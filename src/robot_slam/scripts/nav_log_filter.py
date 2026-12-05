#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
导航关键日志汇总（供 117843.sh 的 nav-log 标签页使用）。

集中显示：
  * 地图名与栅格信息（/map）
  * 初始位姿 / 定位跳变（/amcl_pose）
  * 目标开始、结束与原因（/move_base/status、/move_base/result）
  * 恢复行为的名字与序号（/move_base/recovery_status，如 rotate_recovery）
  * 指令长期为 0 的停滞提示（区分"在转"和"DWA 给不出速度"）
  * 1 Hz 速度对照：/cmd_vel 指令 vs /wheel_odom 实测
  * 1 Hz 雷达三区最小距离（/scan_filtered）
  * 规划失败、DWA 失败、恢复动作、TF 超时（从 /rosout 过滤）

去重策略：
  同类信息按类别每 5 秒最多显示一次，被折叠的条数在下一次显示时以
  "(+N)" 标出。完整记录仍保留在 ~/.ros/log/latest/rosout.log。

说明：
  * 本节点只订阅，不发布任何指令。
  * 输出走 stdout（print），不写 rospy.loginfo，避免污染 rosout。
'''
import re

import rospy
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry, OccupancyGrid
from rosgraph_msgs.msg import Log
from actionlib_msgs.msg import GoalStatus, GoalStatusArray
from move_base_msgs.msg import MoveBaseActionResult, RecoveryStatus
from sensor_msgs.msg import LaserScan

DEDUP_INTERVAL = 5.0
# cmd_vel 连续为 0 超过该秒数，判定为"规划器给不出速度"而不是"正在转向"
STALL_SECONDS = 3.0

STATUS_NAME = {
    GoalStatus.PENDING: 'PENDING', GoalStatus.ACTIVE: 'ACTIVE',
    GoalStatus.PREEMPTED: 'PREEMPTED', GoalStatus.SUCCEEDED: 'SUCCEEDED',
    GoalStatus.ABORTED: 'ABORTED', GoalStatus.REJECTED: 'REJECTED',
    GoalStatus.PREEMPTING: 'PREEMPTING', GoalStatus.RECALLING: 'RECALLING',
    GoalStatus.RECALLED: 'RECALLED', GoalStatus.LOST: 'LOST',
}
ACTIVE_STATES = (GoalStatus.PENDING, GoalStatus.ACTIVE, GoalStatus.PREEMPTING)

# 需要从 /rosout 里挑出来的关键行（顺序即优先级）
PATTERNS = [
    ('规划失败', re.compile(
        r'Failed to get a plan|failed to find a valid plan|'
        r'Got new plan.*failed|Unable to get a plan', re.I)),
    ('DWA失败', re.compile(
        r'DWA planner failed|Could not find a valid velocity|'
        r'potential collision|Trajectory Rollout failed|'
        r'Failed to find a valid control|'
        r'Rotate recovery|aborting', re.I)),
    ('恢复动作', re.compile(
        r'Recovery behavior|clearing.*costmap|conservative reset|'
        r'rotate recovery|clearing radius', re.I)),
    ('TF问题', re.compile(
        r'Timed out waiting for transform|Lookup would require extrapolation', re.I)),
]


def out(msg):
    print('[navlog] ' + msg)
    try:
        import sys
        sys.stdout.flush()
    except Exception:
        pass


class NavLogFilter(object):
    def __init__(self):
        self.cmd = None
        self.odom = None
        self.zones = None
        self.goal_active = False
        self.goal_start = None
        self.last_pose = None
        self.stall_since = None
        self.stall_reported = False
        self._last_hit = {}
        self._suppressed = {}

        rospy.Subscriber('/map', OccupancyGrid, self._map_cb, queue_size=1)
        rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, self._pose_cb,
                         queue_size=5)
        rospy.Subscriber('/move_base/status', GoalStatusArray, self._status_cb,
                         queue_size=5)
        rospy.Subscriber('/move_base/result', MoveBaseActionResult, self._result_cb,
                         queue_size=5)
        # 恢复行为：只在真正执行时发布，能直接区分"原地旋转恢复"与"DWA 转向"
        rospy.Subscriber('/move_base/recovery_status', RecoveryStatus,
                         self._recovery_cb, queue_size=5)
        rospy.Subscriber('/cmd_vel', Twist, self._cmd_cb, queue_size=20)
        rospy.Subscriber('/wheel_odom', Odometry, self._odom_cb, queue_size=20)
        rospy.Subscriber('/scan_filtered', LaserScan, self._scan_cb, queue_size=5)
        rospy.Subscriber('/rosout', Log, self._rosout_cb, queue_size=50)

        rospy.Timer(rospy.Duration(1.0), self._tick)
        out('导航日志汇总已启动（同类信息 %ds 内只显示一次，完整记录见 rosout.log）'
            % int(DEDUP_INTERVAL))

    # ---------------- 基础数据 ----------------
    def _map_cb(self, msg):
        info = msg.info
        out('地图: %dx%d @ %.3f m/px, origin=[%.2f, %.2f], 覆盖 x[%.2f, %.2f] y[%.2f, %.2f]'
            % (info.width, info.height, info.resolution,
               info.origin.position.x, info.origin.position.y,
               info.origin.position.x, info.origin.position.x + info.width * info.resolution,
               info.origin.position.y, info.origin.position.y + info.height * info.resolution))

    def _pose_cb(self, msg):
        p = msg.pose.pose.position
        if self.last_pose is None:
            out('初始位姿: x=%.3f y=%.3f' % (p.x, p.y))
        else:
            jump = ((p.x - self.last_pose[0]) ** 2 + (p.y - self.last_pose[1]) ** 2) ** 0.5
            if jump > 0.30:
                out('定位跳变: %.2f m -> (%.2f, %.2f)' % (jump, p.x, p.y))
        self.last_pose = (p.x, p.y)

    def _status_cb(self, msg):
        active = any(s.status in ACTIVE_STATES for s in msg.status_list)
        if active and not self.goal_active:
            self.goal_active = True
            self.goal_start = rospy.get_time()
            out('目标开始')
        elif not active and self.goal_active:
            self.goal_active = False
            dt = rospy.get_time() - (self.goal_start or rospy.get_time())
            out('目标结束: 耗时 %.1fs' % dt)

    def _result_cb(self, msg):
        st = msg.status
        out('目标结果: %s(%d) %s'
            % (STATUS_NAME.get(st.status, 'UNKNOWN'), st.status,
               st.text if st.text else '(无文本)'))

    def _recovery_cb(self, msg):
        """恢复行为只在执行期间发布；出现即说明 move_base 已判定原地卡住。"""
        name = msg.recovery_behavior_name or '(未命名)'
        key = 'recovery:' + name
        now = rospy.get_time()
        if now - self._last_hit.get(key, 0.0) < 2.0:
            return
        self._last_hit[key] = now
        p = msg.pose_stamped.pose.position
        out('[恢复动作] %s (%d/%d) 触发位姿 (%.2f, %.2f)'
            % (name, msg.current_recovery_number + 1,
               msg.total_number_of_recoveries, p.x, p.y))

    def _check_stall(self):
        """指令长期为 0 → 是规划器给不出速度，不是"正在原地转"。"""
        if self.cmd is None:
            return
        idle = abs(self.cmd[0]) < 1e-3 and abs(self.cmd[2]) < 1e-3
        if not idle:
            self.stall_since = None
            self.stall_reported = False
            return
        now = rospy.get_time()
        if self.stall_since is None:
            self.stall_since = now
        elif not self.stall_reported and now - self.stall_since >= STALL_SECONDS:
            self.stall_reported = True
            out('[停滞] cmd_vel 已 %.0fs 全为 0：DWA 未给出可行速度，不是转向中。'
                '检查起步余隙/旋转空间/局部障碍' % (now - self.stall_since))

    def _cmd_cb(self, msg):
        self.cmd = (msg.linear.x, msg.linear.y, msg.angular.z)

    def _odom_cb(self, msg):
        self.odom = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    def _scan_cb(self, msg):
        zones = [float('inf')] * 3
        angle = msg.angle_min
        for rng in msg.ranges:
            a = angle
            angle += msg.angle_increment
            if rng != rng or rng == float('inf') or rng < msg.range_min:
                continue
            if rng > min(msg.range_max, 6.0):
                continue
            if abs(a) <= 0.5236:
                idx = 0
            elif 0.5236 < a <= 1.5708:
                idx = 1
            elif -1.5708 <= a < -0.5236:
                idx = 2
            else:
                continue
            if rng < zones[idx]:
                zones[idx] = rng
        self.zones = zones

    # ---------------- 关键日志过滤 ----------------
    def _rosout_cb(self, msg):
        text = msg.msg
        for tag, pattern in PATTERNS:
            if not pattern.search(text):
                continue
            now = rospy.get_time()
            last = self._last_hit.get(tag, 0.0)
            if now - last >= DEDUP_INTERVAL:
                pending = self._suppressed.pop(tag, 0)
                suffix = ' (+%d 条同类已折叠)' % pending if pending else ''
                out('[%s] %s%s' % (tag, text.strip().replace('\n', ' '), suffix))
                self._last_hit[tag] = now
            else:
                self._suppressed[tag] = self._suppressed.get(tag, 0) + 1
            return  # 一条消息只归类一次

    # ---------------- 周期摘要 ----------------
    def _tick(self, _event):
        if not self.goal_active:
            self.stall_since = None
            self.stall_reported = False
            return
        self._check_stall()
        cvx = '%+.2f' % self.cmd[0] if self.cmd else 'n/a'
        cvy = '%+.2f' % self.cmd[1] if self.cmd else 'n/a'
        cwz = '%+.2f' % self.cmd[2] if self.cmd else 'n/a'
        wvx = '%+.2f' % self.odom[0] if self.odom else 'n/a'
        wwz = '%+.2f' % self.odom[1] if self.odom else 'n/a'
        if self.zones:
            scan = 'f=%.2f l=%.2f r=%.2f' % tuple(
                -1.0 if z == float('inf') else z for z in self.zones)
        else:
            scan = 'f=n/a l=n/a r=n/a'
        out('cmd(vx=%s vy=%s wz=%s) wheel(vx=%s wz=%s) scan(%s)'
            % (cvx, cvy, cwz, wvx, wwz, scan))


def main():
    rospy.init_node('nav_log_filter')
    NavLogFilter()
    rospy.spin()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
