#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
避障诊断监视器：只订阅数据，不发布任何指令。

用途：排查"前方有空间，小车却前后反复"时，判断问题出在
      指令层（谁在发速度、指令是否来回翻）还是执行层（底盘跟不上轮速）。

日志内容（有活动导航目标时每 period 秒一条，默认 2 s）：
  cmd   : 最近一条 /cmd_vel 的 vx / vy / wz，以及 /cmd_vel 的发布节点
  wheel : /wheel_odom 实测线速度与角速度（底盘反馈）
  scan  : /scan_filtered 前(±30°)、左(30~90°)、右(-90~-30°) 三区最小距离
  rev   : 最近 reverse_window 秒内纵向指令反向次数

查看方式：
  grep '\\[avoidance\\]' ~/.ros/log/latest/rosout.log | tail -30

判读：
  * 指令在前后之间切换 -> 看 src 是谁在发速度，多为 DWA 在两条轨迹间摆动
  * 指令持续前进但 wheel 反向或接近 0 -> 查底盘跟踪、串口响应、轮径/编码器参数
'''
import os

import rospy
from actionlib_msgs.msg import GoalStatus, GoalStatusArray
from geometry_msgs.msg import Twist
from move_base_msgs.msg import MoveBaseActionResult
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

try:
    import xmlrpc.client as xmlrpc  # Python 3
except ImportError:  # pragma: no cover
    import xmlrpclib as xmlrpc  # Python 2

STATUS_NAME = {
    GoalStatus.PENDING: 'PENDING',
    GoalStatus.ACTIVE: 'ACTIVE',
    GoalStatus.PREEMPTED: 'PREEMPTED',
    GoalStatus.SUCCEEDED: 'SUCCEEDED',
    GoalStatus.ABORTED: 'ABORTED',
    GoalStatus.REJECTED: 'REJECTED',
    GoalStatus.PREEMPTING: 'PREEMPTING',
    GoalStatus.RECALLING: 'RECALLING',
    GoalStatus.RECALLED: 'RECALLED',
    GoalStatus.LOST: 'LOST',
}
ACTIVE_STATES = (GoalStatus.PENDING, GoalStatus.ACTIVE, GoalStatus.PREEMPTING)
REVERSE_EPS = 0.01   # 小于该值的纵向指令视为 0，不计入反向


class AvoidanceMonitor(object):
    def __init__(self):
        self.period = rospy.get_param('~period', 2.0)
        self.reverse_window = rospy.get_param('~reverse_window', 4.0)
        self.cmd_topic = rospy.get_param('~cmd_vel_topic', '/cmd_vel')
        self.odom_topic = rospy.get_param('~odom_topic', '/wheel_odom')
        self.scan_topic = rospy.get_param('~scan_topic', '/scan_filtered')
        self.status_topic = rospy.get_param('~status_topic', '/move_base/status')
        self.result_topic = rospy.get_param('~result_topic', '/move_base/result')

        self.cmd = None          # (vx, vy, wz, stamp)
        self.odom = None         # (vx, wz, stamp)
        self.zones = None        # (front, left, right)
        self.vx_hist = []        # [(t, vx)]
        self.goal_active = False
        self.goal_start = None
        self.metrics = []

        self._pub_cache = []
        self._pub_stamp = 0.0
        self._master = None
        try:
            uri = os.environ.get('ROS_MASTER_URI', 'http://localhost:11311')
            self._master = xmlrpc.ServerProxy(uri)
        except Exception:
            self._master = None

        rospy.Subscriber(self.cmd_topic, Twist, self._cmd_cb, queue_size=20)
        rospy.Subscriber(self.odom_topic, Odometry, self._odom_cb, queue_size=20)
        rospy.Subscriber(self.scan_topic, LaserScan, self._scan_cb, queue_size=5)
        rospy.Subscriber(self.status_topic, GoalStatusArray, self._status_cb,
                         queue_size=5)
        rospy.Subscriber(self.result_topic, MoveBaseActionResult, self._result_cb,
                         queue_size=5)

        rospy.Timer(rospy.Duration(self.period), self._tick)
        rospy.loginfo('[avoidance] 监视器已启动: cmd=%s odom=%s scan=%s period=%.1fs',
                      self.cmd_topic, self.odom_topic, self.scan_topic, self.period)

    # ---------------- 数据采集 ----------------
    def _cmd_cb(self, msg):
        now = rospy.get_time()
        self.cmd = (msg.linear.x, msg.linear.y, msg.angular.z, now)
        self.vx_hist.append((now, msg.linear.x))
        keep = now - max(self.reverse_window, self.period) - 1.0
        self.vx_hist = [item for item in self.vx_hist if item[0] >= keep]

    def _odom_cb(self, msg):
        self.odom = (msg.twist.twist.linear.x, msg.twist.twist.angular.z,
                     rospy.get_time())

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
            if abs(a) <= 0.5236:          # ±30°
                idx = 0
            elif 0.5236 < a <= 1.5708:    # 30~90°
                idx = 1
            elif -1.5708 <= a < -0.5236:  # -90~-30°
                idx = 2
            else:
                continue
            if rng < zones[idx]:
                zones[idx] = rng
        self.zones = tuple(zones)

    def _status_cb(self, msg):
        active = any(s.status in ACTIVE_STATES for s in msg.status_list)
        if active and not self.goal_active:
            self.goal_active = True
            self.goal_start = rospy.get_time()
            self.metrics = []
            rospy.loginfo('[avoidance] 检测到活动导航目标，开始记录')
        elif not active and self.goal_active:
            self.goal_active = False
            self._report_goal_end()

    def _result_cb(self, msg):
        st = msg.status
        text = st.text if st.text else '(无文本)'
        rospy.loginfo('[avoidance] 目标结束: status=%s(%d) 原因/结果: %s',
                      STATUS_NAME.get(st.status, 'UNKNOWN'), st.status, text)

    # ---------------- 输出 ----------------
    def _publishers(self):
        if self._master is None:
            return self._pub_cache
        now = rospy.get_time()
        if now - self._pub_stamp < 5.0:
            return self._pub_cache
        self._pub_stamp = now
        try:
            code, _, state = self._master.getSystemState('/avoidance_monitor')
            if code == 1:
                self._pub_cache = dict(state[0]).get(self.cmd_topic, [])
        except Exception:
            pass
        return self._pub_cache

    def _reversals(self):
        now = rospy.get_time()
        sign = 0
        count = 0
        for stamp, vx in self.vx_hist:
            if now - stamp > self.reverse_window:
                continue
            if vx > REVERSE_EPS:
                cur = 1
            elif vx < -REVERSE_EPS:
                cur = -1
            else:
                continue
            if sign != 0 and cur != sign:
                count += 1
            sign = cur
        return count

    def _fmt(self, value):
        return 'n/a' if value is None or value == float('inf') else '%.2f' % value

    def _snapshot(self):
        vx = self.cmd[0] if self.cmd else None
        vy = self.cmd[1] if self.cmd else None
        wz = self.cmd[2] if self.cmd else None
        wvx = self.odom[0] if self.odom else None
        wwz = self.odom[1] if self.odom else None
        front, left, right = self.zones if self.zones else (None, None, None)
        rev = self._reversals()
        return (vx, vy, wz, wvx, wwz, front, left, right, rev)

    def _tick(self, _event):
        if not self.goal_active:
            return
        vx, vy, wz, wvx, wwz, front, left, right, rev = self._snapshot()
        elapsed = rospy.get_time() - (self.goal_start or rospy.get_time())
        rospy.loginfo(
            '[avoidance] t=%.1fs cmd=(vx=%s vy=%s wz=%s) src=%s '
            'wheel=(vx=%s wz=%s) scan(front=%s left=%s right=%s) rev=%d/%.0fs',
            elapsed, self._fmt(vx), self._fmt(vy), self._fmt(wz),
            self._publishers(), self._fmt(wvx), self._fmt(wwz),
            self._fmt(front), self._fmt(left), self._fmt(right),
            rev, self.reverse_window)
        self.metrics.append((front, left, right, rev))

    def _report_goal_end(self):
        duration = rospy.get_time() - (self.goal_start or rospy.get_time())
        if not self.metrics:
            rospy.loginfo('[avoidance] 目标结束，时长 %.1fs（无采样）', duration)
            return
        fronts = [m[0] for m in self.metrics if m[0] not in (None, float('inf'))]
        revs = [m[3] for m in self.metrics]
        rospy.loginfo(
            '[avoidance] 目标结束: 时长 %.1fs 采样 %d 次 最近距离最小 %.2f m '
            '纵向反向次数 max=%d',
            duration, len(self.metrics), min(fronts) if fronts else -1.0,
            max(revs) if revs else 0)


def main():
    rospy.init_node('avoidance_monitor')
    AvoidanceMonitor()
    rospy.spin()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
