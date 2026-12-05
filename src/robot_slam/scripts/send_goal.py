#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
单点导航测试：发一个 move_base 目标并打印结果与原因。

用于"起点能不能转出去"的验证：先发一个沿通道方向的近点，再测原目标。

用法：
  python3 send_goal.py --x 1.20 --y 1.35 --yaw 270
  python3 send_goal.py --x 1.95 --y 3.10 --yaw 90 --timeout 55
  python3 send_goal.py --index 5          # 直接用 LZR_run.py 里的 GOALS[5]
  python3 send_goal.py --route 11         # 按 LZR_run.py 的 TRANSIT[11] 逐段复跑

  # 原地左转 30°（frame=base_link 的简写，用于验证"静止能不能转"）
  python3 send_goal.py --rotate 30 --timeout 20
  python3 send_goal.py --frame base_link --x 0 --y 0 --yaw 30

  # 车后方 0.35m、朝向不变（验证倒车链路；先 dynparam 放开 min_vel_x）
  python3 send_goal.py --frame base_link --x=-0.35 --y=0 --yaw=0 --timeout 25

frame=base_link 时目标按"发目标那一刻的车体位姿"换算成 map 再算残差，
所以结束偏差仍然是 map 坐标系下的位置与朝向。

输出：
  发出后等待结果，打印 state / reason / 耗时；失败时再打印结束位姿偏差
  （位置偏差 m、朝向偏差 °），用来区分"转不出去"和"只差朝向没收敛"。
只通过 actionlib 发目标，不直接发布 /cmd_vel。
'''
import argparse
import math
import os
import sys

import actionlib
import rospy
from actionlib_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 实车生效的到点容差；main() 里用 rosparam 覆盖（日志里的写死值常常对不上实车）
TOL = {'xy': 0.15, 'yaw_deg': 0.57}

STATUS_NAME = {
    GoalStatus.PENDING: 'PENDING', GoalStatus.ACTIVE: 'ACTIVE',
    GoalStatus.PREEMPTED: 'PREEMPTED', GoalStatus.SUCCEEDED: 'SUCCEEDED',
    GoalStatus.ABORTED: 'ABORTED', GoalStatus.REJECTED: 'REJECTED',
    GoalStatus.PREEMPTING: 'PREEMPTING', GoalStatus.RECALLING: 'RECALLING',
    GoalStatus.RECALLED: 'RECALLED', GoalStatus.LOST: 'LOST',
}


def yaw_to_quaternion(yaw):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class PoseWatch(object):
    """持续记录 /amcl_pose，失败时用来区分"转不出去"和"只差朝向"。"""

    def __init__(self):
        self.pose = None
        rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped,
                         self._cb, queue_size=1)

    def _cb(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.pose = (p.x, p.y, 2.0 * math.atan2(q.z, q.w))

    def error_to(self, x, y, yaw_deg):
        """返回 (位置偏差 m, 朝向偏差 °)；没有位姿返回 (None, None)。"""
        if self.pose is None:
            return None, None
        px, py, yaw = self.pose
        dyaw = (math.radians(yaw_deg) - yaw + math.pi) % (2 * math.pi) - math.pi
        return math.hypot(x - px, y - py), abs(math.degrees(dyaw))


def target_in_map(watcher, x, y, yaw_deg, frame):
    """把目标换算成 map 坐标，供"结束残差"使用。

    frame=map 时原样返回；frame=base_link 时按"发送前那一刻的位姿"换算
    （纯旋转测试 --x 0 --y 0 --yaw 30 就是这种）。拿不到位姿返回 None。
    """
    if frame == 'map':
        return x, y, yaw_deg
    if frame != 'base_link':
        return None
    if watcher.pose is None:
        return None
    sx, sy, syaw = watcher.pose
    mx = sx + x * math.cos(syaw) - y * math.sin(syaw)
    my = sy + x * math.sin(syaw) + y * math.cos(syaw)
    return mx, my, math.degrees(syaw) + yaw_deg


def load_mission():
    """复用 LZR_run.py 的 GOALS / TRANSIT，避免两处坐标不一致。"""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
    path = os.path.join(root, 'LZR_run.py')
    if not os.path.exists(path):
        return None, {}
    import importlib.util
    spec = importlib.util.spec_from_file_location('_lzr_mission', path)
    try:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.GOALS, getattr(module, 'TRANSIT', {})
    except Exception:
        return None, {}


def parse_args():
    parser = argparse.ArgumentParser(description='单点 / 分段导航测试')
    parser.add_argument('--x', type=float)
    parser.add_argument('--y', type=float)
    parser.add_argument('--yaw', type=float, default=0.0, help='单位：度')
    parser.add_argument('--index', type=int, help='使用 LZR_run.py 的 GOALS[index]')
    parser.add_argument('--route', type=int,
                        help='按 TRANSIT[index] 逐段复跑，最后到 GOALS[index]')
    parser.add_argument('--frame', default='map')
    parser.add_argument('--rotate', type=float,
                        help='原地转向测试：等价于 --frame base_link --x 0 --y 0 '
                             '--yaw DEG（正数向左）')
    parser.add_argument('--timeout', type=float, default=40.0)
    args, _ = parser.parse_known_args(rospy.myargv()[1:])

    if args.rotate is not None:
        args.frame = 'base_link'
        args.x, args.y, args.yaw = 0.0, 0.0, args.rotate
    if args.route is not None:
        return args
    if args.index is not None:
        goals, _ = load_mission()
        if not goals or not (0 <= args.index < len(goals)):
            parser.error('读不到 LZR_run.py 的 GOALS[%d]' % args.index)
        args.x, args.y, args.yaw = goals[args.index]
    if args.x is None or args.y is None:
        parser.error('需要 --x/--y/--yaw，或 --index，或 --route')
    return args


def send_one(client, x, y, yaw, frame, timeout):
    """发一个目标并等结果；超时会主动 cancel。返回 (finished, state, reason, elapsed)。"""
    goal = MoveBaseGoal()
    goal.target_pose.header.frame_id = frame
    goal.target_pose.header.stamp = rospy.Time.now()
    goal.target_pose.pose.position.x = x
    goal.target_pose.pose.position.y = y
    q = yaw_to_quaternion(math.radians(yaw))
    goal.target_pose.pose.orientation.x = q[0]
    goal.target_pose.pose.orientation.y = q[1]
    goal.target_pose.pose.orientation.z = q[2]
    goal.target_pose.pose.orientation.w = q[3]

    start = rospy.get_time()
    client.send_goal(goal)
    finished = client.wait_for_result(rospy.Duration(timeout))
    elapsed = rospy.get_time() - start
    state = client.get_state() if finished else GoalStatus.LOST
    reason = client.get_goal_status_text()
    if not finished:
        client.cancel_goal()
    return finished, state, reason, elapsed


def report_error(watcher, expect, desc):
    """打印结束时的位姿偏差，区分"转不出去"和"只差朝向没收敛"。"""
    if expect is None:
        print('  结束偏差: 拿不到当前位姿或目标不在 map/base_link 帧，无法计算')
        return
    x, y, yaw = expect
    dxy, dyaw = watcher.error_to(x, y, yaw)
    if dxy is None:
        print('  结束偏差: 未收到 /amcl_pose，无法计算')
        return
    tol_xy = TOL['xy']
    tol_yaw = TOL['yaw_deg']
    if dxy <= tol_xy and dyaw > 3.0:
        tail = '  ← 位置已在 %.2fm 容差内，只差朝向没收敛（容差 %.2f°）' % (tol_xy, tol_yaw)
    elif dxy <= tol_xy:
        tail = '  ← 位置与朝向都在容差内'
    else:
        tail = '  ← 位置还没到，先查该点能否通行/转出去'
    print('  结束偏差(相对%s): 位置 %.2fm，朝向 %.1f°%s'
          % (desc, dxy, dyaw, tail))


def report(watcher, tag, req, expect, timeout, finished, state, reason, elapsed):
    x, y, yaw, frame = req
    print('%s 目标 x=%.2f y=%.2f yaw=%.0f° (frame=%s, 超时 %.0fs)'
          % (tag, x, y, yaw, frame, timeout))
    if frame != 'map' and expect is not None:
        print('  期望的 map 位姿: (%.2f, %.2f, %.0f°)'
              % (expect[0], expect[1], expect[2]))
    if not finished:
        print('  [超时] %.0fs 内未结束，已取消目标。' % timeout)
        print('         若小车仍在沿有效路径前进，用 --timeout 55 再试。')
        report_error(watcher, expect, 'map')
        return 2
    print('  结果: %s(%d) 原因: %s 耗时 %.1fs'
          % (STATUS_NAME.get(state, 'UNKNOWN'), state,
             reason if reason else '(无文本)', elapsed))
    if state == GoalStatus.SUCCEEDED:
        print('  [成功] 该点可达。')
        report_error(watcher, expect, 'map')
        return 0
    report_error(watcher, expect, 'map')
    print('  [失败] 排查方向：')
    low = (reason or '').lower()
    if 'plan' in low:
        print('    - 规划失败：查目标是否在占用/膨胀区、地图连通性、AMCL 定位')
    elif 'control' in low:
        print('    - Failed to find a valid control：局部规划器无可行轨迹。'
              '查该点两侧/左前方的近距离回波与车角扫掠范围（外接半径 0.234m）')
    elif 'collision' in low or 'velocity' in low:
        print('    - DWA 无法生成安全轨迹：查起点外廓(0.36x0.30)、朝向、局部障碍')
    else:
        print('    - 看 nav-log 标签页：有 [恢复动作] 就是旋转恢复，'
              '有 [停滞] 就是 DWA 给不出速度')
    print('    - 若"位置已在容差内、只差朝向"：核对目标 yaw 是否对准下一段，'
          '当前实车 yaw_goal_tolerance=%.3f° 很紧' % TOL['yaw_deg'])
    return 3


def route_audit(route):
    """打印每段"到点朝向 vs 下一段方向"：差得多说明到点后还要原地转。"""
    for i, p in enumerate(route):
        tag = '[%d/%d]' % (i + 1, len(route))
        if i + 1 >= len(route):
            print('%s (%.2f, %.2f, %.0f°) 终点，无下一段' % (tag, p[0], p[1], p[2]))
            continue
        nxt = route[i + 1]
        bearing = math.degrees(math.atan2(nxt[1] - p[1], nxt[0] - p[0]))
        diff = abs((p[2] - bearing + 180.0) % 360.0 - 180.0)
        print('%s (%.2f, %.2f, %.0f°) 下一段方向 %.0f° 差 %.0f°%s'
              % (tag, p[0], p[1], p[2], bearing, diff,
                 '  ← 偏大，到点后要原地转' if diff > 45 else ''))


def run_route(client, index, frame, timeout, watcher):
    """按 TRANSIT[index] 逐段复跑，任一段失败即停。"""
    goals, transit = load_mission()
    if not goals or not (0 <= index < len(goals)):
        print('[失败] 读不到 LZR_run.py 的 GOALS[%d]' % index)
        return 1
    route = list(transit.get(index, [])) + [goals[index]]
    print('复跑 goals[%d] 的中转路线，共 %d 段' % (index, len(route)))
    route_audit(route)
    for i, p in enumerate(route):
        tag = '[%d/%d]' % (i + 1, len(route))
        expect = target_in_map(watcher, p[0], p[1], p[2], frame)
        rc = report(watcher, tag, (p[0], p[1], p[2], frame), expect, timeout,
                    *send_one(client, p[0], p[1], p[2], frame, timeout))
        if rc != 0:
            print('[中止] 第 %d 段未通过，先修这一段再复跑整条路线' % (i + 1))
            return rc
    print('[完成] %d 段全部通过。' % len(route))
    return 0


def main():
    args = parse_args()
    rospy.init_node('send_goal', anonymous=True)

    client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
    print('等待 move_base 动作服务器...')
    if not client.wait_for_server(rospy.Duration(30)):
        print('[失败] move_base 未就绪，先确认 navigation.launch 已启动')
        return 1

    ns = '/move_base/DWAPlannerROS'
    TOL['xy'] = float(rospy.get_param(ns + '/xy_goal_tolerance', 0.15))
    TOL['yaw_deg'] = math.degrees(
        float(rospy.get_param(ns + '/yaw_goal_tolerance', 0.01)))
    print('实车到点容差: 位置 %.2fm，朝向 %.2f°' % (TOL['xy'], TOL['yaw_deg']))

    watcher = PoseWatch()
    rospy.sleep(0.3)  # 等一帧 /amcl_pose，失败时才能给出偏差

    if args.route is not None:
        return run_route(client, args.route, args.frame, args.timeout, watcher)

    expect = target_in_map(watcher, args.x, args.y, args.yaw, args.frame)
    return report(watcher, '发送', (args.x, args.y, args.yaw, args.frame), expect,
                  args.timeout,
                  *send_one(client, args.x, args.y, args.yaw,
                            args.frame, args.timeout))


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except rospy.ROSInterruptException:
        pass
