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

输出：
  发出后等待结果，打印 state / reason / 耗时；失败时给出排查方向。
只通过 actionlib 发目标，不直接发布 /cmd_vel。
'''
import argparse
import math
import os
import sys

import actionlib
import rospy
from actionlib_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from std_msgs.msg import String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

STATUS_NAME = {
    GoalStatus.PENDING: 'PENDING', GoalStatus.ACTIVE: 'ACTIVE',
    GoalStatus.PREEMPTED: 'PREEMPTED', GoalStatus.SUCCEEDED: 'SUCCEEDED',
    GoalStatus.ABORTED: 'ABORTED', GoalStatus.REJECTED: 'REJECTED',
    GoalStatus.PREEMPTING: 'PREEMPTING', GoalStatus.RECALLING: 'RECALLING',
    GoalStatus.RECALLED: 'RECALLED', GoalStatus.LOST: 'LOST',
}


def yaw_to_quaternion(yaw):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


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
    parser.add_argument('--timeout', type=float, default=40.0)
    args, _ = parser.parse_known_args(rospy.myargv()[1:])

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


def report(tag, x, y, yaw, timeout, finished, state, reason, elapsed):
    print('%s 目标 x=%.2f y=%.2f yaw=%.0f° (超时 %.0fs)'
          % (tag, x, y, yaw, timeout))
    if not finished:
        print('  [超时] %.0fs 内未结束，已取消目标。' % timeout)
        print('         若小车仍在沿有效路径前进，用 --timeout 55 再试。')
        return 2
    print('  结果: %s(%d) 原因: %s 耗时 %.1fs'
          % (STATUS_NAME.get(state, 'UNKNOWN'), state,
             reason if reason else '(无文本)', elapsed))
    if state == GoalStatus.SUCCEEDED:
        print('  [成功] 该点可达。')
        return 0
    print('  [失败] 排查方向：')
    if reason and 'plan' in reason.lower():
        print('    - 规划失败：查目标是否在占用/膨胀区、地图连通性、AMCL 定位')
    elif reason and ('collision' in reason.lower() or 'velocity' in reason.lower()):
        print('    - DWA 无法生成安全轨迹：查起点外廓(0.36x0.30)、朝向、局部障碍')
    else:
        print('    - 看 nav-log 标签页：有 [恢复动作] 就是旋转恢复，'
              '有 [停滞] 就是 DWA 给不出速度')
    return 3


def run_route(client, index, frame, timeout):
    """按 TRANSIT[index] 逐段复跑，任一段失败即停。"""
    goals, transit = load_mission()
    if not goals or not (0 <= index < len(goals)):
        print('[失败] 读不到 LZR_run.py 的 GOALS[%d]' % index)
        return 1
    route = list(transit.get(index, [])) + [goals[index]]
    print('复跑 goals[%d] 的中转路线，共 %d 段' % (index, len(route)))
    for i, p in enumerate(route):
        tag = '[%d/%d]' % (i + 1, len(route))
        rc = report(tag, p[0], p[1], p[2], timeout,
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

    if args.route is not None:
        return run_route(client, args.route, args.frame, args.timeout)

    return report('发送', args.x, args.y, args.yaw, args.timeout,
                  *send_one(client, args.x, args.y, args.yaw,
                            args.frame, args.timeout))


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except rospy.ROSInterruptException:
        pass
