#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
单点导航测试：发一个 move_base 目标并打印结果与原因。

用于"起点能不能转出去"的验证：先发一个沿通道方向的近点，再测原目标。

用法：
  python3 send_goal.py --x 1.20 --y 1.35 --yaw 270
  python3 send_goal.py --x 1.95 --y 3.10 --yaw 90 --timeout 55
  python3 send_goal.py --index 5          # 直接用 LZR_run.py 里的 GOALS[5]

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


def load_goals():
    """尽量复用 LZR_run.py 的 GOALS，避免两处坐标不一致。"""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
    path = os.path.join(root, 'LZR_run.py')
    if not os.path.exists(path):
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location('_lzr_goals', path)
    try:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.GOALS
    except Exception:
        return None


def parse_args():
    parser = argparse.ArgumentParser(description='单点导航测试')
    parser.add_argument('--x', type=float)
    parser.add_argument('--y', type=float)
    parser.add_argument('--yaw', type=float, default=0.0, help='单位：度')
    parser.add_argument('--index', type=int, help='使用 LZR_run.py 的 GOALS[index]')
    parser.add_argument('--frame', default='map')
    parser.add_argument('--timeout', type=float, default=40.0)
    args, _ = parser.parse_known_args(rospy.myargv()[1:])

    if args.index is not None:
        goals = load_goals()
        if not goals or not (0 <= args.index < len(goals)):
            parser.error('读不到 LZR_run.py 的 GOALS[%d]' % args.index)
        args.x, args.y, args.yaw = goals[args.index]
    if args.x is None or args.y is None:
        parser.error('需要 --x/--y/--yaw，或 --index')
    return args


def main():
    args = parse_args()
    rospy.init_node('send_goal', anonymous=True)

    client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
    print('等待 move_base 动作服务器...')
    if not client.wait_for_server(rospy.Duration(30)):
        print('[失败] move_base 未就绪，先确认 navigation.launch 已启动')
        return 1

    goal = MoveBaseGoal()
    goal.target_pose.header.frame_id = args.frame
    goal.target_pose.header.stamp = rospy.Time.now()
    goal.target_pose.pose.position.x = args.x
    goal.target_pose.pose.position.y = args.y
    q = yaw_to_quaternion(math.radians(args.yaw))
    goal.target_pose.pose.orientation.x = q[0]
    goal.target_pose.pose.orientation.y = q[1]
    goal.target_pose.pose.orientation.z = q[2]
    goal.target_pose.pose.orientation.w = q[3]

    print('发送目标: x=%.2f y=%.2f yaw=%.0f° (frame=%s, 超时 %.0fs)'
          % (args.x, args.y, args.yaw, args.frame, args.timeout))
    start = rospy.get_time()
    client.send_goal(goal)

    finished = client.wait_for_result(rospy.Duration(args.timeout))
    elapsed = rospy.get_time() - start
    state = client.get_state() if finished else GoalStatus.LOST
    reason = client.get_goal_status_text()

    if not finished:
        client.cancel_goal()
        print('[超时] %.0fs 内未结束，已取消目标。' % args.timeout)
        print('       若小车仍在沿有效路径前进，用 --timeout 55 再试。')
        return 2

    print('结果: %s(%d) 原因: %s 耗时 %.1fs'
          % (STATUS_NAME.get(state, 'UNKNOWN'), state,
             reason if reason else '(无文本)', elapsed))

    if state == GoalStatus.SUCCEEDED:
        print('[成功] 该点可达。')
        return 0

    print('[失败] 排查方向：')
    if reason and ('plan' in reason.lower()):
        print('  - 规划失败：查目标是否在占用/膨胀区、地图连通性、AMCL 定位')
    elif reason and ('collision' in reason.lower() or 'velocity' in reason.lower()):
        print('  - DWA 无法生成安全轨迹：查起点外廓(0.36x0.30)、朝向、局部障碍')
    else:
        print('  - 看 nav-log 标签页或 rosout.log 中 [规划失败]/[DWA失败]/[恢复动作]')
    return 3


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except rospy.ROSInterruptException:
        pass
