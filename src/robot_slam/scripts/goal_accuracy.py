#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
到点精度分解：把"停不准"拆成 定位误差 与 控制误差。

用途（对应"只跑 42 号点，量出误差来自哪里"）：
  车停稳后，用卷尺量出车身实际位置，再和地图估计（/amcl_pose）比：
    est_err = |地图估计 - 目标|     控制/定位综合效果
    act_err = |实车实测 - 目标|     真正到没到
    loc_err = |实车实测 - 地图估计| 定位偏差
  loc_err 大 → 先修定位（AMCL 初值、激光贴图、轮系/IMU）；
  loc_err 小但 act_err 大 → 地图与实车一致，是控制精度/目标坐标问题。

用法：
  # 刚跑完 goals[5] 42 号点，量好实际位置后执行
  python3 goal_accuracy.py --goal "0.95 2.75 -90" --actual "0.98 2.71"
  # 只量地图估计（还没量实车）
  python3 goal_accuracy.py --goal "0.95 2.75 -90"

说明：
  * 只订阅 /amcl_pose，不发目标、不发速度。
  * 同一目标连跑三次、每次记录 act_err，用离散度判断是否可重复。
'''
import argparse
import math
import os
import sys

import rospy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from geometry_msgs.msg import PoseWithCovarianceStamped  # noqa: E402


def parse_xy(text):
    parts = text.replace(',', ' ').split()
    if len(parts) not in (2, 3):
        raise argparse.ArgumentTypeError('格式应为 "x y" 或 "x y yaw"')
    return tuple(float(v) for v in parts)


def wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0


def judge(est_err, act_err, loc_err, tol=0.15, loc_tol=0.10):
    """按"定位误差 vs 控制误差"给出结论。返回 (级别, 文本)。"""
    if est_err <= tol and act_err <= tol:
        return 'ok', '地图估计与实车都在 %.2fm 容差内，这一杆合格' % tol
    if est_err <= tol and act_err > tol:
        if loc_err >= loc_tol:
            return 'fail', ('地图估计进了容差(%.2fm)，实车却差 %.2fm，'
                            '定位偏差 %.2fm → 先重做 AMCL 初始定位、用 '
                            'check_map_alignment.py 核对激光墙线，再复查轮系与 IMU'
                            % (est_err, act_err, loc_err))
        return 'warn', ('地图估计 %.2fm、实车 %.2fm、定位偏差只有 %.2fm：'
                        '地图和实车一致，偏的是目标本身，先复量该点地面坐标'
                        % (est_err, act_err, loc_err))
    if act_err <= tol:
        return 'warn', ('地图估计超差(%.2fm)但实车达标(%.2fm)：定位在终点附近漂了，'
                        '查 AMCL 跳变与激光贴合' % (est_err, act_err))
    return 'warn', ('地图估计 %.2fm、实车 %.2fm 都超差：控制器没停在容差内，'
                    '先降速复测，再查打滑与 DWA 到点判定' % (est_err, act_err))


class PoseWatch(object):
    def __init__(self, topic):
        self.pose = None
        rospy.Subscriber(topic, PoseWithCovarianceStamped, self._cb, queue_size=1)

    def _cb(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.pose = (p.x, p.y, math.degrees(2.0 * math.atan2(q.z, q.w)))


def main():
    parser = argparse.ArgumentParser(description='到点精度分解（定位 vs 控制）')
    parser.add_argument('--goal', type=parse_xy, required=True,
                        help='目标位姿 "x y [yaw]"')
    parser.add_argument('--actual', type=parse_xy, default=None,
                        help='卷尺量出的车身实际位置 "x y [yaw]"')
    parser.add_argument('--tol', type=float, default=0.15,
                        help='DWA xy_goal_tolerance，默认 0.15')
    parser.add_argument('--loc-tol', type=float, default=0.10,
                        help='定位偏差阈值，超过就按定位问题处理，默认 0.10')
    parser.add_argument('--topic', default='/amcl_pose')
    parser.add_argument('--wait', type=float, default=2.0)
    args, _ = parser.parse_known_args(rospy.myargv()[1:])

    rospy.init_node('goal_accuracy')
    watch = PoseWatch(args.topic)
    rospy.sleep(args.wait)
    if watch.pose is None:
        print('[失败] %.0fs 内没收到 %s，AMCL 是否在跑？'
              % (args.wait, args.topic))
        return 1

    gx, gy = args.goal[0], args.goal[1]
    ex, ey, eyaw = watch.pose
    est_err = math.hypot(ex - gx, ey - gy)

    print('目标      : (%.2f, %.2f)' % (gx, gy))
    print('地图估计  : (%.2f, %.2f, %.1f°)  est_err = %.3f m'
          % (ex, ey, eyaw, est_err))
    if len(args.goal) == 3:
        print('目标朝向  : %.0f°，估计朝向偏差 %.1f°'
              % (args.goal[2], abs(wrap_deg(eyaw - args.goal[2]))))

    if args.actual is None:
        print('\n未给 --actual：请用卷尺量出车身实际位置后重跑，例如')
        print('  python3 goal_accuracy.py --goal "%.2f %.2f" --actual "x y"'
              % (gx, gy))
        if est_err <= args.tol:
            print('当前地图估计已在容差内；实车是否到位必须靠实测确认。')
        else:
            print('当前地图估计已超容差(>%.2f)，先查控制/打滑。' % args.tol)
        return 0

    ax, ay = args.actual[0], args.actual[1]
    act_err = math.hypot(ax - gx, ay - gy)
    loc_err = math.hypot(ax - ex, ay - ey)
    print('车体实测  : (%.2f, %.2f)        act_err = %.3f m' % (ax, ay, act_err))
    print('定位偏差  : loc_err = %.3f m（实测 与 地图估计 之差）' % loc_err)

    level, text = judge(est_err, act_err, loc_err,
                        tol=args.tol, loc_tol=args.loc_tol)
    tag = {'ok': '[合格]', 'warn': '[待查]', 'fail': '[定位问题]'}[level]
    print('\n%s %s' % (tag, text))
    print('\n验收提示：同一起点连跑三次并记录 act_err；'
          '离散度小才说明可重复，单次偏差不足以定论。')
    return 0 if level == 'ok' else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except rospy.ROSInterruptException:
        pass
