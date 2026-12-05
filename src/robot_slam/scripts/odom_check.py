#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
里程计标定对照：手动走一段，比较 /wheel_odom 与卷尺/角度线实测值。

用途（对应"先校四个轮子和里程计"）：
  日志里的 wheel 是底盘里程计的估计值。轮速跟上了指令，车身也可能没走出
  对应距离（打滑/着地不均）。本工具只订阅 /wheel_odom，给出这一段的
  路径长度、净位移与角度变化，和实测值比出比例误差。

用法：
  # 直行 1m：回车开始 -> 手动/遥控直行约 1m -> 回车结束 -> 输入实测米数
  python3 odom_check.py --mode drive
  # 也可以事先给实测值，不输入
  python3 odom_check.py --mode drive --actual 1.00

  # 原地转 90°：同理，实测值按角度给
  python3 odom_check.py --mode turn --actual 90

判读：
  |比例误差| <= 3%   正常，不用改
  3% ~ 8%            先查有效轮径/编码器分辨率，再跑一次确认是否稳定
  > 8%               先查打滑、四轮是否同时着地、滚子是否卡滞
  若同一方向比例稳定、换方向就变，优先看打滑与着地，不要只改轮径参数

说明：
  * 只订阅，不发 /cmd_vel；开车由人遥控或手推。
  * 一次只测一个量：直行测距离，原地转测角度。
'''
import argparse
import math
import os
import sys

import rospy
from nav_msgs.msg import Odometry

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class OdomAccum(object):
    """累计 /wheel_odom 的路径长度、净位移与角度变化。"""

    def __init__(self, topic, jump_limit=0.5):
        self.jump_limit = jump_limit
        self.path = 0.0
        self.dtheta = 0.0
        self.samples = 0
        self.skipped = 0
        self.first = None
        self.last = None
        rospy.Subscriber(topic, Odometry, self._cb, queue_size=50)

    def _cb(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = 2.0 * math.atan2(q.z, q.w)
        if self.last is not None:
            step = math.hypot(p.x - self.last[0], p.y - self.last[1])
            if step > self.jump_limit:
                # 里程计跳变（重定位/节点重启），不计入
                self.skipped += 1
            else:
                self.path += step
                self.dtheta += wrap(yaw - self.last[2])
                self.samples += 1
        self.last = (p.x, p.y, yaw)
        if self.first is None:
            self.first = self.last

    def reset(self):
        self.path = 0.0
        self.dtheta = 0.0
        self.samples = 0
        self.skipped = 0
        self.first = self.last

    def net(self):
        """净直线位移 (dx, dy, 距离)。"""
        if self.first is None or self.last is None:
            return 0.0, 0.0, 0.0
        dx = self.last[0] - self.first[0]
        dy = self.last[1] - self.first[1]
        return dx, dy, math.hypot(dx, dy)


def ask(prompt):
    try:
        return input(prompt)
    except EOFError:
        return ''


def ratio_report(label, measured, actual):
    if actual is None or actual <= 0:
        print('  %s：估计 %.3f，未给实测值，跳过比例误差' % (label, measured))
        return
    err = 100.0 * (measured - actual) / actual
    print('  %s：估计 %.3f / 实测 %.3f → 比例误差 %+.1f%%' %
          (label, measured, actual, err))
    if abs(err) <= 3.0:
        print('    判定：正常，不用改参数')
    elif abs(err) <= 8.0:
        print('    判定：偏差可见。先核对有效轮径/编码器分辨率，再跑一次看是否稳定')
    else:
        print('    判定：偏差很大。先查打滑、四轮着地、滚子卡滞，再考虑改轮径参数')
    if err > 0:
        print('    方向：里程计比实际走得多（估计偏大）')
    else:
        print('    方向：里程计比实际走得少（估计偏小）')


def main():
    parser = argparse.ArgumentParser(description='里程计 vs 实测 对照')
    parser.add_argument('--mode', choices=['drive', 'turn'], default='drive')
    parser.add_argument('--topic', default='/wheel_odom')
    parser.add_argument('--actual', type=float,
                        help='实测值：drive 为米，turn 为度')
    args, _ = parser.parse_known_args(rospy.myargv()[1:])

    rospy.init_node('odom_check')
    accum = OdomAccum(args.topic)
    rospy.sleep(1.0)
    if accum.last is None:
        print('[失败] 1s 内没收到 %s，底盘是否启动？' % args.topic)
        return 1

    what = '直行约 1m（卷尺量净位移）' if args.mode == 'drive' else '原地转约 90°'
    print('准备测量：%s' % what)
    print('提示：低速、空旷处，同一方向测三次；换方向再测，便于区分打滑与参数偏差。')
    ask('就绪后回车开始记录...')

    accum.reset()
    start = rospy.get_time()
    ask('开始。让车%s，完成后回车停止...' % ('直行' if args.mode == 'drive' else '转过去'))
    elapsed = rospy.get_time() - start

    actual = args.actual
    if actual is None:
        text = ask('输入实测值（%s，直接回车跳过）：' % ('米' if args.mode == 'drive' else '度'))
        try:
            actual = float(text) if text.strip() else None
        except ValueError:
            actual = None

    dx, dy, net = accum.net()
    print('\n结果（%s，%.1fs，%d 帧，跳过 %d 次跳变）：'
          % (args.topic, elapsed, accum.samples, accum.skipped))
    print('  净位移 dx=%+.3f dy=%+.3f 直线 %.3f m' % (dx, dy, net))
    print('  路径长度 %.3f m   角度变化 %+.1f°'
          % (accum.path, math.degrees(accum.dtheta)))
    if args.mode == 'drive':
        ratio_report('距离', net, actual)
    else:
        ratio_report('角度', abs(math.degrees(accum.dtheta)), actual)
    print('\n注意：这里比的是里程计自身的一致性；地图估计还要靠 AMCL。')
    print('      若里程计比例正常但车停不准，用 goal_accuracy.py 分清定位误差。')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except rospy.ROSInterruptException:
        pass
