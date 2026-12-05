#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
DWA 实车生效参数自检：重点确认"从静止能否采到纯旋转轨迹"。

背景（对应"核对实车生效的转向参数"）：
  DWA 的角速度采样下限是 min_vel_theta。若
      min_vel_theta > acc_lim_theta / controller_frequency
  那么从静止出发的第一个控制周期里，所有采样角速度都超过当前加速度
  允许达到的范围 → 没有任何合法轨迹 → "cmd 和 wheel 全为零，反复
  DWA planner failed to produce path"，最后 Failed to find a valid control。
  加长超时只会延长这段等待。

用法：
  source devel/setup.bash
  python3 check_dwa_params.py
  python3 check_dwa_params.py --ns /move_base

说明：
  * 只读 rosparam，不发目标、不发速度。
  * 车上日志可能带了仓库版没有的诊断改动，所以必须以本机读数为准。
'''
import argparse
import os
import sys

import rospy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 仓库参考值，判据字串与 yaml 注释保持一致
REF = {
    'min_vel_theta': 0.25,
    'acc_lim_theta': 3.0,
    'controller_frequency': 10.0,
    'max_vel_x': 0.15,
    'max_vel_trans': 0.15,
}


def getp(ns, name, default=None):
    return rospy.get_param('%s/DWAPlannerROS/%s' % (ns, name), default)


def main():
    parser = argparse.ArgumentParser(description='DWA 生效参数自检')
    parser.add_argument('--ns', default='/move_base')
    args, _ = parser.parse_known_args(rospy.myargv()[1:])
    rospy.init_node('check_dwa_params')

    ns = args.ns.rstrip('/')
    freq = rospy.get_param('%s/controller_frequency' % ns, None)
    theta = {k: getp(ns, k) for k in
             ('min_vel_theta', 'max_vel_theta', 'acc_lim_theta')}

    if theta['min_vel_theta'] is None or freq is None:
        print('[失败] 读不到 %s/DWAPlannerROS 或 controller_frequency' % ns)
        print('       先启动 navigation.launch，或用 rosparam list 确认命名空间：')
        print('         rosparam list | grep -i dwa')
        return 1

    print('命名空间: %s' % ns)
    print('  controller_frequency : %.1f Hz' % float(freq))
    for k in ('min_vel_theta', 'max_vel_theta', 'acc_lim_theta'):
        print('  %-20s : %s' % (k, theta[k]))

    problems = []
    acc = theta.get('acc_lim_theta')
    if acc is None:
        problems.append('没有 acc_lim_theta，无法判断静止起步可采范围')
    else:
        step = float(acc) / float(freq)
        print('\n[核心判据] 第一个控制周期可达到的角速度上限')
        print('  acc_lim_theta / controller_frequency = %.3f / %.1f = %.3f rad/s'
              % (float(acc), float(freq), step))
        print('  min_vel_theta = %.3f rad/s' % float(theta['min_vel_theta']))
        if step < float(theta['min_vel_theta']):
            problems.append(
                '静止起步采不到纯旋转轨迹：%.3f < min_vel_theta %.3f rad/s'
                % (step, float(theta['min_vel_theta'])))
            print('  → 不合格：所有采样角速度都超出加速度可达到范围，'
                  'DWA 会一直报 no valid control')
            print('     先恢复参考值 %.2f / %.1f / %.1f'
                  % (REF['min_vel_theta'], REF['acc_lim_theta'],
                     REF['controller_frequency']))
        else:
            print('  → 合格：静止时至少能采到 0 附近到 %.3f rad/s 的转向样本'
                  % step)

    mvth = theta.get('min_vel_theta')
    if mvth is not None and float(mvth) <= 0.0:
        problems.append('min_vel_theta <= 0，采样里会包含"纯粹不转"')
        print('  [警告] min_vel_theta <= 0：DWA 可采样 wz=0，'
              '表现为"永远不开始转"')

    # 平移窗口一致性
    vx = getp(ns, 'max_vel_x')
    vt = getp(ns, 'max_vel_trans')
    print('\n[平移窗口]')
    print('  max_vel_x     : %s' % vx)
    print('  max_vel_trans : %s' % vt)
    if vx is not None and vt is not None:
        if float(vt) + 1e-9 < float(vx):
            problems.append('max_vel_trans < max_vel_x，平移上限被截断')
            print('  → 窗口上限会被 max_vel_trans 截断，两者应同步')
        else:
            print('  → 一致')

    # 倒车
    vx_min = getp(ns, 'min_vel_x')
    min_trans = getp(ns, 'min_vel_trans')
    print('\n[倒车]')
    print('  min_vel_x     : %s' % vx_min)
    if vx_min is None:
        print('  → 读不到，无法判断')
    elif float(vx_min) >= 0.0:
        print('  → 不采样倒车：窄处只能前进/原地转，脱困手段只剩 rotate_recovery')
    else:
        print('  → 允许倒车，最大后退 %.2f m/s' % abs(float(vx_min)))
        if min_trans is not None and abs(float(vx_min)) < float(min_trans):
            problems.append('|min_vel_x| < min_vel_trans，倒车样本会被放大')
            print('  [警告] |min_vel_x| < min_vel_trans(%.2f)，倒车样本会被'
                  '按比例放大到 min_vel_trans' % float(min_trans))

    # 横移
    vy_max = getp(ns, 'max_vel_y')
    vy_min = getp(ns, 'min_vel_y')
    vy_samples = getp(ns, 'vy_samples')
    holo = getp(ns, 'holonomic_robot')
    print('\n[横移]')
    print('  max_vel_y=%s min_vel_y=%s vy_samples=%s holonomic_robot=%s'
          % (vy_max, vy_min, vy_samples, holo))
    if vy_max is not None and float(vy_max) == 0.0 and vy_min is not None \
            and float(vy_min) == 0.0:
        if vy_samples is not None and int(vy_samples) > 1:
            problems.append('vy 区间为 0 但 vy_samples=%s，白耗采样' % vy_samples)
            print('  → vy 恒为 0 时 vy_samples 应为 1')
        else:
            print('  → 横移已关闭（底盘 /wheel_odom 的 linear.y 恒为 0，'
                  'DWA 没有可信横移反馈）')

    # 到点容差
    xy_tol = getp(ns, 'xy_goal_tolerance')
    yaw_tol = getp(ns, 'yaw_goal_tolerance')
    latch = getp(ns, 'latch_xy_goal_tolerance')
    print('\n[到点判定]')
    if xy_tol is not None:
        print('  xy_goal_tolerance  : %s m' % xy_tol)
    if yaw_tol is not None:
        print('  yaw_goal_tolerance : %s rad (%.2f°)'
              % (yaw_tol, float(yaw_tol) * 57.2958))
        if float(yaw_tol) < 0.02:
            print('  → 很紧：纯旋转测试可能停在目标旁反复小幅修正；'
                  '这是"到点收敛"问题，不是"转不动"')
    if latch is not None:
        print('  latch_xy_goal_tolerance : %s' % latch)

    print('\n结论：')
    if problems:
        print('  [不合格] %d 项' % len(problems))
        for p in problems:
            print('   - %s' % p)
        return 1
    print('  [OK] 静止纯旋转采样条件与窗口一致性都满足')
    print('  下一步：空旷处 --rotate 30 单测，同时看 nav-log 的 cmd.wz 与 wheel.wz')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except rospy.ROSInterruptException:
        pass
