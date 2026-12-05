#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
定位就绪检查：确认 AMCL 在跑、/initialpose 能被接收、map->odom 没有被抢。

对应现场排查的三步：
  1. rosnode list | grep -E 'amcl|map_server|slam_gmapping|move_base'
     rostopic info /initialpose
     -> 本工具用 ROS Master XML-RPC 直接查，不必手敲。
  2. 用 2D Pose Estimate 给初始位姿
     -> 本工具可用 --pose "x y yaw" 直接下发同样的 PoseWithCovarianceStamped。
  3. 点完没反应 / 跳回原处
     -> 本工具统计下发后的 /amcl_pose 是否响应、map->base_link 是否保持，
        并可调用 /request_nomotion_update 让 AMCL 用下一帧激光重算。

用法：
  # 只体检，不动车
  rosrun robot_slam check_localization.py
  python3 check_localization.py

  # 下发初始位姿并验证是否保持（x=1.6 y=0.35 yaw=-90 度）
  python3 check_localization.py --pose "1.58 0.35 -90" --nomotion

  # 位姿发完就一直被拉回原处时，加长观察窗
  python3 check_localization.py --pose "1.58 0.35 -90" --verify 5.0

说明：
  * 只发布 /initialpose 与 /request_nomotion_update，不发任何速度指令。
  * 不依赖 tf2_ros（Melodic 的 tf2_py 无 Python 3 扩展），用 tf_lite 组链。
  * 未指定 --pose 时完全只读。
'''
import argparse
import math
import os
import sys

import numpy as np
import rospy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from geometry_msgs.msg import PoseWithCovarianceStamped  # noqa: E402
from nav_msgs.msg import OccupancyGrid  # noqa: E402
from tf_lite import TfBuffer, yaw_of  # noqa: E402

try:
    import xmlrpc.client as xmlrpc  # Python 3
except ImportError:  # pragma: no cover
    import xmlrpclib as xmlrpc  # Python 2

CALLER = '/check_localization'

# node 名 -> 说明
NODES = [
    ('/amcl', 'AMCL 定位'),
    ('/slam_gmapping', 'GMapping 建图'),
    ('/map_server', '地图服务'),
    ('/move_base', '导航 move_base'),
    ('/rviz', 'RViz'),
]


def ok(msg):
    print('  [OK]   %s' % msg)


def warn(msg):
    print('  [警告] %s' % msg)


def fail(msg):
    print('  [失败] %s' % msg)


def section(title):
    print('\n' + '=' * 66)
    print(title)
    print('=' * 66)


def master_proxy():
    uri = os.environ.get('ROS_MASTER_URI', 'http://localhost:11311')
    return uri, xmlrpc.ServerProxy(uri)


def node_running(master, name):
    code, _, uri = master.lookupNode(CALLER, name)
    return code == 1, uri


def topic_table(state):
    """把 getSystemState 的三段转成 {topic: [nodes]}。"""
    pubs, subs, srvs = state
    to_dict = lambda items: dict((name, nodes) for name, nodes in items)
    return to_dict(pubs), to_dict(subs), to_dict(srvs)


def parse_pose(text):
    parts = text.replace(',', ' ').split()
    if len(parts) != 3:
        raise argparse.ArgumentTypeError('格式应为 "x y yaw"，例如 "1.58 0.35 -90"')
    return float(parts[0]), float(parts[1]), float(parts[2])


def parse_args():
    parser = argparse.ArgumentParser(
        description='AMCL 定位就绪与初始位姿生效检查')
    parser.add_argument('--pose', type=parse_pose, default=None,
                        help='下发初始位姿 "x y yaw(度)"，不给则只读')
    parser.add_argument('--verify', type=float, default=3.0,
                        help='下发位姿后的观察时长(s)，默认 3.0')
    parser.add_argument('--nomotion', action='store_true',
                        help='下发后调用 /request_nomotion_update')
    parser.add_argument('--tf-window', type=float, default=5.0,
                        help='统计 TF 频率的采样窗口(s)，默认 5.0')
    parser.add_argument('--fixed-frame', default='map')
    parser.add_argument('--base-frame', default='base_link')
    parser.add_argument('--map-topic', default='/map')
    parser.add_argument('--suggest-pose', action='store_true',
                        help='按当前 map->base_link 打印可直接粘贴的 INITIAL_POSE 行')
    parser.add_argument('--wait', type=float, default=5.0)
    args, _ = parser.parse_known_args(rospy.myargv()[1:])
    return args


def report_nodes(master):
    section('1. 定位相关节点')
    running = {}
    for name, desc in NODES:
        present, uri = node_running(master, name)
        running[name] = present
        if present:
            ok('%-16s %s  %s' % (name, desc, uri))
        else:
            print('  [--]   %-16s %s  未运行' % (name, desc))
    return running


def report_topics(state, running):
    section('2. 话题协商（/initialpose 是否有人订阅）')
    pubs, subs, _ = topic_table(state)

    sub_nodes = subs.get('/initialpose', [])
    pub_nodes = pubs.get('/initialpose', [])
    print('  /initialpose 发布者: %s' % (pub_nodes or '无'))
    print('  /initialpose 订阅者: %s' % (sub_nodes or '无'))
    if '/amcl' in sub_nodes:
        ok('/amcl 已订阅 /initialpose，2D Pose Estimate 可以被接收')
    elif running.get('/amcl'):
        warn('/amcl 在运行但没有订阅 /initialpose，检查节点命名空间/remap')
    else:
        fail('没有 /amcl 订阅 /initialpose，此时点位姿不会生效')

    tf_pubs = pubs.get('/tf', [])
    print('  /tf 发布者: %s' % (tf_pubs or '无'))
    print('  /map 发布者: %s' % (pubs.get('/map') or '无'))

    conflict = running.get('/amcl') and running.get('/slam_gmapping')
    if conflict:
        warn('AMCL 与 GMapping 同时存在，二者都会发布 map->odom，定位会被互相覆盖')

    if '/amcl' in tf_pubs and '/slam_gmapping' in tf_pubs:
        warn('两者都在 /tf 发布者列表中，确认只保留一个 map->odom 来源')
    return conflict


def report_tf(args, tf_buffer, conflict):
    section('3. TF 链与 map->odom 更新')

    chain = tf_buffer.chain(args.fixed_frame, args.base_frame)
    print('  帧链: %s' % ' -> '.join(reversed(chain)))
    has_chain = chain and chain[-1] == args.fixed_frame
    if has_chain:
        ok('%s -> %s 链路完整' % (args.fixed_frame, args.base_frame))
    else:
        fail('%s -> %s 链路不完整（缺少 %s）' %
             (args.fixed_frame, args.base_frame, args.fixed_frame))

    key = ('map', 'odom')
    before = sum(1 for p, c, _ in tf_buffer.arrivals if (p, c) == key)
    rospy.sleep(args.tf_window)
    after = sum(1 for p, c, _ in tf_buffer.arrivals if (p, c) == key)
    rate = (after - before) / max(args.tf_window, 1e-6)
    print('  map->odom 更新频率: %.1f Hz（%ds 窗口内 %d 次）'
          % (rate, int(args.tf_window), after - before))
    if after - before == 0:
        fail('窗口内没有任何 map->odom 更新，定位节点没有在发布 TF')
    elif rate > 40:
        warn('更新频率异常偏高（%.1f Hz），可能是多个节点在同一时段抢占发布'
             '（AMCL 与 GMapping 并存时常见）' % rate)
    else:
        ok('map->odom 正常更新')

    mat = tf_buffer.lookup(args.fixed_frame, args.base_frame, args.wait)
    if mat is not None:
        print('  当前位姿: x=%.3f, y=%.3f, yaw=%.2f°'
              % (mat[0, 3], mat[1, 3], math.degrees(yaw_of(mat))))
    return mat


def clearance_at(grid, x, y, window=0.45):
    """到最近占用格的欧氏距离。返回 (距离, 障碍x, 障碍y)；窗口内无障碍时
    后两项为 None。只用 /map 的静态占用格(>=50)，不含未知区。
    """
    arr = np.array(grid.data, dtype=np.int8).reshape(
        grid.info.height, grid.info.width)
    res = grid.info.resolution
    ox, oy = grid.info.origin.position.x, grid.info.origin.position.y
    col = int((x - ox) / res)
    row = int((y - oy) / res)
    if not (0 <= row < arr.shape[0] and 0 <= col < arr.shape[1]):
        return None
    win = max(1, int(window / res))
    r0, r1 = max(0, row - win), min(arr.shape[0], row + win + 1)
    c0, c1 = max(0, col - win), min(arr.shape[1], col + win + 1)
    occ = np.nonzero(arr[r0:r1, c0:c1] >= 50)
    if occ[0].size == 0:
        return float(window), None, None
    dist = np.hypot(occ[0] + r0 - row, occ[1] + c0 - col) * res
    k = int(dist.argmin())
    return (float(dist[k]),
            float(ox + (occ[1][k] + c0) * res),
            float(oy + (occ[0][k] + r0) * res))


def report_clearance(grid, x, y, yaw_deg):
    """起点余隙：小于外接半径就转不动身，只能先直行一小段。"""
    res = clearance_at(grid, x, y)
    if res is None:
        fail('位姿 (%.2f, %.2f) 不在地图内，无法评估余隙' % (x, y))
        return None
    dist, obx, oby = res
    if obx is None:
        ok('当前位置 0.45m 内没有占用格，原地转向空间充足')
        return dist
    rel = (math.degrees(math.atan2(oby - y, obx - x)) - yaw_deg + 180.0) % 360.0 - 180.0
    if abs(rel) <= 45:
        side = '车头前方'
    elif abs(rel) >= 135:
        side = '车尾后方'
    elif rel > 0:
        side = '左前方' if rel < 90 else '左后方'
    else:
        side = '右前方' if rel > -90 else '右后方'
    print('  最近占用格: (%.2f, %.2f)，距离 %.3fm，位于%s（相对车头 %+.0f°）'
          % (obx, oby, dist, side, rel))
    if dist < 0.15:
        fail('余隙 %.3fm < 内切半径 0.15m：足迹已压障碍，必须先挪车' % dist)
    elif dist < 0.234:
        warn('余隙 %.3fm < 外接半径 0.234m：原地转不出去，DWA 起步只能直行，'
             '容易落到 rotate_recovery（LZR_run.py 会自动先直行 0.35~0.80m）'
             % dist)
    elif dist < 0.28:
        warn('余隙 %.3fm 落在膨胀区(0.28m)内：能转但起步代价偏高，观察是否犹豫'
             % dist)
    else:
        ok('余隙 %.3fm：原地转向空间充足' % dist)
    return dist


def report_map(args, mat):
    section('4. 地图、位姿与起点余隙')
    try:
        grid = rospy.wait_for_message(args.map_topic, OccupancyGrid, timeout=args.wait)
    except rospy.ROSException:
        fail('等待 %s 超时，map_server 是否在运行？' % args.map_topic)
        return None

    info = grid.info
    res = info.resolution
    xmin, xmax = info.origin.position.x, info.origin.position.x + info.width * res
    ymin, ymax = info.origin.position.y, info.origin.position.y + info.height * res
    print('  地图: %dx%d @ %.3f m/px, origin=[%.2f, %.2f], 覆盖 x[%.2f, %.2f] y[%.2f, %.2f]'
          % (info.width, info.height, res,
             info.origin.position.x, info.origin.position.y,
             xmin, xmax, ymin, ymax))

    if mat is not None:
        px, py = mat[0, 3], mat[1, 3]
        if xmin <= px <= xmax and ymin <= py <= ymax:
            ok('当前位姿在地图范围内')
            report_clearance(grid, px, py, math.degrees(yaw_of(mat)))
        else:
            fail('当前位姿 (%.2f, %.2f) 落在地图范围外，加载的地图很可能不是当前场地'
                 % (px, py))
    return grid


class PoseMonitor(object):
    """收集 /amcl_pose 与 map->base_link 序列，判断位姿是否被覆盖。"""

    def __init__(self, tf_buffer, args):
        self.tf = tf_buffer
        self.args = args
        self.amcl_poses = []
        rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, self._cb,
                         queue_size=10)

    def _cb(self, msg):
        self.amcl_poses.append(
            (rospy.get_time(),
             msg.pose.pose.position.x,
             msg.pose.pose.position.y))

    def samples(self, duration):
        out = []
        rate = rospy.Rate(10)
        end = rospy.get_time() + duration
        while not rospy.is_shutdown() and rospy.get_time() < end:
            mat = self.tf.lookup(self.args.fixed_frame, self.args.base_frame, 0.2)
            if mat is not None:
                out.append((mat[0, 3], mat[1, 3]))
            rate.sleep()
        return out


def verify_pose(args, tf_buffer):
    section('5. 下发初始位姿并验证')
    x, y, yaw_deg = args.pose
    yaw = math.radians(yaw_deg)
    monitor = PoseMonitor(tf_buffer, args)
    pub = rospy.Publisher('/initialpose', PoseWithCovarianceStamped, queue_size=1)
    rospy.sleep(0.5)

    msg = PoseWithCovarianceStamped()
    msg.header.frame_id = args.fixed_frame
    msg.header.stamp = rospy.Time.now()
    msg.pose.pose.position.x = x
    msg.pose.pose.position.y = y
    msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
    msg.pose.pose.orientation.w = math.cos(yaw / 2.0)
    # 与 RViz 2D Pose Estimate 默认一致：x/y 标准差 0.5，yaw 0.26
    msg.pose.covariance[0] = 0.25
    msg.pose.covariance[7] = 0.25
    msg.pose.covariance[35] = 0.0685

    print('  下发位姿: x=%.3f, y=%.3f, yaw=%.1f° (frame=%s)'
          % (x, y, yaw_deg, args.fixed_frame))
    pub.publish(msg)
    rospy.sleep(1.0)

    if args.nomotion:
        try:
            from std_srvs.srv import Empty
            rospy.wait_for_service('/request_nomotion_update', timeout=args.wait)
            rospy.ServiceProxy('/request_nomotion_update', Empty)()
            ok('已调用 /request_nomotion_update')
        except (rospy.ROSException, rospy.ServiceException) as exc:
            warn('调用 /request_nomotion_update 失败: %s' % exc)

    n_before = len(monitor.amcl_poses)
    samples = monitor.samples(args.verify)
    n_new = len(monitor.amcl_poses) - n_before

    if n_new == 0:
        warn('%ds 内没有收到新的 /amcl_pose，AMCL 可能没有处理这次位姿'
             % int(args.verify))
    else:
        ok('%ds 内收到 %d 条 /amcl_pose，AMCL 已响应' % (int(args.verify), n_new))
        _, ax, ay = monitor.amcl_poses[-1]
        print('  AMCL 最新估计: x=%.3f, y=%.3f (与下发值差 %.3f m)'
              % (ax, ay, math.hypot(ax - x, ay - y)))

    if len(samples) < 3:
        warn('map->base_link 采样不足（%d 个），TF 可能没在更新' % len(samples))
        return

    devs = [math.hypot(sx - x, sy - y) for sx, sy in samples]
    final = devs[-1]
    print('  位姿偏差: 起始 %.3f m, 最大 %.3f m, 结束 %.3f m'
          % (devs[0], max(devs), final))
    if final > 0.50 and max(devs) > 0.50:
        fail('位姿被拉回约 %.2f m：AMCL 不接受该初始位姿。'
             '优先核对地图是否为当前场地，以及 map->odom 是否被 GMapping 覆盖'
             % final)
    elif final <= 0.30:
        ok('位姿基本保持，激光墙线可继续用于比对')
    else:
        warn('存在 %.2f m 漂移，观察时间可加长(--verify)后再判断' % final)


def main():
    args = parse_args()
    rospy.init_node('check_localization')

    uri, master = master_proxy()
    section('0. ROS Master')
    try:
        code, _, state = master.getSystemState(CALLER)
        if code != 1:
            fail('getSystemState 返回异常: %s' % state)
            return 1
        ok('已连接 %s' % uri)
    except Exception as exc:
        fail('连接 ROS Master 失败: %s' % exc)
        print('       检查 roscore 是否运行、ROS_MASTER_URI 是否为 %s' % uri)
        return 1

    running = report_nodes(master)
    conflict = report_topics(state, running)

    tf_buffer = TfBuffer()
    rospy.sleep(1.5)  # 先攒一段 TF 再统计
    mat = report_tf(args, tf_buffer, conflict)
    report_map(args, mat)

    if args.suggest_pose:
        section('初始位姿建议')
        if mat is None:
            fail('拿不到 %s -> %s，无法给出建议' % (args.fixed_frame, args.base_frame))
        else:
            print('  前提：此刻 RViz 里激光点已贴合地图墙线（位置准确）。')
            print('  把下面一行写进 config/local.env，之后启动即自动定位：')
            print('    export INITIAL_POSE="%.2f %.2f %.0f"'
                  % (mat[0, 3], mat[1, 3], math.degrees(yaw_of(mat))))

    if args.pose is not None:
        verify_pose(args, tf_buffer)

    section('结论与建议')
    amcl = running.get('/amcl')
    gmapping = running.get('/slam_gmapping')
    if amcl and gmapping:
        fail('当前同时存在 AMCL 与 GMapping：map->odom 有两个发布源，'
             '定位会来回跳。先停掉其中一个（./117843.sh nav 或 map 二选一）')
    elif gmapping:
        warn('当前是建图模式（只有 /slam_gmapping）：'
             '2D Pose Estimate 不会重设 GMapping 的位置。'
             '要在地图上定位，请改运行 ./117843.sh nav')
    elif amcl:
        ok('AMCL 在线。若位姿仍不对齐，用 --pose 下发实际位姿后再看贴合度：')
        print('       python3 check_localization.py --pose "x y yaw" --nomotion')
        print('       随后运行 check_map_alignment.py 判断是否只剩视角问题')
    else:
        fail('没有任何定位来源。底盘与雷达就绪后启动导航：')
        print('       roslaunch robot_slam navigation.launch')
        print('       或 ./117843.sh nav')

    if not args.pose:
        print('\n  提示: 加 --pose "x y yaw" 可直接下发并验证位姿是否被保持。')
    print('\n  本工具只发布 /initialpose 与 /request_nomotion_update，不发送速度指令。')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except rospy.ROSInterruptException:
        pass
