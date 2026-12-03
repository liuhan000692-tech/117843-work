#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
激光-地图贴合度自检：区分"RViz 视角转过了"和"定位/坐标系真的错了"。

原理：
  把 /scan_filtered 的激光点按 TF 变换到 map 坐标系，统计有多少点落在
  地图的占据栅格（墙线）附近，得到"贴合率"；再绕机器人中心做小角度扫描，
  找出让贴合率最高的偏航偏移量。据此判断误差性质。

判读规则：
  贴合率 >= 0.75 且 最优偏移 < 1.0°   -> 定位与 TF 正常，屏幕方位异常来自 RViz 的
                                        View Angle，保持 Angle=0 即可
  最优偏移 >= 1.5° 且 贴合率提升明显   -> 存在固定角度偏差，检查 base_link->laser_link
                                        的安装朝向（雷达装反/URDF yaw 写错）
  两者都不满足                        -> 整体贴合差：地图与场地不匹配或初始位姿错误，
                                        先用 2D Pose Estimate 重设，再换 map yaml

用法：
  rosrun robot_slam check_map_alignment.py
  rosrun robot_slam check_map_alignment.py _scan_topic:=/scan _max_range:=4.0
  python3 check_map_alignment.py --tol 0.12 --yaw-range 15

注意：不依赖 tf2_ros（Melodic 的 tf2_py 只有 Python 2 扩展），
      改为自行订阅 /tf 与 /tf_static 组链，py2/py3 均可运行。
'''
import argparse
import math

import numpy as np
import rospy
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage

MAX_BEAMS = 150          # 评估用激光束上限，控制耗时
OCCUPIED_THRESHOLD = 65  # OccupancyGrid 中视为墙的阈值


def norm(name):
    return name.lstrip('/')


class TfBuffer(object):
    """极简 TF 缓存：只做 child -> parent 的单链回溯，够本工具使用。"""

    def __init__(self):
        self.edges = {}
        rospy.Subscriber('/tf', TFMessage, self._cb, queue_size=200)
        rospy.Subscriber('/tf_static', TFMessage, self._cb, queue_size=200)

    def _cb(self, msg):
        for tr in msg.transforms:
            self.edges[norm(tr.child_frame_id)] = (
                norm(tr.header.frame_id), transform_to_matrix(tr.transform))

    def lookup(self, target, source, timeout=5.0):
        deadline = rospy.get_time() + timeout
        while not rospy.is_shutdown() and rospy.get_time() < deadline:
            mat = self._walk(norm(target), norm(source))
            if mat is not None:
                return mat
            rospy.sleep(0.1)
        return None

    def _walk(self, target, source):
        mat = np.eye(4)
        cur = source
        seen = set()
        for _ in range(32):
            if cur == target:
                return mat
            if cur in seen or cur not in self.edges:
                return None
            seen.add(cur)
            parent, tf = self.edges[cur]
            mat = tf.dot(mat)   # T_parent_child * T(...)child_source
            cur = parent
        return None

    def chain(self, target, source):
        """返回从 source 回溯到 target 的帧名列表，用于打印。"""
        names = [source]
        cur = source
        for _ in range(32):
            if cur == norm(target):
                return names
            if cur not in self.edges:
                return names
            cur = self.edges[cur][0]
            names.append(cur)
        return names


def transform_to_matrix(tr):
    x, y, z, w = tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        rot = np.eye(3)
    else:
        s = 2.0 / n
        rot = np.array([
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ])
    mat = np.eye(4)
    mat[:3, :3] = rot
    mat[:3, 3] = [tr.translation.x, tr.translation.y, tr.translation.z]
    return mat


def yaw_of(mat):
    return math.atan2(mat[1, 0], mat[0, 0])


def extract_points(scan, max_range):
    ranges = np.asarray(scan.ranges, dtype=float)
    angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
    low = max(scan.range_min, 0.05)
    high = min(scan.range_max, max_range) if scan.range_max > 0 else max_range
    valid = np.isfinite(ranges) & (ranges >= low) & (ranges <= high)
    if not np.any(valid):
        return np.zeros((0, 2))
    return np.stack([ranges[valid] * np.cos(angles[valid]),
                     ranges[valid] * np.sin(angles[valid])], axis=1)


def occupied_cells(grid, center, radius):
    data = np.asarray(grid.data, dtype=np.int8).reshape(
        grid.info.height, grid.info.width)
    res = grid.info.resolution
    ox = grid.info.origin.position.x
    oy = grid.info.origin.position.y
    rows, cols = np.nonzero(data >= OCCUPIED_THRESHOLD)
    xs = ox + (cols + 0.5) * res
    ys = oy + (rows + 0.5) * res
    keep = (np.abs(xs - center[0]) <= radius) & (np.abs(ys - center[1]) <= radius)
    return np.stack([xs[keep], ys[keep]], axis=1)


def nearest_distance(points, cells, chunk=120):
    out = np.empty(len(points))
    for i in range(0, len(points), chunk):
        block = points[i:i + chunk]
        d2 = ((block[:, None, :] - cells[None, :, :]) ** 2).sum(-1)
        out[i:i + chunk] = np.sqrt(d2.min(axis=1))
    return out


def hit_ratio(points, cells, tol):
    if len(points) == 0 or len(cells) == 0:
        return 0.0
    return float((nearest_distance(points, cells) <= tol).mean())


def rotate(points, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return points.dot(np.array([[c, -s], [s, c]]).T)


def parse_args():
    parser = argparse.ArgumentParser(
        description='激光-地图贴合度自检（区分视角错误与定位错误）')
    parser.add_argument('--map-topic', default='/map')
    parser.add_argument('--scan-topic', default='/scan_filtered')
    parser.add_argument('--fixed-frame', default='map')
    parser.add_argument('--sensor-frame', default='laser_link')
    parser.add_argument('--base-frame', default='base_link')
    parser.add_argument('--max-range', type=float, default=3.0,
                        help='参与评估的激光最大距离(m)，默认 3.0')
    parser.add_argument('--tol', type=float, default=0.10,
                        help='判定命中墙线的距离阈值(m)，默认 0.10')
    parser.add_argument('--yaw-range', type=float, default=10.0,
                        help='偏航扫描范围(度)，默认 ±10')
    parser.add_argument('--yaw-step', type=float, default=0.5,
                        help='偏航扫描步长(度)，默认 0.5')
    parser.add_argument('--wait', type=float, default=10.0)
    args, _ = parser.parse_known_args(rospy.myargv()[1:])
    return args


def main():
    args = parse_args()
    rospy.init_node('check_map_alignment')

    print('=' * 64)
    print(' 激光-地图贴合度自检')
    print('=' * 64)

    try:
        grid = rospy.wait_for_message(args.map_topic, OccupancyGrid, timeout=args.wait)
        scan = rospy.wait_for_message(args.scan_topic, LaserScan,
                                      timeout=args.wait)
    except rospy.ROSException as exc:
        print('[失败] 等待话题超时: %s' % exc)
        print('       请确认 map_server 与雷达节点已启动，话题名是否正确：')
        print('       %s / %s' % (args.map_topic, args.scan_topic))
        return 1

    tf_buffer = TfBuffer()
    t_map_base = tf_buffer.lookup(args.fixed_frame, args.base_frame, args.wait)
    t_map_laser = tf_buffer.lookup(args.fixed_frame, args.sensor_frame, args.wait)

    if t_map_base is None or t_map_laser is None:
        print('[失败] TF 链不完整，已收到的帧: %s'
              % sorted(set(tf_buffer.edges.keys())))
        print('       缺少 %s -> %s 或 -> %s，先排查:' %
              (args.fixed_frame, args.base_frame, args.sensor_frame))
        print('       rosrun tf tf_echo %s %s' %
              (args.fixed_frame, args.base_frame))
        print('       rosrun rqt_tf_tree rqt_tf_tree')
        return 1

    print('TF 链: %s' % ' -> '.join(reversed(
        tf_buffer.chain(args.fixed_frame, args.sensor_frame))))

    px, py = t_map_base[0, 3], t_map_base[1, 3]
    pyaw = math.degrees(yaw_of(t_map_base))
    print('机器人位姿: x=%.3f m, y=%.3f m, yaw=%.2f° (frame=%s)'
          % (px, py, pyaw, args.fixed_frame))

    res = grid.info.resolution
    ox = grid.info.origin.position.x
    oy = grid.info.origin.position.y
    xmin, xmax = ox, ox + grid.info.width * res
    ymin, ymax = oy, oy + grid.info.height * res
    print('地图: %dx%d @ %.3f m/px, 覆盖 x[%.2f, %.2f] y[%.2f, %.2f]'
          % (grid.info.width, grid.info.height, res, xmin, xmax, ymin, ymax))
    if not (xmin <= px <= xmax and ymin <= py <= ymax):
        print('[警告] 机器人当前位姿落在地图范围之外，'
              '定位或地图选择肯定有问题（贴合率仅供参考）')

    points = extract_points(scan, args.max_range)
    if len(points) < 10:
        print('[失败] %s 有效激光点只有 %d 个，检查雷达是否出数、'
              'range 配置是否匹配' % (args.scan_topic, len(points)))
        return 1

    if len(points) > MAX_BEAMS:
        idx = np.linspace(0, len(points) - 1, MAX_BEAMS).astype(int)
        points = points[idx]

    p3 = np.hstack([points, np.zeros((len(points), 1))])
    pts_map = p3.dot(t_map_laser[:3, :3].T) + t_map_laser[:3, 3]
    pts_map = pts_map[:, :2]

    cells = occupied_cells(grid, (px, py), args.max_range + 0.5)
    if len(cells) == 0:
        print('[失败] 机器人 %.1f m 范围内没有任何占据栅格，'
              '说明这块地图里没有墙（地图与场地不匹配）' % (args.max_range + 0.5))
        return 1
    print('参与评估: %d 个激光点, %d 个占据栅格'
          % (len(pts_map), len(cells)))

    base_ratio = hit_ratio(pts_map, cells, args.tol)
    print('\n当前位姿贴合率: %.1f%% (阈值 %.2f m)'
          % (base_ratio * 100.0, args.tol))

    step = args.yaw_step
    n = int(round(args.yaw_range / step))
    offsets = np.array([k * step for k in range(-n, n + 1)])
    ratios = np.array([
        hit_ratio(rotate(pts_map, math.radians(off)), cells, args.tol)
        for off in offsets])

    # 贴合率在最优角附近会形成平台（阈值 tol 吸收了部分角度误差），
    # 取峰值平台的中心而非第一个达峰值，避免系统性地偏向平台一端。
    best_ratio = float(ratios.max())
    plateau = offsets[ratios >= best_ratio - 0.02]
    best_offset = float(plateau.mean())

    print('偏航扫描 %s° (步长 %s°，%d 个采样):' % (args.yaw_range, step, len(offsets)))
    for off, ratio in zip(offsets, ratios):
        if abs(off % 2.0) < 1e-9 or abs(ratio - best_ratio) < 1e-9:
            print('  %+6.1f°  贴合率 %5.1f%%%s'
                  % (off, ratio * 100.0, '  <' if abs(ratio - best_ratio) < 1e-9 else ''))

    gain = best_ratio - base_ratio
    print('\n峰值平台: %+.1f° ~ %+.1f°，取中心 %+.1f°'
          % (plateau.min(), plateau.max(), best_offset))
    print('贴合率: %.1f%% -> %.1f%% (提升 %.1f 个百分点)'
          % (base_ratio * 100.0, best_ratio * 100.0, gain * 100.0))

    print('\n' + '-' * 64)
    if base_ratio >= 0.75 and abs(best_offset) < 1.0:
        print('【结论】定位与 TF 正常，激光点贴合地图墙线。')
        print('        屏幕上的方位/倾斜异常来自 RViz 的 View Angle，')
        print('        保持 Angle=0、Fixed Frame=map 即可，无需改地图 origin。')
    elif abs(best_offset) >= 1.5 and gain >= 0.10:
        print('【结论】存在约 %.1f° 的固定角度偏差，旋转后贴合率明显提升。' %
              best_offset)
        print('        优先检查 base_link -> laser_link 的安装朝向：')
        print('        rosrun tf tf_echo %s %s' %
              (args.base_frame, args.sensor_frame))
        print('        对照 URDF 中 laser_joint 的 rpy 与雷达实际朝向。')
    else:
        print('【结论】整体贴合率偏低（%.1f%%），没有明显的固定角度偏差。'
              % (base_ratio * 100.0))
        print('        属于地图与场地不匹配或初始位姿错误：')
        print('        1) RViz 用 2D Pose Estimate 按实际车头方向重设；')
        print('        2) 确认 map_server 加载的是当前场地的 yaml；')
        print('        3) 排除 GMapping 与 AMCL 同时发布 map->odom。')
    print('-' * 64)
    print('提示: 本工具只读取数据，未发布任何控制指令。')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except rospy.ROSInterruptException:
        pass
