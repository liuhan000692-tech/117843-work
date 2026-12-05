#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
激光-局部代价地图覆盖自检：回答"挡板到底进没进局部代价地图"。

背景：
  实测出现过"前方激光只剩 0.21 m，cmd_vel 仍给 0.10 m/s 前进"，随后规划失败、
  原地旋转恢复。这种情况要么是挡板没被标记进局部代价地图（漏标），要么是
  footprint 没包住真实车角（撞的是轮廓外的部分）。本脚本只订阅、不发布指令，
  把两者分开量化。

坐标系约定（重要）：
  * /move_base/local_costmap/footprint 是 PolygonStamped，已经按车体位姿变换到
    代价地图坐标系（rolling 窗下就是 odom），并已包含 footprint_padding。
    所以它只能直接用于扫掠，绝不能再叠加一次车体位置；
  * 参数 /move_base/{local,global}_costmap/footprint 是 base_link 下的原始轮廓，
    必须先按 footprint_padding 外扩，再旋转 + 平移一次才进代价地图坐标系；
  * 任何轮廓顶点越出代价地图范围、或轮廓内出现未知格(-1)，都按"无法确认"报告，
    不再当作可通行。

代价等级（costmap_2d_publisher.cpp，ROS Melodic）：
  100 = 致命格(LETHAL)，99 = 内切格(INSCRIBED)，1~98 = 膨胀代价，0 = 空闲，-1 = 未知。

做法：
  1. 把 /scan_filtered 的激光点按 TF 变换到代价地图坐标系，统计落格等级；
  2. 按 5° 扇区对照"激光最近距离"与"代价地图该方向最近挡路格距离"，
     只在代价地图覆盖范围与实际障碍标记量程内判定漏标，并把相邻漏标扇区
     合并成区间（零散单扇区 ≠ 整块挡板漏标）；
  3. 用代价地图坐标系下的 footprint 做沿车头方向的扫掠：再前进 5/10/15/20 cm
     会不会压到致命/内切格，以及当前轮廓到最近致命格的余隙；
  4. 给出结论、免责说明与排查顺序。

用法（车停在碰撞前姿态附近再跑）：
  rosrun robot_slam check_costmap_obstacle.py
  python3 check_costmap_obstacle.py --advance 0.30 --tol 0.15

注意：不依赖 tf2_ros（Melodic 的 tf2_py 只有 Python 2 扩展），
      改为自行订阅 /tf 与 /tf_static 组链，py2/py3 均可运行。
'''
import argparse
import math
import os
import sys

import numpy as np
import rospy
from geometry_msgs.msg import PolygonStamped
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tf_lite import TfBuffer, yaw_of  # noqa: E402  (同目录下的极简 TF 工具)

LETHAL = 100          # costmap_2d 的 LETHAL_OBSTACLE
INSCRIBED = 99        # costmap_2d 的 INSCRIBED_INFLATED_OBSTACLE
INFLATED_MAX = 98     # 98 及以下都还是膨胀代价，不是"内切"
BLOCK_THRESHOLD = 65  # 扇区对照时把 >= 该值视为"这一格挡路"


def extract_points(scan, max_range):
    """返回车体系 (x, y) 激光点与对应距离，只保留有效量程。"""
    ranges = np.asarray(scan.ranges, dtype=float)
    angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
    low = max(scan.range_min, 0.03)
    high = min(scan.range_max, max_range) if scan.range_max > 0 else max_range
    valid = np.isfinite(ranges) & (ranges >= low) & (ranges <= high)
    if not np.any(valid):
        return np.zeros((0, 2)), np.zeros((0,))
    pts = np.stack([ranges[valid] * np.cos(angles[valid]),
                    ranges[valid] * np.sin(angles[valid])], axis=1)
    return pts, ranges[valid]


def transform_pts(mat, pts):
    """把 Nx2 点用 4x4 变换到目标坐标系。"""
    if len(pts) == 0:
        return np.zeros((0, 2))
    homo = np.hstack([pts, np.zeros((len(pts), 1)), np.ones((len(pts), 1))])
    out = mat.dot(homo.T).T
    return out[:, :2]


def grid_array(grid):
    return np.asarray(grid.data, dtype=np.int8).reshape(
        grid.info.height, grid.info.width)


def to_cell(grid, xy):
    res = grid.info.resolution
    ox = grid.info.origin.position.x
    oy = grid.info.origin.position.y
    cols = ((xy[:, 0] - ox) / res).astype(int)
    rows = ((xy[:, 1] - oy) / res).astype(int)
    return rows, cols


def values_at(grid, xy):
    """取点集处的代价值；地图外返回 -2 掩码。"""
    data = grid_array(grid)
    rows, cols = to_cell(grid, xy)
    inside = ((rows >= 0) & (rows < data.shape[0]) &
              (cols >= 0) & (cols < data.shape[1]))
    out = np.full(len(xy), -2, dtype=int)   # -2 = 地图外
    out[inside] = data[rows[inside], cols[inside]]
    return out, inside


def classify(values):
    return {
        'lethal': int((values >= LETHAL).sum()),
        'inscribed': int((values == INSCRIBED).sum()),
        'inflated': int(((values > 0) & (values <= INFLATED_MAX)).sum()),
        'free': int((values == 0).sum()),
        'unknown': int((values == -1).sum()),
        'outside': int((values == -2).sum()),
    }


# ---------------- 轮廓几何 ----------------
def poly_area(poly):
    """有向面积：>0 为逆时针。"""
    area = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return area / 2.0


def pad_polygon(poly, padding):
    """把凸/凹多边形沿外法线整体外扩 padding（Minkowski 近似的顶点法）。

    与 costmap_2d 的 padFootprint 语义一致：每个顶点沿相邻两边外法线的
    角平分方向外扩 padding / cos(半角)，矩形四角正好得到
    (±(半长+padding), ±(半宽+padding))。
    """
    if padding <= 0:
        return list(poly)
    ccw = poly_area(poly) > 0
    n = len(poly)
    out = []
    for i in range(n):
        prev = poly[(i - 1) % n]
        cur = poly[i]
        nxt = poly[(i + 1) % n]
        normals = []
        for a, b in ((prev, cur), (cur, nxt)):
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy)
            if length < 1e-9:
                continue
            # 逆时针多边形的外法线为 (dy, -dx)；顺时针取反
            nx, ny = ((dy / length, -dx / length) if ccw
                      else (-dy / length, dx / length))
            normals.append((nx, ny))
        if not normals:
            out.append(cur)
            continue
        bx = sum(v[0] for v in normals)
        by = sum(v[1] for v in normals)
        blen = math.hypot(bx, by)
        if blen < 1e-9:            # 180° 折返：直接沿第一条法线
            nx, ny = normals[0]
            out.append((cur[0] + nx * padding, cur[1] + ny * padding))
            continue
        ux, uy = bx / blen, by / blen
        cos_half = ux * normals[0][0] + uy * normals[0][1]
        scale = padding / max(cos_half, 0.2)
        out.append((cur[0] + ux * scale, cur[1] + uy * scale))
    return out


def poly_mask(xs, ys, poly):
    """奇偶射线法：返回 xs/ys 网格点是否落在 poly 内。向量化。"""
    inside = np.zeros(xs.shape, dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = (y1 > ys) != (y2 > ys)
        with np.errstate(divide='ignore', invalid='ignore'):
            xint = (x2 - x1) * (ys - y1) / (y2 - y1) + x1
        inside ^= cond & (xs < xint)
    return inside


def transform_poly(mat, poly):
    pts = np.asarray(poly, dtype=float)
    out = transform_pts(mat, pts)
    return [(float(x), float(y)) for x, y in out]


# ---------------- 扇区对照 ----------------
def window_reach(centre, ox, oy, res, w, h, theta):
    """从 centre 沿 theta 到代价地图边界的距离（窗内可覆盖量程）。"""
    dx, dy = math.cos(theta), math.sin(theta)
    reach = float('inf')
    for lo, hi, org, d in ((ox, ox + w * res, centre[0], dx),
                           (oy, oy + h * res, centre[1], dy)):
        if abs(d) < 1e-9:
            continue
        reach = min(reach, (hi - org) / d if d > 0 else (lo - org) / d)
    return max(0.0, reach)


def gap_segments(gaps, bin_width):
    """把相邻漏标扇区合并成区间：[(起始角, 结束角, 扇区数)]。"""
    if not gaps:
        return []
    segs = []
    cur_start = None
    last_deg = None
    count = 0
    for deg, _laser, _cost in gaps:
        if last_deg is not None and abs(deg - last_deg) <= bin_width * 1.5:
            count += 1
            last_deg = deg
            continue
        if cur_start is not None:
            segs.append((cur_start, last_deg, count))
        cur_start, last_deg, count = deg, deg, 1
    if cur_start is not None:
        segs.append((cur_start, last_deg, count))
    return segs


def sector_compare(scan, costmap, t_cost_laser, centre, bins=72, tol=0.10,
                   max_range=1.5, mark_range=1.0):
    """按极角分箱，对照激光最近距离与代价地图该方向最近挡路格距离。

    只在"代价地图覆盖范围"与"障碍标记量程"内判定漏标：
      * 激光距离超过窗内可达距离 -> 标 beyond（窗外，无法确认），不算漏标；
      * 超过 mark_range（obstacle_range）-> 该方向的代价地图本来就不会标记，
        也不算漏标。
    返回 (rows, gaps, beyond)：
      rows  : [(deg, laser_r, costmap_r, delta)] 全部有效扇区
      gaps  : [(deg, laser_r, costmap_r)]  窗内、量程内的漏标扇区
      beyond: [(deg, laser_r, reach)]      窗外扇区，单独报告
    """
    pts, _ = extract_points(scan, 6.0)
    if len(pts) == 0:
        return [], [], []
    pts_odom = transform_pts(t_cost_laser, pts)
    data = grid_array(costmap)
    res = costmap.info.resolution
    ox = costmap.info.origin.position.x
    oy = costmap.info.origin.position.y
    w, h = costmap.info.width, costmap.info.height
    rel = pts_odom - centre
    rng = np.hypot(rel[:, 0], rel[:, 1])
    ang = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))

    edges = np.linspace(-180.0, 180.0, bins + 1)
    rows, gaps, beyond = [], [], []
    step = res * 0.5
    for i in range(bins):
        sel = (ang >= edges[i]) & (ang < edges[i + 1]) & (rng <= max_range)
        if not np.any(sel):
            continue
        laser_r = float(rng[sel].min())
        theta = math.radians((edges[i] + edges[i + 1]) / 2.0)
        reach = window_reach(centre, ox, oy, res, w, h, theta)
        # 窗外或超出障碍标记量程：这一方向本来就没有对应的代价，不算漏标
        if laser_r > reach - res or laser_r > mark_range:
            beyond.append((0.5 * (edges[i] + edges[i + 1]), laser_r, reach))
            continue
        costmap_r = float('nan')
        dist = res
        while dist <= laser_r + 0.60:
            x = centre[0] + dist * math.cos(theta)
            y = centre[1] + dist * math.sin(theta)
            col = int((x - ox) / res)
            row = int((y - oy) / res)
            if 0 <= row < h and 0 <= col < w:
                if data[row, col] >= BLOCK_THRESHOLD:
                    costmap_r = dist
                    break
            else:
                break
            dist += step
        delta = (laser_r - costmap_r) if costmap_r == costmap_r else float('nan')
        rows.append((0.5 * (edges[i] + edges[i + 1]), laser_r, costmap_r, delta))
        if costmap_r != costmap_r or costmap_r > laser_r + tol:
            gaps.append((0.5 * (edges[i] + edges[i + 1]), laser_r, costmap_r))
    return rows, gaps, beyond


# ---------------- 轮廓扫掠 ----------------
def sweep_check(costmap, poly_odom, yaw, max_advance=0.20, step=0.02):
    """沿车头方向平移"已在代价地图坐标系"的轮廓，找首次压到致命/内切格的距离。

    poly_odom 必须已经在代价地图坐标系（话题轮廓直接用；参数轮廓先 pad+变换）。
    返回 dict:
      first_hit : 首次压到 >= INSCRIBED 的前进距离（None = 全程安全）
      clearance : 当前轮廓内格到最近致命/内切格的近似距离（m，None = 无数据）
      outside_vertices : 轮廓顶点越出代价地图范围的个数（>0 即无法确认）
      unknown_cells    : 当前轮廓覆盖的未知格数（>0 即无法确认）
    """
    data = grid_array(costmap)
    res = costmap.info.resolution
    ox = costmap.info.origin.position.x
    oy = costmap.info.origin.position.y
    w, h = costmap.info.width, costmap.info.height
    xs = ox + (np.arange(w) + 0.5) * res
    ys = oy + (np.arange(h) + 0.5) * res
    grid_x, grid_y = np.meshgrid(xs, ys)
    hard = data >= INSCRIBED

    outside_vertices = sum(
        1 for x, y in poly_odom
        if not (ox <= x <= ox + w * res and oy <= y <= oy + h * res))
    unknown_cells = 0
    first_hit = None
    clearance = None
    advance = 0.0
    while advance <= max_advance + 1e-6:
        dx = advance * math.cos(yaw)
        dy = advance * math.sin(yaw)
        poly = [(px + dx, py + dy) for px, py in poly_odom]
        mask = poly_mask(grid_x, grid_y, poly)
        if advance == 0.0:
            unknown_cells = int((mask & (data == -1)).sum())
        if first_hit is None and (mask & hard).any():
            first_hit = advance
        if advance == 0.0 and mask.any():
            idx = np.argwhere(mask)
            occ_rows, occ_cols = np.nonzero(hard)
            if occ_rows.size:
                d2 = ((idx[:, 0][:, None] - occ_rows[None, :]) ** 2 +
                      (idx[:, 1][:, None] - occ_cols[None, :]) ** 2)
                # 量到障碍格边缘（格中心距离 - 半格），与真实余隙更接近
                clearance = float(np.sqrt(d2.min())) * res - res / 2.0
        advance += step
    return {
        'first_hit': first_hit,
        'clearance': clearance,
        'outside_vertices': outside_vertices,
        'unknown_cells': unknown_cells,
    }


# ---------------- 轮廓读取 ----------------
def read_footprint_param():
    for ns in ('/move_base/local_costmap', '/move_base/global_costmap'):
        value = rospy.get_param(ns + '/footprint', None)
        if not value:
            continue
        if isinstance(value[0], (int, float)):
            flat = [float(v) for v in value]
            pts = list(zip(flat[0::2], flat[1::2]))
        else:
            pts = [(float(p[0]), float(p[1])) for p in value]
        padding = rospy.get_param(ns + '/footprint_padding', 0.0)
        return pts, float(padding or 0.0), ns
    return None, 0.0, None


def parse_args():
    parser = argparse.ArgumentParser(
        description='激光-局部代价地图覆盖自检（只订阅，不发指令）')
    parser.add_argument('--costmap-topic',
                        default='/move_base/local_costmap/costmap')
    parser.add_argument('--scan-topic', default='/scan_filtered')
    parser.add_argument('--footprint-topic',
                        default='/move_base/local_costmap/footprint')
    parser.add_argument('--max-range', type=float, default=1.5,
                        help='参与扇区统计的激光最大距离（m，默认 1.5）')
    parser.add_argument('--mark-range', type=float, default=None,
                        help='障碍标记量程（默认读 obstacle_range，缺省 1.0）')
    parser.add_argument('--bins', type=int, default=72,
                        help='扇区数（默认 72 → 5°/扇区）')
    parser.add_argument('--tol', type=float, default=0.10,
                        help='激光与代价地图距离容差（m，默认 0.10）')
    parser.add_argument('--advance', type=float, default=0.20,
                        help='扫掠检查的最大前进距离（m，默认 0.20）')
    parser.add_argument('--stamp-tol', type=float, default=0.5,
                        help='话题时间戳差的告警阈值（s，默认 0.5）')
    parser.add_argument('--wait', type=float, default=10.0)
    return parser.parse_args()


def main():
    args = parse_args()
    rospy.init_node('check_costmap_obstacle')

    print('=' * 64)
    print(' 激光-局部代价地图覆盖自检（车保持静止）')
    print('=' * 64)

    try:
        costmap = rospy.wait_for_message(args.costmap_topic, OccupancyGrid,
                                         timeout=args.wait)
        scan = rospy.wait_for_message(args.scan_topic, LaserScan,
                                      timeout=args.wait)
    except rospy.ROSException as exc:
        print('[失败] 等待话题超时: %s' % exc)
        print('       先确认导航已启动（./117843.sh check），话题名是否正确：')
        print('       %s / %s' % (args.costmap_topic, args.scan_topic))
        return 1

    tf_buffer = TfBuffer()
    frame = costmap.header.frame_id or 'odom'
    t_cost_laser = tf_buffer.lookup(frame, scan.header.frame_id, args.wait)
    t_cost_base = tf_buffer.lookup(frame, 'base_link', args.wait)
    if t_cost_laser is None or t_cost_base is None:
        print('[失败] TF 链不完整，已收到的帧: %s'
              % sorted(set(tf_buffer.edges.keys())))
        print('       缺少 %s -> %s 或 -> base_link' % (frame, scan.header.frame_id))
        return 1

    res = costmap.info.resolution
    ox = costmap.info.origin.position.x
    oy = costmap.info.origin.position.y
    w, h = costmap.info.width, costmap.info.height
    print('TF: %s <- %s <- base_link' % (frame, scan.header.frame_id))
    print('激光: %s  局部代价地图: %s %dx%d @ %.3f m/cell, origin=[%.2f, %.2f]'
          % (args.scan_topic, args.costmap_topic, w, h, res, ox, oy))
    print('地图覆盖 x[%.2f, %.2f] y[%.2f, %.2f]（rolling，车体在窗中心附近）'
          % (ox, ox + w * res, oy, oy + h * res))

    # ---- 0. 时间戳核对 ----
    now = rospy.get_rostime()
    age_cost = (now - costmap.header.stamp).to_sec() if costmap.header.stamp else -1.0
    age_scan = (now - scan.header.stamp).to_sec() if scan.header.stamp else -1.0
    diff = abs(age_cost - age_scan) if age_cost >= 0 and age_scan >= 0 else -1.0
    print('\n-- 0. 时间戳 --')
    print('  代价地图年龄 %.3f s，激光年龄 %.3f s，两者相差 %.3f s'
          % (age_cost, age_scan, diff))
    if age_cost < 0 or age_scan < 0:
        print('  [提示] 话题没有 header.stamp，无法核对时间；'
              '若用了 use_sim_time，确认 /clock 正常')
    elif diff > args.stamp_tol:
        print('  [警告] 两者相差超过 %.1f s：比较结果不可信，'
              '先查 /clock、TF 时间与 topic 缓存' % args.stamp_tol)
    for parent, child in ((frame, 'base_link'), (frame, scan.header.frame_id)):
        age = tf_buffer.age(parent, child)
        print('  TF %s -> %s 最近一次更新 %.3f s 前'
              % (parent, child, age if age is not None else -1.0))
        if age is None or age > args.stamp_tol:
            print('  [警告] 该 TF 不新鲜：位姿/激光点投影会整体偏，'
                  '先修 TF 再看本页结论')

    # ---- 1. 激光点落格统计 ----
    pts, raw = extract_points(scan, 6.0)
    pts_odom = transform_pts(t_cost_laser, pts)
    values, inside = values_at(costmap, pts_odom)
    stats = classify(values)
    print('\n-- 1. 激光点落格统计（%d 个有效点，最小量程 %.2f m）--'
          % (len(pts), raw.min() if len(raw) else -1.0))
    print('  致命(100): %d   内切(99): %d   膨胀(1~98): %d   '
          '自由(0): %d   未知(-1): %d   窗外出界: %d'
          % (stats['lethal'], stats['inscribed'], stats['inflated'],
             stats['free'], stats['unknown'], stats['outside']))
    marked = stats['lethal'] + stats['inscribed'] + stats['inflated']
    if marked == 0:
        print('  [警告] 没有任何激光点落进代价地图的障碍区：挡板没被标记，'
              '先查雷达高度/遮挡/scan_filtered 过滤')
    else:
        print('  有 %d 个激光点落进障碍区（致命/内切/膨胀）' % marked)

    # ---- 2. 扇区对照 ----
    mark_range = args.mark_range
    if mark_range is None:
        # plugins 写法下 obstacle_range 在 obstacle_layer/ 命名空间里；
        # 旧式写法在 costmap 顶层。两条都查，避免回退到 1.0 让判定范围偏小。
        for key in ('/move_base/local_costmap/obstacle_layer/obstacle_range',
                    '/move_base/local_costmap/obstacle_range'):
            mark_range = rospy.get_param(key, None)
            if mark_range is not None:
                break
        if mark_range is None:
            mark_range = 1.0
    centre = t_cost_base[:2, 3]
    rows, gaps, beyond = sector_compare(
        scan, costmap, t_cost_laser, centre, bins=args.bins, tol=args.tol,
        max_range=args.max_range, mark_range=float(mark_range))
    print('\n-- 2. 扇区对照（激光最近 vs 代价地图该方向最近挡路格）--')
    print('  判定范围: 窗内可达距离 与 障碍标记量程 %.2f m 的较小值' % mark_range)
    tight = sorted(rows, key=lambda item: item[1])[:6]
    for deg, laser_r, costmap_r, delta in tight:
        costmap_txt = ('%.2f' % costmap_r) if costmap_r == costmap_r else '未命中'
        delta_txt = ('%+.2f' % delta) if delta == delta else '  n/a'
        print('    %+6.1f°  激光 %.2f m   代价地图 %s m   差值 %s'
              % (deg, laser_r, costmap_txt, delta_txt))
    if gaps:
        segs = gap_segments(gaps, 360.0 / args.bins)
        print('  [警告] %d 个扇区激光测到近距离，代价地图对应方向却空缺（漏标）:'
              % len(gaps))
        for deg, laser_r, costmap_r in sorted(gaps, key=lambda i: i[1])[:8]:
            costmap_txt = ('%.2f' % costmap_r) if costmap_r == costmap_r else '未命中'
            print('    %+6.1f°  激光 %.2f m   代价地图 %s m'
                  % (deg, laser_r, costmap_txt))
        for a, b, n in segs:
            if n >= 2:
                print('  [重点] 连续漏标区间 %+.1f° ~ %+.1f°（%d 个扇区）：'
                      '更像整块/一段挡板没进图，而不是单点噪声' % (a, b, n))
        print('       排查顺序: 雷达扫描高度/俯仰 → 挡板是否低于扫描平面 → '
              'scan_filtered 过滤参数 → 雷达 TF 与定位（check_map_alignment.py）')
    else:
        print('  判定范围内未发现漏标扇区')
    if beyond:
        print('  [说明] %d 个扇区激光距离超过窗内可达距离或标记量程（窗外/超量程），'
              '不参与漏标判定' % len(beyond))
        for deg, laser_r, reach in sorted(beyond, key=lambda i: -i[1])[:3]:
            print('    %+6.1f°  激光 %.2f m   窗内可达 %.2f m'
                  % (deg, laser_r, reach))
    print('  [免责] 本段只统计"激光回波是否都有对应代价"，'
          '不能证明某一块挡板被完整标记；\n'
          '         整块漏标要看上面的连续漏标区间与 RViz 里板面/端头/底座是否都在。')

    # ---- 3. footprint 与扫掠 ----
    print('\n-- 3. footprint 与扫掠 --')
    poly_odom = None
    source = '未找到'
    frame_id = ''
    if args.footprint_topic:
        try:
            msg = rospy.wait_for_message(args.footprint_topic, PolygonStamped,
                                         timeout=args.wait)
            raw_poly = [(p.x, p.y) for p in msg.polygon.points]
            frame_id = (msg.header.frame_id or frame).lstrip('/')
            if len(raw_poly) >= 3:
                if frame_id == frame:
                    # 已是代价地图坐标系（rolling 下即 odom），已含 padding
                    poly_odom = raw_poly
                    source = 'topic %s（frame=%s，已含位姿与 padding）' % (
                        args.footprint_topic, frame_id)
                else:
                    mat = tf_buffer.lookup(frame, frame_id, args.wait)
                    if mat is not None:
                        poly_odom = transform_poly(mat, raw_poly)
                        source = 'topic %s（frame=%s → %s）' % (
                            args.footprint_topic, frame_id, frame)
                    else:
                        print('  [警告] 轮廓 frame=%s 无法变换到 %s，改读参数'
                              % (frame_id, frame))
        except rospy.ROSException:
            print('  [提示] 未收到 %s，改读参数' % args.footprint_topic)

    if poly_odom is None:
        param_poly, padding, ns = read_footprint_param()
        if not param_poly:
            print('  [跳过] 话题与参数都拿不到 footprint')
        else:
            padded = pad_polygon(param_poly, padding)
            poly_odom = transform_poly(t_cost_base, padded)
            source = ('param %s/footprint（base_link 原始轮廓，'
                      '已加 padding %.3f 再旋转平移一次）' % (ns, padding))

    if poly_odom:
        xs = [p[0] for p in poly_odom]
        ys = [p[1] for p in poly_odom]
        print('  来源: %s' % source)
        print('  顶点(代价地图系): %s' % ', '.join('(%.3f, %.3f)' % p
                                                   for p in poly_odom))
        print('  外接框: 长 %.3f m × 宽 %.3f m   面积 %.4f m²'
              % (max(xs) - min(xs), max(ys) - min(ys),
                 abs(poly_area(poly_odom))))
        print('  车体位姿: x=%.3f y=%.3f yaw=%.1f° (frame=%s)'
              % (t_cost_base[0, 3], t_cost_base[1, 3],
                 math.degrees(yaw_of(t_cost_base)), frame))
        result = sweep_check(costmap, poly_odom, yaw_of(t_cost_base),
                             max_advance=args.advance)
        if result['outside_vertices']:
            print('  [无法确认] 轮廓有 %d 个顶点越出代价地图范围'
                  '（窗口 %.1f×%.1f m），本项余隙/碰撞结论不可用'
                  % (result['outside_vertices'], w * res, h * res))
        if result['unknown_cells']:
            print('  [无法确认] 轮廓覆盖到 %d 个未知格(-1)：'
                  '该处既没标记也没清空，不能当作可通行' % result['unknown_cells'])
        if result['clearance'] is not None:
            print('  当前轮廓到最近致命/内切格: %.3f m（按格边缘估算）'
                  % result['clearance'])
        print('  精度说明: 判定按格中心进行，量化误差约 ±1 格 = ±%.3f m'
              % res)
        if not result['outside_vertices'] and not result['unknown_cells']:
            if result['first_hit'] is None:
                print('  沿车头方向前进 %.2f m 内不会压到致命/内切格'
                      % args.advance)
            else:
                print('  [警告] 沿车头方向再前进 %.2f m 就会压到致命/内切格'
                      ' —— 此刻任何前进指令都不安全，应先停/退'
                      % result['first_hit'])

    # ---- 4. 结论 ----
    print('\n-- 4. 结论 --')
    if marked == 0:
        print('  * 挡板没进局部代价地图：优先查雷达高度/遮挡/过滤与 TF，'
              '而不是继续调 DWA 参数')
    elif gaps:
        print('  * 挡板已部分进图（%d 点命中），但仍有 %d 个扇区漏标：'
              '撞点可能正好落在漏掉的那一截' % (marked, len(gaps)))
    else:
        print('  * 判定范围内激光回波都有对应代价；若仍撞，'
              '问题在轮廓覆盖车角、速度或障碍代价权重（occdist_scale）')
    print('  * 本脚本只读数据；改完 footprint 请重启 navigation.launch 再看一次')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except rospy.ROSInterruptException:
        pass
