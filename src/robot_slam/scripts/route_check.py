#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
静态地图路线核查：判断两点直连是否被挡、最短绕行路径与建议中转点。

用于"检测点 → 出口点 → 下一检测点"的分段验证：
  * 直连被挡或余隙不足 → 全局路径必然绕行，起步就要大角度转向；
  * 输出绕行路径折点（带余隙），据此挑一个"宽处的出口点"当中转点；
  * --emit 打印可直接粘进 LZR_run.py GOALS 的条目。

用法：
  # 本轮失败段：检测点 goals[10] -> goals[11]
  python3 route_check.py --from 10 --to 11
  # 换原图对照（原图保留中央挡板）
  python3 route_check.py --from 10 --to 11 --map src/robot_slam/maps/my_map.yaml
  # 直接给坐标（检测点 1 格 14 -> 检测点 2 格 44）
  python3 route_check.py --pos 0.4,1.6 --pos 1.6,2.8
  # 只查某一点的余隙（起点能否原地转向）
  python3 route_check.py --at 0.03,0.03

参数说明：
  --radius        车体外接半径，默认 0.252（= hypot(0.175+0.015, 0.15+0.015)，
                 即名义外廓叠加 footprint_padding 0.015 后的外接圆）。中心点离
                  障碍小于该值就无法原地转圈，这是 DWA 起步的硬约束。
                  若改了 footprint 或 padding，必须同步这个默认值。
  --inflation     仅用于报告：余隙小于该值的折点标"窄"（默认 0.22，与
                  costmap_common_params.yaml 的 inflation_radius 一致；
                  改膨胀半径必须同步这里的默认值）。
  --allow-unknown 把未知区当可通行（默认禁止，等价 allow_unknown=false）。
  --emit          打印 GOALS 条目的 Python 代码。
'''
import argparse
import heapq
import math
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_map(yaml_path):
    info = {}
    with open(yaml_path) as handle:
        for line in handle:
            if ':' not in line:
                continue
            key, _, value = line.partition(':')
            value = value.split('#')[0].strip()
            if key.strip() and value:
                info[key.strip()] = value
    image = info.get('image', '')
    if not os.path.isabs(image):
        image = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), image)
    img = np.array(Image.open(image).convert('L'))
    origin = [float(v) for v in info.get('origin', '0 0 0')
              .strip('[]').replace(',', ' ').split()]
    return img, float(info.get('resolution', 0.05)), origin, image


def load_goals():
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


class Grid(object):
    def __init__(self, img, res, origin, radius, inflation, allow_unknown):
        self.img = img
        self.res = res
        self.radius = radius
        self.ox, self.oy = origin[0], origin[1]
        self.h, self.w = img.shape
        occ = img <= 100
        # 每个自由栅格到最近障碍栅格的距离（米）
        from scipy import ndimage as ndi
        clearance = ndi.distance_transform_edt(~occ) * res
        self.clearance = clearance
        self.passable = clearance >= radius
        if not allow_unknown:
            self.passable &= ~((img > 100) & (img < 250))
        self.narrow = clearance < inflation

    def cell(self, x, y):
        """世界坐标 -> (row, col)，地图外返回 None（取点所在栅格，用 floor）。"""
        c = int(math.floor((x - self.ox) / self.res))
        r = self.h - 1 - int(math.floor((y - self.oy) / self.res))
        if 0 <= r < self.h and 0 <= c < self.w:
            return r, c
        return None

    def world(self, r, c):
        return self.ox + c * self.res, self.oy + (self.h - 1 - r) * self.res

    def clearance_at(self, x, y):
        rc = self.cell(x, y)
        if rc is None:
            return -1.0
        return float(self.clearance[rc])

    def nearest(self, x, y):
        """返回 (余隙, 最近占用格的世界坐标)；地图外返回 None。"""
        from scipy import ndimage as ndi
        if not hasattr(self, '_idx'):
            occ = self.img <= 100
            self._dist, self._idx = ndi.distance_transform_edt(
                ~occ, return_indices=True)
        rc = self.cell(x, y)
        if rc is None:
            return None
        r, c = rc
        orow, ocol = int(self._idx[0][r, c]), int(self._idx[1][r, c])
        return float(self.clearance[r, c]), self.world(orow, ocol)

    def passable_at(self, x, y):
        rc = self.cell(x, y)
        return rc is not None and bool(self.passable[rc])


def straight_probe(grid, a, b, step=None):
    """沿直线采样，返回 (最小余隙, 最近点, 是否被挡)。"""
    step = step or grid.res * 0.5
    dist = math.hypot(b[0] - a[0], b[1] - a[1])
    n = max(2, int(dist / step) + 1)
    worst, worst_pt, blocked = float('inf'), a, False
    for i in range(n + 1):
        t = float(i) / n
        x = a[0] + (b[0] - a[0]) * t
        y = a[1] + (b[1] - a[1]) * t
        cl = grid.clearance_at(x, y)
        if cl < 0:
            blocked = True
        if cl < worst:
            worst, worst_pt = cl, (x, y)
        if not grid.passable_at(x, y):
            blocked = True
    return worst, worst_pt, blocked


def plan(grid, a, b):
    """8 邻接 Dijkstra：代价按离障碍越近加价，倾向走宽处。"""
    start, goal = grid.cell(*a), grid.cell(*b)
    if start is None or goal is None:
        return None, '起点或终点在地图外'
    if not grid.passable[start]:
        return None, '起点本身不可通行（余隙 %.2fm）' % grid.clearance[start]
    if not grid.passable[goal]:
        return None, '终点本身不可通行（余隙 %.2fm）' % grid.clearance[goal]

    h, w = grid.h, grid.w
    inf = float('inf')
    cost = np.full((h, w), inf)
    prev = {}
    cost[start] = 0.0
    heap = [(0.0, start)]
    nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
            (0, 1), (1, -1), (1, 0), (1, 1)]
    while heap:
        cur, (r, c) = heapq.heappop(heap)
        if (r, c) == goal:
            break
        if cur > cost[r, c]:
            continue
        for dr, dc in nbrs:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w) or not grid.passable[nr, nc]:
                continue
            step = grid.res * (math.sqrt(2) if dr and dc else 1.0)
            penalty = 1.0
            if grid.narrow[nr, nc]:
                penalty = 3.0
            nxt = cur + step * penalty
            if nxt < cost[nr, nc]:
                cost[nr, nc] = nxt
                prev[(nr, nc)] = (r, c)
                heapq.heappush(heap, (nxt, (nr, nc)))
    if cost[goal] == inf:
        return None, '静态地图内不连通（按半径 %.3fm 判定）' % grid.radius
    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    path.reverse()
    return path, None


def simplify(grid, path, angle_deg=12.0, min_step=0.30):
    """折线简化：只保留转向超过 angle_deg 的拐点，并补足最小间距。"""
    pts = [grid.world(r, c) for r, c in path]
    if len(pts) <= 2:
        return pts
    keep = [pts[0]]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = keep[-1], pts[i], pts[i + 1]
        a1 = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        a2 = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
        d = abs((a2 - a1 + math.pi) % (2 * math.pi) - math.pi)
        far = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= min_step
        if math.degrees(d) > angle_deg and far:
            keep.append(p1)
    keep.append(pts[-1])
    return keep


def heading(p0, p1):
    return math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))


def main():
    parser = argparse.ArgumentParser(description='静态地图路线核查')
    parser.add_argument('--map', default='src/robot_slam/maps/my_map.yaml')
    parser.add_argument('--from', dest='src', type=int, help='起点 GOALS 下标')
    parser.add_argument('--to', dest='dst', type=int, help='终点 GOALS 下标')
    parser.add_argument('--pos', action='append', default=[],
                        help='直接给坐标 x,y（给两次即起点与终点）')
    parser.add_argument('--at', help='只查单点余隙 x,y（如起点 0.03,0.03）')
    parser.add_argument('--radius', type=float, default=0.252)
    parser.add_argument('--inflation', type=float, default=0.22)
    parser.add_argument('--allow-unknown', action='store_true')
    parser.add_argument('--emit', action='store_true')
    args = parser.parse_args()

    if args.at:
        x, y = [float(v) for v in args.at.split(',')]
        img, res, origin, image = load_map(args.map)
        grid = Grid(img, res, origin, args.radius, args.inflation,
                    args.allow_unknown)
        print('地图: %s' % image)
        nearest = grid.nearest(x, y)
        if nearest is None:
            print('[失败] (%.2f, %.2f) 不在地图范围内' % (x, y))
            return 1
        cl, np_xy = nearest
        print('点位 (%.3f, %.3f)  余隙 %.3fm  最近占用格 (%.3f, %.3f)'
              % (x, y, cl, np_xy[0], np_xy[1]))
        if cl < 0.15:
            print('  判定：已进入内切半径(0.15m)，足迹压障碍，必须先挪车')
        elif cl < args.radius:
            print('  判定：小于外接半径 %.3fm，原地转向放不下，'
                  '只能先沿车头方向直行一小段' % args.radius)
        elif cl < args.inflation:
            print('  判定：够转向，但在膨胀区(%.2fm)内，起步会被判高代价' % args.inflation)
        else:
            print('  判定：余隙充足，可原地转向')
        return 0

    if args.pos:
        if len(args.pos) != 2:
            parser.error('--pos 需要给两次：起点 x,y 终点 x,y')
        pts = [tuple(float(v) for v in item.split(',')) for item in args.pos]
        a, b = pts[0], pts[1]
        label_a = label_b = '自定义'
    else:
        if args.src is None or args.dst is None:
            parser.error('需要 --from/--to，或两次 --pos')
        goals = load_goals()
        if not goals:
            parser.error('读不到 LZR_run.py 的 GOALS')
        a, b = tuple(goals[args.src][:2]), tuple(goals[args.dst][:2])
        label_a = 'goals[%d]' % args.src
        label_b = 'goals[%d]' % args.dst

    img, res, origin, image = load_map(args.map)
    grid = Grid(img, res, origin, args.radius, args.inflation, args.allow_unknown)

    print('地图: %s  (%dx%d @ %.3fm, origin=[%.2f, %.2f])'
          % (image, img.shape[1], img.shape[0], res, origin[0], origin[1]))
    print('判定: 外接半径 %.3fm 内视为不可通行；余隙 < %.2fm 标"窄"'
          % (args.radius, args.inflation))
    print('%s (%.2f, %.2f) -> %s (%.2f, %.2f)  直线 %.2fm'
          % (label_a, a[0], a[1], label_b, b[0], b[1],
             math.hypot(b[0] - a[0], b[1] - a[1])))

    worst, worst_pt, blocked = straight_probe(grid, a, b)
    print('\n[直连]')
    print('  最小余隙 %.3fm @ (%.2f, %.2f)%s'
          % (worst, worst_pt[0], worst_pt[1],
             '  ← 小于车体外接半径，直连被挡' if blocked else ''))
    if worst < args.inflation:
        print('  该点位于膨胀区（inflation_radius=%.2f），DWA 会绕行或减速' % args.inflation)

    path, err = plan(grid, a, b)
    if path is None:
        print('\n[规划] 失败: %s' % err)
        return 1

    length = 0.0
    for i in range(1, len(path)):
        p0 = grid.world(*path[i - 1])
        p1 = grid.world(*path[i])
        length += math.hypot(p1[0] - p0[0], p1[1] - p0[1])

    keep = simplify(grid, path)
    print('\n[规划] 最短路径 %.2fm（直线 %.2fm，绕行 +%.2fm）'
          % (length, math.hypot(b[0] - a[0], b[1] - a[1]),
             length - math.hypot(b[0] - a[0], b[1] - a[1])))
    print('  折点（余隙 = 到最近障碍的距离，越大越宽）:')
    for i, p in enumerate(keep):
        cl = grid.clearance_at(*p)
        if i == 0:
            hd = heading(keep[0], keep[1]) if len(keep) > 1 else 0.0
        elif i == len(keep) - 1:
            hd = heading(keep[-2], keep[-1])
        else:
            hd = heading(keep[i], keep[i + 1])
        flag = ' 窄' if cl < args.inflation else ''
        print('    [%d] (%5.2f, %5.2f) 余隙 %.3fm 航向 %6.1f°%s'
              % (i, p[0], p[1], cl, hd, flag))

    if args.emit:
        print('\n[粘贴用] 依次作为中转点插入（航向沿前进方向）:')
        print('    # 由 route_check.py 生成，外接半径 %.3fm 判据' % args.radius)
        for i in range(1, len(keep) - 1):
            hd = heading(keep[i], keep[i + 1])
            print('    [%.2f, %.2f, %.0f],' % (keep[i][0], keep[i][1], hd))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
