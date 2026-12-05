#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
地图区域工具：统计、清除或补写指定世界坐标矩形内的占用栅格。

用途：
  1. report —— 统计矩形内的占用格数量/占比，用来确认地图文件里是否
     真的带那片障碍，以及范围有多大；
  2. clear  —— 把该矩形内的栅格改写为空闲(254)或未知(205)，另存为
     新地图（默认 field_clear），再用 config/local.env 的 MAP_NAME 试用；
  3. mark   —— 把实测挡板位置补写成占用格（值 0），另存为新地图
     （默认 <原名>_with_barriers）。底图（如 my_map2）把挡板擦掉了、
     但现场挡板确实存在时用这个：让静态地图重新带上挡板，
     全局规划与 TRANSIT 判据才会绕开它。

用法：
  # 看 my_map 中央区域 (x 0.86~2.14, y 1.02~3.14) 有多少占用格
  # 该矩形是实测出的"折线状假障碍"外接框，共 449 格，不含任何墙体
  python3 map_region_tool.py --map src/robot_slam/maps/my_map.yaml \
          --report --x0 0.86 --y0 1.02 --x1 2.14 --y1 3.14

  # 擦掉该区域，生成 field_clear.pgm / field_clear.yaml
  python3 map_region_tool.py --map src/robot_slam/maps/my_map.yaml \
          --clear --x0 0.86 --y0 1.02 --x1 2.14 --y1 3.14

  # 擦除后按"未知"填充（让规划器避开而不是当作可通行）
  ... --clear --fill unknown

  # 现场挡板实测：(x 1.02~1.16, y 1.95~2.62)，补进 my_map2
  # -> 生成 my_map2_with_barriers.pgm/.yaml（原点/分辨率与原图一致）
  python3 map_region_tool.py --map src/robot_slam/maps/my_map2.yaml \
          --mark --x0 1.02 --y0 1.95 --x1 1.16 --y1 2.62

  # 挡板端头/底座比板面宽，可再用第二个矩形补一次（--out 指向同一份）
  python3 map_region_tool.py --map src/robot_slam/maps/my_map2_with_barriers.yaml \
          --mark --x0 0.98 --y0 1.92 --x1 1.20 --y1 2.65 \
          --out my_map2_with_barriers

注意：这是离线改图，改完必须现场复核（激光是否贴合、目标点是否连通）。
      my_map2 的 origin/resolution 必须保持不变，否则 GOALS 坐标全部失效。
'''
import argparse
import os

import numpy as np
from PIL import Image

OCC_THRESHOLD = 100     # 灰度 <= 该值视为占据
FREE_THRESHOLD = 250    # 灰度 >= 该值视为空闲
FILL = {'free': 254, 'unknown': 205}


def read_yaml(path):
    data = {}
    with open(path, 'r') as handle:
        for line in handle:
            if ':' not in line:
                continue
            key, _, value = line.partition(':')
            key = key.strip()
            value = value.split('#')[0].strip()
            if not key or not value:
                continue
            data[key] = value
    return data


def load_map(yaml_path):
    info = read_yaml(yaml_path)
    image = info.get('image', '')
    if not os.path.isabs(image):
        image = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), image)
    img = np.array(Image.open(image).convert('L'))
    origin = [float(v) for v in info.get('origin', '0 0 0')
              .strip('[]').replace(',', ' ').split()]
    res = float(info.get('resolution', 0.05))
    return img, res, origin, info, image


def region_slice(img, res, origin, x0, y0, x1, y1):
    """返回 (裁剪后的 region, 是否被裁剪, 未裁剪的原始 region)。

    region = (r0, r1, c0, c1)；空区域时 r1<=r0 或 c1<=c0，调用方必须拒绝。
    """
    h, w = img.shape
    cols = sorted([int((x0 - origin[0]) / res), int((x1 - origin[0]) / res)])
    rows = sorted([h - 1 - int((y1 - origin[1]) / res),
                   h - 1 - int((y0 - origin[1]) / res)])
    raw = (rows[0], rows[1] + 1, cols[0], cols[1] + 1)
    r0 = max(0, min(raw[0], h))
    r1 = max(0, min(raw[1], h))
    c0 = max(0, min(raw[2], w))
    c1 = max(0, min(raw[3], w))
    clipped = (r0, r1, c0, c1) != raw
    return (r0, r1, c0, c1), clipped, raw


def report(img, region):
    r0, r1, c0, c1 = region
    block = img[r0:r1, c0:c1]
    occ = int((block <= OCC_THRESHOLD).sum())
    free = int((block >= FREE_THRESHOLD).sum())
    total = int(block.size)
    print('  区域栅格: %dx%d = %d' % (r1 - r0, c1 - c0, total))
    print('  占用格: %d (%.1f%%)  空闲格: %d (%.1f%%)  其它/未知: %d'
          % (occ, 100.0 * occ / max(total, 1),
             free, 100.0 * free / max(total, 1),
             total - occ - free))
    return occ, total


def save_map(img, yaml_info, src_yaml, out_base):
    out_dir = os.path.dirname(os.path.abspath(src_yaml))
    pgm_path = os.path.join(out_dir, out_base + '.pgm')
    yaml_path = os.path.join(out_dir, out_base + '.yaml')
    Image.fromarray(img).save(pgm_path)
    with open(yaml_path, 'w') as handle:
        handle.write('image: %s.pgm\n' % out_base)
        handle.write('resolution: %s\n' % yaml_info.get('resolution', '0.05'))
        handle.write('origin: [%s]\n' % ', '.join(
            yaml_info.get('origin', '0 0 0').strip('[]').replace(',', ' ').split()))
        handle.write('negate: %s\n' % yaml_info.get('negate', '0'))
        handle.write('occupied_thresh: %s\n' % yaml_info.get('occupied_thresh', '0.65'))
        handle.write('free_thresh: %s\n' % yaml_info.get('free_thresh', '0.196'))
    return pgm_path, yaml_path


def main():
    parser = argparse.ArgumentParser(description='地图区域统计 / 清除 / 补写')
    parser.add_argument('--map', default='src/robot_slam/maps/my_map.yaml')
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--clear', action='store_true')
    parser.add_argument('--mark', action='store_true',
                        help='把矩形写成占用格（按实测挡板位置补回地图）')
    parser.add_argument('--x0', type=float, required=True)
    parser.add_argument('--y0', type=float, required=True)
    parser.add_argument('--x1', type=float, required=True)
    parser.add_argument('--y1', type=float, required=True)
    parser.add_argument('--fill', choices=sorted(FILL), default='free')
    parser.add_argument('--out', default='field_clear')
    args = parser.parse_args()
    if args.mark and args.clear:
        parser.error('--mark 与 --clear 不能同时使用')

    img, res, origin, info, image = load_map(args.map)
    print('地图文件: %s' % image)
    print('  尺寸 %dx%d @ %.3f m/px, origin=[%.2f, %.2f]'
          % (img.shape[1], img.shape[0], res, origin[0], origin[1]))
    region, clipped, raw = region_slice(
        img, res, origin, args.x0, args.y0, args.x1, args.y1)
    print('矩形 x[%.2f, %.2f] y[%.2f, %.2f] -> 行[%d:%d] 列[%d:%d]'
          % (args.x0, args.x1, args.y0, args.y1,
             region[0], region[1], region[2], region[3]))
    if region[1] <= region[0] or region[3] <= region[2]:
        print('[错误] 矩形完全落在 %dx%d 的地图之外（请求 行[%d:%d] 列[%d:%d]），'
              '未写入任何内容' % (img.shape[1], img.shape[0],
                                  raw[0], raw[1], raw[2], raw[3]))
        print('       地图覆盖 x[%.2f, %.2f] y[%.2f, %.2f]'
              % (origin[0], origin[0] + img.shape[1] * res,
                 origin[1], origin[1] + img.shape[0] * res))
        return 2
    if clipped:
        print('  [警告] 矩形部分越界，实际只处理 行[%d:%d] 列[%d:%d]'
              '（请求 行[%d:%d] 列[%d:%d]），越界部分被裁掉'
              % (region[0], region[1], region[2], region[3],
                 raw[0], raw[1], raw[2], raw[3]))
    occ, total = report(img, region)

    if not (args.clear or args.mark):
        if occ > 0:
            print('\n结论: 该地图文件内确实存在 %d 个占用格。' % occ)
            print('      若现场已清空，可加 --clear 生成 %s.yaml 后试用。' % args.out)
        else:
            print('\n结论: 该地图文件内该区域没有占用格；'
                  'RViz 里的障碍来自实时层(LaserScan/代价地图)或另一份地图。')
        return 0

    if args.mark:
        # 默认输出名跟随原图，避免误写成 field_clear
        if args.out == 'field_clear':
            args.out = os.path.splitext(
                os.path.basename(args.map))[0] + '_with_barriers'
        value = 0                      # PGM 黑 = 占用
        action = '补写'
    else:
        value = FILL[args.fill]
        action = '清除'

    new_img = img.copy()
    r0, r1, c0, c1 = region
    new_img[r0:r1, c0:c1] = value
    after = int((new_img[r0:r1, c0:c1] <= OCC_THRESHOLD).sum())
    pgm_path, yaml_path = save_map(new_img, info, args.map, args.out)
    if args.mark:
        print('\n已%s %d 个占用格（矩形内现有占用格 %d 个）'
              % (action, after, after))
    else:
        print('\n已%s %d 个占用格（填充值 %d = %s）'
              % (action, occ - after, value, args.fill))
    print('  新地图: %s' % pgm_path)
    print('  新配置: %s' % yaml_path)
    print('  试用:  在 config/local.env 里设置 MAP_NAME="%s.yaml"' % args.out)
    if args.mark:
        print('  提醒:   矩形落在可通行区中间时会把通道堵死；')
        print('          用 route_check.py --from 10 --to 11 --map %s.yaml 复核' % args.out)
    else:
        print('  提醒:   换图后必须重新核对初始位姿与全部目标点坐标。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
