#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
Copyright (c) [Zachary]
本代码受版权法保护，未经授权禁止任何形式的复制、分发、修改等使用行为。
Author:Zachary

巡检任务主控：
  语音唤醒(/start_mission) -> 依次访问 4 个检测点 -> 云端识别线索
  -> 按线索顺序访问任务点 -> 前往终点 -> 终点动作 -> 播报

可靠性约定：
  * goto() 一律返回 bool，所有调用点都检查返回值；失败则不拍照、不播报已到达。
  * 所有开环位移动作统一走 _drive_for()，无论正常结束还是异常中断都会发零速，
    避免残留 linear.x/linear.y 让底盘继续行驶。
  * 每次启动重置 clue / task_numbers，重复触发不会沿用上次线索。
  * 需要绕行的路段走 TRANSIT 表的中转点（goto_via），每段单独计时；出口段
    失败就取消目标、停车、记录位姿偏差并放弃该目标，不再改发远端目标。
  * goto_via() 判路优先用"实车全局代价地图"：调用
    /move_base/NavfnROS/make_plan（或 /move_base/make_plan）试规划，plan.poses 为空即在发目标前
    判死（不再白等 move_base 15s 报 Failed to find a valid plan）。
    直连可解就跳过中转；直连无解再逐段验证中转链，只走可通的前缀。
    静态 /map 判据（TRANSIT_GATE / TRANSIT_CORRIDOR）只在 make_plan 服务
    不可用时作为回退——它看不见临时挡板，正是上轮误判"畅通"的根源。
  * GOALS 里格网点（GRID_CELLS）写的是赛场理想坐标，现场用
    _grid_origin/_grid_heading 做平移+旋转标定；检测点还可用
    _detect_backoff 沿观察方向整体后退，避免被挡板压住或拍不全线索牌。
  * goto() 等待期间做卡滞检测：4s 内 >=6 次新全局路径 + map->base_link 平移
    <5cm + 未进入最终对准（距目标 >0.35m）。触发后取消目标并等取消确认，
    以实际停车位为基准取前/后/左/右 0.22~0.25m 候选，按"轮廓代价 → 试规划
    有解 → 不绕远"筛选、余隙大者优先，交给 move_base 低速执行（不碰
    /cmd_vel、不用 _drive_for），再用 TF 核对位移，有效才重试原目标一次。
    定位过期（TF>1s）立即取消并停车；模板 1 的 14->15 段排除向西的脱困点。
  * 短距离脱困只做一次：无候选、位移不足或重试再次卡滞就结束本段并记原因。
  * 任务开始前读 /amcl_pose 与 /map 计算起点余隙：小于车体外接半径(默认
    0.252m) 时原地转不出去，先沿车头方向直行 0.35~0.80m 再转向（起步段）。
  * 视觉服务返回 success=False（采集失败/云端失败）时按"无线索"处理并记录原因。
'''
import actionlib
import numpy as np
import os
import rospy
import sys
import threading
from actionlib_msgs.msg import GoalStatus
from collections import deque
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from math import atan2, cos, degrees, floor, hypot, pi, radians, sin
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from nav_msgs.msg import OccupancyGrid, Path
from nav_msgs.srv import GetPlan
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

# 到点核对要用 map->base_link 的实时值与新鲜度，复用仓库里的 tf_lite
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'src', 'robot_slam', 'scripts'))
from tf_lite import TfBuffer, yaw_of  # noqa: E402
from run_logger import setup_run_logger, log_calls, log_state  # noqa: E402

from std_srvs.srv import Empty, Trigger  # noqa: E402

# 自定义 TTS 语音播报服务接口
from TTS_audio.srv import StringService, StringServiceRequest


def yaw_to_quaternion(yaw):
    """仅绕 z 轴旋转的四元数，替代 tf.transformations（Melodic 下 tf2_py 无 py3 扩展）。"""
    return 0.0, 0.0, sin(yaw / 2.0), cos(yaw / 2.0)

# ==================== 常量配置 ====================
# 检测点(对应 goals 下标)
POINTS = [10, 11, 12, 13]
DETECTION_HALF_WIDTH = 0.20  # 以最终 map 坐标为中心，X、Y 各允许的偏差（米）


def in_detection_area(pose, center):
    return (pose is not None and
            max(abs(pose[0] - center[0]), abs(pose[1] - center[1]))
            <= DETECTION_HALF_WIDTH + 1e-9)


# 线索编号 -> 任务点(goals 下标)
TASK_GOAL_MAP = {31: 0, 32: 1, 33: 2, 40: 3, 41: 4, 42: 5, 49: 6, 50: 7, 51: 8}

# 预设导航点位：[x, y, yaw(度)]
#
# 坐标系（官方赛场俯视图，3.6m × 9 格，格心间距 0.40m）：
#   1 号格中心为 (0, 0)，X 正方向指向 10 号格，Y 正方向指向 2 号格。
#   任意格号 n：x = ((n - 1) // 9) * 0.4，y = ((n - 1) % 9) * 0.4
#   9 个黄色任务格 31/32/33/40/41/42/49/50/51 严格取格心（需入框）；
#   4 个检测点取 14/44/68/38 号格心，yaw 指向各自贴靠的那面墙：
#     14 号在 X=0.4 一列 -> 朝 -X 墙(180°)；44 号在 Y=2.8 一行 -> 朝 +Y 墙(90°)
#     68 号在 X=2.8 一列 -> 朝 +X 墙(0°)；  38 号在 Y=0.4 一行 -> 朝 -Y 墙(-90°)
#   yaw 只决定车头/相机朝向，不改变格心落点（move_base 位置与朝向分开收敛）。
#
# 注意：这批坐标与官方 3.6m 格网对齐，底图必须也是同一格网（两张图复核结果）：
#   my_map2.yaml：13 个点余隙均 >= 0.50m，可直接用；
#   my_map.yaml ：保留了实验室隔断/挡板，31/40/49(1.2,1.2 一带) 余隙仅 0.10m、
#                 49/50/51(2.0,*) 余隙 0.06m，属"格心落在旧隔断上"，
#                 用这张图跑会顶墙——先擦除隔断或换回按官方格网重建的底图。
GOALS = [
    # 0..8 的任务点只要求「车身进框」，无朝向要求，yaw 统一写 0.0。
    # 注意：真正免掉到点转身的是调用处的 ignore_yaw=True（goto 会把目标 yaw
    # 改写成「当前位姿指向目标」的方向），改这里的 270/0 本身不会改变行为；
    # 保留正确值是为了 ignore_yaw=False 的手动调试不至于白转一圈。
    [1.2, 1.2, 0.0],       # 0  任务点 31（格 31 中心）
    [1.2, 1.6, 0.0],       # 1  任务点 32（格 32 中心）
    [1.2, 2.0, 0.0],       # 2  任务点 33（格 33 中心）
    [1.6, 1.2, 0.0],       # 3  任务点 40（格 40 中心）
    [1.6, 1.6, 0.0],       # 4  任务点 41（格 41 中心）
    [1.6, 2.0, 0.0],       # 5  任务点 42（格 42 中心）
    [2.0, 1.2, 0.0],       # 6  任务点 49（格 49 中心）
    [2.0, 1.6, 0.0],       # 7  任务点 50（格 50 中心）
    [2.0, 2.0, 0.0],       # 8  任务点 51（格 51 中心）
    [1.4, 1.4, 0.0],        # 9  中转点
    [0.4, 1.6, 180.0],     # 10 检测点 1（格 14 中心，朝 -X 墙）
    [1.6, 2.8, 90.0],      # 11 检测点 2（格 44 中心，朝 +Y 墙）
    [2.8, 1.6, 0.0],       # 12 检测点 3（格 68 中心，朝 +X 墙）
    [1.6, 0.4, -90.0],     # 13 检测点 4（格 38 中心，朝 -Y 墙）
    [1.111, 1.238, 0.0],    # 14 中转点(暂未使用)
    [0.15, 3.05, 90.0],     # 15 终点 = 9 号格（格心 x=0.0,y=3.2，格框 x[-0.2,0.2] y[3.0,3.4]）。
                            # 原 [0.4, 2.95] 的 y=2.95 落在 17 号格框内（2.6~3.0），
                            # 全局规划会把车硬拐进 T 形挡板后面的 17 号格、卡在挡板旁。
                            # 取格内偏右上 (0.15, 3.05)：距房间内壁 0.40m（my_map2 实测，
                            # 格心只有 0.24m、原 (0.05,3.15) 只有 0.30m），既 > DWA 外接圆
                            # 0.252m，又给 inflation 0.22 留出 18cm 余量。
                            # 注意格 9 位于左上角，内部理论最大余隙约 0.44m，
                            # 想更远离墙就只能离开 9 号格（=回到 17 号格那个坑）。
                            # yaw 无用（终点走 ignore_yaw=True），列 90 只为可读。
    [2.88, 1.67, 130.0],    # 16 备用点（旧格网，检测点改格心后暂未同步）
    [1.5, 3.03, 225.0],     # 17 备用点（旧格网，检测点改格心后暂未同步）
]

# 哪些 GOALS 条目是按"格号"定义的（会参与 _apply_grid_calibration 换算）：
#   0..8   -> 任务格 31/32/33/40/41/42/49/50/51
#   10..13 -> 检测点格 14/44/68/38
#   15     -> 终点格 9
# 注意：登记的是"GOALS 下标 -> 格号"，换算只做平移/旋转，不重新取格心，
# 所以 GOALS 里 9 号格那 5cm/5cm 的偏移在现场标定后依然保留。
# 中转点、备用点是现场通道/墙边的实测 map 坐标，不参与换算。
GRID_CELLS = {
    0: 31, 1: 32, 2: 33, 3: 40, 4: 41, 5: 42, 6: 49, 7: 50, 8: 51,
    10: 14, 11: 44, 12: 68, 13: 38, 15: 9,
}

# 模板 1 的右侧路线候选。格号和车头角度均使用赛场坐标。
# 第 15 格是离开第 14 格的东向出口，后两点须按现场代价图验证。
TEMPLATE1_EAST_VIA = [(15, 90.0), (24, 0.0), (35, 0.0)]
TEMPLATE1_MAX_WEST_DRIFT = 0.08

# ==================== 短距离脱困（卡滞） ====================
# 触发判据（三条同时满足）：
#   1) 最近 STUCK_WINDOW 秒内收到 >= STUCK_MIN_PLANS 次新全局路径
#      （planner_frequency=2Hz 时 8s 最多 16 次，卡住时几乎每次重规划都发一条）；
#   2) 相对"上次明显位移/明显转向"的平移 < STUCK_MAX_MOVE 且朝向变化 < STUCK_MAX_TURN；
#   3) 距目标仍 > STUCK_FINAL_MARGIN，排除最后一段原地对朝向（那段车不动是正常的）。
#
# 4s/6 次是误杀源头：从起点起步先原地转向 4s，planner 2Hz 正好发 8 条路径，
# 平移始终 0，旧判据只看 (x, y) 不看 yaw，于是"正常起步转向"被判成卡滞并
# 立刻取消目标，车就再也不动了。现在把朝向变化也算作"有动作"（见
# _wait_goal_outcome 里的 turned），窗口 8s -> 6s -> 5s。
#
# 注意 STUCK_MIN_PLANS 实际上已经不起筛选作用：现场日志出现过
# "8.0s 内 64 次新路径"，而 plan_times 是 deque(maxlen=64)，
# 说明 /move_base/NavfnROS/plan 实际发布频率约 8Hz（planner_frequency 写的是
# 2.0，但 make_plan 服务调用也会 publish 同一条话题），6s 窗口内条目必然
# 远超 12。真正的闸门是"STUCK_WINDOW 内平移 < STUCK_MAX_MOVE 且转向
# < STUCK_MAX_TURN"，条数只作为"规划器仍在工作"的健全性检查。
# 所以调小 STUCK_MIN_PLANS 没有任何加速效果，别再改它。
STUCK_WINDOW = 5.0
STUCK_MIN_PLANS = 12
STUCK_MAX_MOVE = 0.05
# 原地转向超过该角度视为"在动"，重置卡滞基准（deg）
STUCK_MAX_TURN = 8.0
STUCK_FINAL_MARGIN = 0.35

# 脱困候选：以实际停车位为基准，前/后/左/右各三档。
# 必须明显大于 dwa 的 xy_goal_tolerance(0.20)，否则发 0.22m 的脱困目标时
# DWA 认为"已在容差内"直接 SUCCEEDED，车只挪 2cm，_execute_escape 核对
# moved >= ESCAPE_MIN_MOVE(0.10) 必然失败 —— 脱困 100% 失败并中止本段。
# 取 0.35/0.45/0.60/0.80：0.35 是"刚出膨胀带"的最小值，0.60 用于退过一次
# inflation_radius(0.22)+车长(0.38) 的整块贴边区；0.80 只在"前后被夹住、
# 必须一次退过一个挡板宽度"时才会胜出（余隙降序排序，近的候选排在前面）。
# 加了第三档只在 ESCAPE_STALL_ABORT 提前掐断的前提下才是"加速"：
# 每个废候选最多 4s，12 个候选全废也只要 ~48s；不做提前掐断时
# 12 个候选各等满 ESCAPE_TIMEOUT 反而会把单段拖到 2 分钟以上。
ESCAPE_DISTANCES = (0.35, 0.45, 0.60, 0.80)
# 执行判据：TF 核对到的实际位移 >= 该值才算"脱困成功"（约等于 xy_goal_tolerance
# 0.20 的一半——20cm 容差内短目标返回 SUCCEEDED 可能只走了几厘米）
ESCAPE_MIN_MOVE = 0.10
# 单个候选的执行上限：到点/到位/超时任一命中即取消，避免冲过头
ESCAPE_TIMEOUT = 12.0
# 停滞提前掐断：单个候选执行 ESCAPE_STALL_ABORT 秒后位移仍 < ESCAPE_STALL_MOVE，
# 就判定"move_base 根本推不动"，立刻取消、不再等满 ESCAPE_TIMEOUT。
# 依据：现场日志里 5 个候选各耗 12s、TF 位移全是 0.00m —— 冤枉的 60s 全在
# 等"不会发生的事"。有这一条，12s -> 4s，单段最多省 40s。
ESCAPE_STALL_ABORT = 4.0
ESCAPE_STALL_MOVE = 0.02
# 连续这么多个候选位移不足就直接放弃 move_base 候选、转激光脱困。
# 连续 0.00m 说明 DWA 压根产不出合法轨迹，再试剩下 10 个也是同一结果。
ESCAPE_MAX_FAIL = 2
# 候选的路径长度上限系数：L > 3*直线 + 0.20 视为"明显绕远"直接排除。
# 2.0 -> 3.0：现场被排除的候选正是"直线 0.45m 但要走 1.06m 绕开挡板"，
# 这种"绕一圈出去"恰恰是被困时需要的，不应判死。0.10 -> 0.20 同步放宽。
ESCAPE_DETOUR_RATIO = 3.0
ESCAPE_DETOUR_SLACK = 0.20
# ==================== 终点强制到达（兜底） ====================
# 两次 goto_via(15) 都失败后启用：每轮"激光脱困 → 清图 → 短超时重发"。
# 单轮超时 15s 是关键——默认 _goal_timeout(50s) 在已知到不了的点上纯属白等，
# 3 分钟总限时下最多只等得起 3 轮。
FORCE_ENDPOINT_ROUNDS = 3
FORCE_ENDPOINT_ROUND_TIMEOUT = 15.0
# 终点段兜底总预算：超过就认输，避免把最后的播报/停车时间也吃掉。
FORCE_ENDPOINT_BUDGET = 60.0
# 算作"到达终点"的半径，必须与 goto_via(15, arrive_dist=0.18) 一致；
# 不要为了"看起来成功"放大它——放大会把车停在 9 号格框外还报到达。
FORCE_ENDPOINT_ARRIVE = 0.18

# 试规划判 blocked 时仍让 move_base 试一次的超时上限。
# 试规划（NavfnROS/make_plan）只用来"提前判掉必死"，但起点本身贴在
# 膨胀区、或目标格压边但局部规划能绕过去时它也会报无解；直接 return False
# 会让车纹丝不动。给一次机会，但不能白等满 goal_timeout(35s)。
BLOCKED_TRY_TIMEOUT = 15.0

# ==================== 激光保护的开环短距脱困 ====================
# 使用场景：车心擦进内切区（发布值 99）或势场回溯失败时，全局规划器会
# 持续报 "Failed to get a plan from potential..."，一条路径都出不来。这时
# 把脱困目标再交给 move_base 毫无意义（现场：每次等满 8.2s 后 PREEMPTED）。
# 唯一出路是自己用极低速 + 每 50ms 查激光急停，把车挪出禁区，再清图交回去。
#
# 速度取 0.10/0.08，比 DWA 的 max_vel_x(0.15) 更低；位移 0.10m 足够把车心
# 从 253 边界拉出来（栅格 0.02m，往内 5 格）。全程不与 move_base 抢控制，
# 调用前必须已 cancel_goal + stop_base。
LASER_ESCAPE_V = 0.10           # 直行/后退速度 m/s
LASER_ESCAPE_VY = 0.08          # 横移速度 m/s（麦轮）
LASER_ESCAPE_DIST = 0.10        # 目标位移 m
LASER_ESCAPE_TIMEOUT = 3.0      # 单次上限 s
LASER_STOP_FRONT = 0.30         # 直行/后退的急停距离
LASER_STOP_SIDE = 0.22          # 横移的急停距离（车半宽 0.15，留 7cm 余量）
# 方向优先级：前 → 后 → 右 → 左。后方用 LASER_FRONT_MIN(0.45) 这个更严的门槛，
# 因为后退是"沿来路退出"，必须确认后面确实空；横移门槛低一些，但排在后退之后，
# 避免车头顶墙时靠左右横移来回摇摆（见 _laser_escape 的说明）。
LASER_FRONT_MIN = 0.45         # 允许直行/后退的最低前后余隙
LASER_SIDE_MIN = 0.32          # 允许横移的最低侧向余隙
# 车体轮廓（实测 footprint 0.35x0.30 + padding 0.015）：用于候选点的代价采样。
# 必须与 costmap_common_params.yaml 的 footprint/footprint_padding 同步：
#   半长 0.175 + 0.015 = 0.19   半宽 0.15 + 0.015 = 0.165
# padding 0.01 -> 0.015 是为了补回撞板余量（有效车宽 0.33m，0.39m 通道仍通）。
FOOTPRINT_HALF_LEN = 0.19
FOOTPRINT_HALF_WID = 0.165

# ==================== 检测点兜底（"绝不轻易放弃"） ====================
# 赛制是"触碰围挡即终止"，所以兜底一律走 move_base（受 DWA/代价地图约束），
# 绝不用开环 cmd_vel 硬推；宁可停远几十厘米拍照，也不要撞。
#
# 第 2 级：中心点仍到不了时，沿墙面（相机朝向的切向）左右各偏 0.30m 再试。
DETECT_BACKUP_OFFSET = 0.30
# 第 3 级：距检测点中心 < 0.60m 就不再强求到点，原地慢转对准后直接拍照
# （50cm 外相机照样能认墙上 20cm 高的线索牌）。
DETECT_CLOSE_RANGE = 0.60
# 重试/备用点的单次超时上限：防止单个检测点把 3 分钟总时限拖爆。
DETECT_RETRY_TIMEOUT = 28.0
# 单个检测点的总预算：中心点(35s) + 清图/慢挪 + 拍照(约10s) 大约 55s。
# 超预算就不再试备点，直接走"够近就拍"那一级——4 个检测点若各拖满
# 28s×3 次，光检测点就要 5 分钟以上，终点分根本来不及拿。
DETECT_BUDGET = 55.0
# 失败后"朝空旷侧慢挪"的候选距离：由 _execute_escape 执行，位移 >=
# ESCAPE_MIN_MOVE(0.10m) 即取消，所以实际只挪 8~13cm。
# 必须 > xy_goal_tolerance(0.20) + ESCAPE_MIN_MOVE(0.10)，否则 DWA 会认为
# 0.25m 的短目标"已在容差内"而立刻 SUCCEEDED，车原地不动就被判失败。
DETECT_NUDGE_DIST = 0.35
# 原地对准的最大耗时（闭环，收敛即退）。
DETECT_ALIGN_TIMEOUT = 8.0
# 代价地图分级。
# 重要：costmap_2d 的 Costmap2DPublisher 在发布 nav_msgs/OccupancyGrid 前会查
# cost_translation_table_ 做一次有损映射（melodic-devel/costmap_2d_publisher.cpp）：
#   0                    -> 0        自由
#   1 ~ 252（膨胀/中间代价）-> 1 ~ 98   线性压缩：1 + 97*(i-1)/251
#   253 INSCRIBED        -> 99       内切禁行（车身放不下）
#   254 LETHAL           -> 100      真实障碍
#   255 NO_INFORMATION   -> -1       未知
# 所以订阅 "/move_base/global_costmap/costmap" 拿到的 data 里**永远不会有
# -3/-2/253/254**，只有 99 / 100 / -1。旧代码只匹配 -3/-2，于是 99(内切) 和
# 100(真实障碍) 全被判成 'ok'：_obstacle_clearance 永远找不到障碍、恒返回
# 0.50m，慢挪/备选点会被选进实心墙里，车发完目标就卡死。
# 保留 -3/-2/253/254 只为兼容非标准发布者（如自己写的 costmap 桥）。
COST_INSCRIBED = (99, -3, 253)
COST_LETHAL = (100, -2, 254)
COST_UNKNOWN = (-1, 255)
# 膨胀代价达到该值仅作为"余隙偏小"的提示，不参与拒绝。
# 发布值 1~98 对应内部 1~252，90 约等于内部 232（离障碍约 1 格），只用于日志。
COST_HIGH = 90

_COST_TEXT = {
    'inscribed': '压内切禁行区（车身放不下）',
    'lethal': '扫到真实障碍',
    'unknown': '经过未知格',
    'off_map': '越出代价地图',
}

# ==================== 中转点（分段绕行） ====================
# 用途：把"大角度起步 + 长距离绕行"拆成几段短距离直行，避免 DWA 在窄处
#       找不到可行起步轨迹、move_base 反复原地旋转恢复。
#
# 键 = 目标点在 GOALS 里的下标；值 = 先依次到达的中转点 [x, y, yaw(度)]，
#       最后再走目标点本身。不在表里的目标点仍然直连。
#
# 下表针对 goals[10] 检测点1(0.4,1.6) -> goals[11] 检测点2(1.6,2.8)：
#   * 起点朝 180°（贴 -X 墙拍线索牌），两点直连方向 45°（1.70m），在
#     (1.06, 2.26) 被中央挡板挡住（route_check.py 实测最小余隙 0.000m）；
#   * 首段先向南退半步（0.30, 1.30）：0.32m，行进方向约 -108°，相对车头
#     只需转 72°，比直接朝 45° 起步（转 135°）温和得多；
#   * 第一点朝向取 -45°，与下一段 (0.30,1.30)->(0.76,0.84) 的方向一致，
#     让车在该点就对准下一段，避免"到点后再原地转 45°"；
#   * 第二点保留 0°，接后面向东的路线；
#   * 之后沿南侧通道东行、再北上东侧通道，五段中转均为 0.3~1.6m 的短直行，
#     末段 (2.38,2.70)->(1.6,2.8) 0.79m，绕过挡板北端后向西收进 44 号格心。
#
# 用含 padding 的外接圆 0.252m 逐段复核（route_check.py --pos 每段一次）：
#   0.4,1.6   -> 0.30,1.30   余隙 0.597m  OK
#   0.30,1.30 -> 0.76,0.84   余隙 0.297m  OK
#   0.76,0.84 -> 2.24,0.84   余隙 0.260m  贴边（仅多 8mm）
#   2.24,0.84 -> 2.38,1.12   余隙 0.242m  ← 低于 0.252m，这一段仍要改
#   2.38,1.12 -> 2.38,2.70   余隙 0.280m  OK
#   2.38,2.70 -> 1.6,2.8     余隙 0.300m  OK
# padding 0.01 -> 0.015 后外接圆 0.245 -> 0.252，上面每段余量都少了 7mm。
# 南侧通道净宽约 0.52m，2×0.252=0.504m —— 只剩 1.6cm 富余，比 0.245 时更紧：
# padding 再加到 0.03 就会整条走不通（2×0.277=0.554 > 0.52）。
# 段 3 还差 10mm，建议改成两段折线或改走北侧；先用命令复核再上车：
#   python3 src/robot_slam/scripts/route_check.py --pos 2.24,0.84 --pos 2.38,1.12
#
# 复核命令（两份地图都查一遍，半径按含 padding 的外接圆）：
#   python3 src/robot_slam/scripts/route_check.py --from 10 --to 11 --emit
#   python3 src/robot_slam/scripts/route_check.py --from 10 --to 11 \
#           --map src/robot_slam/maps/my_map2.yaml
#
# 注意：这条绕行是为 my_map.yaml（中央挡板还在）准备的。用 my_map2.yaml 时
# 挡板已从图上擦除，10->11 直连只有 1.70m、最小余隙 0.660m，绕行是多余的。
# 程序会自动判断：见下方 TRANSIT_GATE，地图上检测不到挡板就直接直连。
# 需要强制开关时：python3 LZR_run.py _enable_transit:=false（或 true）
TRANSIT = {
    11: [
        [0.30, 1.30, -45.0],    # 起步点：先向南半步，提前对准下一段
        [0.76, 0.84, 0.0],      # 绕过中央挡板南端
        [2.24, 0.84, 0.0],      # 沿南侧通道东行
        [2.38, 1.12, 90.0],     # 拐进东侧通道
        [2.38, 2.70, 90.0],     # 东通道北口，留出右转余量
    ],
}

# 绕行前提判定（两条互补，任一命中就走中转）：
#   1) TRANSIT_CORRIDOR：从"当前定位（无位姿时退回 GOALS[起点]）"到目标的连线，
#      遍历线上所有相交栅格（Amanatides-Woo 体素遍历，不按步长跳格），并按
#      车体半宽 + footprint_padding(0.15+0.015) 做 ±0.165m 带宽检查。任何一格被占用、
#      或出现未知格/出图，都按"直连不可用"处理；
#   2) TRANSIT_GATE：显式采样点，补走廊判据可能漏掉的薄板端头/底座。
#
# 关键前提是"挡板必须在静态地图上"。my_map2.yaml 把挡板擦掉了，此时两条判据
# 都为空——现场挡板还在就必须改用补写过挡板的底图：
#   python3 src/robot_slam/scripts/map_region_tool.py --map .../my_map2.yaml \
#           --mark --x0 X0 --y0 Y0 --x1 X1 --y1 Y1
#   -> 生成 my_map2_with_barriers.yaml，再把它写进 config/local.env 的 MAP_NAME
# 否则全局规划只会靠局部代价地图的实时激光，撞点永远慢半拍。
TRANSIT_CORRIDOR = {
    11: (10, 11),    # 检测点4 -> 检测点3 的直连走廊
}

# 走廊带宽半宽：车体半宽 0.15 + footprint_padding 0.015 = 0.165m。
# 改 footprint 或 footprint_padding 时必须同步这里（与 costmap 的 footprint一致）。
CORRIDOR_HALF_WIDTH = 0.165
# 位姿新鲜度：TF 链/AMCL 都超过该秒数就认为"无法确认位姿"，
# 不再拿旧位姿（或预设起点）当直连依据
CORRIDOR_POSE_MAX_AGE = 2.0

# 超时后的"还要多久"估算用速度：max_vel_x 提到 0.15 后轮速反馈约 0.10~0.12 m/s，
# 取 0.105 做保守估计，只用于打印建议值，不参与任何控制。
TIMEOUT_ETA_SPEED = 0.105

# 到点容差的回退值（参数服务器读不到时使用），与 dwa_local_planner_params.yaml 一致
DEFAULT_XY_TOL = 0.20
# 0.22 -> 0.25：与 dwa_local_planner_params.yaml 的 yaw_goal_tolerance 同步。
# 两端不一致时，DWA 已按 0.25 停下、客户端仍按 0.22 等，会把"其实到了"误判成
# 朝向没到而继续磨蹭，最后吃满 goal_timeout。
DEFAULT_YAW_TOL = 0.25

TRANSIT_GATE = {
    11: [(0.95, 2.28), (1.20, 2.30), (1.50, 2.30)],
}


class NavigationDemo(object):
    def __init__(self):
        self.set_pose_pub = rospy.Publisher(
            '/initialpose', PoseWithCovarianceStamped, queue_size=5)
        self.arrive_pub = rospy.Publisher('/voicewords', String, queue_size=10)
        self.pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)

        # 单段导航超时。默认 35s 是"够转弯+减速+对准"的经验值；
        # 长直段（如 10->11 约 2.16m、实测轮速 0.07m/s ≈ 31s 纯直行）要加时，
        # 用 config/local.env 的 MISSION_ARGS 或命令行覆盖，不必改代码：
        #   python3 LZR_run.py _goal_timeout:=50.0
        self.goal_timeout = rospy.get_param('~goal_timeout', 35.0)
        # 中转点绕行：见 TRANSIT 表。关闭后所有目标点恢复直连。
        self.enable_transit = rospy.get_param('~enable_transit', True)
        # 每个中转点单独计时，短段不需要 35s
        self.transit_timeout = rospy.get_param('~transit_timeout', 25.0)

        # 起步段：起点余隙不足时先沿车头直行一小段。
        # 默认 0 = 关闭：现场出现过"任务在发第一个检测点之前就被余隙检查拦住"，
        # 结果整轮任务没开始。需要时显式打开：
        #   python3 LZR_run.py _start_kick:=0.6   （或写进 local.env 的 MISSION_ARGS）
        # 打开后会沿车头找 0.35~0.80m 的空点先走一步；找不到则本轮不发第一个检测点。
        self.start_kick = rospy.get_param('~start_kick', 0.0)
        # 能否原地转向的判据半径：必须与 footprint + footprint_padding 一致。
        # 实测 0.35x0.30 加 0.015 padding 后 = hypot(0.19, 0.165) = 0.252m；
        # 写大了（0.277/0.291）会把本来能转的起点判成"转不出去"，
        # 写小了（0.234/0.245）会漏报"余隙不够、一转就蹭"。
        self.min_turn_clearance = rospy.get_param('~min_turn_clearance', 0.252)
        self.start_waypoint = rospy.get_param('~start_waypoint', '')

        # 格网标定：GOALS 里的任务点/检测点写的是"以 1 号格中心为 (0,0)、
        # 1->10 为 +X、1->2 为 +Y"的赛场理想坐标。场地在 ROS map 里的实际
        # 位置/朝向要用现场量出的两个量确定，量到后直接命令行覆盖，不必改代码：
        #   _grid_origin:="0.42,1.58"   # 1 号格中心在 map 里的 (x, y)
        #   _grid_heading:=180           # 1->10 方向在 map 里的朝向(度)
        # 不填则按理想坐标直接用（= 假定 map 与赛场格网重合）。
        self.grid_origin = rospy.get_param('~grid_origin', '')
        self.grid_heading = float(rospy.get_param('~grid_heading', 0.0))
        self.grid_transform = None
        self.template1_east_route = rospy.get_param('~template1_east_route', False)
        # 东向路线的中间格（格号:到达朝向），默认见 TEMPLATE1_EAST_VIA。
        # 现场若 35 号格被挡板占住，直接换格号即可，不必改源码：
        #   _template1_via:="15:90,24:0,36:90"
        self.template1_via = rospy.get_param('~template1_via', '')
        # 用实测 map 坐标指定入口/通过/转弯点（优先于 _template1_via），格式：
        #   _template1_route:="0.40,2.00,90; 0.62,2.62,90; 1.25,2.78,90"
        # 每点 x,y,yaw(度)，分号分隔，不参与格网换算。适合"入口外摆正 →
        # 沿板平行低速通过 → 板端外再转弯"而格心落点不合适的情况。
        self.template1_route = rospy.get_param('~template1_route', '')

        # 检测点后退：检测点取格心距墙约 0.4m，若相机视野不够或该点被挡板
        # 压住，可沿"相机观察方向的反方向"整体后退这一段距离。
        # 0.0 -> 0.20：4 个检测点统一后退 20cm（地图实测余隙 0.50~0.72m ->
        # 0.70~0.92m），给相机拍摄 20cm 高线索牌留出对焦距离，也把车从
        # "贴墙 0.5m、DWA 在膨胀边上来回试"的位置挪开。
        # 代价：检测点整体离墙远 20cm，若某面墙上的牌子偏小/偏低导致识别失败，
        # 停用方式是把本默认值改回 0.0，或命令行 _detect_backoff:=0.0。
        self.detect_backoff = float(rospy.get_param('~detect_backoff', 0.20))

        # 起点位姿与静态地图：判断"能不能原地转向"，并自动生成起步点
        self.pose = None          # 最近一次 /amcl_pose: (x, y, yaw_rad)
        self.pose_time = None     # 收到该位姿的本机时刻
        self.pose_stamp = None    # 该位姿的 header.stamp
        self.grid = None
        # 到点核对用实时 TF（比缓存位姿准，还能给出新鲜度）
        self.tf = TfBuffer()
        self.xy_tol = None        # 实车生效容差，每次诊断时重新读（支持动态调参）
        self.yaw_tol = None
        self._tol_key = None      # 只在容差值变化时打日志，避免刷屏
        rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped,
                         self._pose_cb, queue_size=1)
        rospy.Subscriber('/map', OccupancyGrid, self._map_cb, queue_size=1)

        # 实车全局代价地图：判"能不能到"只能用这张图。静态 /map 里没有临时挡板，
        # 拿它判直连会得出"畅通"，然后 move_base 在约 15s 后报
        # Failed to find a valid plan（本轮 goals[11]/[13]/40/终点 都是这个）。
        self.gcost = None
        rospy.Subscriber('/move_base/global_costmap/costmap', OccupancyGrid,
                         self._gcost_cb, queue_size=1)

        # 新全局路径时间戳：卡滞判据靠它区分"规划器在反复重算"与"车在正常走"。
        # 名字由 base_global_planner 决定：navfn/NavfnROS -> /move_base/NavfnROS/plan，
        # global_planner/GlobalPlanner -> /move_base/GlobalPlanner/plan。
        self.plan_times = deque(maxlen=64)
        # 最近若干条全局路径是否为空。规划器算不出路时仍会 publish 一个
        # poses 为空的 Path，卡滞判据照样计入"有重算"，但此时把脱困目标再交给
        # move_base 只会白等（现场就是 8.2s × 多个候选的空转），要直接转激光脱困。
        self.plan_empty = deque(maxlen=8)
        # 两个 planner 的 plan 话题都订阅：当前配置是 navfn/NavfnROS
        # （/move_base/NavfnROS/plan），换成 global_planner 时自动走另一条。
        # 同一时刻只有一条在真正发布，不会重复计数。
        for plan_topic in ('/move_base/NavfnROS/plan',
                           '/move_base/GlobalPlanner/plan'):
            rospy.Subscriber(plan_topic, Path, self._plan_cb, queue_size=5)

        # 激光：脱困兜底要在 move_base 完全算不出路时自己低速挪出来，
        # 全靠这一帧数据做急停保护。与代价地图用的 /scan_filtered 同一话题。
        self.scan_lock = threading.Lock()
        self.scan_front = None      # 车头 ±30° 最近距离
        self.scan_left = None       # 左侧 60~120°
        self.scan_right = None      # 右侧 -60~-120°
        self.scan_back = None       # 车尾 ±30°
        self.scan_time = 0.0
        rospy.Subscriber('/scan_filtered', LaserScan, self._scan_cb, queue_size=1)

        self.move_base = actionlib.SimpleActionClient('move_base', MoveBaseAction)
        if not self.move_base.wait_for_server(rospy.Duration(60)):
            rospy.logerr('move_base 在 60s 内未就绪，导航功能不可用')

        # 主动清图服务：每个检测点出发前、以及失败重试前调一次。
        # 上一检测点静止拍照期间 accumulate 的残影（挡板进出激光视野留下的
        # 旧标记）会一直挂在局部代价地图上，等到 move_base 自己触发
        # clear_costmap_recovery 时已经白等了十几秒。
        self.clear_costmaps_client = None
        try:
            rospy.wait_for_service('/move_base/clear_costmaps', timeout=5.0)
            self.clear_costmaps_client = rospy.ServiceProxy(
                '/move_base/clear_costmaps', Empty)
            rospy.loginfo('清图服务 /move_base/clear_costmaps 已连接')
        except rospy.ROSException:
            rospy.logwarn('清图服务 5s 内不可用：检测点出发前无法主动清残影，'
                          '只依赖 move_base 自己的清障恢复行为')

        # 全局规划器的试规划服务：请求一次就用"当前全局代价地图"算一条路，
        # plan.poses 为空说明这张图上无解，可以在发目标前就判掉，
        # 不必等 move_base 自己失败（15s）或多等 _goal_timeout（加时也无效）。
        # 按优先级探测：当前 base_global_planner 是 navfn/NavfnROS，
        # 规划器自己的服务名是 /move_base/NavfnROS/make_plan；换回
        # global_planner 时会落到最后一个候选，不必再改代码。
        self.plan_client = None
        self.plan_service = None
        for name in ('/move_base/NavfnROS/make_plan',
                     '/move_base/make_plan',
                     '/move_base/GlobalPlanner/make_plan'):
            try:
                rospy.wait_for_service(name, timeout=3.0)
            except rospy.ROSException:
                continue
            self.plan_client = rospy.ServiceProxy(name, GetPlan)
            self.plan_service = name
            rospy.loginfo('全局规划服务 %s 已连接', name)
            break
        if self.plan_client is None:
            rospy.logwarn('全局规划服务 9s 内都不可用：goto_via 回退到静态 /map 判据，'
                          '此时代价地图里的临时挡板仍然看不见')

        rospy.loginfo('等待视觉检测服务 /fruit_detection 可用...')
        rospy.wait_for_service('/fruit_detection', timeout=20)
        self.fruit_detection_service = rospy.ServiceProxy('/fruit_detection', Trigger)
        rospy.loginfo('视觉检测服务连接成功')

        rospy.loginfo('等待 TTS 服务 /tts_service 可用...')
        rospy.wait_for_service('tts_service', timeout=20)
        self.tts_service = rospy.ServiceProxy('tts_service', StringService)
        rospy.loginfo('TTS 服务连接成功')

        # 按现场标定把 GOALS 从"赛场理想坐标"换算到 ROS map 坐标
        self._apply_grid_calibration()
        self._apply_detect_backoff()

        # 任务状态
        self.task_numbers = []
        self.clue = 1
        self._running = False

    # ------------------- 格网标定 -------------------
    def _apply_grid_calibration(self):
        """把 GOALS 里按格号写的点从赛场理想坐标换算到 map 坐标。

        映射：x_map = ox + X*cosθ - Y*sinθ
              y_map = oy + X*sinθ + Y*cosθ
              yaw_map = yaw_grid + θ
        其中 (ox, oy) 是 1 号格中心在 map 里的位置，θ 是"1->10"方向在 map
        里的朝向。θ 与平移都不填时不做换算（等价于 map 与格网重合）。

        只换算 GRID_CELLS 里登记的格网格点（9 个任务点 + 4 个检测点 + 终点格 9）；
        中转点、备用点是现场通道/墙边的实测 map 坐标，不参与换算。
        """
        if not self.grid_origin:
            rospy.loginfo('[Grid] 未提供 _grid_origin/_grid_heading，GOALS 按理想坐标'
                          '（1 号格中心=(0,0)、1->10 为 +X）直接使用；'
                          '若实车 map 与赛场格网有平移/旋转，先用 '
                          'goal_accuracy.py 量出 1 号格中心与 1->10 方向再传参')
            return

        try:
            ox, oy = [float(v) for v in self.grid_origin.split(',')]
        except ValueError:
            rospy.logerr('[Grid] _grid_origin 格式应为 "x,y"，收到 %r；'
                         '本次不换算，按理想坐标执行', self.grid_origin)
            return

        theta = radians(self.grid_heading)
        c, s = cos(theta), sin(theta)
        self.grid_transform = (ox, oy, c, s)
        for index in GRID_CELLS:
            GOALS[index][:] = self._grid_to_map(*GOALS[index])
        rospy.loginfo('[Grid] 已按 1 号格中心 (%.2f, %.2f)、1->10 朝向 %.0f° 换算 %d 个'
                      '格网点；任务点 31 -> (%.2f, %.2f)，检测点 1(格14) -> (%.2f, %.2f)',
                      ox, oy, self.grid_heading, len(GRID_CELLS),
                      GOALS[0][0], GOALS[0][1], GOALS[10][0], GOALS[10][1])
        if TRANSIT:
            rospy.logwarn('[Grid] TRANSIT 里的中转点是上一轮布局的实测 map 坐标，'
                          '不参与本次换算；格网平移/旋转后必须先复核这些入口，'
                          '否则中转链会指向错误位置')

    def _grid_to_map(self, x, y, yaw):
        ox, oy, c, s = self.grid_transform
        return [ox + x * c - y * s, oy + x * s + y * c,
                (yaw + self.grid_heading + 180.0) % 360.0 - 180.0]

    def _apply_detect_backoff(self):
        """检测点沿"相机观察方向的反方向"整体后退 detect_backoff 米。

        适合两种情况：终点格被临时挡板压住（全局代价地图上 cost >= 50），
        或退到 0.4m 外相机拍不全 20cm 高线索牌。yaw 不变，车仍正对同一面墙。
        """
        if self.detect_backoff <= 0.0:
            return
        for idx in POINTS:
            yaw = radians(GOALS[idx][2])
            GOALS[idx][0] -= self.detect_backoff * cos(yaw)
            GOALS[idx][1] -= self.detect_backoff * sin(yaw)
            rospy.loginfo('[Navi] 检测点 goals[%s] 沿观察方向后退 %.2fm → '
                          '(%.2f, %.2f, %.0f°)',
                          idx, self.detect_backoff,
                          GOALS[idx][0], GOALS[idx][1], GOALS[idx][2])

    # ------------------- TTS 播报 -------------------
    def tts_client(self, text):
        try:
            request = StringServiceRequest()
            request.data = text
            response = self.tts_service(request)
            rospy.loginfo('TTS 播报: %s | 响应: %s', text, response.result)
            return True
        except rospy.ServiceException as exc:
            rospy.logerr('TTS 服务调用失败: %s', exc)
            return False

    # ------------------- 视觉识别 -------------------
    def detect_clue(self):
        """调用视觉服务。返回线索字符串；失败返回 None。"""
        try:
            response = self.fruit_detection_service()
        except rospy.ServiceException as exc:
            rospy.logerr('视觉服务调用异常: %s', exc)
            return None

        if not response.success:
            # 采集失败 / 云端失败，消息里带原因
            rospy.logwarn('视觉服务未返回结果: %s', response.message)
            return None
        return response.message

    # ------------------- 速度控制 -------------------
    def stop_base(self, repeat=3):
        """连发多次零速，确保底盘不保留最后一条非零指令。"""
        msg = Twist()
        for _ in range(repeat):
            self.pub.publish(msg)
            rospy.sleep(0.02)

    def _drive_for(self, duration, vx=0.0, vy=0.0, wz=0.0):
        """按时长开环驱动，退出(含异常/中断)时必定归零。"""
        msg = Twist()
        msg.linear.x = vx
        msg.linear.y = vy
        msg.angular.z = wz
        start = rospy.get_time()
        try:
            while rospy.get_time() - start < duration and not rospy.is_shutdown():
                self.pub.publish(msg)
                rospy.sleep(0.05)
        finally:
            self.stop_base()

    # ------------------- 终点动作 -------------------
    def end(self):
        self._drive_for(1.2, vx=1.0)

    def end78(self):
        self._drive_for(0.5, vy=0.379)
        rospy.sleep(0.5)
        self._drive_for(2.0, vx=0.45)

    def end1827(self):
        self._drive_for(0.7, vy=-0.379)
        rospy.sleep(0.5)
        self._drive_for(1.2, vx=0.45)

    # ------------------- 初始位姿 -------------------
    def set_pose(self, p):
        x, y, th = p
        pose = PoseWithCovarianceStamped()
        pose.header.stamp = rospy.Time.now()
        pose.header.frame_id = 'map'
        pose.pose.pose.position.x = x
        pose.pose.pose.position.y = y
        q = yaw_to_quaternion(th / 180.0 * pi)
        pose.pose.pose.orientation.x = q[0]
        pose.pose.pose.orientation.y = q[1]
        pose.pose.pose.orientation.z = q[2]
        pose.pose.pose.orientation.w = q[3]
        self.set_pose_pub.publish(pose)
        return True

    # ------------------- 起点余隙与起步段 -------------------
    def _pose_cb(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        # 仅绕 z 轴的旋转，yaw = 2*atan2(qz, qw)
        self.pose = (p.x, p.y, 2.0 * atan2(q.z, q.w))
        self.pose_time = rospy.get_time()
        self.pose_stamp = msg.header.stamp

    def _map_cb(self, msg):
        info = msg.info
        self.grid = (np.array(msg.data, dtype=np.int8).reshape(
            info.height, info.width), info.resolution,
            info.origin.position.x, info.origin.position.y)

    def clearance(self, x, y, window=0.45):
        """到最近占用格的欧氏距离(米)；地图未就绪返回 None。

        点落在未知区(-1，房间外还没建图的区域)直接返回 0.0，避免把车引出去；
        窗口内没有占用格时返回 window（下界，足够判定"有余量"）。
        """
        if self.grid is None:
            return None
        arr, res, ox, oy = self.grid
        col = int((x - ox) / res)
        row = int((y - oy) / res)
        if not (0 <= row < arr.shape[0] and 0 <= col < arr.shape[1]):
            return None
        if arr[row, col] < 0:
            return 0.0
        win = max(1, int(window / res))
        r0, r1 = max(0, row - win), min(arr.shape[0], row + win + 1)
        c0, c1 = max(0, col - win), min(arr.shape[1], col + win + 1)
        occ = np.nonzero(arr[r0:r1, c0:c1] >= 50)
        if occ[0].size == 0:
            return float(window)
        dist = np.hypot(occ[0] + r0 - row, occ[1] + c0 - col) * res
        return float(dist.min())

    # ------------------- 全局代价地图试规划 -------------------
    def _plan_cb(self, msg):
        """记录每条新全局路径的时间，并记下它是否为空。

        规划器算不出路时仍会 publish 一个 poses 为空的 Path（global_planner
        publishPlan 无条件发布），所以时间戳照记，但空路径说明此刻把脱困
        目标再交给 move_base 只会白等。
        """
        self.plan_times.append(rospy.get_time())
        self.plan_empty.append(len(msg.poses) == 0)

    def _scan_cb(self, msg):
        """把激光按车头前/后/左/右四个扇区取最近距离，供开环脱困急停用。

        角度约定：LaserScan.angle_min + i*increment 是相对激光坐标系的方位角，
        laser_link 与 base_link 同向（安装后未做旋转），所以 0° 就是车头。
        无效值（inf/nan/超量程）一律丢弃。
        """
        inc = msg.angle_increment
        lo = msg.range_min if msg.range_min > 0.01 else 0.05
        hi = msg.range_max if msg.range_max > 0.1 else 10.0
        zones = {'front': [], 'left': [], 'right': [], 'back': []}
        ang = msg.angle_min
        for r in msg.ranges:
            if r == r and lo <= r <= hi:            # r == r 排除 nan
                d = degrees((ang + pi) % (2 * pi) - pi)
                if -30.0 <= d <= 30.0:
                    zones['front'].append(r)
                elif 60.0 <= d <= 120.0:
                    zones['left'].append(r)
                elif -120.0 <= d <= -60.0:
                    zones['right'].append(r)
                elif abs(d) >= 150.0:
                    zones['back'].append(r)
            ang += inc
        with self.scan_lock:
            for key, vals in zones.items():
                if vals:
                    setattr(self, 'scan_' + key, min(vals))
            self.scan_time = rospy.get_time()

    def _scan_snapshot(self, max_age=0.6):
        """返回 (front, left, right, back)；数据过期返回 None。"""
        with self.scan_lock:
            if rospy.get_time() - self.scan_time > max_age:
                return None
            return (self.scan_front, self.scan_left,
                    self.scan_right, self.scan_back)

    def _gcost_cb(self, msg):
        info = msg.info
        self.gcost = (np.array(msg.data, dtype=np.int16).reshape(
            info.height, info.width), info.resolution,
            info.origin.position.x, info.origin.position.y)

    def _gcost(self, x, y):
        """全局代价地图上该格的代价；未就绪/出图返回 None。

        发布值是 costmap 映射后的：0 自由，1~98 膨胀（越高越贴障），
        99 内切禁行，100 真实障碍，-1 未知。详见文件顶部 COST_* 注释。
        """
        if self.gcost is None:
            return None
        arr, res, ox, oy = self.gcost
        col = int((x - ox) / res)
        row = int((y - oy) / res)
        if not (0 <= row < arr.shape[0] and 0 <= col < arr.shape[1]):
            return None
        return int(arr[row, col])

    def _pose_stamped(self, x, y, yaw_deg):
        p = PoseStamped()
        p.header.frame_id = 'map'
        p.header.stamp = rospy.Time.now()
        p.pose.position.x = x
        p.pose.position.y = y
        q = yaw_to_quaternion(yaw_deg / 180.0 * pi)
        p.pose.orientation.x = q[0]
        p.pose.orientation.y = q[1]
        p.pose.orientation.z = q[2]
        p.pose.orientation.w = q[3]
        return p

    @log_calls('debug')                 # 高频（重试/脱困每段都会调），压到 DEBUG
    def _make_plan(self, start, goal, tolerance=0.45, east_axis=None):
        """用"当前全局代价地图"试规划一段，返回 (state, info)。

        注意 tolerance 的实际作用：nav_msgs/GetPlan 里虽然有这个字段，但
        global_planner 的 makePlanService 只调 3 参 makePlan，从不读 req.tolerance；
        而 4 参 makePlan 内部也没有任何容差搜索逻辑（melodic-devel/planner_core.cpp）。
        换句话说 global_planner 的 default_tolerance 参数同样不起作用，目标格
        一旦落在致命/内切格就是硬失败。这里仍按 yaml 传 0.45，一是换回 navfn
        时能生效，二是避免"传 0 就等于要求精确落点"的误解。
        真正的兜底在 _plan_mission_goal 的区域内换点，以及 goto_via 里
        blocked 也放行给 move_base 试一次。

        state = 'ok'          有解，info 形如 '128 点 / 3.42m'
                'blocked'     无解（plan.poses 为空），即 move_base 会说
                              Failed to find a valid plan 的那种情况
                'unavailable' 服务没接上/调用异常，调用方应回退静态判据
        """
        if self.plan_client is None:
            return 'unavailable', 'make_plan 服务不可用'
        try:
            resp = self.plan_client(self._pose_stamped(*start),
                                    self._pose_stamped(*goal),
                                    tolerance)
        except rospy.ServiceException as exc:
            return 'unavailable', '调用异常: %s' % exc
        poses = resp.plan.poses
        if not poses:
            return 'blocked', 'plan.poses 为空'
        if east_axis is not None:
            ex, ey = east_axis
            westward = max((start[0] - p.pose.position.x) * ex
                           + (start[1] - p.pose.position.y) * ey for p in poses)
            # 容许少量栅格与定位误差，挡住绕回旧西侧通道的路线。
            if westward > TEMPLATE1_MAX_WEST_DRIFT:
                return 'blocked', '东向出口预规划先向西绕 %.2fm' % westward
        length = sum(hypot(b.pose.position.x - a.pose.position.x,
                           b.pose.position.y - a.pose.position.y)
                     for a, b in zip(poses[:-1], poses[1:]))
        return 'ok', '%d 点 / %.2fm' % (len(poses), length)

    def _plan_mission_goal(self, index, start):
        """返回规划状态、说明、实际落点。只有线索检测点允许改选区域内的落点。"""
        center = GOALS[index]
        state, info = self._make_plan(start, center)
        if state != 'blocked' or index not in POINTS:
            return state, info, center

        # 5 cm 采样，包含四边和四角。从离中心最近的位置开始，保持相机朝向。
        offsets = sorted((i * i + j * j, i, j)
                         for i in range(-4, 5) for j in range(-4, 5) if i or j)
        step = DETECTION_HALF_WIDTH / 4
        for _, i, j in offsets:
            if rospy.is_shutdown():
                return 'blocked', '节点正在关闭，停止区域试规划', center
            dx, dy = i * step, j * step
            candidate = [center[0] + dx, center[1] + dy, center[2]]
            state, info = self._make_plan(start, candidate)
            if state == 'ok':
                rospy.loginfo('[检测区] goals[%d] 中心无解，选用 (%.3f, %.3f, %.1f°)，'
                              '相对中心 (%+.2f, %+.2f)m', index, *candidate, dx, dy)
                return state, info, candidate
            if state == 'unavailable':
                return 'blocked', '中心无解，区域试规划中断：' + info, center
        return 'blocked', '检测区内未找到有路径的采样点', center

    def _log_plan_block(self, index, start, target):
        """全局代价地图无解时打印可定位的证据：起点/中点/终点的代价。

        截图只能看出"挡板附近有代价区"，真正决定成败的是失败那一刻
        Global Costmap 上这三个点的值。判读要注意：发布出来的膨胀代价是
        1~98（内部 1~252 压缩而来），只是"离障碍多近的罚分"；只有
        99（内切禁行）/100（真实障碍）/-1（未知）才代表"这个格不能落脚"。
        别把 90 多的膨胀值当成压障 —— 贴板平行行驶时车壳本来就在这一档。
        """
        if start is None:
            rospy.logwarn('[Navi] goals[%s] 无可用位姿，无法打印代价分布', index)
            return
        mid = ((start[0] + target[0]) / 2.0, (start[1] + target[1]) / 2.0)
        for name, (x, y) in (('起点', start[:2]), ('中点', mid),
                             ('终点', target[:2])):
            cost = self._gcost(x, y)
            rospy.logwarn('[Navi] goals[%s] %s (%.2f, %.2f) 全局代价 %s',
                          index, name, x, y,
                          'n/a（未收到 costmap）' if cost is None else cost)
        goal_cost = self._gcost(target[0], target[1])
        goal_class = self._cost_class(goal_cost)
        if goal_class in ('lethal', 'inscribed'):
            rospy.logerr('[Navi] goals[%s] 终点落在%s（cost=%s）：坐标压到挡板/墙。'
                         '检测点用 _detect_backoff 或 ±0.20m 检测区换点，'
                         '任务点按实地格框重新标定（_grid_origin/_grid_heading）',
                         index, _COST_TEXT.get(goal_class, goal_class), goal_cost)
        elif goal_class == 'unknown':
            rospy.logwarn('[Navi] goals[%s] 终点在未知区（cost=%s）：检查底图覆盖 '
                          '与 allow_unknown', index, goal_cost)
        elif goal_class == 'off_map':
            rospy.logwarn('[Navi] goals[%s] 终点越出代价地图：核对坐标与底图原点',
                          index)
        elif goal_cost is not None and goal_cost >= COST_HIGH:
            rospy.logwarn('[Navi] goals[%s] 终点余隙偏小（膨胀代价 %d，仍可落脚）：'
                          'DWA 会贴障减速，贴板通过时这是正常值',
                          index, goal_cost)

    def _check_transit_chain(self, index, start, waypoints):
        """仅返回能连接到最终目标的中转前缀。"""
        current = start
        passed = []
        for i, wp in enumerate(waypoints):
            state, info = self._make_plan(current, wp)
            if state != 'ok':
                rospy.logwarn('[Navi] goals[%s] 中转第 %d/%d 段无解（%s：%s）：'
                              '(%.2f, %.2f) → (%s, %s, %.0f°)',
                              index, i + 1, len(waypoints), state, info,
                              current[0], current[1], wp[0], wp[1], wp[2])
                break
            rospy.loginfo('[Navi] goals[%s] 中转第 %d/%d 段可解：%s',
                          index, i + 1, len(waypoints), info)
            passed.append(wp)
            current = wp
        if not passed:
            return None
        state, info, _ = self._plan_mission_goal(index, current)
        if state == 'ok':
            rospy.loginfo('[Navi] goals[%s] 中转链末端到目标可解：%s', index, info)
        else:
            rospy.logwarn('[Navi] goals[%s] 最后一个已通中转点 (%.2f, %.2f) 到目标'
                          '仍无解（%s：%s），跳过这个中转前缀',
                          index, current[0], current[1], state, info)
            return None
        return passed

    def _cell_value(self, x, y):
        """静态地图上该点的原始值：-1 未知 / 0 空闲 / >=50 占用；地图外 None。"""
        if self.grid is None:
            return None
        arr, res, ox, oy = self.grid
        col = int((x - ox) / res)
        row = int((y - oy) / res)
        if not (0 <= row < arr.shape[0] and 0 <= col < arr.shape[1]):
            return None
        return int(arr[row, col])

    def _is_occupied(self, x, y):
        value = self._cell_value(x, y)
        return value is not None and value >= 50

    def _line_cells(self, x0, y0, x1, y1):
        """Amanatides-Woo 体素遍历：返回线段穿过的全部栅格 (row, col)。

        与"按固定步长采样"不同，它保证每一个与线段相交的栅格都被访问到，
        不会因为步长 0.05m 而跳过 0.02m 的薄挡板格。
        """
        arr, res, ox, oy = self.grid
        height, width = arr.shape
        gx0, gy0 = (x0 - ox) / res, (y0 - oy) / res
        gx1, gy1 = (x1 - ox) / res, (y1 - oy) / res
        col, row = int(floor(gx0)), int(floor(gy0))
        col_end, row_end = int(floor(gx1)), int(floor(gy1))
        dx, dy = gx1 - gx0, gy1 - gy0
        step_c = 1 if dx > 0 else -1
        step_r = 1 if dy > 0 else -1
        if abs(dx) < 1e-12:
            t_max_c = t_delta_c = float('inf')
        else:
            t_max_c = ((col + (1 if dx > 0 else 0)) - gx0) / dx
            t_delta_c = abs(1.0 / dx)
        if abs(dy) < 1e-12:
            t_max_r = t_delta_r = float('inf')
        else:
            t_max_r = ((row + (1 if dy > 0 else 0)) - gy0) / dy
            t_delta_r = abs(1.0 / dy)

        cells = [(row, col)]
        guard = 0
        limit = 4 * (abs(col_end - col) + abs(row_end - row)) + 64
        while (row != row_end or col != col_end) and guard < limit:
            guard += 1
            if abs(t_max_c - t_max_r) < 1e-12:
                # 正好穿过格角：两侧邻格都算，避免漏格
                row += step_r
                col += step_c
                t_max_c += t_delta_c
                t_max_r += t_delta_r
                cells.append((row - step_r, col))
                cells.append((row, col - step_c))
                cells.append((row, col))
            elif t_max_c < t_max_r:
                col += step_c
                t_max_c += t_delta_c
                cells.append((row, col))
            else:
                row += step_r
                t_max_r += t_delta_r
                cells.append((row, col))
            if not (0 <= row < height and 0 <= col < width):
                # 出了地图就不再沿方向继续（后面的格都是"出图"）
                break
        return cells

    def _corridor_check(self, source, target, half_width=None):
        """直连走廊体检：中心线 ±半宽共 5 条线，遍历各自穿过的所有栅格。

        返回 dict(cells, blocked, unknown, outside)：
          blocked : 被占用的格中心世界坐标（静态地图 >= 50）
          unknown : 未知格(-1) 个数
          outside : 出图格个数
        """
        half_width = CORRIDOR_HALF_WIDTH if half_width is None else half_width
        arr, res, ox, oy = self.grid
        height, width = arr.shape
        dx, dy = target[0] - source[0], target[1] - source[1]
        length = hypot(dx, dy)
        if length < 1e-6:
            return {'cells': 0, 'blocked': [], 'unknown': 0, 'outside': 0}
        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux                       # 左法线
        offsets = (-half_width, -0.5 * half_width, 0.0,
                   0.5 * half_width, half_width)
        seen = set()
        blocked = []
        unknown = 0
        outside = 0
        for off in offsets:
            sx, sy = source[0] + nx * off, source[1] + ny * off
            ex, ey = target[0] + nx * off, target[1] + ny * off
            for row, col in self._line_cells(sx, sy, ex, ey):
                key = (row, col)
                if key in seen:
                    continue
                seen.add(key)
                if not (0 <= row < height and 0 <= col < width):
                    outside += 1
                    continue
                value = int(arr[row, col])
                if value >= 50:
                    blocked.append((ox + (col + 0.5) * res,
                                    oy + (row + 0.5) * res))
                elif value < 0:
                    unknown += 1
        return {'cells': len(seen), 'blocked': blocked,
                'unknown': unknown, 'outside': outside}

    def _transit_needed(self, index):
        """当前底图上这段路是否真的被挡：被挡 → 绕行；畅通 → 直连。

        判据优先级：显式采样点（TRANSIT_GATE）→ 直连走廊采样
        （TRANSIT_CORRIDOR）。两者都没登记的路段保持原逻辑（照走中转）。
        """
        gate = TRANSIT_GATE.get(index)
        corridor = TRANSIT_CORRIDOR.get(index)
        if not gate and not corridor:
            return True
        if self.grid is None:
            rospy.logwarn('[Navi] 没有 /map，无法判断挡板是否在地图上，按原配置走中转')
            return True

        if gate:
            hits = [p for p in gate if self._is_occupied(*p)]
            if hits:
                rospy.loginfo('[Navi] 地图上检测到中央挡板 %d/%d 个判据格，'
                              'goals[%s] 保留中转绕行', len(hits), len(gate), index)
                return True

        if corridor:
            start, end = corridor
            if not (0 <= end < len(GOALS)):
                return True
            # 起点必须用"实际停车姿态"：上一段失败时车停在半路，拿 GOALS[start]
            # 算出来的"畅通"只代表计划起点，不代表车此刻能不能直着过去。
            pose, _age, src = self._current_pose(max_age=CORRIDOR_POSE_MAX_AGE)
            if pose is None:
                # 位姿确认不了就不判"畅通"：预设起点 GOALS[%d] 只代表计划位置，
                # 上一段失败后车常停在半路，拿它确认直连会把"没验证"当成"能过"。
                rospy.logwarn('[Navi] 无法确认当前位姿（%s）；直连走廊判据不可用，'
                              '按保守策略走中转，不用预设起点 GOALS[%d] 当直连依据。'
                              '先恢复定位/TF，再判断这段能否直连',
                              src, start)
                return True
            source = (pose[0], pose[1])
            origin = '当前位姿(%.2f, %.2f, %s)' % (pose[0], pose[1], src)
            target = (GOALS[end][0], GOALS[end][1])
            info = self._corridor_check(source, target)
            if info['blocked']:
                x, y = info['blocked'][0]
                rospy.loginfo('[Navi] 直连走廊(%s→goals[%s])被挡 %d/%d 格'
                              '（首个 (%.2f, %.2f)），保留中转绕行',
                              origin, index, len(info['blocked']), info['cells'],
                              x, y)
                return True
            if info['unknown'] or info['outside']:
                rospy.logwarn('[Navi] 直连走廊(%s→goals[%s])有 %d 个未知格 / '
                              '%d 格出图，无法确认畅通，按保守策略走中转',
                              origin, index, info['unknown'], info['outside'])
                return True
            rospy.loginfo('[Navi] 直连走廊(%s→goals[%s])畅通：%d 格、'
                          '带宽 ±%.2fm 内无占用',
                          origin, index, info['cells'], CORRIDOR_HALF_WIDTH)

        rospy.logwarn('[Navi] 判据格与直连走廊全空（当前底图无挡板），'
                      'goals[%s] 跳过 %d 个中转点、直连目标',
                      index, len(TRANSIT.get(index, [])))
        return False

    def _start_kick_point(self):
        """沿车头方向找一个 0.35~0.80m 的空旷点，先直行一小步。

        注意 ~start_kick 默认已是 0（关闭）：本函数只在显式打开时才做检查，
        关闭时直接返回 'enough'，任务照常发第一个检测点。

        起点余隙小于车体外接半径时（实测 (0.03, 0.03) 只有 0.180m < 0.252m），
        move_base 无法在原地转向：全局路径一开始就要拐弯，DWA 出不了可行轨迹，
        只能落到 rotate_recovery 整圈转。先给一个与车头同向的短目标，车不用
        转就能先离开停车位。

        返回 (起步点, 状态)：'kick' 给出起步点；'enough' 不需要起步段；
        'blocked' 余隙不足且车头方向找不到可行起步点，调用方应停止本轮任务。
        """
        if self.start_waypoint:
            values = [float(v) for v in
                      self.start_waypoint.replace(',', ' ').split()]
            if len(values) == 3:
                return values, 'kick'
            rospy.logwarn('~start_waypoint 应为 "x,y,yaw"，已忽略: %s',
                          self.start_waypoint)
            return None, 'enough'

        if self.start_kick <= 0:
            return None, 'enough'

        deadline = rospy.get_time() + 3.0
        while self.pose is None and rospy.get_time() < deadline:
            rospy.sleep(0.1)
        if self.pose is None:
            rospy.logwarn('[起步] 3s 内没收到 /amcl_pose，跳过起步段')
            return None, 'enough'

        x, y, yaw = self.pose
        cl = self.clearance(x, y)
        if cl is None:
            rospy.logwarn('[起步] 没有 /map，无法判断余隙，跳过起步段')
            return None, 'enough'
        if cl >= self.min_turn_clearance:
            rospy.loginfo('[起步] 起点 (%.2f, %.2f) 余隙 %.2fm >= %.2fm，'
                          '可以原地转向，不插起步点',
                          x, y, cl, self.min_turn_clearance)
            return None, 'enough'

        candidates = [d for d in (0.80, 0.65, 0.50, 0.35)
                      if d <= self.start_kick + 0.2]
        measured = []
        for dist in candidates:
            px = x + dist * cos(yaw)
            py = y + dist * sin(yaw)
            cl_new = self.clearance(px, py)
            measured.append('%+.2fm→%s' % (dist, 'n/a' if cl_new is None
                                           else '%.2fm' % cl_new))
            if cl_new is not None and cl_new >= self.min_turn_clearance:
                rospy.logwarn('[起步] 起点余隙 %.2fm 不足（< %.2fm），先沿车头 '
                              '%.2fm 走到 (%.2f, %.2f)，余隙 %.2fm，再转向',
                              cl, self.min_turn_clearance, dist, px, py, cl_new)
                return [px, py, degrees(yaw)], 'kick'
        rospy.logwarn('[起步] 车头 %.2f~%.2fm 内没有余隙 >= %.2fm 的位置'
                      '（各候选点实测 %s）；请人工挪车或重新定位后再启动任务',
                      min(candidates), max(candidates), self.min_turn_clearance,
                      ', '.join(measured))
        return None, 'blocked'

    def _run_start_kick(self):
        """任务开始前的起步段。

        返回状态字符串，供调用方区分"不用起步"和"起不来"：
          'enough'  —— 余隙足够（或无法判断/已关闭），照常发第一个检测点
          'kick'    —— 已按起步点尝试过；到达与否都不阻塞后续（失败只告警）
          'blocked' —— 余隙不足且车头方向找不到可用起步点：此时直接发第一个
                       检测点必然从原地大角度转向，应先人工挪车/重新定位
        """
        point, state = self._start_kick_point()
        if state != 'kick' or point is None:
            return state
        rospy.loginfo('[起步] 起步点: %s', point)
        if self.goto(point, timeout=self.transit_timeout,
                     param_name='_transit_timeout'):
            rospy.loginfo('[起步] 已离开停车位，继续前往第一个检测点')
            return 'kick'
        rospy.logwarn('[起步] 起步点未到达，仍尝试直接前往检测点')
        return 'kick'

    # ------------------- 导航回调 -------------------
    def _done_cb(self, status, result):
        # status: GoalStatus 常量；reason: move_base 给出的成败原因
        reason = self.move_base.get_goal_status_text()
        rospy.loginfo('[Navi] 导航结束 state=%s reason=%s', status, reason)
        if status == GoalStatus.SUCCEEDED:
            self.arrive_pub.publish('arrived to target point')
        else:
            rospy.logwarn('[Navi] 未成功到达（state=%s），不发布到达消息', status)

    def _active_cb(self):
        rospy.loginfo('[Navi] 导航已激活')

    def _feedback_cb(self, feedback):
        pass

    # ------------------- 失败定位 -------------------
    def _tolerances(self):
        """实车生效的到点容差，每次都重新读（支持 dynparam 现场改）。

        原来只在第一次读，动态把容差改回 0.01 后诊断日志仍报 0.06，
        会把"只差朝向"的失败误判成"位置也没到"。
        参数缺失时回退到与 dwa_local_planner_params.yaml 一致的默认值，
        并在日志里标明"用的是回退值"，避免把默认值当成实车值。
        """
        ns = '/move_base/DWAPlannerROS'
        notes = []
        xy = rospy.get_param(ns + '/xy_goal_tolerance', None)
        if xy is None:
            xy = DEFAULT_XY_TOL
            notes.append('位置用回退默认 %.2fm' % xy)
        yaw = rospy.get_param(ns + '/yaw_goal_tolerance', None)
        if yaw is None:
            yaw = DEFAULT_YAW_TOL
            notes.append('朝向用回退默认 %.3frad' % yaw)
        self.xy_tol = float(xy)
        self.yaw_tol = float(yaw)
        key = (round(self.xy_tol, 4), round(self.yaw_tol, 4), tuple(notes))
        if key != self._tol_key:
            self._tol_key = key
            rospy.loginfo('[Navi] 当前到点容差：位置 %.2fm，朝向 %.2f°（%.3f rad）%s',
                          self.xy_tol, degrees(self.yaw_tol), self.yaw_tol,
                          ('（%s）' % '；'.join(notes)) if notes else '')
        return self.xy_tol, self.yaw_tol

    def _current_pose(self, max_age=None):
        """返回 (位姿, 年龄s, 来源)；max_age 给定时过期即视为不可用。

        TF 是多段链（map→odom→base_link），/tf 里没有 map→base_link 的直接边，
        对单条边取 age() 恒为 None；这里的年龄取自 chain_age()（整条链最旧的
        动态段），静态边不计入。TF 过期时再试新鲜 AMCL 缓存；
        两者都不可用时返回 (None, None, 原因)，调用方不得据此判"畅通"。
        """
        tf_note = 'TF 不可用'
        if self.tf is not None:
            mat = self.tf.lookup('map', 'base_link', 0.1)
            if mat is not None:
                age = self.tf.chain_age('map', 'base_link')
                if age is None:
                    tf_note = 'TF 链无动态时间戳（无法确认新鲜度）'
                elif max_age is None or age <= max_age:
                    return ((mat[0, 3], mat[1, 3], degrees(yaw_of(mat))), age,
                            'map->base_link(链上最旧一段 %.2fs)' % age)
                else:
                    tf_note = 'TF 链最旧一段 %.1fs 已过期' % age

        amcl_note = 'AMCL 缓存不可用'
        if self.pose is not None:
            age = None if self.pose_time is None else rospy.get_time() - self.pose_time
            src = ('AMCL缓存(header.stamp=%.3f)' % self.pose_stamp.to_sec()
                   if self.pose_stamp is not None else 'AMCL缓存')
            if age is None:
                amcl_note = 'AMCL 缓存缺接收时刻'
            elif max_age is None or age <= max_age:
                return ((self.pose[0], self.pose[1], degrees(self.pose[2])), age,
                        '%s 年龄 %.2fs' % (src, age))
            else:
                amcl_note = 'AMCL 缓存 %.1fs 已过期' % age
        return None, None, '%s；%s' % (tf_note, amcl_note)

    def _pose_error(self, target):
        """返回 (到目标的位置偏差 m, 朝向偏差 °)；拿不到位姿时返回 (None, None)。"""
        pose, _age, _src = self._current_pose()
        if pose is None:
            return None, None
        x, y, yaw_deg = pose
        dxy = hypot(target[0] - x, target[1] - y)
        dyaw = (target[2] - yaw_deg + 180.0) % 360.0 - 180.0
        return dxy, abs(dyaw)

    def _log_goal_failure(self, target, why, reason=''):
        """失败时打印位姿偏差，区分"转不出去"和"只差朝向没收敛"。"""
        pose, age, src = self._current_pose()
        if pose is None:
            rospy.logwarn('[Navi] 失败段（%s）：拿不到 map->base_link，无法给出偏差', why)
            return
        dxy, dyaw = self._pose_error(target)
        xy_tol, yaw_tol = self._tolerances()
        cl = self.clearance(pose[0], pose[1])
        if dxy <= xy_tol and dyaw > degrees(yaw_tol):
            hint = '位置已在容差内、只差朝向没收敛'
        elif dxy <= xy_tol:
            hint = '位置和朝向都在容差内（SUCCEEDED 却报失败，多为 preempt）'
        else:
            hint = '位置还没到，先查该点两侧/车角扫掠范围内有无近障'
        text = (reason or '').lower()
        if 'control' in text:
            hint += '；move_base 报 Failed to find a valid control，' \
                    '说明该姿态下局部无可行轨迹（先查近障，再核对 min_vel_theta）'
        elif 'plan' in text:
            hint += '；move_base 报 Failed to find a valid plan：本次全局规划未生成' \
                    '有效路径。先查全局代价地图上的起点格与目标格是否被占用/未知' \
                    '（RViz 勾选 Global Costmap 的 costmap 层），' \
                    '再看起终点之间是否被新挡板围死、allow_unknown 是否过严'
            # 失败那一刻的全局代价地图：起点/中点/终点各花多少代价
            self._log_plan_block(-1, (pose[0], pose[1], pose[2]), target)
        rospy.logwarn('[Navi] 失败段（%s）：位置偏差 %.2fm/容差 %.2f，'
                      '朝向偏差 %.1f°/容差 %.2f°，%s 年龄 %s，当前点余隙 %s → %s',
                      why, dxy, xy_tol, dyaw, degrees(yaw_tol), src,
                      'n/a' if age is None else '%.2fs' % age,
                      '未知' if cl is None else '%.2fm' % cl, hint)

    def _log_arrival(self, target):
        """到点核对：按实车容差判断"容差内/超出容差"，并记录位姿新鲜度。

        SUCCEEDED 只说明 move_base 判过，不等于当前这一帧位姿也在容差内；
        位姿年龄大或超出容差时，说明拿到的不是判定用的那一帧。
        """
        pose, age, src = self._current_pose()
        if pose is None:
            rospy.logwarn('[Navi] 到点核对：拿不到 map->base_link，跳过')
            return
        dxy, dyaw = self._pose_error(target)
        xy_tol, yaw_tol = self._tolerances()
        ok_xy = dxy <= xy_tol
        ok_yaw = dyaw <= degrees(yaw_tol)
        rospy.loginfo('[Navi] 到点核对：%s (%.2f, %.2f, %.1f°)，位姿年龄 %s；'
                      '残差 位置 %.2fm/容差 %.2f，朝向 %.1f°/容差 %.2f° → %s',
                      src, pose[0], pose[1], pose[2],
                      'n/a' if age is None else '%.2fs' % age,
                      dxy, xy_tol, dyaw, degrees(yaw_tol),
                      '容差内' if (ok_xy and ok_yaw) else '超出容差')
        if not (ok_xy and ok_yaw):
            rospy.logwarn('[Navi] 到达却被判为超出容差：多数是拿到的位姿不是判定'
                          '那一帧（AMCL 跳动/年龄偏大）。该点实际停位请用 '
                          'goal_accuracy.py 复核，再判断下一段从什么姿态出发')

    # ------------------- 导航到目标点 -------------------
    @log_calls()
    def goto(self, p, timeout=None, param_name='_goal_timeout', east_departure=None,
             ignore_yaw=False, arrive_dist=0.18):
        """导航到 [x, y, yaw]；成功返回 True，超时/失败/取消返回 False。

        param_name 只用于超时建议文案：直连段由 _goal_timeout 控制，
        中转/起步段由 _transit_timeout 控制，推荐错参数改了也不生效。

        ignore_yaw=True（终点、黄色任务点用）：
          1) 发目标前把目标朝向改成"当前位姿指向目标"的连线方向。否则
             move_base 会先开到点、再原地转 180° 对朝向，而终点前那段
             通道很窄，转圈最容易用车角扫到围栏。
          2) 一进入 arrive_dist 圈就立刻取消目标、停车并返回 True。
             配合 dwa 的 latch_xy_goal_tolerance: true，不会出现
             "朝向转到一半又倒出去重新进圈"的反复。
        """
        timeout = self.goal_timeout if timeout is None else timeout
        p = list(p)
        if ignore_yaw:
            pose0, _age0, _src0 = self._current_pose(max_age=2.5)
            if pose0 is not None and hypot(p[0] - pose0[0], p[1] - pose0[1]) > 0.15:
                p[2] = degrees(atan2(p[1] - pose0[1], p[0] - pose0[0]))
                rospy.loginfo('[Navi] 免对朝向：目标 yaw 改为朝目标方向 %.0f°',
                              p[2])
        rospy.loginfo('[Navi] 前往目标点: %s（超时 %.0fs，参数 %s，ignore_yaw=%s）',
                      p, timeout, param_name, ignore_yaw)
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = 'map'
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = p[0]
        goal.target_pose.pose.position.y = p[1]
        goal.target_pose.pose.position.z = 0.0
        q = yaw_to_quaternion(p[2] / 180.0 * pi)
        goal.target_pose.pose.orientation.x = q[0]
        goal.target_pose.pose.orientation.y = q[1]
        goal.target_pose.pose.orientation.z = q[2]
        goal.target_pose.pose.orientation.w = q[3]

        retry_left = 1          # 每次 goto 最多脱困一次；重试仍卡滞就结束本段
        while True:
            # 每段新目标开始前清空路径时间戳：plan_times 是全局的，上一段
            # （尤其是上一次卡滞/脱困）留下的记录会落在 STUCK_WINDOW 里，
            # 让本段刚起步就凑够 STUCK_MIN_PLANS 被误判卡滞。
            self.plan_times.clear()
            goal.target_pose.header.stamp = rospy.Time.now()
            self.move_base.send_goal(
                goal, self._done_cb, self._active_cb, self._feedback_cb)
            outcome = self._wait_goal_outcome(
                timeout, p, east_departure,
                ignore_yaw=ignore_yaw, arrive_dist=arrive_dist)

            if outcome == 'arrived':
                rospy.loginfo('[Navi] 已进入目标位置圈（免对朝向，%.2fm）：%s',
                              arrive_dist, p)
                self._log_arrival(p)
                return True
            if outcome == 'done':
                break
            if outcome == 'stuck':
                if retry_left <= 0:
                    rospy.logerr('[Navi] 脱困后再次卡滞，结束本段：%s', p)
                    self._log_goal_failure(p, '脱困后再次卡滞')
                    return False
                retry_left -= 1
                escaped = self._short_escape(p, east_departure)
                if not escaped:
                    # move_base 候选全灭时，最后用激光保护的开环短挪把车拽出
                    # 内切区；成功则清图后重试原目标，不至于整段作废。
                    rospy.logwarn('[Navi] move_base 脱困候选全部无效，'
                                  '改用激光保护的开环短挪')
                    escaped = self._laser_escape('候选耗尽')
                    if escaped:
                        self._clear_costmaps('激光脱困后')
                if not escaped:
                    rospy.logerr('[Navi] 卡滞且脱困未产生有效位移，结束本段：%s', p)
                    self._log_goal_failure(p, '卡滞且无可通脱困点')
                    return False
                rospy.loginfo('[Navi] 脱困已产生有效位移，重试原目标一次：%s', p)
                continue
            if outcome != 'timeout':
                # 'pose_lost' / 'west_drift'：等待函数内部已取消目标并停车
                rospy.logerr('[Navi] 本段中止（%s）：%s', outcome, p)
                return False

            # ---- 超时 ----
            # 顺序很重要：先取消并停车，再查位姿/打日志。
            # 反过来时，TF 查询与日志耗时期间旧目标仍在执行，车会继续动。
            self.move_base.cancel_goal()
            self.stop_base()
            rospy.logwarn('[Navi] 导航超时(%.0fs)，已取消目标并停车: %s', timeout, p)
            dxy, _dyaw = self._pose_error(p)
            if dxy is not None:
                eta = dxy / TIMEOUT_ETA_SPEED
                margin = max(8.0, 0.25 * (timeout + eta))
                suggest = timeout + eta + margin
                rospy.logwarn('[Navi] 超时剩余 %.2fm；按 %.2fm/s 估算直线还需约 %.0fs，'
                              '建议 %s:=%.0f'
                              '（已用 %.0fs + 预计 %.0fs + 转弯/减速余量 %.0fs）。'
                              '只有"取消前一直在接近目标"时加时才有效；'
                              '若 cmd 长期为 0，加时只会在原地多等，先查该点通路',
                              dxy, TIMEOUT_ETA_SPEED, eta, param_name, suggest,
                              timeout, eta, margin)
            self._log_goal_failure(p, '超时 %.0fs' % timeout)
            return False

        state = self.move_base.get_state()
        if state != GoalStatus.SUCCEEDED:
            rospy.logwarn('[Navi] 导航未成功 state=%s，目标: %s', state, p)
            self.stop_base()
            self._log_goal_failure(p, 'state=%s' % state,
                                   self.move_base.get_goal_status_text())
            return False

        rospy.loginfo('[Navi] 到达目标点 %s', p)
        # 到达也记残差：原来日志只有 SUCCEEDED，看不出停在容差哪一侧
        self._log_arrival(p)
        # 目标已带朝向，move_base 会自己收敛；此处不再额外补转
        return True

    def _wait_goal_outcome(self, timeout, target, east_departure=None,
                           ignore_yaw=False, arrive_dist=0.18):
        """轮询等待 move_base 结果，同时做定位过期、东偏与卡滞检测。

        返回 'done' | 'arrived' | 'timeout' | 'stuck' | 'pose_lost' | 'west_drift'。
        'arrived' 是 ignore_yaw=True 时"进入 arrive_dist 圈"的提前结束：
        不等 move_base 把朝向也转到位，直接取消目标停车（这一步在终点前
        能省下十几秒，也避免窄通道里原地转圈擦围栏）。
        'stuck' / 'pose_lost' / 'west_drift' / 'arrived' 返回前都已取消目标、
        等取消确认并发零速。

        卡滞判据（三条同时满足，见文件顶部常量）：
          8s 窗口内新路径 >= 12 次（planner_frequency=2Hz 时最多 16 次）、
          相对上次明显位移/转向的平移 < 5cm 且朝向变化 < 8°、
          距目标 > 0.35m（最后一段只原地对朝向不算卡滞）。
        """
        deadline = rospy.get_time() + timeout
        base_pose = None                  # 上次"明显位移"后的位置，卡滞基准
        base_time = rospy.get_time()
        while not rospy.is_shutdown():
            remaining = deadline - rospy.get_time()
            if remaining <= 0:
                return 'timeout'
            if self.move_base.wait_for_result(rospy.Duration(min(remaining, 0.10))):
                return 'done'

            # 1.0s -> 2.5s：global_costmap 0.02 分辨率、10Hz 更新，TF 链最旧一段
            # 偶尔抖到 1s 出头是很常见的（CPU 抢占、雷达回调排队），旧值会把
            # 一次抖动当成"定位丢失"直接取消目标，表现为刚发目标就停。
            pose, _age, _src = self._current_pose(max_age=2.5)
            if pose is None:
                self._cancel_and_confirm()
                rospy.logerr('[Navi] map->base_link 超过 2.5s 未更新（定位过期），'
                             '已取消目标并停车：%s', target)
                return 'pose_lost'

            # 免对朝向模式：进入位置圈就收工，不等朝向收敛。
            if ignore_yaw and hypot(pose[0] - target[0],
                                    pose[1] - target[1]) <= arrive_dist:
                self._cancel_and_confirm()
                rospy.loginfo('[Navi] 距目标 %.2fm <= %.2fm，免对朝向直接停车',
                              hypot(pose[0] - target[0], pose[1] - target[1]),
                              arrive_dist)
                return 'arrived'

            if east_departure is not None:
                s, axis = east_departure
                westward = ((s[0] - pose[0]) * axis[0]
                            + (s[1] - pose[1]) * axis[1])
                if westward > TEMPLATE1_MAX_WEST_DRIFT:
                    self._cancel_and_confirm()
                    rospy.logwarn('[模板1] 东向出口已取消：实测向西偏移 %.2fm',
                                  westward)
                    return 'west_drift'

            if base_pose is None:
                base_pose = (pose[0], pose[1], pose[2])
                base_time = rospy.get_time()
                continue

            # 平移或原地转向任一"明显"都算在动。起步时车先原地转向是常态，
            # 那时平移恒为 0，只看 (x, y) 会把正常起步判成卡滞并取消目标。
            moved = hypot(pose[0] - base_pose[0], pose[1] - base_pose[1])
            turned = abs((pose[2] - base_pose[2] + 180.0) % 360.0 - 180.0)
            if moved > STUCK_MAX_MOVE or turned > STUCK_MAX_TURN:
                base_pose = (pose[0], pose[1], pose[2])
                base_time = rospy.get_time()
                continue

            if hypot(pose[0] - target[0], pose[1] - target[1]) <= STUCK_FINAL_MARGIN:
                continue

            now = rospy.get_time()
            if now - base_time < STUCK_WINDOW:
                continue
            recent = [t for t in self.plan_times if now - t <= STUCK_WINDOW]
            if len(recent) < STUCK_MIN_PLANS:
                continue

            self._cancel_and_confirm()
            rospy.logwarn('[Navi] 判定卡滞：%.1fs 内 %d 次新路径、平移 < %.2fm、'
                          '距目标 %.2fm；已取消并停车，准备短距离脱困',
                          STUCK_WINDOW, len(recent), STUCK_MAX_MOVE,
                          hypot(pose[0] - target[0], pose[1] - target[1]))
            return 'stuck'
        return 'timeout'

    def _cancel_and_confirm(self, timeout=1.5):
        """取消当前目标并等 actionlib 给出结果，然后发零速。"""
        self.move_base.cancel_goal()
        confirmed = self.move_base.wait_for_result(rospy.Duration(timeout))
        state = self.move_base.get_state()
        self.stop_base()
        if confirmed or state == GoalStatus.PREEMPTED:
            rospy.loginfo('[Navi] 取消已确认（state=%s）', state)
            return True
        rospy.logwarn('[Navi] 取消未在 %.1fs 内确认（state=%s），已发零速',
                      timeout, state)
        return False

    # ------------------- 短距离脱困 -------------------
    @log_calls()
    def _laser_escape(self, tag=''):
        """激光保护下的极低速开环短挪，把车从内切区里拉出来。

        只在 move_base 已经算不出路径、且目标已取消时调用。方向按激光选：
          1) 正前方 >= 0.45m      -> 直行 0.10 m/s
          2) 正后方 >= 0.45m      -> 后退 0.10 m/s（原路退出，优先于横移）
          3) 某侧 >= 0.32m 且更宽 -> 横移 0.08 m/s（麦轮）
          4) 都不满足             -> 不动，返回 False（宁可不动也不撞）
        每 50ms 查一次激光，对应方向低于急停阈值立刻停；位移或超时即结束。

        后方为什么要提到横移前面（2.0 版本是 前→右→左→后）：
          现场日志出现过 scan(f=0.19 l=0.25 r=0.77) 的典型姿态——车头顶墙、
          右侧宽敞，于是每次脱困都选右移 10cm；右移后右侧变窄、左侧变宽，
          下一次又翻过去选左移，来回摇摆始终出不去。
          车头顶墙时的正确动作是"沿原路退出"：后方通常就是刚才开进来的
          空地，退 10cm 就能把车头从墙前拉开，让 DWA 重新有前向轨迹可选。
          后方 0.45m 的门槛比横移的 0.32m 更严，等于"只有确认后面确实空
          才后退"，不会为了脱困往未知区域倒。

        返回是否真的挪出了 >= 一半目标位移。
        """
        snap = self._scan_snapshot()
        if snap is None:
            rospy.logwarn('[激光脱困] %s：没有可用激光（未订阅到 /scan_filtered '
                          '或数据超过 0.6s），不做开环移动', tag)
            return False
        front, left, right, back = [(-1.0 if v is None else v) for v in snap]

        if front >= LASER_FRONT_MIN:
            vx, vy, zone, guard = LASER_ESCAPE_V, 0.0, 'front', LASER_STOP_FRONT
        elif back >= LASER_FRONT_MIN:
            vx, vy, zone, guard = -LASER_ESCAPE_V, 0.0, 'back', LASER_STOP_FRONT
        elif right >= LASER_SIDE_MIN and right >= left:
            vx, vy, zone, guard = 0.0, -LASER_ESCAPE_VY, 'right', LASER_STOP_SIDE
        elif left >= LASER_SIDE_MIN:
            vx, vy, zone, guard = 0.0, LASER_ESCAPE_VY, 'left', LASER_STOP_SIDE
        else:
            rospy.logwarn('[激光脱困] %s：前 %.2f/左 %.2f/右 %.2f/后 %.2f 都不够，'
                          '四周无处可挪，保持静止', tag, front, left, right, back)
            return False

        pose, _age, src = self._current_pose(max_age=1.5)
        if pose is None:
            rospy.logwarn('[激光脱困] %s：拿不到位姿（%s），不做开环移动', tag, src)
            return False
        start = (pose[0], pose[1])
        rospy.loginfo('[激光脱困] %s：前 %.2f/左 %.2f/右 %.2f/后 %.2f → '
                      '向 %s（vx=%.2f vy=%.2f，目标 %.2fm，急停 %.2fm）',
                      tag, front, left, right, back, zone, vx, vy,
                      LASER_ESCAPE_DIST, guard)

        msg = Twist()
        msg.linear.x = vx
        msg.linear.y = vy
        deadline = rospy.get_time() + LASER_ESCAPE_TIMEOUT
        moved = 0.0
        stop_reason = '超时'
        idx = ('front', 'left', 'right', 'back').index(zone)
        while not rospy.is_shutdown() and rospy.get_time() < deadline:
            self.pub.publish(msg)
            rospy.sleep(0.05)
            snap = self._scan_snapshot()
            if snap is None:
                stop_reason = '激光中断'
                break
            val = snap[idx]
            if val is None or val < guard:
                stop_reason = '%s 侧 %.2fm < %.2fm' % (
                    zone, -1.0 if val is None else val, guard)
                break
            pose, _age, _src = self._current_pose(max_age=1.5)
            if pose is None:
                stop_reason = '定位中断'
                break
            moved = hypot(pose[0] - start[0], pose[1] - start[1])
            if moved >= LASER_ESCAPE_DIST:
                stop_reason = '已到位'
                break
        self.stop_base()
        rospy.loginfo('[激光脱困] %s：位移 %.3fm（%s）', tag, moved, stop_reason)
        return moved >= LASER_ESCAPE_DIST * 0.5

    def _short_escape(self, target, east_departure=None):
        """前/后/左/右 0.22~0.25m 候选：验车体扫掠 → 试规划 → 交给 move_base。

        返回 True 表示 TF 核对到 >= ESCAPE_MIN_MOVE 的实际位移。
        全程不碰 /cmd_vel，也不用 _drive_for()：速度仍由 DWA 的 max_vel_x 限制。
        例外：最近几条全局路径全为空（规划器完全算不出路）时，把候选交给
        move_base 只会每次白等一个 STUCK_WINDOW，此时直接转 _laser_escape()。
        """
        if len(self.plan_empty) >= 3 and all(self.plan_empty):
            rospy.logwarn('[脱困] 最近 %d 条全局路径全为空（规划器算不出路），'
                          '跳过 move_base 候选，改用激光保护的开环短挪',
                          len(self.plan_empty))
            return self._laser_escape('空路径')
        pose, _age, src = self._current_pose(max_age=1.0)
        if pose is None:
            rospy.logwarn('[脱困] 定位不可用（%s），不做脱困', src)
            return False
        start = (pose[0], pose[1], pose[2])
        east_axis = None if east_departure is None else east_departure[1]

        candidates = self._escape_candidates(start, east_axis)
        if not candidates:
            rospy.logwarn('[脱困] 前后左右 %d 个候选全被排除（车体扫掠/规划无解/绕远），'
                          '结束本段', 4 * len(ESCAPE_DISTANCES))
            return False
        rospy.loginfo('[脱困] 起点 (%.2f, %.2f, %.0f°)，可用候选 %d 个（按余隙降序）',
                      start[0], start[1], start[2], len(candidates))
        fails = 0
        for cand, clearance, _length, detail in candidates:
            rospy.loginfo('[脱困] 试执行 (%s)：最近障碍 %.2fm、全局路径 %s',
                          ', '.join('%.2f' % v for v in cand),
                          9.99 if clearance is None else clearance, detail)
            if self._execute_escape(start, cand):
                return True
            fails += 1
            if fails >= ESCAPE_MAX_FAIL:
                rospy.logwarn('[脱困] 连续 %d 个候选位移 < %.2fm（move_base 已推不动），'
                              '放弃剩余 %d 个候选，改走激光保护的开环短挪',
                              fails, ESCAPE_MIN_MOVE, len(candidates) - fails)
                return False
            rospy.logwarn('[脱困] 该候选位移不足，换下一个')
        return False

    def _escape_candidates(self, start, east_axis=None):
        """生成并筛选脱困候选，返回 [(点, 最近障碍距离, 路径长, 说明)]。

        与旧实现的区别（旧版把膨胀代价 >=99 当"压障"，会把车壳平行贴板、
        实际仍有空隙的候选误杀——现场出现过 [脱困] 排除前向 99）：
          1) 车体中心只查"内切禁行/真实障碍/未知"（253/254/255），
             膨胀代价 1~252 不再是否决项；
          2) 轮廓四角/四边中点只查真实障碍、未知格、出图；
          3) 从起点到候选点按 5cm 插值做车体扫掠，避免"落点合法但沿途擦板"；
          4) 仍用 make_plan 排除无解与绕远，最后按最近障碍距离降序（余隙大优先）。
        模板 1 的 14→15 段（east_axis 非 None）排除向西超限的候选。
        """
        yaw = radians(start[2])
        ux, uy = cos(yaw), sin(yaw)
        lx, ly = -uy, ux
        dirs = (('前', ux, uy), ('后', -ux, -uy), ('左', lx, ly), ('右', -lx, -ly))
        out = []
        for name, dx, dy in dirs:
            for dist in ESCAPE_DISTANCES:
                cx = start[0] + dx * dist
                cy = start[1] + dy * dist
                if east_axis is not None:
                    east_proj = (dx * east_axis[0] + dy * east_axis[1]) * dist
                    if east_proj < -TEMPLATE1_MAX_WEST_DRIFT:
                        rospy.loginfo('[脱困] 排除%s向 (%.2f, %.2f)：会触发东向保护',
                                      name, cx, cy)
                        continue
                goal = (cx, cy, start[2])
                status, clearance = self._sweep_status(start, goal)
                if status != 'ok':
                    rospy.loginfo('[脱困] 排除%s向 (%.2f, %.2f)：车体扫掠%s',
                                  name, cx, cy, _COST_TEXT.get(status, status))
                    continue
                state, detail = self._make_plan(start, goal)
                if state != 'ok':
                    rospy.loginfo('[脱困] 排除%s向 (%.2f, %.2f)：试规划 %s（%s）',
                                  name, cx, cy, state, detail)
                    continue
                length = self._plan_length(detail)
                if (length is not None
                        and length > ESCAPE_DETOUR_RATIO * dist + ESCAPE_DETOUR_SLACK):
                    rospy.loginfo('[脱困] 排除%s向 (%.2f, %.2f)：明显绕远（%s，'
                                  '直线 %.2fm）', name, cx, cy, detail, dist)
                    continue
                out.append((goal, clearance, length, detail))
        # 余隙大优先；clearance 为 None（无代价图）时排末尾
        out.sort(key=lambda item: (-(item[1] if item[1] is not None else -9.9),
                                   item[2] if item[2] is not None else 9.9))
        return out

    @staticmethod
    def _cost_class(cost):
        """代价地图原始值 -> ok / unknown / lethal / inscribed / off_map。"""
        if cost is None:
            return 'off_map'
        if cost in COST_INSCRIBED:
            return 'inscribed'
        if cost in COST_LETHAL:
            return 'lethal'
        if cost in COST_UNKNOWN:
            return 'unknown'
        return 'ok'

    def _footprint_samples(self, x, y, yaw_deg):
        """车体多边形内部网格采样（步长 = 代价栅格），覆盖整块车身。

        只采 8 个边界点会漏掉"薄板正好落在两个采样点之间"的情况
        （实测：4cm 竖板可整块穿过 0.19m 长的车体边而不被任何顶点命中），
        所以按栅格步长铺满，含 padding 后的 0.38×0.33 车身约 19×17 点。
        """
        res = self.gcost[1] if self.gcost is not None else 0.02
        c, s = cos(radians(yaw_deg)), sin(radians(yaw_deg))
        nl = max(1, int(np.ceil(2 * FOOTPRINT_HALF_LEN / res)))
        nw = max(1, int(np.ceil(2 * FOOTPRINT_HALF_WID / res)))
        points = []
        for i in range(nl + 1):
            bl = -FOOTPRINT_HALF_LEN + 2 * FOOTPRINT_HALF_LEN * i / nl
            for j in range(nw + 1):
                bw = -FOOTPRINT_HALF_WID + 2 * FOOTPRINT_HALF_WID * j / nw
                points.append((x + bl * c - bw * s, y + bl * s + bw * c))
        return points

    def _footprint_pose_status(self, x, y, yaw_deg, ignore_inscribed=False):
        """单个位姿的车体检查，返回 (状态, 最近真实障碍距离)。

        中心：内切禁行/真实障碍/未知都拒——那种位置车身确实放不下；
        车体网格：只拒真实障碍、未知、出图；膨胀代价（1~252）不拒，
              因为沿板平行行驶时靠板一侧的车壳本来就落在膨胀区里。

        ignore_inscribed=True 时连"内切禁行"也放行（真实障碍/未知/出图仍拒）。
        只用于"起点本身已经压在内切区"的场景，见 _sweep_status 的说明。
        """
        cls = self._cost_class(self._gcost(x, y))
        if cls != 'ok' and not (ignore_inscribed and cls == 'inscribed'):
            return cls, None
        for px, py in self._footprint_samples(x, y, yaw_deg):
            cls = self._cost_class(self._gcost(px, py))
            if cls != 'ok' and not (ignore_inscribed and cls == 'inscribed'):
                return cls, None
        return 'ok', self._obstacle_clearance(x, y)

    def _sweep_status(self, start, goal, step=None):
        """沿 start->goal 直线插值（朝向同步插值），逐位姿检查车体扫掠。

        步长默认取代价栅格尺寸（0.02m）：用 0.05m 步长时，0.04m 宽的薄板
        可以正好落在两次插值之间而漏检（离线用例已复现）。
        返回 (状态, 途中最小最近障碍距离)；任一位姿不合法立即返回。

        起点已经压在内切区（99）时，整条通路容忍 inscribed：车就在那儿，
        沿任何方向挪一步都仍可能落在内切带里。旧实现从 k=0 就开始判，
        于是前/后/左/右 8 个脱困候选在第 0 步全部返回 inscribed，连正前方
        1.22m 的空地都被排除，车一步不动（现场就是这种锁死）。
        真实障碍(100)/未知(-1)/出图仍然一律拒绝，由车体网格点判定。
        """
        if step is None:
            step = self.gcost[1] if self.gcost is not None else 0.02
        dist = hypot(goal[0] - start[0], goal[1] - start[1])
        steps = max(1, int(np.ceil(dist / step)))
        dyaw = (goal[2] - start[2] + 180.0) % 360.0 - 180.0
        tolerate_inscribed = (
            self._cost_class(self._gcost(start[0], start[1])) == 'inscribed')
        if tolerate_inscribed:
            rospy.loginfo('[扫掠] 起点本身在内切区（%.2f, %.2f），'
                          '本段只拒真实障碍/未知/出图', start[0], start[1])
        clearance = None
        for k in range(steps + 1):
            t = float(k) / steps
            x = start[0] + (goal[0] - start[0]) * t
            y = start[1] + (goal[1] - start[1]) * t
            yaw = start[2] + dyaw * t
            status, clr = self._footprint_pose_status(
                x, y, yaw, ignore_inscribed=tolerate_inscribed)
            if status != 'ok':
                return status, clearance
            if clr is not None and (clearance is None or clr < clearance):
                clearance = clr
        return 'ok', clearance

    def _obstacle_clearance(self, x, y, window=0.50):
        """该点到最近"真实障碍"格（发布值 100）的距离；窗口内没有则返回 window。

        用真实障碍而不是膨胀代价：膨胀 1~98 只表示离障碍多近的罚分，
        贴板平行行驶时数值本来就高，不能当碰撞依据。
        """
        if self.gcost is None:
            return None
        arr, res, ox, oy = self.gcost
        col = int((x - ox) / res)
        row = int((y - oy) / res)
        if not (0 <= row < arr.shape[0] and 0 <= col < arr.shape[1]):
            return None
        win = max(1, int(window / res))
        r0, r1 = max(0, row - win), min(arr.shape[0], row + win + 1)
        c0, c1 = max(0, col - win), min(arr.shape[1], col + win + 1)
        sub = arr[r0:r1, c0:c1]
        mask = (sub == COST_LETHAL[0]) | (sub == COST_LETHAL[1])
        occ = np.nonzero(mask)
        if occ[0].size == 0:
            return float(window)
        dist = np.hypot(occ[0] + r0 - row, occ[1] + c0 - col) * res
        return float(dist.min())

    def _execute_escape(self, start, cand):
        """交给 move_base 低速执行一小段，三条退出条件任一命中即取消。

        退出：action 完成 / TF 核对位移 >= ESCAPE_MIN_MOVE / 超 ESCAPE_TIMEOUT /
        ESCAPE_STALL_ABORT 秒后位移仍 < ESCAPE_STALL_MOVE（推不动，提前掐断）。
        15cm 到点容差下，短目标可能返回 SUCCEEDED 却只挪几厘米，
        所以最终能否脱困只认 TF 量到的位移，不看 SUCCEEDED。
        """
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = 'map'
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = cand[0]
        goal.target_pose.pose.position.y = cand[1]
        goal.target_pose.pose.position.z = 0.0
        q = yaw_to_quaternion(cand[2] / 180.0 * pi)
        goal.target_pose.pose.orientation.x = q[0]
        goal.target_pose.pose.orientation.y = q[1]
        goal.target_pose.pose.orientation.z = q[2]
        goal.target_pose.pose.orientation.w = q[3]

        self.move_base.send_goal(
            goal, self._done_cb, self._active_cb, self._feedback_cb)
        begin = rospy.get_time()
        stalled = False
        while not rospy.is_shutdown():
            elapsed = rospy.get_time() - begin
            if elapsed >= ESCAPE_TIMEOUT:
                break
            if self.move_base.wait_for_result(rospy.Duration(0.10)):
                break
            pose, _age, _src = self._current_pose(max_age=1.0)
            if pose is None:
                break
            moved_now = hypot(pose[0] - start[0], pose[1] - start[1])
            if moved_now >= ESCAPE_MIN_MOVE:
                break
            # 推不动就提前掐断：现场 5 个候选各耗满 12s、位移全 0.00m，
            # 这段时间纯粹在等"不会发生的事"。
            if elapsed >= ESCAPE_STALL_ABORT and moved_now < ESCAPE_STALL_MOVE:
                stalled = True
                break
        self._cancel_and_confirm()
        if stalled:
            rospy.logwarn('[脱困] (%.2f, %.2f) 已等 %.1fs 位移仍 < %.2fm，'
                          '判定 move_base 推不动，提前取消（省下 %.1fs）',
                          cand[0], cand[1], ESCAPE_STALL_ABORT,
                          ESCAPE_STALL_MOVE, ESCAPE_TIMEOUT - ESCAPE_STALL_ABORT)

        pose, _age, _src = self._current_pose(max_age=1.0)
        if pose is None:
            rospy.logwarn('[脱困] 执行后定位不可用，无法核对位移')
            return False
        moved = hypot(pose[0] - start[0], pose[1] - start[1])
        ok = moved >= ESCAPE_MIN_MOVE
        rospy.loginfo('[脱困] (%s) 执行结束：TF 核对位移 %.2fm → %s',
                      ', '.join('%.2f' % v for v in cand), moved,
                      '有效' if ok else '不足')
        return ok

    @staticmethod
    def _plan_length(info):
        """从 _make_plan 的 '128 点 / 3.42m' 里取长度；解析失败返回 None。"""
        try:
            return float(info.split('/')[-1].strip().rstrip('m'))
        except (IndexError, ValueError):
            return None

    def _template1_route_points(self):
        """解析 ~template1_route（"x,y,yaw; x,y,yaw"），返回 [[x,y,yaw]] 或 None。

        这些是实测 map 坐标，**不参与** _grid_origin/_grid_heading 换算；
        用于格心落点恰好压在挡板拐角、或需要"入口摆正→沿板平行→板端外转弯"
        这种自定义走法。任一项解析失败只跳过该项；全部失败返回 None，
        由调用方回退到 _template1_via（格号方案）。
        """
        if not self.template1_route:
            return None
        points = []
        for item in str(self.template1_route).split(';'):
            item = item.strip()
            if not item:
                continue
            parts = [p.strip() for p in item.split(',')]
            try:
                if len(parts) < 2:
                    raise ValueError('至少需要 x,y')
                x, y = float(parts[0]), float(parts[1])
                yaw = float(parts[2]) if len(parts) > 2 and parts[2] else 0.0
            except ValueError:
                rospy.logwarn('[模板1] _template1_route 里 %r 格式应为 x,y[,yaw(度)]，'
                              '已跳过', item)
                continue
            points.append([x, y, yaw])
        if not points:
            rospy.logwarn('[模板1] _template1_route=%r 解析不出点，回退 _template1_via',
                          self.template1_route)
            return None
        return points

    def _template1_via_cells(self):
        """解析 ~template1_via（形如 "15:90,24:0,35:0"），非法项跳过。

        返回 [(格号, 到达朝向度)]；未配置或全部非法时回退 TEMPLATE1_EAST_VIA。
        """
        if not self.template1_via:
            return TEMPLATE1_EAST_VIA
        cells = []
        for item in str(self.template1_via).split(','):
            item = item.strip()
            if not item:
                continue
            cell_text, _, yaw_text = item.partition(':')
            try:
                cells.append((int(cell_text),
                              float(yaw_text) if yaw_text else 0.0))
            except ValueError:
                rospy.logwarn('[模板1] _template1_via 里 %r 格式应为 格号:朝向，已跳过',
                              item)
        if not cells:
            rospy.logwarn('[模板1] _template1_via=%r 解析不出格号，回退默认 %s',
                          self.template1_via, TEMPLATE1_EAST_VIA)
            return TEMPLATE1_EAST_VIA
        return cells

    def _goto_template1_second_detection(self, target):
        """模板 1 的 14→44，运动前逐段按实际停车位姿验路。"""
        if self.grid_transform is None:
            rospy.logerr('[模板1] 请先用实测 _grid_origin 和 _grid_heading 标定格网')
            return False

        start, _, _ = self._current_pose(max_age=CORRIDOR_POSE_MAX_AGE)
        first = GOALS[10]
        if not in_detection_area(start, first):
            rospy.logwarn('[模板1] 车未停在第一检测点附近，跳过 14→44 路线')
            return False

        # 优先用实测 map 坐标指定入口/通过/转弯点（_template1_route）；
        # 没配才退回到"格号 + 到达朝向"（_template1_via）。
        route_points = self._template1_route_points()
        if route_points is not None:
            via = [('实测点%d' % (k + 1), p) for k, p in enumerate(route_points)]
            rospy.loginfo('[模板1] 使用实测路线 %d 点（不参与格网换算）：%s',
                          len(via),
                          '; '.join('(%.2f, %.2f, %.0f°)' % tuple(p) for p in route_points))
        else:
            via_cells = self._template1_via_cells()
            rospy.loginfo('[模板1] 中转格 %s → 目标 goals[11] %s',
                          ', '.join('%d(%.0f°)' % c for c in via_cells), target)
            via = []
            for cell, yaw in via_cells:
                row, column = divmod(cell - 1, 9)
                via.append(('%d号格' % cell,
                            self._grid_to_map(row * 0.4, column * 0.4, yaw)))
        _, _, c, s = self.grid_transform
        east_axis = (-s, c)

        stops = via + [('目标(检测点2)', target)]
        for i, (label, goal) in enumerate(stops):
            if i > 0:
                start, _, _ = self._current_pose(max_age=CORRIDOR_POSE_MAX_AGE)
            if start is None:
                rospy.logwarn('[模板1] 车位不可用，跳过到 %s 的导航', label)
                return False
            if i == len(via):
                state, detail, goal = self._plan_mission_goal(11, start)
            else:
                state, detail = self._make_plan(start, goal,
                                                east_axis=east_axis if i == 0 else None)
            if state != 'ok':
                rospy.logwarn('[模板1] 到 %s 未发目标（%s）：%s', label, state, detail)
                return False
            rospy.loginfo('[模板1] 到 %s %s 有全局路径（%s）', label, goal, detail)
            if i < len(via):
                arrived = self.goto(goal, timeout=self.transit_timeout,
                                    param_name='_transit_timeout',
                                    east_departure=(start, east_axis) if i == 0 else None)
            else:
                arrived = self.goto(goal)
            if not arrived:
                return False
        return True

    @log_calls()
    def goto_via(self, index, ignore_yaw=False, arrive_dist=0.18, timeout=None):
        """优先按"当前全局代价地图"判路，再决定直连还是走中转。

        ignore_yaw / arrive_dist 只透传给"去最终目标"的那一次 goto（终点、
        黄色任务点用），中转点仍按原朝向走，避免中途停位漂移。

        旧逻辑只查静态 /map：临时挡板不在图上 → 判"直连畅通" → 发目标后
        move_base 约 15s 报 Failed to find a valid plan（本轮 goals[11]、
        goals[13]、40、终点 都是这样，加 _goal_timeout 到 60s 也没用）。
        现在先用全局规划器的 make_plan 试规划（请求用的就是实车
        Global Costmap），poses 为空就在发目标前判掉：

          * 直连可解            -> 直接 goto（跳过中转，省时间）
          * 直连无解、中转链可解 -> 依次走可通且能连接目标的中转段
          * 直连无解、中转链无解 -> 返回 False，并打印起点/中点/终点代价，
                                    等现场清障或改 _grid_origin 重标定
          * make_plan 服务不在   -> 回退旧的静态 /map 判据（_transit_needed）

        中转点(出口)失败时：取消目标、停车、记录位姿偏差，然后放弃这个目标。
        """
        # timeout 只作用于"去最终目标"的那一次 goto；中转段仍用 _transit_timeout。
        # 默认 None = 用 _goal_timeout(50s)，终点兜底会显式压到 15s。
        gt = self.goal_timeout if timeout is None else float(timeout)
        target = GOALS[index]
        if index == 11 and self.template1_east_route:
            return self._goto_template1_second_detection(target)
        pose, _age, src = self._current_pose(max_age=CORRIDOR_POSE_MAX_AGE)
        start = None if pose is None else (pose[0], pose[1], pose[2])

        state, info = 'unavailable', '无法确认当前位姿'
        if start is not None:
            state, info, target = self._plan_mission_goal(index, start)
            if state == 'ok':
                rospy.loginfo('[Navi] goals[%s] 全局代价地图直连可解（%s，起点 %s）'
                              '→ 跳过中转点', index, info, src)
                return self.goto(target, timeout=gt, ignore_yaw=ignore_yaw,
                                 arrive_dist=arrive_dist)
            if state == 'blocked':
                rospy.logwarn('[Navi] goals[%s] 全局代价地图直连无解（%s），'
                              '起点 %s → 目标 (%.2f, %.2f, %.0f°)',
                              index, info, src, target[0], target[1], target[2])
                self._log_plan_block(index, start, target)

        if not self.enable_transit or index not in TRANSIT:
            if state == 'blocked':
                # 试规划无解且无中转：仍然交给 move_base 试一次（超时压到
                # BLOCKED_TRY_TIMEOUT）。试规划会把"起点贴膨胀边、局部能绕"
                # 的情况也报成 blocked，直接 return False 就是"一开始就不动"。
                rospy.logwarn('[Navi] goals[%s] 试规划无解且无中转配置，'
                              '仍交给 move_base 试一次（上限 %.0fs）',
                              index, BLOCKED_TRY_TIMEOUT)
                return self.goto(target, timeout=min(gt, BLOCKED_TRY_TIMEOUT),
                                 param_name='_goal_timeout',
                                 ignore_yaw=ignore_yaw, arrive_dist=arrive_dist)
            rospy.logwarn('[Navi] goals[%s] 试规划不可用（%s），直接发目标由 '
                          'move_base 尝试', index, info)
            return self.goto(target, timeout=gt, ignore_yaw=ignore_yaw,
                             arrive_dist=arrive_dist)

        waypoints = TRANSIT[index]
        if state == 'unavailable':
            # 服务不可用：退回旧的静态 /map 判据（临时挡板看不见，只能粗判）
            if not self._transit_needed(index):
                return self.goto(target, timeout=gt, ignore_yaw=ignore_yaw,
                             arrive_dist=arrive_dist)
            chain = waypoints
            rospy.logwarn('[Navi] goals[%s] 回退静态判据走中转（%d 段），'
                          '注意静态图看不到临时挡板', index, len(chain))
        else:
            chain = self._check_transit_chain(index, start, waypoints)
            if chain is None:
                # 中转链也断：别直接放弃，让 move_base 直连试一次短的
                rospy.logwarn('[Navi] goals[%s] 中转链未获得到目标的有效路径，'
                              '改由 move_base 直连试一次（上限 %.0fs）；'
                              '不通再确认挡板位置/换通道入口，或用 '
                              'route_check.py 复核中转点', index,
                              BLOCKED_TRY_TIMEOUT)
                return self.goto(target, timeout=min(gt, BLOCKED_TRY_TIMEOUT),
                                 param_name='_goal_timeout',
                                 ignore_yaw=ignore_yaw, arrive_dist=arrive_dist)
            if len(chain) < len(waypoints):
                rospy.logwarn('[Navi] goals[%s] 只走前 %d/%d 个中转点，'
                              '到点后重新判路', index, len(chain), len(waypoints))

        rospy.loginfo('[Navi] goals[%s] 走中转路线，共 %d 段', index, len(chain))
        for i, wp in enumerate(chain):
            rospy.loginfo('[Navi] 中转点 %d/%d: %s', i + 1, len(chain), wp)
            if self.goto(wp, timeout=self.transit_timeout,
                         param_name='_transit_timeout'):
                continue
            self.move_base.cancel_all_goals()
            self.stop_base()
            dxy, dyaw = self._pose_error(wp)
            rospy.logerr('[Navi] goals[%s] 第 %d 段中转失败，已取消并停车；'
                         '位置偏差 %s，朝向偏差 %s。先单测这个出口：'
                         'send_goal.py --x %.2f --y %.2f --yaw %.0f --timeout %.0f',
                         index, i + 1,
                         'n/a' if dxy is None else '%.2fm' % dxy,
                         'n/a' if dyaw is None else '%.1f°' % dyaw,
                         wp[0], wp[1], wp[2], self.transit_timeout)
            return False
        if index in POINTS:
            # 中转链是在出发前试算的，最后一段按实际停车位置重新选点。
            pose, _, _ = self._current_pose(max_age=CORRIDOR_POSE_MAX_AGE)
            if pose is not None:
                state, info, target = self._plan_mission_goal(index, pose)
                if state == 'blocked':
                    rospy.logwarn('[检测区] goals[%d] 中转后无可达落点：%s', index, info)
                    return False
        return self.goto(target, timeout=gt, ignore_yaw=ignore_yaw,
                         arrive_dist=arrive_dist)

    def cancel(self):
        self.move_base.cancel_all_goals()
        self.stop_base()
        return True

    # ------------------- 单检测点任务 -------------------
    def _clear_costmaps(self, tag=''):
        """主动清 move_base 代价地图（清完留 0.4s 让下一帧规划用上新图）。

        上一检测点静止拍照时的残影会挂在局部代价地图上：move_base 要连续
        3 次规划失败（约 15s）才触发自己的清障恢复，期间任务看着就是"卡死"。
        返回是否真的调用了服务。
        """
        if self.clear_costmaps_client is None:
            return False
        try:
            self.clear_costmaps_client()
        except rospy.ServiceException as exc:
            rospy.logwarn('[清图] %s：调用失败 %s', tag, exc)
            return False
        rospy.loginfo('[清图] %s：已请求 /move_base/clear_costmaps', tag)
        rospy.sleep(0.4)
        return True

    # ------------------- 终点强制到达 -------------------
    def _force_reach_endpoint(self, index=15,
                              max_rounds=FORCE_ENDPOINT_ROUNDS,
                              arrive_dist=FORCE_ENDPOINT_ARRIVE,
                              budget=FORCE_ENDPOINT_BUDGET):
        """终点多轮兜底：激光脱困 → 清图 → 短超时重发，直到进 arrive_dist 圈。

        与"连续发两次 goto_via"的区别：
          1) 每轮先 _laser_escape()：终点失败的现场表现是"车贴墙 0.15m 余隙、
             DWA 一条合法轨迹都出不来"，不先把车挪出内切区，重发多少次都一样；
          2) 每轮清代价地图，丢掉贴板时留在局部图的激光残影；
          3) 单轮超时压到 FORCE_ENDPOINT_ROUND_TIMEOUT(15s)，不再每轮吃满 50s；
          4) 总预算 FORCE_ENDPOINT_BUDGET(60s)——3 分钟总限时，终点段不能无限试。
        全程只用激光保护的受控运动，不做 _drive_for 盲推（触碰围挡即终止）。
        """
        begin = rospy.get_time()
        no_move_rounds = 0

        def _dist_now():
            pose, _age, _src = self._current_pose(max_age=2.0)
            if pose is None:
                return None
            return hypot(GOALS[index][0] - pose[0], GOALS[index][1] - pose[1])

        for rnd in range(1, int(max_rounds) + 1):
            dist = _dist_now()
            if dist is not None and dist <= arrive_dist:
                rospy.loginfo('[终点兜底] 第 %d 轮前已进圈：距终点 %.2fm <= %.2fm',
                              rnd, dist, arrive_dist)
                return True
            if rospy.get_time() - begin >= budget:
                rospy.logwarn('[终点兜底] 预算 %.0fs 用尽（第 %d 轮前），停止兜底；'
                              '当前距终点 %s', budget, rnd,
                              'n/a' if dist is None else '%.2fm' % dist)
                return False

            rospy.logwarn('[终点兜底] 第 %d/%d 轮：距终点 %s，先激光脱困 → 清图 → '
                          '重发（单轮上限 %.0fs）', rnd, max_rounds,
                          'n/a' if dist is None else '%.2fm' % dist,
                          FORCE_ENDPOINT_ROUND_TIMEOUT)
            moved = self._laser_escape('终点兜底第%d轮' % rnd)
            if moved:
                no_move_rounds = 0
            else:
                no_move_rounds += 1
                if no_move_rounds >= 2:
                    rospy.logerr('[终点兜底] 连续 %d 轮激光脱困都推不动，'
                                 '四周没有可挪方向，放弃兜底', no_move_rounds)
                    return False
            self._clear_costmaps('终点兜底第%d轮' % rnd)
            if self.goto_via(index, ignore_yaw=True, arrive_dist=arrive_dist,
                             timeout=FORCE_ENDPOINT_ROUND_TIMEOUT):
                rospy.loginfo('[终点兜底] 第 %d 轮重发成功', rnd)
                return True
            rospy.logwarn('[终点兜底] 第 %d 轮失败：距终点 %s', rnd,
                          'n/a' if _dist_now() is None
                          else '%.2fm' % _dist_now())

        dist = _dist_now()
        ok = dist is not None and dist <= arrive_dist
        rospy.logwarn('[终点兜底] %d 轮结束：距终点 %s → %s', max_rounds,
                      'n/a' if dist is None else '%.2fm' % dist,
                      '算作到达' if ok else '仍未到达')
        return ok

    def _detection_targets(self, center):
        """中心点 + 沿墙面左右各 DETECT_BACKUP_OFFSET 的备用观测点。

        墙面方向 = 相机朝向(center yaw)再转 90°；备用点保持同一 yaw，
        仍然正对那面墙，只是左右挪开，避开"中心点被临时挡板压住"的情况。
        备用点只查"落点处车体放不放得下"，不查直线扫掠：去备点的实际路径
        由 move_base 自己规划（未必是直线），拿起点到终点的直线插值去筛
        会把本来能绕过去的备点全误杀。
        """
        x, y, yaw = center
        tangent = radians(yaw + 90.0)
        ux, uy = cos(tangent), sin(tangent)
        out = [('中心点', [x, y, yaw])]
        for side, sign in (('左备点', 1.0), ('右备点', -1.0)):
            target = [x + sign * DETECT_BACKUP_OFFSET * ux,
                      y + sign * DETECT_BACKUP_OFFSET * uy,
                      yaw]
            status, _clr = self._footprint_pose_status(target[0], target[1], yaw)
            if status != 'ok':
                rospy.loginfo('[兜底] %s (%.2f, %.2f) 落点车体%s，不采用',
                              side, target[0], target[1],
                              _COST_TEXT.get(status, status))
                continue
            out.append((side, target))
        return out

    def _nudge_to_free_side(self):
        """朝"四周里车体扫掠合法且余隙最大"的一侧挪 8~13cm，脱离膨胀边。

        走 move_base 的短目标（_execute_escape），仍受 DWA 与代价地图约束，
        不用开环 cmd_vel——赛制触碰围挡即终止，任何兜底都不能硬推。
        返回实际位移(米)。
        """
        pose, _age, _src = self._current_pose(max_age=1.0)
        if pose is None:
            rospy.logwarn('[兜底] 慢挪失败：拿不到当前位姿')
            return 0.0
        before = (pose[0], pose[1], pose[2])
        best = None
        for ang in (0.0, 90.0, -90.0, 180.0):
            t = radians(pose[2] + ang)
            cand = [pose[0] + DETECT_NUDGE_DIST * cos(t),
                    pose[1] + DETECT_NUDGE_DIST * sin(t),
                    pose[2]]
            status, clr = self._sweep_status(before, tuple(cand))
            if status != 'ok':
                continue
            if best is None or (clr if clr is not None else 0.0) > best[0]:
                best = (clr if clr is not None else 0.0, cand)
        if best is None:
            rospy.logwarn('[兜底] 前后左右 %.2fm 内都没有扫掠合法的落点，不慢挪',
                          DETECT_NUDGE_DIST)
            return 0.0
        rospy.loginfo('[兜底] 朝余隙 %.2fm 一侧慢挪（约 %.2fm）',
                      best[0], ESCAPE_MIN_MOVE)
        self._execute_escape(before, best[1])
        pose2, _age, _src = self._current_pose(max_age=1.0)
        moved = 0.0 if pose2 is None else hypot(pose2[0] - before[0],
                                                pose2[1] - before[1])
        rospy.loginfo('[兜底] 慢挪实际位移 %.2fm', moved)
        return moved

    def _align_to_yaw(self, yaw_deg, timeout=DETECT_ALIGN_TIMEOUT):
        """原地慢转对准 yaw_deg（闭环，收敛即退）。返回最终朝向误差(度)。

        只在原地余隙 >= min_turn_clearance 时才转：这个兜底发生在"已经贴近
        检测点"的时候，整圈旋转最容易用车角扫到挡板。
        余隙不够就保留当前朝向直接拍照（相机 FOV 远大于几度偏差）。
        """
        pose, _age, _src = self._current_pose(max_age=1.0)
        if pose is None:
            rospy.logwarn('[就近拍] 拿不到位姿，跳过原地对准')
            return None
        err = abs((yaw_deg - pose[2] + 180.0) % 360.0 - 180.0)
        clr = self.clearance(pose[0], pose[1])
        if clr is not None and clr < self.min_turn_clearance:
            rospy.logwarn('[就近拍] 原地余隙 %.2fm < %.2fm，不转向，'
                          '保留当前朝向（偏差 %.1f°）直接拍照',
                          clr, self.min_turn_clearance, err)
            return err
        _, yaw_tol = self._tolerances()
        tol_deg = degrees(yaw_tol)
        deadline = rospy.get_time() + timeout
        msg = Twist()
        while not rospy.is_shutdown() and rospy.get_time() < deadline:
            pose, _age, _src = self._current_pose(max_age=1.0)
            if pose is None:
                break
            err = (yaw_deg - pose[2] + 180.0) % 360.0 - 180.0
            if abs(err) <= tol_deg:
                break
            # 0.45 -> 0.60：现场 cmd wz=-0.39 时轮速只有 -0.09（麦轮反转侧
            # 顶不住静摩擦），给到 -0.85 才能跟到 -0.74。原地对准留在 0.45
            # 等于一直在死区里打滑，所以整体抬到 0.60。
            wz = 0.60 if err > 0 else -0.60
            if abs(err) < 12.0:
                # 最后 12° 降速系数 0.4 -> 0.7（0.60x0.7 = 0.42 rad/s）：
                # 按 0.4 会掉到 0.24，又回到死区，收尾阶段反而更慢更抖。
                wz *= 0.7
            msg.angular.z = wz
            self.pub.publish(msg)
            rospy.sleep(0.05)
        self.stop_base()
        final = abs((yaw_deg - pose[2] + 180.0) % 360.0 - 180.0) if pose else None
        rospy.loginfo('[就近拍] 原地对准结束：朝向偏差 %s（容差 %.1f°）',
                      'n/a' if final is None else '%.1f°' % final, tol_deg)
        return final

    def _reach_detection_point(self, point):
        """三级"不放弃"兜底，尽量把车弄到检测点附近。返回是否已进入拍照范围。

        1) 中心点：出发前清图 -> goto_via（含判路/中转/内建脱困）；
           失败则清图 + 朝空旷侧慢挪 8~13cm，再试一次；
        2) 中心点两次都失败：切左右备点（沿墙面 ±0.30m，单次限 28s），
           同样每点清图 + 失败慢挪再试一次；
        3) 全部导航失败：只要距中心 < DETECT_CLOSE_RANGE 就允许就地拍照，
           由 _detect_at 负责原地对准。
        """
        center = GOALS[point]
        deadline = rospy.get_time() + DETECT_BUDGET
        for idx, (tag, target) in enumerate(self._detection_targets(center)):
            for attempt in (1, 2):
                if rospy.get_time() >= deadline:
                    rospy.logwarn('[兜底] 本检测点预算 %.0fs 已用完，停止继续试'
                                  '（%s 第 %d 次）', DETECT_BUDGET, tag, attempt)
                    break
                if attempt == 2:
                    self._clear_costmaps('%s 重试' % tag)
                    if self._nudge_to_free_side() < ESCAPE_MIN_MOVE:
                        rospy.logwarn('[兜底] %s 慢挪无效，直接重发目标', tag)
                if idx == 0 and attempt == 1:
                    self._clear_costmaps('出发前')
                    ok = self.goto_via(point)
                else:
                    rospy.loginfo('[兜底] 前往%s %s（第 %d 次，超时 %.0fs）',
                                  tag, target, attempt, DETECT_RETRY_TIMEOUT)
                    ok = self.goto(target, timeout=DETECT_RETRY_TIMEOUT,
                                   param_name='_detect_retry_timeout')
                if ok:
                    rospy.loginfo('[兜底] %s 到位', tag)
                    return True
                dxy, _dyaw = self._pose_error(center)
                if dxy is not None and dxy <= DETECT_CLOSE_RANGE:
                    rospy.logwarn('[兜底] %s 未完全到位，但距中心 %.2fm '
                                  '<= %.2fm，转入就地拍照',
                                  tag, dxy, DETECT_CLOSE_RANGE)
                    return True
                rospy.logwarn('[兜底] %s 第 %d 次失败（余距 %s）', tag, attempt,
                              'n/a' if dxy is None else '%.2fm' % dxy)
        pose, _age, _src = self._current_pose(max_age=1.0)
        dxy = None if pose is None else hypot(pose[0] - center[0],
                                              pose[1] - center[1])
        if dxy is not None and dxy <= DETECT_CLOSE_RANGE:
            rospy.logwarn('[兜底] 三级兜底结束，距中心 %.2fm 仍在拍照范围', dxy)
            return True
        return False

    def _detect_at(self, point):
        """在当前位置对准后拍照识别，并收集线索。成功(含无线索)返回 True。"""
        center = GOALS[point]
        pose, _age, src = self._current_pose(max_age=1.0)
        if pose is None:
            rospy.logwarn('[检测区] goals[%s] 拿不到位姿（%s），跳过拍照', point, src)
            return False
        dist = hypot(pose[0] - center[0], pose[1] - center[1])
        if dist > DETECT_CLOSE_RANGE:
            rospy.logwarn('[检测区] goals[%d] 距中心 %.2fm > %.2fm，超出口袋范围，'
                          '不拍照', point, dist, DETECT_CLOSE_RANGE)
            return False
        self.stop_base()
        rospy.loginfo('[检测区] goals[%d] 距中心 %.2fm，偏差 (%+.3f, %+.3f)m，'
                      '开始就地对准 -> 拍照',
                      point, dist, pose[0] - center[0], pose[1] - center[1])
        yaw_error = self._align_to_yaw(center[2])
        if yaw_error is None:
            rospy.logwarn('[检测区] goals[%d] 对准失败，仍按当前朝向拍照', point)
        detect_result = self.detect_clue()
        if detect_result is None:
            rospy.logwarn('检测点 goals[%s] 未获得识别结果', point)
            return False

        rospy.loginfo('检测点 goals[%s] 识别结果: %s', point, detect_result)
        if detect_result == '无':
            rospy.logwarn('检测点 goals[%s] 无有效线索', point)
            return True

        try:
            task_id = int(detect_result)
        except ValueError:
            rospy.logwarn('检测结果不是有效数字: %s', detect_result)
            return False

        if task_id not in TASK_GOAL_MAP:
            rospy.logwarn('任务编号不在范围内: %s', task_id)
            return False

        self.task_numbers.append(task_id)
        rospy.loginfo('收集到任务编号: %s', task_id)
        self.tts_client('已检测第%d条线索为%d号' % (self.clue, task_id))
        self.clue += 1
        return True

    @log_calls()
    def mission(self, point):
        """导航到检测点并识别线索。成功(含无线索)返回 True，导航失败返回 False。

        与旧实现的区别（旧版一次 goto_via 返回 False 就直接跳过并永久放弃该点）：
          1) 出发前主动清图，清掉上一检测点拍照期间攒下的残影；
          2) 失败后清图 + 朝空旷侧慢挪 8~13cm 再试一次（仍走 move_base，
             不用开环 cmd_vel，绝不硬撞）；
          3) 仍失败则切该墙面左右 ±0.30m 的备用观测点；
          4) 只要距中心 < DETECT_CLOSE_RANGE(0.60m)，就地慢转对准后照常拍照，
             不再因为"没完全到容差内"而空手跳过。
        """
        rospy.loginfo('导航到检测点 → goals[%s] = %s', point, GOALS[point])
        if not self._reach_detection_point(point):
            rospy.logerr('检测点 goals[%s] 三级兜底后仍未进入拍照范围，跳过识别', point)
            label = POINTS.index(point) + 1 if point in POINTS else point
            self.tts_client('前往第%s个检测点失败' % label)
            return False
        return self._detect_at(point)

    # ------------------- 按线索访问任务点 -------------------
    def go_to_task_positions(self):
        rospy.loginfo('按线索顺序前往任务点: %s', self.task_numbers)
        arrived = 0
        for task_id in self.task_numbers:
            goal_index = TASK_GOAL_MAP.get(task_id)
            if goal_index is None:
                rospy.logwarn('任务编号 %s 无效，跳过', task_id)
                continue
            # 黄色任务点也只要求"车停进 38x32cm 的框"，不要求朝向：
            # 用 0.12m 的到达圈确保车身主体落在框内，同时省掉到点后原地转圈。
            if not self.goto_via(goal_index, ignore_yaw=True, arrive_dist=0.12):
                rospy.logwarn('前往任务点 %d 号失败，跳过', task_id)
                continue
            arrived += 1
            rospy.sleep(2)
            self.tts_client('已到达任务点%d号' % task_id)
        rospy.loginfo('任务点到达 %d/%d', arrived, len(self.task_numbers))
        return arrived

    # ------------------- 任务入口 -------------------
    def _run_mission(self):
        self.task_numbers = []
        self.clue = 1

        rospy.loginfo('接收到启动信号，开始执行任务')
        if self.template1_east_route:
            rospy.loginfo('[任务] 模板 1 东向路线已启用（第一检测点 → 第二检测点）')
        rospy.loginfo('[任务] 普通导航先试全局规划，中转回退：%s',
                      '允许' if self.enable_transit else '关闭')
        if self.grid is not None:
            arr, res, ox, oy = self.grid
            rospy.loginfo('[任务] 底图: %dx%d @ %.3fm/cell, origin=[%.2f, %.2f]',
                          arr.shape[1], arr.shape[0], res, ox, oy)
        self.tts_client('比赛开始')
        rospy.sleep(0.5)

        # 起点余隙不足时先直行一小段，避免"一发目标就整圈转"。
        # 'blocked' 与 'enough' 必须区分：余隙本来就够（或已关闭起步段）时
        # 继续发第一个检测点是对的；余隙不够又找不到起步点还硬发，只会
        # 从原地大角度转向、再落到整圈旋转恢复。
        kick_state = self._run_start_kick()
        if kick_state == 'blocked':
            rospy.logerr('[起步] 起点余隙不足且车头方向无可用起步点；'
                         '本轮不发送第一个检测点，请人工挪车或重新定位后重启任务')
            self.tts_client('起点余隙不足，请人工挪车')
            self.stop_base()
            return

        ok_points = 0
        for i, p in enumerate(POINTS):
            rospy.loginfo('\n======================================')
            rospy.loginfo('=== 开始处理第 %d 个检测点 ===', i + 1)
            rospy.loginfo('======================================\n')
            rospy.sleep(0.5)
            if self.mission(p):
                ok_points += 1
            rospy.sleep(1.0)

        rospy.loginfo('检测点完成 %d/%d，收集到线索: %s',
                      ok_points, len(POINTS), self.task_numbers)

        # 不管认到几条线索都必须跑到终点：旧实现这里直接 return，连终点分
        # 一起丢掉。线索为 0 只影响任务点，不影响终点。
        if not self.task_numbers:
            rospy.logerr('未收集到任何有效线索：跳过任务点，直接跑终点（保住终点分）')
            self.tts_client('未识别到线索，直接前往终点')
        else:
            self.go_to_task_positions()

        # 终点免对朝向：直接开进 0.18m 圈就停，不再"到点再转一圈对 180°"。
        # 终点前那段通道很窄，转圈最容易用车角扫到围栏（触碰即终止）。
        if not self.goto_via(15, ignore_yaw=True, arrive_dist=0.18):
            # 第二手：清图 + 朝空旷侧慢挪后重发
            # （终点已在上面 ignore_yaw=True 进 9 号格 0.18m 圈即停）
            rospy.logwarn('第一次前往终点失败，清图 + 慢挪后重试一次')
            self._clear_costmaps('终点重试')
            self._nudge_to_free_side()
            if not self.goto_via(15, ignore_yaw=True, arrive_dist=0.18):
                # 第三手：多轮"激光脱困 → 清图 → 短超时重发"。只有它也失败才认输，
                # 因为终点分是整场最后一块分，早放弃等于白跑。
                rospy.logerr('两次前往终点均失败，转终点强制到达兜底')
                if not self._force_reach_endpoint(15):
                    rospy.logerr('终点强制到达兜底仍失败，停止任务')
                    self.tts_client('前往终点失败')
                    self.stop_base()
                    return

        # 原来这里调 end1827()：_drive_for(0.7, vy=-0.379) 横移 +
        # _drive_for(1.2, vx=0.45) 前进，是依赖"车头朝 180°"的开环动作。
        # 现在已经免对朝向进圈停车，朝向是随机的，再开环横移/前进就是
        # 闭着眼撞围栏，且赛制触碰围挡即终止。改成直接停稳播报。
        self.stop_base()
        rospy.loginfo('[终点] 已进入终点位置圈，停车等待（不再执行开环 end1827）')
        self.tts_client('已到达终点')

    def start_mission_callback(self, msg):
        if not ('start' in msg.data or '比赛开始' in msg.data or '游戏开始' in msg.data):
            return
        if self._running:
            rospy.logwarn('任务正在执行，忽略重复启动信号')
            return
        self._running = True
        try:
            self._run_mission()
        except rospy.ROSInterruptException:
            rospy.logwarn('任务被中断')
            raise
        except Exception as exc:  # 兜底：任何异常都要先停车
            rospy.logerr('任务异常终止: %s', exc)
            self.stop_base()
        finally:
            self._running = False


def main():
    rospy.init_node('navigation_demo')

    # 每次运行一个独立日志文件（logs/run_<时间戳>_p<pid>.log），
    # 单文件按 ~log_max_mb 轮转，跨运行按 ~log_keep_days/~log_max_files 清理。
    # 参数：_log_dir（默认 <仓库>/logs）、_log_level=debug|info|warn|error、
    #       _log_max_mb=5、_log_backup_count=3、_log_keep_days=7、
    #       _log_max_files=30、_log_console=false（roslaunch 已负责屏幕输出）
    setup_run_logger(
        base_dir=os.path.dirname(os.path.abspath(__file__)),
        log_dir=rospy.get_param('~log_dir', ''),
        level=rospy.get_param('~log_level', 'info'),
        max_bytes=int(float(rospy.get_param('~log_max_mb', 5.0)) * 1024 * 1024),
        backup_count=int(rospy.get_param('~log_backup_count', 3)),
        keep_days=float(rospy.get_param('~log_keep_days', 7.0)),
        max_files=int(rospy.get_param('~log_max_files', 30)),
        console=bool(rospy.get_param('~log_console', False)),
        node='navigation_demo')

    rospy.loginfo('导航节点初始化成功，等待语音唤醒信号...')
    navi = NavigationDemo()
    log_state('导航参数',
              goal_timeout=navi.goal_timeout,
              transit_timeout=navi.transit_timeout,
              enable_transit=navi.enable_transit,
              template1_east_route=navi.template1_east_route,
              template1_via=navi.template1_via or '(默认 %s)' % (TEMPLATE1_EAST_VIA,),
              template1_route=navi.template1_route or '(未配置，用格号)',
              grid_origin=navi.grid_origin or '(未标定)',
              grid_heading=navi.grid_heading,
              detect_backoff=navi.detect_backoff,
              start_kick=navi.start_kick,
              min_turn_clearance=navi.min_turn_clearance,
              xy_tol=navi.xy_tol, yaw_tol=navi.yaw_tol)
    if navi.template1_east_route and navi.grid_transform is None:
        # 原来是 logfatal + return：格网标定缺失/格式错时整个程序直接不启动，
        # 连语音唤醒都不监听，等于 0 分。改成关掉东向路线继续跑完整流程：
        # 所有依赖 template1_east_route 的分支（第 11 点东向出口、_run_mission
        # 的模板1流程）都在这个 flag 下，置 False 就退回普通路线。
        rospy.logerr('[模板1] 格网标定无效（_grid_origin/_grid_heading 缺失或格式错），'
                     '已关闭东向路线继续运行；请核对 '
                     '_grid_origin:="x,y" 与 _grid_heading:=度')
        navi.template1_east_route = False
    rospy.loginfo('[启动] 主控 %s，模板1东向路线=%s', os.path.abspath(__file__),
                  '启用' if navi.template1_east_route else '关闭')
    rospy.Subscriber('/start_mission', String, navi.start_mission_callback)
    rospy.spin()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
