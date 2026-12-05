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
  * 中转点只对"底图上确实被挡"的路段生效（TRANSIT_GATE 判据格 +
    TRANSIT_CORRIDOR 直连走廊体素遍历，含 ±0.18m 带宽、未知格/出图保守判挡）：
    底图把挡板擦掉后会自动直连；反过来，
    现场还有挡板就必须加载补写过挡板的底图（my_map2_with_barriers.yaml），
    否则静态地图看不见它，只能等局部代价地图事后避让，撞点必然慢半拍。
  * 任务开始前读 /amcl_pose 与 /map 计算起点余隙：小于车体外接半径(默认
    0.255m) 时原地转不出去，先沿车头方向直行 0.35~0.80m 再转向（起步段）。
  * 视觉服务返回 success=False（采集失败/云端失败）时按"无线索"处理并记录原因。
'''
import actionlib
import numpy as np
import os
import rospy
import sys
from actionlib_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from math import atan2, cos, degrees, floor, hypot, pi, sin
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String

# 到点核对要用 map->base_link 的实时值与新鲜度，复用仓库里的 tf_lite
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'src', 'robot_slam', 'scripts'))
from tf_lite import TfBuffer, yaw_of  # noqa: E402

from std_srvs.srv import Trigger  # noqa: E402

# 自定义 TTS 语音播报服务接口
from TTS_audio.srv import StringService, StringServiceRequest


def yaw_to_quaternion(yaw):
    """仅绕 z 轴旋转的四元数，替代 tf.transformations（Melodic 下 tf2_py 无 py3 扩展）。"""
    return 0.0, 0.0, sin(yaw / 2.0), cos(yaw / 2.0)

# ==================== 常量配置 ====================
# 检测点(对应 goals 下标)
POINTS = [10, 11, 12, 13]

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
    [1.2, 1.2, 270.0],     # 0  任务点 31（格 31 中心）
    [1.2, 1.6, 270.0],     # 1  任务点 32（格 32 中心）
    [1.2, 2.0, 270.0],     # 2  任务点 33（格 33 中心）
    [1.6, 1.2, 270.0],     # 3  任务点 40（格 40 中心）
    [1.6, 1.6, 270.0],     # 4  任务点 41（格 41 中心）
    [1.6, 2.0, 270.0],     # 5  任务点 42（格 42 中心）
    [2.0, 1.2, 270.0],     # 6  任务点 49（格 49 中心）
    [2.0, 1.6, 270.0],     # 7  任务点 50（格 50 中心）
    [2.0, 2.0, 270.0],     # 8  任务点 51（格 51 中心）
    [1.4, 1.4, 0.0],        # 9  中转点
    [0.4, 1.6, 180.0],     # 10 检测点 1（格 14 中心，朝 -X 墙）
    [1.6, 2.8, 90.0],      # 11 检测点 2（格 44 中心，朝 +Y 墙）
    [2.8, 1.6, 0.0],       # 12 检测点 3（格 68 中心，朝 +X 墙）
    [1.6, 0.4, -90.0],     # 13 检测点 4（格 38 中心，朝 -Y 墙）
    [1.111, 1.238, 0.0],    # 14 中转点(暂未使用)
    [0.4, 2.95, 180.0],     # 15 终点
    [2.88, 1.67, 130.0],    # 16 备用点（旧格网，检测点改格心后暂未同步）
    [1.5, 3.03, 225.0],     # 17 备用点（旧格网，检测点改格心后暂未同步）
]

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
# 用含 padding 的外接圆 0.255m 逐段复核（route_check.py --pos 每段一次）：
#   0.4,1.6   -> 0.30,1.30   余隙 0.597m  OK
#   0.30,1.30 -> 0.76,0.84   余隙 0.297m  OK
#   0.76,0.84 -> 2.24,0.84   余隙 0.260m  贴边（仅多 5mm）
#   2.24,0.84 -> 2.38,1.12   余隙 0.242m  ← 低于 0.255m，这一段仍要改
#   2.38,1.12 -> 2.38,2.70   余隙 0.280m  OK
#   2.38,2.70 -> 1.6,2.8     余隙 0.300m  OK
# 南侧通道净宽约 0.52m，2×0.255=0.510m —— 只有 1cm 富余，属于"擦着过"：
# padding 再回 0.03 就会整条走不通（2×0.277=0.554 > 0.52）。
# 段 3 还差 13mm，建议改成两段折线或改走北侧；先用命令复核再上车：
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
#      车体半宽 + footprint_padding 做 ±0.18m 带宽检查。任何一格被占用、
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

# 超时后的"还要多久"估算用速度：本轮日志前进时轮速反馈中位数 0.07~0.08 m/s，
# 取 0.07 做保守估计，只用于打印建议值，不参与任何控制。
TIMEOUT_ETA_SPEED = 0.07

# 到点容差的回退值（参数服务器读不到时使用），与 dwa_local_planner_params.yaml 一致
DEFAULT_XY_TOL = 0.15
DEFAULT_YAW_TOL = 0.06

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
        # 名义 0.36x0.30 加 1.5cm padding 后 = hypot(0.195, 0.165) = 0.255m；
        # 写大了（0.277/0.291）会把本来能转的起点判成"转不出去"，
        # 写小了（0.234）会漏报"余隙不够、一转就蹭"。
        self.min_turn_clearance = rospy.get_param('~min_turn_clearance', 0.255)
        self.start_waypoint = rospy.get_param('~start_waypoint', '')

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

        self.move_base = actionlib.SimpleActionClient('move_base', MoveBaseAction)
        if not self.move_base.wait_for_server(rospy.Duration(60)):
            rospy.logerr('move_base 在 60s 内未就绪，导航功能不可用')

        rospy.loginfo('等待视觉检测服务 /fruit_detection 可用...')
        rospy.wait_for_service('/fruit_detection', timeout=20)
        self.fruit_detection_service = rospy.ServiceProxy('/fruit_detection', Trigger)
        rospy.loginfo('视觉检测服务连接成功')

        rospy.loginfo('等待 TTS 服务 /tts_service 可用...')
        rospy.wait_for_service('tts_service', timeout=20)
        self.tts_service = rospy.ServiceProxy('tts_service', StringService)
        rospy.loginfo('TTS 服务连接成功')

        # 任务状态
        self.task_numbers = []
        self.clue = 1
        self._running = False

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

        起点余隙小于车体外接半径时（实测 (0.03, 0.03) 只有 0.180m < 0.255m），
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
    def goto(self, p, timeout=None, param_name='_goal_timeout'):
        """导航到 [x, y, yaw]；成功返回 True，超时/失败/取消返回 False。

        param_name 只用于超时建议文案：直连段由 _goal_timeout 控制，
        中转/起步段由 _transit_timeout 控制，推荐错参数改了也不生效。
        """
        timeout = self.goal_timeout if timeout is None else timeout
        rospy.loginfo('[Navi] 前往目标点: %s（超时 %.0fs，参数 %s）',
                      p, timeout, param_name)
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

        self.move_base.send_goal(
            goal, self._done_cb, self._active_cb, self._feedback_cb)

        finished = self.move_base.wait_for_result(rospy.Duration(timeout))
        if not finished:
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

    def goto_via(self, index):
        """先依次走 TRANSIT[index] 的中转点，再走 GOALS[index]。

        中转点(出口)失败时：取消目标、停车、记录位姿偏差，然后放弃这个目标。
        不再"失败就改发远端目标"——那样一次出口失败会接连触发后面几个远端
        目标，车还卡在原地时只是白白再超时一次。
        """
        if not self.enable_transit or index not in TRANSIT:
            return self.goto(GOALS[index])
        if not self._transit_needed(index):
            return self.goto(GOALS[index])

        waypoints = TRANSIT[index]
        rospy.loginfo('[Navi] goals[%s] 走中转路线，共 %d 段', index, len(waypoints))
        for i, wp in enumerate(waypoints):
            rospy.loginfo('[Navi] 中转点 %d/%d: %s', i + 1, len(waypoints), wp)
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
        return self.goto(GOALS[index])

    def cancel(self):
        self.move_base.cancel_all_goals()
        self.stop_base()
        return True

    # ------------------- 单检测点任务 -------------------
    def mission(self, point):
        """导航到检测点并识别线索。成功(含无线索)返回 True，导航失败返回 False。"""
        rospy.loginfo('导航到检测点 → goals[%s] = %s', point, GOALS[point])
        if not self.goto_via(point):
            rospy.logerr('检测点 goals[%s] 导航失败，跳过识别', point)
            label = POINTS.index(point) + 1 if point in POINTS else point
            self.tts_client('前往第%s个检测点失败' % label)
            return False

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

    # ------------------- 按线索访问任务点 -------------------
    def go_to_task_positions(self):
        rospy.loginfo('按线索顺序前往任务点: %s', self.task_numbers)
        arrived = 0
        for task_id in self.task_numbers:
            goal_index = TASK_GOAL_MAP.get(task_id)
            if goal_index is None:
                rospy.logwarn('任务编号 %s 无效，跳过', task_id)
                continue
            if not self.goto_via(goal_index):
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
        rospy.loginfo('[任务] 中转绕行: %s',
                      '按 /map 判据格+直连走廊自动判断' if self.enable_transit
                      else '已关闭(_enable_transit:=false)，全部直连')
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

        if not self.task_numbers:
            rospy.logerr('未收集到任何有效线索，任务终止')
            self.tts_client('未识别到线索，任务终止')
            self.stop_base()
            return

        self.go_to_task_positions()

        if not self.goto_via(15):
            rospy.logerr('前往终点失败，停止任务')
            self.tts_client('前往终点失败')
            self.stop_base()
            return

        self.end1827()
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
    rospy.loginfo('导航节点初始化成功，等待语音唤醒信号...')
    navi = NavigationDemo()
    rospy.Subscriber('/start_mission', String, navi.start_mission_callback)
    rospy.spin()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
