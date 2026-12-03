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
  * 视觉服务返回 success=False（采集失败/云端失败）时按"无线索"处理并记录原因。
'''
import actionlib
import rospy
from actionlib_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from math import cos, pi, sin
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from std_msgs.msg import String
from std_srvs.srv import Trigger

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
GOALS = [
    [1.1, 1.35, 270.0],     # 0  任务点 31
    [1.1, 1.85, 270.0],     # 1  任务点 32
    [1.1, 2.3, 270.0],      # 2  任务点 33
    [1.2, 1.35, 270.0],     # 3  任务点 40
    [1.2, 1.85, 270.0],     # 4  任务点 41
    [1.2, 2.3, 270.0],      # 5  任务点 42
    [2.0, 1.35, 270.0],     # 6  任务点 49
    [2.0, 1.85, 270.0],     # 7  任务点 50
    [2.0, 2.3, 270.0],      # 8  任务点 51
    [1.4, 1.4, 0.0],        # 9  中转点
    [0.27, 1.75, 180.0],    # 10 检测点 4
    [1.65, 3.15, 90.0],     # 11 检测点 3
    [2.88, 1.85, 0.0],      # 12 检测点 2
    [1.58, 0.35, -90.0],    # 13 检测点 1
    [1.111, 1.238, 0.0],    # 14 中转点(暂未使用)
    [0.4, 2.95, 180.0],     # 15 终点
    [2.88, 1.67, 130.0],    # 16 备用点
    [1.5, 3.03, 225.0],     # 17 备用点
]


class NavigationDemo(object):
    def __init__(self):
        self.set_pose_pub = rospy.Publisher(
            '/initialpose', PoseWithCovarianceStamped, queue_size=5)
        self.arrive_pub = rospy.Publisher('/voicewords', String, queue_size=10)
        self.pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)

        self.goal_timeout = rospy.get_param('~goal_timeout', 35.0)
        self.align_duration = rospy.get_param('~align_duration', 10)
        self.align_speed = rospy.get_param('~align_speed', 0.4)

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

    # ------------------- 导航回调 -------------------
    def _done_cb(self, status, result):
        rospy.loginfo('导航完成! status=%s result=%s', status, result)
        self.arrive_pub.publish('arrived to target point')

    def _active_cb(self):
        rospy.loginfo('[Navi] 导航已激活')

    def _feedback_cb(self, feedback):
        pass

    def _align_heading(self, target_angle):
        """到点后按目标朝向做一次短促对齐（DWA 角容差过小，靠它兜底）。"""
        if abs(target_angle) <= 4.0:
            return
        msg = Twist()
        msg.angular.z = self.align_speed if target_angle > 0 else -self.align_speed
        try:
            for _ in range(self.align_duration):
                self.pub.publish(msg)
                rospy.sleep(0.05)
        finally:
            self.stop_base()

    # ------------------- 导航到目标点 -------------------
    def goto(self, p):
        """导航到 [x, y, yaw]；成功返回 True，超时/失败/取消返回 False。"""
        rospy.loginfo('[Navi] 前往目标点: %s', p)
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

        finished = self.move_base.wait_for_result(rospy.Duration(self.goal_timeout))
        if not finished:
            self.move_base.cancel_goal()
            rospy.logwarn('[Navi] 导航超时(%.0fs)，已取消目标: %s', self.goal_timeout, p)
            self.stop_base()
            return False

        state = self.move_base.get_state()
        if state != GoalStatus.SUCCEEDED:
            rospy.logwarn('[Navi] 导航未成功 state=%s，目标: %s', state, p)
            self.stop_base()
            return False

        rospy.loginfo('[Navi] 到达目标点 %s', p)
        self._align_heading(p[2])
        return True

    def cancel(self):
        self.move_base.cancel_all_goals()
        self.stop_base()
        return True

    # ------------------- 单检测点任务 -------------------
    def mission(self, point):
        """导航到检测点并识别线索。成功(含无线索)返回 True，导航失败返回 False。"""
        rospy.loginfo('导航到检测点 → goals[%s] = %s', point, GOALS[point])
        if not self.goto(GOALS[point]):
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
            if not self.goto(GOALS[goal_index]):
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
        self.tts_client('比赛开始')
        rospy.sleep(0.5)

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

        if not self.goto(GOALS[15]):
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
