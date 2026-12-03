#!/usr/bin/env python2
# -*- coding: utf-8 -*-
'''
Copyright (c) [Zachary]
本代码受版权法保护，未经授权禁止任何形式的复制、分发、修改等使用行为。
Author:Zachary
'''
# ==================== 导入依赖库/ROS消息 ====================
import rospy                                     # ROS 核心Python库
import actionlib                                 # ROS动作库(用于导航)
from actionlib_msgs.msg import *                 # 导航状态消息
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal   # 导航动作/目标消息
from nav_msgs.msg import Path                    # 路径消息(未使用)
from geometry_msgs.msg import PoseWithCovarianceStamped   # 初始位姿消息
from tf.transformations import quaternion_from_euler   # 欧拉角转四元数(姿态计算)
from math import pi                              # 圆周率
from std_msgs.msg import String, Int32           # 标准字符串/整数消息
from ar_track_alvar_msgs.msg import AlvarMarkers # 二维码标签识别消息(未使用)
from geometry_msgs.msg import Twist              # 机器人速度控制消息，改速度
from geometry_msgs.msg import Point              # 坐标点消息(未使用)
import sys, os, time                             # 系统/时间库
import dynamic_reconfigure.client               # 动态参数配置(未使用)
from std_srvs.srv import Trigger, TriggerRequest # 标准服务消息(视觉检测调用)
# 自定义 TTS 语音播报服务接口
from TTS_audio.srv import StringService, StringServiceRequest

# ==================== 全局变量定义 ====================
time_val = 1          # 机器人终点动作计时变量
clue = 1              # 线索计数(第1条、第2条线索...)
# 预设的【检测点】索引列表(对应launch文件中的导航点位)
points=[10,11,12,13]#也就是坐标点
#points=[13,12,11,10]
# 存储视觉识别到的【任务编号】(1-9)
task_numbers = []#9个任务点
# 点位语音文件映射(未使用，代码中用的是文本播报)
point_audio = {
    12: "/home/abot/demo/src/robot_slam/mp3/01.mp3",
    13: "/home/abot/demo/src/robot_slam/mp3/02.mp3",
    14: "/home/abot/demo/src/robot_slam/mp3/03.mp3",
    15: "/home/abot/demo/src/robot_slam/mp3/04.mp3"
}
goals = [
    #注意改非任务点和终点

   #[1.111, 1.238, 270.0],     #31
   # [1.115, 1.785, 270.0],     #32
    #[1.115, 2.174, 270.0],     #33
   # [1.556, 1.238, 270.0],     #40
   # [1.556, 1.785, 270.0],     # 41
   # [1.556, 2.174, 270.0],     # 42
   # [2.001, 1.238, 270.0],     #49
   # [2.001, 1.785, 270.0],     #50
   # [2.001, 2.174, 270.0],     #51
    #[1.4, 1.4, 0.0],
   # [1.55, 0.35, -90.0],   # 10  检测点1
   # [2.88, 1.67, 0.0],  # 11  检测点2
   # [1.46, 2.95, 90.0],   # 12  检测点3
   # [0.25, 1.59, 180.0],   # 13  检测点4

    [1.1, 1.35, 270.0],     #31
    [1.1, 1.85, 270.0],     #32
    [1.1, 2.3, 270.0],     #33
    [1.2, 1.35, 270.0],     #40
    [1.2, 1.85, 270.0],     # 41
    [1.2, 2.3, 270.0],     # 42
    [2.0, 1.35, 270.0],     #49
    [2.0, 1.85, 270.0],     #50
    [2.0, 2.3, 270.0],     #51
    [1.4, 1.4, 0.0],
    [0.27, 1.75, 180.0],   # 10  检测点4
    [1.65, 3.15, 90.0],  # 11  检测点3
    [2.88, 1.85, 0.0],   # 12  检测点2
    [1.58, 0.35, -90.0],   # 13  检测点1
    [1.111, 1.238, 0.0],   # 14  中转点,没用到暂时

    #[0.25,2.50, 90.0],     # 15  终点7,8点进
    [0.4, 2.95, 180.0],    #终点18,27点进

    [2.88, 1.67, 130.0],
    [1.5, 3.03, 225.0]
]
# ==================== 核心导航类定义 ====================
class navigation_demo:
    # 构造函数：初始化节点、发布者、订阅者、服务客户端
    def __init__(self):
        # 1. 发布者：设置机器人初始位姿(地图坐标系)
        self.set_pose_pub = rospy.Publisher('/initialpose', PoseWithCovarianceStamped, queue_size=5)
        # 2. 发布者：播报到达消息(未使用)
        self.arrive_pub = rospy.Publisher('/voicewords', String, queue_size=10)

        # 3. 导航动作客户端：连接move_base(ROS官方导航模块)
        self.move_base = actionlib.SimpleActionClient("move_base", MoveBaseAction)
        # 等待导航服务启动(超时60秒)
        self.move_base.wait_for_server(rospy.Duration(60))
        # 4. 发布者：控制机器人底盘速度(前进/旋转/平移)
        self.pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1000)

        # 5. 连接【视觉大模型检测服务】还有这里
        rospy.loginfo("等待视觉大模型检测服务 /fruit_detection 可用...")
        rospy.wait_for_service('/fruit_detection', timeout=20)
        self.fruit_detection_service = rospy.ServiceProxy('/fruit_detection', Trigger)
        rospy.loginfo("视觉大模型检测服务连接成功！")

        # 6. 连接【TTS语音播报服务】
        rospy.loginfo("等待 TTS 服务 /tts_service 可用...")
        rospy.wait_for_service('tts_service', timeout=20)
        self.tts_service = rospy.ServiceProxy('tts_service', StringService)
        rospy.loginfo("TTS服务连接成功！")

    # ------------------- TTS语音播报客户端 -------------------
    def tts_client(self, text):
        """
        功能：调用语音服务播报文本
        适配：自定义TTS服务，参数为data字段
        :param text: 要播报的中文文本
        """
        # Python2中文编码兼容
        if isinstance(text, unicode):
            text = text.encode('utf-8')
        try:
            # 构造语音服务请求
            request = StringServiceRequest()
            request.data = text  # 服务接收的关键字段
            response = self.tts_service(request)
            rospy.loginfo("TTS播报成功: %s | 响应: %s" % (text, response.result))
            return True
        except rospy.ServiceException as e:
            rospy.logerr("TTS服务调用失败: %s" % str(e))
            return False

    # ------------------- 调用视觉检测服务 -------------------
    def call_fruit_detection_service(self):
    	"""
   	功能：调用视觉服务识别线索(返回数字,计算结果)
    	"""
    	try:
            # 设置参数: 启动检测
            rospy.set_param('/detect', 1)
            rospy.sleep(0.5)
            # 调用服务并获取识别结果
            response = self.fruit_detection_service()
            rospy.loginfo("视觉大模型识别结果: %s" % response.message)
            return response.message
    	except rospy.ServiceException as e:
            rospy.logerr("视觉大模型服务调用失败: %s" % e)
            return "无"

    # ------------------- 机器人终点动作(看进终点的路径) -------------------
    def end(self):
        msg = Twist()
        msg.linear.x = 1.0  # 后退
        msg.linear.y = 0.0
        msg.angular.z = 0.0
        start = rospy.get_time()
        while rospy.get_time() - start < 1.2:
            self.pub.publish(msg)
            rospy.sleep(0.05)
        msg.linear.x = 0
        self.pub.publish(msg)
    def end78(self):
        msg = Twist()
        msg.linear.x = 0.0  # 后退
        msg.linear.y = 0.379
        msg.angular.z = 0.0
        start = rospy.get_time()
        while rospy.get_time() - start < 0.5:
            self.pub.publish(msg)
            rospy.sleep(0.05)
        msg.linear.x = 0
        self.pub.publish(msg)
        rospy.loginfo("终点：等待 0.5 秒")
        rospy.sleep(0.5)
        rospy.loginfo("终点：开始侧移")
        msg.linear.y = 0.0  # 侧移
        msg.linear.x = 0.45
        msg.angular.z = 0.0
        # 侧移 1.0 秒
        start = rospy.get_time()
        while rospy.get_time() - start < 2.0:
            self.pub.publish(msg)
            rospy.sleep(0.05)
        
        # 最终停止
        msg.linear.y = 0
        self.pub.publish(msg)

    def end1827(self):
        msg = Twist()
        msg.linear.x = 0.0  # 后退
        msg.linear.y = -0.379
        msg.angular.z = 0.0
        start = rospy.get_time()
        while rospy.get_time() - start < 0.7:
            self.pub.publish(msg)
            rospy.sleep(0.05)
        msg.linear.x = 0
        self.pub.publish(msg)
        rospy.loginfo("终点：等待 0.5 秒")
        rospy.sleep(0.5)
        rospy.loginfo("终点：开始侧移")
        msg.linear.y = 0.0  # 侧移
        msg.linear.x = 0.45
        msg.angular.z = 0.0
        # 侧移 1.0 秒
        start = rospy.get_time()
        while rospy.get_time() - start < 1.2:
            self.pub.publish(msg)
            rospy.sleep(0.05)
        
        # 最终停止
        msg.linear.y = 0
        self.pub.publish(msg)
    # ------------------- 设置初始位姿 -------------------
    def set_pose(self, p):
        """
        功能：告诉机器人在地图中的初始坐标
        :param p: [x 坐标, y 坐标, 朝向角度]
        """
        if self.move_base is None:
            return False
        x, y, th = p
        # 构造位姿消息
        pose = PoseWithCovarianceStamped()
        pose.header.stamp = rospy.Time.now()
        pose.header.frame_id = 'map'

        pose.pose.pose.position.x = x
        pose.pose.pose.position.y = y

        # 欧拉角(角度) → 四元数(ROS姿态标准格式)
        q = quaternion_from_euler(0.0, 0.0, th / 180.0 * pi)
        pose.pose.pose.orientation.x = q[0]
        pose.pose.pose.orientation.y = q[1]
        pose.pose.pose.orientation.z = q[2]
        pose.pose.pose.orientation.w = q[3]

        # 发布初始位姿
        self.set_pose_pub.publish(pose)
        return True

    # ------------------- 导航回调函数 -------------------
    def _done_cb(self, status, result):
        """导航完成后自动调用"""
        rospy.loginfo("导航完成! status=%s result=%s" % (status, result))
        self.arrive_pub.publish("arrived to target point")

    def _active_cb(self):
        """导航开始时自动调用"""
        rospy.loginfo("[Navi] 导航已激活")

    def _feedback_cb(self, feedback):
        """导航过程中实时反馈(无需处理)"""
        pass
    # ------------------- 核心：导航到目标点 -------------------
    def goto(self, p):
        """
        功能：导航到指定坐标

        :param p: [x, y, 朝向角度]
        """
        rospy.loginfo("[Navi] 前往目标点: %s" % p)
        from geometry_msgs.msg import PoseStamped
        reset_goal = PoseStamped()
        reset_goal.header.frame_id = "map"
        # 构造导航目标消息
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = 'map'
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = p[0]
        goal.target_pose.pose.position.y = p[1]
        goal.target_pose.pose.position.z = 0.0
        # 姿态转换
        q = quaternion_from_euler(0.0, 0.0, p[2] / 180.0 * pi)
        goal.target_pose.pose.orientation.x = q[0]
        goal.target_pose.pose.orientation.y = q[1]
        goal.target_pose.pose.orientation.z = q[2]
        goal.target_pose.pose.orientation.w = q[3]

        # 发送导航目标并绑定回调
        self.move_base.send_goal(goal, self._done_cb, self._active_cb, self._feedback_cb)
        # 等待导航结果(超时30秒)
        result = self.move_base.wait_for_result(rospy.Duration(35))
        if not result:
            self.move_base.cancel_goal()
            rospy.loginfo("导航超时，取消目标")
            return False
        else:
            # 判断是否成功到达
            if self.move_base.get_state() == GoalStatus.SUCCEEDED:
                rospy.loginfo("到达目标点 %s 成功！" % p)
                # 抵达后强制原地转向对齐目标角度
		rospy.sleep(0.2) 
                twist = Twist()
                target_angle = p[2]
                if abs(target_angle) > 4:
                    twist.angular.z = 0.4 if target_angle > 0 else -0.4
                    for _ in range(10):
                        self.pub.publish(twist)
                        rospy.sleep(0.05)
        		twist.angular.z = 0
                    self.pub.publish(twist)
                return True

    # ------------------- 取消导航 -------------------
    def cancel(self):
        self.move_base.cancel_all_goals()
        return True
    # ------------------- 单个检测点完整任务逻辑 -------------------
    def mission(self, point):
        """
        单个检测点执行流程：
        1. 导航到检测点
        2. 视觉识别线索
        3. 语音播报线索
        4. 保存线索编号
        """
        global clue, id, find_id
        id = 0
        find_id = 0
        rospy.sleep(0.1)
        rospy.loginfo("导航到检测点 → 目标点索引%s" % point)
        # 步骤1: 导航到预设检测点
        self.goto(goals[point])

        # 步骤2: 调用视觉检测
        detect_result = self.call_fruit_detection_service()
        rospy.loginfo("当前检测点%s结果: %s" % (point, detect_result))

        # 步骤3: 处理识别结果
        if detect_result != "无":
            try:
                # 转换为数字(任务编号1-9)
                task_id = int(detect_result)
                if task_id in [31, 32, 33, 40, 41, 42, 49, 50, 51]:
                    # 保存有效线索
                    task_numbers.append(task_id)
                    rospy.loginfo("收集到任务编号: %s" % task_id)

                    # 语音播报: 已检测第X条线索为X号
                    tts_text = u"  已检测第%d条线索为%d号  " % (clue, task_id)
                    self.tts_client(tts_text)
                    clue += 1  # 线索计数+1
                else:
                    rospy.logwarn("任务编号超出范围: %s" % task_id)
            except ValueError:
                rospy.logwarn("检测结果不是有效数字: %s" % detect_result)

        # 重置标记
        id = 0
        find_id = 0
    # ------------------- 执行识别 -------------------
    def recognize(self, p):
        self.mission(p)
        return True

    # ------------------- 按线索导航到任务点 -------------------
    def go_to_task_positions(self):
        """
        按识别到的线索，依次导航到对应任务点
        """
        rospy.loginfo("开始按顺序前往任务位置: %s" % task_numbers)
        # 遍历所有线索
        for idx, task_id in enumerate(task_numbers):
            
	    task_map = {
            	31: 1,
            	32: 2,
            	33: 3,
            	40: 4,
            	41: 5,
            	42: 6,
            	49: 7,
            	50: 8,
           	51: 9
      	    }
 	    if task_id in task_map:
		task_num = task_map[task_id]
                # 导航到线索对应的任务点
		goal_index =  task_num - 1
                self.goto(goals[goal_index])
                rospy.sleep(2)
                # 语音播报到达任务点
                tts_text = u"  已到达任务点%d号  " % task_id
                self.tts_client(tts_text)
		rospy.loginfo("  已到达任务点%d号  " % task_id)
            else:
                rospy.logwarn("任务编号%s无效，跳过" % task_id)
    # ------------------- 任务启动回调 -------------------
    def start_mission_callback(self, msg):
        """
        订阅/start_mission话题，收到"start"消息后执行全套任务
        """
        if msg.data == "start" or "比赛开始" in msg.data or "游戏开始" in msg.data:
            rospy.loginfo("接收到语音唤醒的启动信号，开始执行任务！")
            self.tts_client(u"    比赛开始    ")
            rospy.sleep(0.5)
	    #self.end()
            # 执行所有检测点任务（宽松版）
            for i, p in enumerate(points):
                rospy.loginfo("\n======================================")
                rospy.loginfo("=== 开始处理第 %s 个检测点 ===" % (i+1))
                rospy.loginfo("======================================\n")
                rospy.sleep(0.5)
                self.recognize(p)
                rospy.sleep(1.0)
            rospy.loginfo("\n=== 所有检测点处理完成 ===")
            rospy.loginfo("收集到的任务编号: %s" % task_numbers)

            # 按线索导航
            self.go_to_task_positions()

            # 导航到终点
            self.goto(goals[15])
            # 执行终点动作，7，8，15，16转
            self.end1827()
            # 语音播报到达终点
            tts_text = u"  已到达终点  "
            self.tts_client(tts_text)
# ======================== 主函数 ========================
if __name__ == "__main__":
    # 1. 初始化ROS节点
    rospy.init_node('navigation_demo', anonymous=True)
    rospy.loginfo("导航节点初始化成功！等待语音唤醒信号...")

    # 3. 创建导航对象
    navi = navigation_demo()
    # 4. 订阅启动话题(收到start开始任务)
    rospy.Subscriber('/start_mission', String, navi.start_mission_callback)

    # 5. 保持节点运行，等待信号
    rospy.spin()
