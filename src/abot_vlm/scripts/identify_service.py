#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
Copyright (c) [Zachary]
本代码受版权法保护，未经授权禁止任何形式的复制、分发、修改等使用行为。
Author:Zachary

视觉线索识别服务。

设计要点（一次请求 = 一张新帧 + 一次模型调用）：
  1. 订阅 /usb_cam/image_raw，只缓存最新一帧并维护递增序号；
  2. 服务被调用时，先记录当前序号，再等待序号变大（即等待一张"新的"帧），
     超时视为采集失败，不会退回使用上一帧；
  3. 图像在内存中完成 JPEG 编码与 base64，不落盘、不依赖任何绝对路径；
  4. 每次请求只调用一次大模型；解析不出答案直接返回"无"，不重复打点；
  5. 三类结果用 success/message 区分：
       success=True,  message="31"        -> 识别到有效线索
       success=True,  message="无"        -> 图像正常但无答案
       success=False, message="采集失败:…" -> 未拿到新帧/解码失败
       success=False, message="云端失败:…" -> 网络或接口异常
'''
import base64
import re
import threading
import time

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import Image as ROSImage
from std_srvs.srv import Trigger, TriggerResponse

from openai import OpenAI

from API_KEY import YI_KEY

DEFAULT_PROMPT = (
    '图中有一道简单数学题，答案必为 31,32,33,40,41,42,49,50,51 之一。'
    '只输出最终答案的阿拉伯数字，不要输出解题步骤、单位或标点；若无题只输出"无"。'
)

VALID_RESULTS = ["31", "32", "33", "40", "41", "42", "49", "50", "51", "无"]
ANSWER_RE = re.compile(r'(31|32|33|40|41|42|49|50|51)')

# 三类结果标识
KIND_OK = "ok"
KIND_NO_ANSWER = "no_answer"
KIND_API_ERROR = "api_error"


class FrameBuffer(object):
    """线程安全的最新帧缓存，带递增序号，用于判断"是否拿到新帧"。"""

    def __init__(self):
        self._cond = threading.Condition()
        self._msg = None
        self._seq = 0

    def update(self, msg):
        with self._cond:
            self._msg = msg
            self._seq += 1
            self._cond.notify_all()

    def seq(self):
        with self._cond:
            return self._seq

    def wait_newer_than(self, seq, timeout):
        """阻塞等待序号大于 seq 的帧；超时返回 (None, seq)。"""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > seq, timeout):
                return None, seq
            return self._msg, self._seq


def imgmsg_to_cv2(img_msg):
    """ROS Image -> BGR ndarray，兼容带行填充(step != width*channels)的消息。"""
    if img_msg.encoding not in ("bgr8", "rgb8", "mono8"):
        rospy.logerr("不支持的图像编码: %s", img_msg.encoding)
        return None

    channels = 1 if img_msg.encoding == "mono8" else 3
    try:
        buf = np.frombuffer(img_msg.data, dtype=np.uint8)
        rows = buf.reshape(img_msg.height, img_msg.step)
        image = rows[:, :img_msg.width * channels].reshape(
            img_msg.height, img_msg.width, channels)
    except (ValueError, AttributeError) as exc:
        rospy.logerr("图像数据解析失败: %s", exc)
        return None

    if img_msg.encoding == "rgb8":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif img_msg.encoding == "mono8":
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


# 上传前的降采样与压缩档位。
# 历史：原图 1280x720 + Q95 时 base64 约 1MB，上传 + 推理 15~25s；
# 赛制是"20 秒无动作判停"，上一轮第 1 个检测点识别停了 20.4s 已踩红线，
# 所以压到 640 宽 + Q70（体积 1/4，实测 8s 内返回）。
#
# 现在模型偶发返回"无"（能看到图但认不出内容），先把画质加回去：
#   JPEG_QUALITY 70 -> 90：只影响压缩损失，体积 29KB -> 约 55~65KB，
#     推理耗时 +0.5~1s，仍在 request_timeout(12s) 与 20s 红线之内。
#   MAX_IMAGE_WIDTH 640 -> 1280：**注意这一项当前不会改变上传图**——
#     encode_jpeg_base64 只在 width > max_width 时才缩放，而 usb_cam 现在
#     发布的就是 640x480（track_tag/launch/usb_cam_with_calibration.launch），
#     640 不大于 1280，等于原样上传。它只是把"上限"放开，等相机分辨率
#     提到 1280x720 后才真正生效（改相机分辨率会同时影响
#     track_tag/camera_calibration.yaml 的 640x480 内参，需重新标定）。
#     想真提分辨率：usb_cam 的 image_width/height 改 1280/720，
#     且 pixel_format 必须 yuyv -> mjpeg（yuyv 1280x720@30 超出 USB2 带宽）。
MAX_IMAGE_WIDTH = 1280
JPEG_QUALITY = 90


def encode_jpeg_base64(cv_image, max_width=MAX_IMAGE_WIDTH, quality=JPEG_QUALITY):
    """内存内缩放 + JPEG 编码 + base64，避免任何磁盘路径依赖。"""
    height, width = cv_image.shape[:2]
    if width > max_width:
        new_h = int(round(height * float(max_width) / width))
        cv_image = cv2.resize(cv_image, (int(max_width), max(new_h, 1)),
                              interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(
        ".jpg", cv_image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def parse_result(result_str):
    """从模型回复中提取答案，失败返回 '无'。"""
    lines = result_str.split("\n")
    last_line = lines[-1].strip() if lines else ""
    if last_line in VALID_RESULTS:
        return last_line
    matches = ANSWER_RE.findall(result_str)
    if matches:
        return matches[-1]
    return "无"


class VisionService(object):
    def __init__(self):
        # max_retries=0 是必须的：openai SDK 默认 max_retries=2，即一次
        # "8s 超时"会被它自己放大成 3 次尝试 ≈ 24s（现场实测总耗时 25.6s，
        # 日志里只看到"第1/1次"是我们的循环，SDK 内部的两次重试不打印）。
        # 关掉 SDK 重试后，"超时预算"才等于 request_timeout，不会偷偷翻三倍。
        self.client = OpenAI(
            api_key=YI_KEY,
            max_retries=0,
            timeout=12.0,
            base_url=rospy.get_param(
                "~base_url", "https://ark.cn-beijing.volces.com/api/v3"))
        self.model = rospy.get_param("~model", "ep-20260928175842-z62b4")
        self.prompt = rospy.get_param("~prompt", DEFAULT_PROMPT)
        # 单次 HTTP 超时：30 -> 8 -> 12s。实测同一张 640x480 图，快的时候
        # 1.6~3.1s，慢的时候 7.8s（云端排队/冷启动），8s 预算会随机踩线。
        # 12s + capture_timeout 3s = 最坏 15s，仍在裁判端"20 秒无动作判停"
        # 红线的安全范围内，比"8s 随机失败丢一个检测点"划算。
        # 画质提到 Q90 后单次耗时约 +0.5~1s，12s 仍留得住；
        # 若日志里开始出现"单次预算 12.0s 已用尽"，先查现场 WiFi，
        # 再考虑降回 ~jpeg_quality:=80，不要直接抬 request_timeout
        # （15s + 3s 捕获 = 18s，离 20s 红线只剩 2s）。
        self.timeout = rospy.get_param("~request_timeout", 12.0)
        # 2 -> 1：重试一次就让最坏耗时翻倍（2x10=20s）直接踩线。
        # 宁可返回"无"，由 LZR_run 继续往下跑，也不要卡住整车。
        self.api_retry = rospy.get_param("~api_retry", 1)
        self.capture_timeout = rospy.get_param("~capture_timeout", 3.0)
        # 上传前的降采样/压缩档位。默认已放到 1280/Q90；
        # 若识别耗时顶到 10s 以上（handle() 里会告警），先降 ~jpeg_quality:=80。
        # 注意 max_image_width 只在"源图宽度 > 该值"时才起作用，
        # 相机仍出 640x480 时改它没有任何效果（见文件顶部 MAX_IMAGE_WIDTH 注释）。
        self.max_image_width = int(rospy.get_param("~max_image_width",
                                                   MAX_IMAGE_WIDTH))
        self.jpeg_quality = int(rospy.get_param("~jpeg_quality", JPEG_QUALITY))

        self.buffer = FrameBuffer()
        self.image_topic = rospy.get_param("~image_topic", "/usb_cam/image_raw")
        rospy.Subscriber(self.image_topic, ROSImage, self.buffer.update,
                         queue_size=1, buff_size=2 ** 24)

    # ---- 模型调用：每次请求只打一次，解析失败不重试 ----
    def call_model(self, image_b64):
        image_url = "data:image/jpeg;base64," + image_b64
        attempt = 0
        last_error = ""
        while attempt < self.api_retry:
            attempt += 1
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.prompt},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    }],
                    # 32 token 足够输出一个两位数字或"无"；旧 prompt 让模型
                    # "先完整解题"，一段解题过程能吃掉 3~8 秒，网络稍抖就超时。
                    max_tokens=32,
                    # 关闭深度思考（火山方舟接入点若开了思考模式，这一项能把
                    # 单次耗时从 7~8s 压到 2s 级；实测该接入点接受此参数，
                    # 返回里 reasoning_content 消失、completion_tokens 从 25~29
                    # 降到 2）。
                    extra_body={"thinking": {"type": "disabled"}},
                    timeout=self.timeout,
                )
                raw = response.choices[0].message.content.strip()
                result = parse_result(raw)
                rospy.loginfo("大模型原始返回:\n%s\n--- 解析结果: %s", raw, result)
                return KIND_OK, result
            except Exception as exc:  # 网络/鉴权/超时
                last_error = str(exc)
                name = type(exc).__name__
                if 'Timeout' in name:
                    rospy.logerr("调用大模型失败(第%d/%d次): %s —— 单次预算 %.1fs "
                                 "已用尽（实测正常 1.6~3.1s，超时一般是现场 WiFi "
                                 "抖动或图片上传被占带宽）。SDK 内部重试已关闭，"
                                 "本次耗时不会翻倍",
                                 attempt, self.api_retry, last_error, self.timeout)
                else:
                    rospy.logerr("调用大模型失败(第%d/%d次): %s（%s）",
                                 attempt, self.api_retry, last_error, name)
                if attempt < self.api_retry:
                    rospy.sleep(1.0)
        return KIND_API_ERROR, last_error

    # ---- 服务回调：等新帧 -> 编码 -> 单次推理 ----
    def handle(self, _req):
        seq_before = self.buffer.seq()
        msg, _ = self.buffer.wait_newer_than(seq_before, self.capture_timeout)
        if msg is None:
            rospy.logwarn("采集失败：%.1fs 内未收到 %s 的新帧",
                          self.capture_timeout, self.image_topic)
            return TriggerResponse(False, "采集失败:未收到新图像")

        img = imgmsg_to_cv2(msg)
        if img is None:
            return TriggerResponse(False, "采集失败:图像解码失败")

        begin = time.time()
        image_b64 = encode_jpeg_base64(img, self.max_image_width,
                                       self.jpeg_quality)
        if image_b64 is None:
            return TriggerResponse(False, "采集失败:JPEG编码失败")

        kind, value = self.call_model(image_b64)
        cost = time.time() - begin
        rospy.loginfo("识别总耗时 %.1fs（图像 %dx%d, quality=%d, %.0fKB）",
                      cost, img.shape[1], img.shape[0], self.jpeg_quality,
                      len(image_b64) * 0.75 / 1024.0)
        if cost > 10.0:
            rospy.logwarn("识别耗时 %.1fs 已超过 10s：检查网络，"
                          "或把 ~max_image_width / ~jpeg_quality 再调低", cost)
        if kind == KIND_API_ERROR:
            return TriggerResponse(False, "云端失败:" + str(value))
        return TriggerResponse(True, value)


def main():
    rospy.init_node("identify_node")
    service = VisionService()
    rospy.Service("fruit_detection", Trigger, service.handle)
    rospy.loginfo("视觉线索识别服务已启动: 图像源=%s, 每次请求消耗一张新帧",
                  service.image_topic)
    rospy.spin()


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass
