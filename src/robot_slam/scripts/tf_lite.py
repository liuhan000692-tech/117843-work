#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
极简 TF 工具：只做 child -> parent 的单链回溯，够诊断脚本使用。

不依赖 tf / tf2_ros 的原因：Melodic 的 tf2_py 只提供 Python 2 扩展
(PyInit__tf2)，在 Python 3 下 `import tf2_ros` 会直接 ImportError。
本模块改为自行订阅 /tf 与 /tf_static，手工组链，py2/py3 通用。

对外接口：
    TfBuffer()                    -> .lookup(target, source, timeout) / .chain(...)
                                     .age(parent, child)   单条边的到达年龄
                                     .chain_age(target, source)  整条链最旧动态段年龄
    transform_to_matrix(transform) -> 4x4 numpy
    yaw_of(matrix)                 -> 绕 z 的偏航角(rad)
    norm(frame)                    -> 去掉前导斜杠
'''
import numpy as np
import rospy
from tf2_msgs.msg import TFMessage


def norm(frame):
    return frame.lstrip('/')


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
    import math
    return math.atan2(mat[1, 0], mat[0, 0])


class TfBuffer(object):
    """缓存 /tf 与 /tf_static，按 child -> parent 回溯求变换。"""

    def __init__(self, parent_arrivals=None):
        self.edges = {}
        self.stamp = {}
        # 来自 /tf_static 的边：latched 只发一次，其"年龄"没有意义，
        # 判断整条链新鲜度时必须排除
        self.static_edges = set()
        # 可选：记录每次收到的 (parent, child) 到达时刻，用于统计发布频率
        self.arrivals = parent_arrivals if parent_arrivals is not None else []
        rospy.Subscriber('/tf', TFMessage, self._cb, queue_size=200)
        rospy.Subscriber('/tf_static', TFMessage, self._cb_static,
                         queue_size=200)

    def _cb(self, msg):
        self._store(msg, static=False)

    def _cb_static(self, msg):
        self._store(msg, static=True)

    def _store(self, msg, static):
        now = rospy.get_time()
        for tr in msg.transforms:
            parent = norm(tr.header.frame_id)
            child = norm(tr.child_frame_id)
            self.edges[child] = (parent, transform_to_matrix(tr.transform))
            self.stamp[(parent, child)] = now
            if static:
                self.static_edges.add((parent, child))
            else:
                self.static_edges.discard((parent, child))
            self.arrivals.append((parent, child, now))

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
            mat = tf.dot(mat)
            cur = parent
        return None

    def chain(self, target, source):
        """返回 source 回溯到 target 的帧名列表。"""
        names = [norm(source)]
        cur = norm(source)
        for _ in range(32):
            if cur == norm(target):
                return names
            if cur not in self.edges:
                return names
            cur = self.edges[cur][0]
            names.append(cur)
        return names

    def age(self, parent, child):
        """单条边(parent->child)距最近一次收到的秒数；没有该边时返回 None。"""
        key = (norm(parent), norm(child))
        if key not in self.stamp:
            return None
        return rospy.get_time() - self.stamp[key]

    def chain_age(self, target, source):
        """source→target 整条链上最旧一段"动态"变换的年龄（秒）。

        实车 TF 通常是 map→odom→base_link 这样的多段链，/tf 里没有
        map→base_link 的直接边，所以 age('map','base_link') 恒为 None，
        用它判断新鲜度会把几十秒前的旧位姿当成当前位姿。
        这里沿链回溯，跳过 /tf_static 的边，取动态段里最老的一段：
          * 链不通 / 某段没有到达时刻 -> None（无法确认新鲜度）
          * 整条链都是静态边       -> None（没有可用的动态时间戳）
        """
        target = norm(target)
        cur = norm(source)
        ages = []
        seen = set()
        for _ in range(32):
            if cur == target:
                return max(ages) if ages else None
            if cur in seen or cur not in self.edges:
                return None
            seen.add(cur)
            parent = self.edges[cur][0]
            if (parent, cur) not in self.static_edges:
                stamp = self.stamp.get((parent, cur))
                if stamp is None:
                    return None
                ages.append(rospy.get_time() - stamp)
            cur = parent
        return None
