# 使用前请根据实际工作空间路径修改 config_path 参数

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quick per-experiment zero update.

Uses already calibrated mass and COM. At one fixed static pose, averages wrench
samples and computes current force/torque zero offsets:
  F_zero = F_mean - F_gravity
  tau_zero = tau_mean - COM x F_gravity
"""
import os
import math
import threading
import numpy as np
import rospy
import tf
from tf.transformations import quaternion_matrix
from geometry_msgs.msg import WrenchStamped
import sys

# 确保 rosrun/roslaunch 启动时也能找到同目录下的 gc_utils.py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


from gc_utils import load_yaml, save_yaml, vec_from_yaml, vec_to_xyz, rot_z

G = 9.81


class QuickZero(object):
    def __init__(self):
        rospy.init_node('quick_gravity_zero', anonymous=True)
        default_cfg = os.path.expanduser('~/assistive_feeding_ws/src/gravity_compensation_manager/config/gravity_params.yaml')
        self.config_path = rospy.get_param('~config', default_cfg)
        self.cfg = load_yaml(self.config_path)

        self.base_frame = self.cfg.get('frames', {}).get('base_frame', 'base_link')
        self.tool_frame = self.cfg.get('frames', {}).get('tool_frame', 'tool0')
        self.sensor_frame = self.cfg.get('frames', {}).get('sensor_frame', 'sensor_link')
        self.wrench_topic = self.cfg.get('sensor', {}).get('wrench_topic', '/ft_sensor/srift_data')
        self.sample_count = int(rospy.get_param('~sample_count', self.cfg.get('calibration', {}).get('sample_count', 500)))
        self.settle_time = float(rospy.get_param('~settle_time_sec', self.cfg.get('calibration', {}).get('settle_time_sec', 2.0)))

        self.mass = float(self.cfg.get('model', {}).get('mass_kg', 1.15))
        self.com = vec_from_yaml(self.cfg, ['model', 'com_sensor_m'], [0, 0, 0])
        self.force_sign = int(self.cfg.get('calibration_result', {}).get('force_sign', 1))
        self.alpha_sign = int(self.cfg.get('calibration_result', {}).get('alpha_sign', 1))
        self.alpha_deg = float(self.cfg.get('mount', {}).get('alpha_deg', 63.7))

        self.latest = None
        self.lock = threading.Lock()
        self.tf_listener = tf.TransformListener()
        self.sub = rospy.Subscriber(self.wrench_topic, WrenchStamped, self._cb, queue_size=200)

    def _cb(self, msg):
        with self.lock:
            self.latest = msg

    def latest_msg(self):
        with self.lock:
            return self.latest

    @staticmethod
    def wrench_vec(msg):
        return np.array([msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z,
                         msg.wrench.torque.x, msg.wrench.torque.y, msg.wrench.torque.z], dtype=float)

    def wait_for_msg(self):
        rate = rospy.Rate(20)
        while not rospy.is_shutdown() and self.latest_msg() is None:
            rospy.loginfo_throttle(1.0, 'Waiting for wrench topic %s ...', self.wrench_topic)
            rate.sleep()

    def sample_mean(self):
        samples = []
        rate = rospy.Rate(500)
        last_seq = None
        while len(samples) < self.sample_count and not rospy.is_shutdown():
            msg = self.latest_msg()
            if msg is None:
                rate.sleep(); continue
            if last_seq is not None and msg.header.seq == last_seq:
                rate.sleep(); continue
            last_seq = msg.header.seq
            samples.append(self.wrench_vec(msg))
            rate.sleep()
        arr = np.vstack(samples)
        return arr.mean(axis=0), arr.std(axis=0)

    def get_R_sensor_to_base(self):
        try:
            self.tf_listener.waitForTransform(self.base_frame, self.sensor_frame, rospy.Time(0), rospy.Duration(2.0))
            _, rot = self.tf_listener.lookupTransform(self.base_frame, self.sensor_frame, rospy.Time(0))
            return quaternion_matrix(rot)[0:3, 0:3]
        except tf.Exception:
            self.tf_listener.waitForTransform(self.base_frame, self.tool_frame, rospy.Time(0), rospy.Duration(2.0))
            _, rot = self.tf_listener.lookupTransform(self.base_frame, self.tool_frame, rospy.Time(0))
            R_t2b = quaternion_matrix(rot)[0:3, 0:3]
            R_s2t = rot_z(self.alpha_sign * math.radians(self.alpha_deg))
            return R_t2b.dot(R_s2t)

    def run(self):
        self.wait_for_msg()
        rospy.loginfo('Keep robot and load static. Settling %.2f sec...', self.settle_time)
        rospy.sleep(self.settle_time)
        mean, std = self.sample_mean()
        R_s2b = self.get_R_sensor_to_base()
        g_base = np.array([0.0, 0.0, -G])
        g_sensor = R_s2b.T.dot(g_base)
        F_gravity = self.force_sign * self.mass * g_sensor
        tau_gravity = np.cross(self.com, F_gravity)

        F_zero = mean[0:3] - F_gravity
        tau_zero = mean[3:6] - tau_gravity

        rospy.loginfo('Mean wrench sensor: F=%s tau=%s', np.round(mean[0:3], 5), np.round(mean[3:6], 5))
        rospy.loginfo('Std  wrench sensor: F=%s tau=%s', np.round(std[0:3], 5), np.round(std[3:6], 5))
        rospy.loginfo('Computed F_zero=%s', np.round(F_zero, 6))
        rospy.loginfo('Computed tau_zero=%s', np.round(tau_zero, 6))

        self.cfg.setdefault('zero', {})['force_sensor_N'] = vec_to_xyz(F_zero)
        self.cfg['zero']['torque_sensor_Nm'] = vec_to_xyz(tau_zero)
        save_yaml(self.config_path, self.cfg)
        print('\nQuick zero saved to:', self.config_path)


if __name__ == '__main__':
    QuickZero().run()
