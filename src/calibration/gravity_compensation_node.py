# 使用前请根据实际工作空间路径修改 config_path 参数

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Online gravity compensation node with integrated quick-zero service.

Publishes compensated wrench in base_frame. It uses long-term mass/COM from YAML
and per-experiment zero offsets from YAML or from the quick-zero service.

Service:
  /gravity_compensation/quick_zero   std_srvs/Trigger
"""
import os
import math
import threading
import numpy as np
import rospy
import tf
from tf.transformations import quaternion_matrix
from geometry_msgs.msg import WrenchStamped
from std_srvs.srv import Trigger, TriggerResponse
import sys

# 确保 rosrun/roslaunch 启动时也能找到同目录下的 gc_utils.py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from gc_utils import load_yaml, save_yaml, vec_from_yaml, vec_to_xyz, rot_z

G = 9.81


class GravityCompensator(object):
    def __init__(self):
        rospy.init_node('gravity_compensation_node', anonymous=True)
        default_cfg = os.path.expanduser('~/assistive_feeding_ws/src/gravity_compensation_manager/config/gravity_params.yaml')
        self.config_path = rospy.get_param('~config', default_cfg)
        self.load_config()

        self.lock = threading.Lock()
        self.latest_msg = None
        self.force = np.zeros(3)
        self.torque = np.zeros(3)
        self.torque_filter_ready = False

        self.tf_listener = tf.TransformListener()
        self.sub = rospy.Subscriber(self.wrench_topic, WrenchStamped, self.callback, queue_size=200)
        self.pub = rospy.Publisher(self.comp_topic, WrenchStamped, queue_size=100)
        self.srv = rospy.Service('~quick_zero', Trigger, self.handle_quick_zero)
        self.srv2 = rospy.Service('/gravity_compensation/quick_zero', Trigger, self.handle_quick_zero)

        rospy.loginfo('Gravity compensation node started')
        rospy.loginfo('Raw topic: %s', self.wrench_topic)
        rospy.loginfo('Compensated topic: %s', self.comp_topic)
        rospy.loginfo('Quick zero service: /gravity_compensation/quick_zero')

    def load_config(self):
        self.cfg = load_yaml(self.config_path)
        self.base_frame = self.cfg.get('frames', {}).get('base_frame', 'base_link')
        self.tool_frame = self.cfg.get('frames', {}).get('tool_frame', 'tool0')
        self.sensor_frame = self.cfg.get('frames', {}).get('sensor_frame', 'sensor_link')
        self.output_frame = self.cfg.get('runtime', {}).get('output_frame', self.base_frame)
        self.wrench_topic = self.cfg.get('sensor', {}).get('wrench_topic', '/ft_sensor/srift_data')
        self.comp_topic = self.cfg.get('sensor', {}).get('compensated_topic', '/sri/wrench_compensated')

        self.mass = float(self.cfg.get('model', {}).get('mass_kg', 1.15))
        self.com = vec_from_yaml(self.cfg, ['model', 'com_sensor_m'], [0, 0, 0])
        self.F_zero = vec_from_yaml(self.cfg, ['zero', 'force_sensor_N'], [0, 0, 0])
        self.tau_zero = vec_from_yaml(self.cfg, ['zero', 'torque_sensor_Nm'], [0, 0, 0])

        self.alpha_deg = float(self.cfg.get('mount', {}).get('alpha_deg', 63.7))
        self.force_sign = int(self.cfg.get('calibration_result', {}).get('force_sign', 1))
        self.alpha_sign = int(self.cfg.get('calibration_result', {}).get('alpha_sign', 1))

        runtime = self.cfg.get('runtime', {})
        self.rate_hz = float(runtime.get('publish_rate_hz', 100))
        self.torque_filter_alpha = float(runtime.get('torque_filter_alpha', 0.2))
        self.filter_torque = bool(runtime.get('filter_torque', True))
        self.filter_force = bool(runtime.get('filter_force', False))
        self.manual_trim = vec_from_yaml(self.cfg, ['runtime', 'manual_force_trim_base_N'], [0, 0, 0])
        self.quick_zero_samples = int(self.cfg.get('calibration', {}).get('sample_count', 500))
        self.quick_zero_settle = float(self.cfg.get('calibration', {}).get('settle_time_sec', 2.0))

    @staticmethod
    def wrench_vec(msg):
        return np.array([msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z,
                         msg.wrench.torque.x, msg.wrench.torque.y, msg.wrench.torque.z], dtype=float)

    def callback(self, msg):
        raw = self.wrench_vec(msg)
        with self.lock:
            self.latest_msg = msg
            F_raw = raw[0:3]
            tau_raw = raw[3:6]
            # Keep filtering minimal. Zero/gravity compensation is done in process().
            if not self.torque_filter_ready:
                self.force = F_raw.copy()
                self.torque = tau_raw.copy()
                self.torque_filter_ready = True
            else:
                if self.filter_force:
                    self.force = self.torque_filter_alpha * F_raw + (1.0 - self.torque_filter_alpha) * self.force
                else:
                    self.force = F_raw.copy()
                if self.filter_torque:
                    self.torque = self.torque_filter_alpha * tau_raw + (1.0 - self.torque_filter_alpha) * self.torque
                else:
                    self.torque = tau_raw.copy()

    def get_R_sensor_to_base(self):
        try:
            self.tf_listener.waitForTransform(self.base_frame, self.sensor_frame, rospy.Time(0), rospy.Duration(0.3))
            _, rot = self.tf_listener.lookupTransform(self.base_frame, self.sensor_frame, rospy.Time(0))
            return quaternion_matrix(rot)[0:3, 0:3]
        except tf.Exception:
            try:
                self.tf_listener.waitForTransform(self.base_frame, self.tool_frame, rospy.Time(0), rospy.Duration(0.3))
                _, rot = self.tf_listener.lookupTransform(self.base_frame, self.tool_frame, rospy.Time(0))
                R_t2b = quaternion_matrix(rot)[0:3, 0:3]
                R_s2t = rot_z(self.alpha_sign * math.radians(self.alpha_deg))
                return R_t2b.dot(R_s2t)
            except tf.Exception:
                return None

    def gravity_terms_sensor(self, R_s2b):
        g_base = np.array([0.0, 0.0, -G])
        g_sensor = R_s2b.T.dot(g_base)
        F_gravity = self.force_sign * self.mass * g_sensor
        tau_gravity = np.cross(self.com, F_gravity)
        return F_gravity, tau_gravity

    def process(self):
        R_s2b = self.get_R_sensor_to_base()
        if R_s2b is None:
            return None
        with self.lock:
            if self.latest_msg is None:
                return None
            F_meas = self.force.copy()
            tau_meas = self.torque.copy()
            stamp = self.latest_msg.header.stamp if self.latest_msg.header.stamp else rospy.Time.now()

        F_gravity, tau_gravity = self.gravity_terms_sensor(R_s2b)
        F_comp_sensor = F_meas - self.F_zero - F_gravity
        tau_comp_sensor = tau_meas - self.tau_zero - tau_gravity

        F_base = R_s2b.dot(F_comp_sensor) + self.manual_trim
        tau_base = R_s2b.dot(tau_comp_sensor)
        return stamp, np.hstack((F_base, tau_base))

    def publish(self, stamp, wrench):
        msg = WrenchStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.output_frame
        msg.wrench.force.x = float(wrench[0])
        msg.wrench.force.y = float(wrench[1])
        msg.wrench.force.z = float(wrench[2])
        msg.wrench.torque.x = float(wrench[3])
        msg.wrench.torque.y = float(wrench[4])
        msg.wrench.torque.z = float(wrench[5])
        self.pub.publish(msg)

    def sample_raw_mean(self, n):
        samples = []
        rate = rospy.Rate(500)
        last_seq = None
        while len(samples) < n and not rospy.is_shutdown():
            with self.lock:
                msg = self.latest_msg
            if msg is None:
                rate.sleep(); continue
            if last_seq is not None and msg.header.seq == last_seq:
                rate.sleep(); continue
            last_seq = msg.header.seq
            samples.append(self.wrench_vec(msg))
            rate.sleep()
        arr = np.vstack(samples)
        return arr.mean(axis=0), arr.std(axis=0)

    def handle_quick_zero(self, req):
        try:
            rospy.loginfo('Quick zero requested. Keep robot static. Settling %.2f sec...', self.quick_zero_settle)
            rospy.sleep(self.quick_zero_settle)
            R_s2b = self.get_R_sensor_to_base()
            if R_s2b is None:
                return TriggerResponse(False, 'TF unavailable')
            mean, std = self.sample_raw_mean(self.quick_zero_samples)
            F_gravity, tau_gravity = self.gravity_terms_sensor(R_s2b)
            self.F_zero = mean[0:3] - F_gravity
            self.tau_zero = mean[3:6] - tau_gravity
            self.cfg.setdefault('zero', {})['force_sensor_N'] = vec_to_xyz(self.F_zero)
            self.cfg['zero']['torque_sensor_Nm'] = vec_to_xyz(self.tau_zero)
            save_yaml(self.config_path, self.cfg)
            msg = 'quick_zero OK. F_zero=%s tau_zero=%s F_std=%s' % (
                np.round(self.F_zero, 5), np.round(self.tau_zero, 5), np.round(std[0:3], 5))
            rospy.loginfo(msg)
            return TriggerResponse(True, msg)
        except Exception as e:
            return TriggerResponse(False, str(e))

    def spin(self):
        rate = rospy.Rate(self.rate_hz)
        while not rospy.is_shutdown():
            out = self.process()
            if out is not None:
                stamp, wrench = out
                self.publish(stamp, wrench)
                rospy.loginfo_throttle(1.0, 'Compensated wrench base: %s', np.round(wrench, 4))
            rate.sleep()


if __name__ == '__main__':
    GravityCompensator().spin()
