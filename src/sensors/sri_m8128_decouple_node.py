#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ROS TCP driver for SRI M8128 acquisition card.

This node follows the user's working readnew.py logic:
  1. Connect to M8128 over TCP.
  2. Configure sample rate with AT+SMPR=<rate>.
  3. Configure upload data as voltage channels:
       AT+SGDM=(A01,A02,A03,A04,A05,A06);V;1;(WMA:1)
  4. Start streaming with AT+GSD.
  5. Parse six little-endian float32 voltage channels.
  6. Apply the local 6x6 decoupling matrix to produce Fx,Fy,Fz,Mx,My,Mz.

Published topics:
  /sri_force_sensor/wrench_raw      geometry_msgs/WrenchStamped, decoupled but not software-tared
  /sri_force_sensor/wrench_zeroed   geometry_msgs/WrenchStamped, raw minus software bias
  /sri_force_sensor/voltage_channels std_msgs/Float64MultiArray, A01..A06 before decoupling
  /sri_force_sensor/bias            geometry_msgs/Wrench, current software bias

Service:
  /sri_m8128_decouple_node/tare     std_srvs/Trigger, set current mean wrench as bias
"""
from __future__ import print_function

import socket
import struct
import threading
import time

import rospy
from geometry_msgs.msg import Wrench, WrenchStamped
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Trigger, TriggerResponse


DEFAULT_DECOUPLE_MATRIX = [
    [-0.48669526,  -67.16118902,  -0.766325502,   67.28277147,  -0.420535569, -0.140855387],
    [-0.198492989, -39.06363911,   0.698561377,  -38.66578276,  -0.143146009, 76.65415576],
    [-123.903357,   0.085231852, -121.3989646,    -0.355754521, -123.0546211,  0.504136323],
    [-1.960215277,  0.00069307,    1.887859135,    0.006463438, -0.04090531,   0.006957112],
    [-1.165260853, -0.008332213,  -1.109881125,   -0.013552296,  2.260642101, -0.017323129],
    [ 0.015820673,  1.314207188,  -0.017566501,    1.323397901, -0.004131949,  1.226973065],
]


def _to_bytes(text):
    if isinstance(text, bytes):
        return text
    return text.encode('ascii')


def _wrench_from_values(values, frame_id):
    msg = WrenchStamped()
    msg.header.stamp = rospy.Time.now()
    msg.header.frame_id = frame_id
    msg.wrench.force.x = values[0]
    msg.wrench.force.y = values[1]
    msg.wrench.force.z = values[2]
    msg.wrench.torque.x = values[3]
    msg.wrench.torque.y = values[4]
    msg.wrench.torque.z = values[5]
    return msg


def _wrench_msg_from_values(values):
    msg = Wrench()
    msg.force.x = values[0]
    msg.force.y = values[1]
    msg.force.z = values[2]
    msg.torque.x = values[3]
    msg.torque.y = values[4]
    msg.torque.z = values[5]
    return msg


class M8128TcpClient(object):
    def __init__(self, host, port, sample_rate, decouple_matrix, connect_timeout=3.0, recv_timeout=1.0):
        self.host = host
        self.port = int(port)
        self.sample_rate = int(sample_rate)
        self.decouple_matrix = decouple_matrix
        self.connect_timeout = float(connect_timeout)
        self.recv_timeout = float(recv_timeout)
        self.sock = None
        self.buffer = bytearray()

    def connect(self):
        self.close()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(self.connect_timeout)
        self.sock.connect((self.host, self.port))
        self.sock.settimeout(self.recv_timeout)

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

    def send_cmd(self, cmd, read_ack=True, ack_timeout=0.3):
        if self.sock is None:
            raise RuntimeError('socket is not connected')
        self.sock.sendall(_to_bytes(cmd))
        if not read_ack:
            return b''
        old_timeout = self.sock.gettimeout()
        self.sock.settimeout(ack_timeout)
        try:
            data = self.sock.recv(1024)
            return data
        except socket.timeout:
            return b''
        finally:
            self.sock.settimeout(old_timeout)

    def configure(self):
        # Stop a previous stream if the device is already streaming.
        try:
            self.send_cmd('AT+GSD=STOP\r\n', read_ack=True)
        except Exception:
            pass

        # Query IP is not required, but useful when debugging. Ignore failures.
        try:
            ack = self.send_cmd('AT+EIP=?\r\n', read_ack=True)
            if ack:
                rospy.loginfo('M8128 EIP response: %s', repr(ack))
        except Exception:
            pass

        ack = self.send_cmd('AT+SMPR=%d\r\n' % self.sample_rate, read_ack=True)
        rospy.loginfo('M8128 SMPR response: %s', repr(ack))

        # IMPORTANT: This matches the provided readnew.py.
        # V means upload voltage channels A01..A06, then this ROS node applies the matrix locally.
        ack = self.send_cmd('AT+SGDM=(A01,A02,A03,A04,A05,A06);V;1;(WMA:1)\r\n', read_ack=True)
        rospy.loginfo('M8128 SGDM response: %s', repr(ack))

        # Start continuous binary stream.
        self.send_cmd('AT+GSD\r\n', read_ack=False)

    def stop_stream(self):
        try:
            self.send_cmd('AT+GSD=STOP\r\n', read_ack=False)
        except Exception:
            pass

    @staticmethod
    def _sum_check_ok(frame):
        # M8128 manual says SUM is calculated over Data only.
        # For the default 6-channel, 1-point packet: data bytes are frame[6:30], checksum frame[30].
        if len(frame) < 31:
            return True
        data = frame[6:-1]
        expected = sum(bytearray(data)) & 0xFF
        got = frame[-1]
        if not isinstance(got, int):  # Python 2 compatibility
            got = ord(got)
        return expected == got

    def _parse_one_frame(self):
        # Find AA55 frame header.
        while True:
            idx = self.buffer.find(bytearray([0xAA, 0x55]))
            if idx < 0:
                # keep a possible partial header byte
                if len(self.buffer) > 1:
                    self.buffer = self.buffer[-1:]
                return None
            if idx > 0:
                del self.buffer[:idx]
            break

        if len(self.buffer) < 4:
            return None

        package_len = self.buffer[2] * 256 + self.buffer[3]
        total_len = 4 + package_len
        if package_len <= 0 or package_len > 4096:
            # Bad length, discard header and resync.
            del self.buffer[:2]
            return None
        if len(self.buffer) < total_len:
            return None

        frame = bytes(self.buffer[:total_len])
        del self.buffer[:total_len]

        # Need header(2), length(2), package number(2), 6 float32(24), checksum(1) = 31 bytes.
        if len(frame) < 30:
            return None

        # The readnew.py slices data[6:10] ... data[26:30].
        channels = list(struct.unpack('<6f', frame[6:30]))
        wrench = self.apply_decoupling(channels)
        return channels, wrench

    def recv_sample(self):
        while not rospy.is_shutdown():
            parsed = self._parse_one_frame()
            if parsed is not None:
                return parsed
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError('socket closed by M8128')
            self.buffer.extend(bytearray(chunk))
        return None

    def apply_decoupling(self, ch):
        out = [0.0] * 6
        for r in range(6):
            s = 0.0
            row = self.decouple_matrix[r]
            for c in range(6):
                s += row[c] * ch[c]
            out[r] = s
        return out


class SriM8128DecoupleNode(object):
    def __init__(self):
        self.host = rospy.get_param('~host', '192.168.0.108')
        self.port = int(rospy.get_param('~port', 4008))
        self.frame_id = rospy.get_param('~frame_id', 'sensor_link')
        self.sample_rate = int(rospy.get_param('~sample_rate', 100))
        self.publish_rate = float(rospy.get_param('~publish_rate', 100))
        self.print_to_console = bool(rospy.get_param('~print_to_console', True))
        self.print_hz = float(rospy.get_param('~print_hz', 10))

        self.raw_topic = rospy.get_param('~wrench_raw_topic', '/sri_force_sensor/wrench_raw')
        self.zeroed_topic = rospy.get_param('~wrench_zeroed_topic', '/sri_force_sensor/wrench_zeroed')
        self.channels_topic = rospy.get_param('~channels_topic', '/sri_force_sensor/voltage_channels')
        self.bias_topic = rospy.get_param('~bias_topic', '/sri_force_sensor/bias')

        matrix_param = rospy.get_param('~decouple_matrix', DEFAULT_DECOUPLE_MATRIX)
        self.decouple_matrix = self._validate_matrix(matrix_param)

        self.bias = [0.0] * 6
        self.last_wrench = None
        self.lock = threading.Lock()
        self.last_print = 0.0

        self.pub_raw = rospy.Publisher(self.raw_topic, WrenchStamped, queue_size=100)
        self.pub_zeroed = rospy.Publisher(self.zeroed_topic, WrenchStamped, queue_size=100)
        self.pub_channels = rospy.Publisher(self.channels_topic, Float64MultiArray, queue_size=100)
        self.pub_bias = rospy.Publisher(self.bias_topic, Wrench, queue_size=10, latch=True)

        self.tare_samples = int(rospy.get_param('~tare_samples', 50))
        self.tare_srv = rospy.Service('~tare', Trigger, self.handle_tare)

        self.client = M8128TcpClient(
            host=self.host,
            port=self.port,
            sample_rate=self.sample_rate,
            decouple_matrix=self.decouple_matrix,
            connect_timeout=float(rospy.get_param('~connect_timeout', 3.0)),
            recv_timeout=float(rospy.get_param('~recv_timeout', 1.0)),
        )

    @staticmethod
    def _validate_matrix(matrix):
        if len(matrix) != 6:
            raise ValueError('decouple_matrix must have 6 rows')
        out = []
        for row in matrix:
            if len(row) != 6:
                raise ValueError('each decouple_matrix row must have 6 values')
            out.append([float(x) for x in row])
        return out

    def handle_tare(self, req):
        samples = []
        start = time.time()
        timeout = 3.0
        while len(samples) < self.tare_samples and not rospy.is_shutdown():
            with self.lock:
                if self.last_wrench is not None:
                    samples.append(list(self.last_wrench))
            if time.time() - start > timeout:
                break
            time.sleep(0.01)

        if not samples:
            return TriggerResponse(False, 'No wrench samples available for tare')

        new_bias = [sum(s[i] for s in samples) / float(len(samples)) for i in range(6)]
        with self.lock:
            self.bias = new_bias
        self.pub_bias.publish(_wrench_msg_from_values(new_bias))
        return TriggerResponse(True, 'Tare set from %d samples: %s' % (len(samples), ['%.5f' % x for x in new_bias]))

    def run(self):
        rospy.loginfo('Connecting to SRI M8128 at %s:%d', self.host, self.port)
        self.client.connect()
        rospy.loginfo('Connected. Configuring M8128 stream as voltage channels + local decoupling matrix.')
        self.client.configure()
        rospy.on_shutdown(self.shutdown)
        rospy.loginfo('Publishing raw wrench to %s', self.raw_topic)
        rospy.loginfo('Publishing zeroed wrench to %s', self.zeroed_topic)
        rospy.loginfo('Tare service: %s/tare', rospy.get_name())

        rate = rospy.Rate(self.publish_rate) if self.publish_rate > 0 else None
        while not rospy.is_shutdown():
            sample = self.client.recv_sample()
            if sample is None:
                continue
            channels, wrench = sample
            with self.lock:
                self.last_wrench = list(wrench)
                bias = list(self.bias)
            zeroed = [wrench[i] - bias[i] for i in range(6)]

            self.pub_channels.publish(Float64MultiArray(data=channels))
            self.pub_raw.publish(_wrench_from_values(wrench, self.frame_id))
            self.pub_zeroed.publish(_wrench_from_values(zeroed, self.frame_id))

            if self.print_to_console:
                now = time.time()
                interval = 1.0 / self.print_hz if self.print_hz > 0 else 0.0
                if interval == 0.0 or (now - self.last_print) >= interval:
                    rospy.loginfo(
                        'raw Fx=%.3f Fy=%.3f Fz=%.3f | Mx=%.3f My=%.3f Mz=%.3f | ch=%s',
                        wrench[0], wrench[1], wrench[2], wrench[3], wrench[4], wrench[5],
                        ['%.6f' % c for c in channels]
                    )
                    self.last_print = now

            if rate is not None:
                rate.sleep()

    def shutdown(self):
        rospy.loginfo('Stopping M8128 GSD stream and closing socket')
        try:
            self.client.stop_stream()
        except Exception:
            pass
        self.client.close()


if __name__ == '__main__':
    rospy.init_node('sri_m8128_decouple_node')
    try:
        SriM8128DecoupleNode().run()
    except Exception as exc:
        rospy.logfatal('sri_m8128_decouple_node failed: %s', exc)
        raise
