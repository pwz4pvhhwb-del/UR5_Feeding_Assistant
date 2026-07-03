# 此节点为视觉感知模块的示例版本，演示从深度图获取3D坐标的流程。
# 最终部署时替换为自训练的 YOLOv8n 口腔状态识别模型（见 vision/results/）。

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import rospy
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped
from cv_bridge import CvBridge

class RobustMouthTrackerNode:
    def __init__(self):
        rospy.init_node('yolo_mouth_tracker')
        self.bridge = CvBridge()
        
        self.model = YOLO('yolov8n-pose.pt') 
        
        self.color_sub = rospy.Subscriber('/camera/color/image_raw', Image, self.color_cb)
        self.depth_sub = rospy.Subscriber('/camera/aligned_depth_to_color/image_raw', Image, self.depth_cb)
        self.cam_info_sub = rospy.Subscriber('/camera/color/camera_info', CameraInfo, self.info_cb)
        
        self.mouth_pub = rospy.Publisher('/vision/mouth_center_3d', PointStamped, queue_size=1)
        
        self.depth_image = None
        self.cam_intrinsics = None

    def info_cb(self, msg):
        if self.cam_intrinsics is None:
            self.cam_intrinsics = rs.intrinsics()
            self.cam_intrinsics.width = msg.width
            self.cam_intrinsics.height = msg.height
            self.cam_intrinsics.ppx = msg.K[2]
            self.cam_intrinsics.ppy = msg.K[5]
            self.cam_intrinsics.fx = msg.K[0]
            self.cam_intrinsics.fy = msg.K[4]
            self.cam_intrinsics.model = rs.distortion.brown_conrady
            self.cam_intrinsics.coeffs = msg.D

    def depth_cb(self, msg):
        self.depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")

    def color_cb(self, msg):
        # 诊断 1：底层数据源是否齐全？
        if self.depth_image is None:
            rospy.logwarn_throttle(2.0, "【诊断】正在等待深度图数据...")
            return
        if self.cam_intrinsics is None:
            rospy.logwarn_throttle(2.0, "【诊断】正在等待相机内参(Camera Info)...")
            return
            
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        
        # 稍微降低置信度阈值，防止你靠太近导致人脸特征不全
        results = self.model.predict(frame, conf=0.5, classes=[0], verbose=False)
        
        # 诊断 2：YOLO 有没有看到你？
        if len(results) == 0 or len(results[0].boxes) == 0:
            rospy.logwarn_throttle(2.0, "【诊断】画面中未检测到人(Person类)，请调整站位！")
            return
            
        best_idx = np.argmax(results[0].boxes.conf.cpu().numpy())
        keypoints = results[0].keypoints.xy.cpu().numpy()[best_idx]
        
        if len(keypoints) >= 5:
            nose = keypoints[0] 
            
            # 如果姿态模型没抓准特征点，会返回 [0,0]
            if nose[0] == 0 and nose[1] == 0:
                rospy.logwarn_throttle(2.0, "【诊断】检测到人体，但未捕捉到面部鼻尖特征！")
                return

            u_center = int(nose[0])
            v_center = int(nose[1] + 20) 
            
            h, w = self.depth_image.shape
            if 0 <= u_center < w and 0 <= v_center < h:
                depth_mm = self.depth_image[v_center, u_center]
                depth_m = depth_mm / 1000.0
                
                # 诊断 3：核心数据汇报！
                rospy.loginfo_throttle(2.0, f"【成功】锁定嘴巴像素: ({u_center}, {v_center}), 当前测得深度: {depth_m:.3f} 米")
                
                # 诊断 4：是否触发安全锁？
                if not (0.15 < depth_m < 0.8):
                    rospy.logwarn_throttle(2.0, f"【拦截】深度 {depth_m:.3f} 米不在安全范围(0.15~0.8)内，停止发布坐标！(注意：如果深度是 0.000，说明该像素点是深度盲区空洞)")
                    return
                
                point_3d = rs.rs2_deproject_pixel_to_point(self.cam_intrinsics, [u_center, v_center], depth_m)
                
                target_msg = PointStamped()
                target_msg.header.stamp = msg.header.stamp
                target_msg.header.frame_id = msg.header.frame_id
                target_msg.point.x = point_3d[0]
                target_msg.point.y = point_3d[1]
                target_msg.point.z = point_3d[2]
                
                self.mouth_pub.publish(target_msg)
                rospy.loginfo_throttle(2.0, "🚀 【发射】3D坐标已成功推流至后台！")

if __name__ == '__main__':
    try:
        node = RobustMouthTrackerNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
