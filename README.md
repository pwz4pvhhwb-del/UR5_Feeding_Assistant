
# 基于视觉-力觉融合的机器人辅助自主喂食系统

**Robot-Assisted Autonomous Feeding System Based on Vision-Force Fusion**

本项目以UR5协作机械臂为平台，融合YOLOv8n视觉感知与多维力觉反馈，实现从口腔状态识别到柔顺喂食动作的完整闭环。

---

## 项目状态
仿真环境下的运动规划验证与重力补偿参数辨识已完成，视觉模型训练完成，手眼标定与真机部署联调进行中。

## 主要特性
- **视觉感知**：自建12人数据集，YOLOv8n三类口腔状态识别（mAP50: 0.991）
- **运动规划**：ROS + MoveIt 无碰撞路径规划验证
- **力觉控制**：20姿态重力补偿参数辨识（拟合残差RMSE 0.73N）
- **融合架构**：视觉-力觉闭环，ROS Topic控制权切换 + 导纳控制器

## 本仓库内容
```text
UR5_Feeding_Assistant/
├── vision/                    # 视觉模块训练记录与结果
├── scripts/                   # 预标注自动化脚本
└── src/                       # 核心代码示例
    ├── perception/            # YOLO视觉推理节点
    ├── planning/              # 仿生轨迹规划器
    ├── sensors/               # 六维力传感器驱动
    └── calibration/           # 重力补偿标定工具
```

## 技术栈
- 机器人：UR5 / ROS / MoveIt
- 感知：PyTorch / YOLOv8n
- 语言：Python / C++

## 当前进度
- [x] MoveIt仿真规划验证
- [x] 重力补偿参数辨识
- [x] YOLOv8n模型训练（mAP50: 0.991）
- [ ] 手眼标定 / 真机部署 / 实测验证

## 重要说明
本仓库展示技术方案与代码示例。

## 联系方式
GitHub: [pwz4pvhhwb-del](https://github.com/pwz4pvhhwb-del) · 邮箱: 346376256@qq.com

