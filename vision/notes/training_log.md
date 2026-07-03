# 喂食系统视觉模型训练日志

## 数据集
- 来源：12人视频抽帧（P01-P12）
- 总量：1920张
- 类别：closed_mouth / semi_open_mouth / open_mouth
- 划分：train/val/test = 按人物划分，保证测试集人物不出现在训练集中

## 训练命令
```bash
yolo detect train \
  data=/path/to/data.yaml \
  model=yolov8n.pt \
  imgsz=640 \
  epochs=50 \
  batch=4 \
  device=cpu
```

## 最终结果（test set）
| 指标 | 值 |
|:---|:---|
| Precision | 0.972 |
| Recall | 0.977 |
| mAP50 | 0.991 |
| mAP50-95 | 0.937 |

## 各类别AP
| Class | Precision | Recall | mAP50 |
|:---|:---|:---|:---|
| closed_mouth | 0.990 | 1.000 | 0.994 |
| semi_open_mouth | 0.969 | 0.955 | 0.988 |
| open_mouth | 0.957 | 0.976 | 0.992 |

## 预标注脚本
使用训练好的模型对未标注人物（P04-P12）进行自动预标注，人工修正后纳入数据集，形成数据闭环。
（预标注脚本见仓库根目录）
