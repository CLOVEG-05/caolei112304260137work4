# YOLOv8 Traffic Sign Detection

基于 YOLOv8 的交通标志目标检测项目。

## 📋 项目简介

使用 Ultralytics YOLOv8 模型对交通标志进行目标检测。数据集通过 Roboflow 获取和预处理。

## 📊 数据集

- 来源: Roboflow
- 类别: 多种交通标志类型
- 标注格式: YOLO 格式

## 🛠️ 技术栈

- Python
- Ultralytics YOLOv8
- OpenCV
- Roboflow

## 📁 项目结构

```
├── data.yaml                  # 数据集配置
├── traffic_signs_detection.py # 训练脚本
├── generate_submission.py     # 提交文件生成
├── train/                     # 训练集
├── valid/                     # 验证集
├── test/                      # 测试集
├── runs/                      # 训练结果
└── yolov8n.pt                 # 预训练权重
```

## 📝 License

MIT
