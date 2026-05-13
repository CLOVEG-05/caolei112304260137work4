# 交通标志检测实验

基于 YOLOv8 的交通标志检测任务实现。

## 项目结构

```
├── data.yaml              # 数据集配置文件
├── traffic_signs_detection.py  # 训练和测试脚本
├── generate_submission.py # 生成提交文件脚本
├── baseline_infer.py      # 基线推理脚本
├── sample_submission.csv  # 提交文件示例
├── 第四次实验报告模板.md   # 实验报告
├── test/                  # 测试数据集
│   └── images/            # 测试图像
└── runs/                  # 训练结果目录
    └── detect/
        └── traffic_signs_model-10/
            ├── weights/
            │   └── best.pt    # 训练好的模型
            └── results.png    # 训练结果图
```

## 数据集

本项目使用的交通标志数据集包含以下类别：

| 类别ID | 类别名称 |
|--------|----------|
| 0 | Green Light |
| 1 | Red Light |
| 2 | Speed Limit 10 |
| 3 | Speed Limit 100 |
| 4 | Speed Limit 110 |
| 5 | Speed Limit 120 |
| 6 | Speed Limit 20 |
| 7 | Speed Limit 30 |
| 8 | Speed Limit 40 |
| 9 | Speed Limit 50 |
| 10 | Speed Limit 60 |
| 11 | Speed Limit 70 |
| 12 | Speed Limit 80 |
| 13 | Speed Limit 90 |
| 14 | Stop |

## 环境要求

- Python 3.11+
- PyTorch 2.7.1+cu118
- ultralytics 8.4.47
- CUDA 11.8（推荐使用GPU）

安装依赖：
```bash
pip install ultralytics
```

## 训练模型

```bash
python traffic_signs_detection.py
```

训练参数：
- epochs: 20
- imgsz: 640
- batch: 8
- device: 0（GPU）

## 生成提交文件

```bash
python generate_submission.py
```

这将对 `test/images` 目录中的所有图像进行预测，并生成 `submission.csv` 文件。

## 训练结果

| 指标 | 数值 |
|------|------|
| mAP50 | 0.958 |
| mAP50-95 | 0.819 |
| Precision | 0.957 |
| Recall | 0.875 |

## 提交文件格式

提交文件 `submission.csv` 包含以下字段：
- image_id: 图像文件名
- class_id: 类别ID
- x_center: 边界框中心x坐标（归一化）
- y_center: 边界框中心y坐标（归一化）
- width: 边界框宽度（归一化）
- height: 边界框高度（归一化）
- confidence: 置信度

## 上传到 GitHub

```bash
# 初始化仓库
git init

# 添加文件
git add .

# 提交
git commit -m "Initial commit - Traffic Sign Detection"

# 添加远程仓库
git remote add origin https://github.com/CLOVEG-05/caolei112304260137work4.git

# 推送到主分支
git push -u origin main
```

## 实验报告

实验报告位于 `第四次实验报告模板.md`，包含完整的实验分析和结果讨论。

## License

MIT License
