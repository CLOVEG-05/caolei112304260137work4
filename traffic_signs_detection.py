# 导入必要的库
import os
import csv
from pathlib import Path

# 解决 OpenMP 运行时库的问题
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# 先导入 ultralytics 模块，然后替换 check_font 函数
import ultralytics.utils.checks

# 保存原始的 check_font 函数
original_check_font = ultralytics.utils.checks.check_font

# 替换为无操作函数
ultralytics.utils.checks.check_font = lambda *args, **kwargs: None

# 现在导入 YOLO
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

# 数据集配置
data_yaml = 'data.yaml'

# 训练模型
def train_model():
    # 加载预训练模型
    model = YOLO('yolov8n.pt')
    
    # 训练模型
    results = model.train(
        data=data_yaml,
        epochs=20,
        imgsz=640,
        batch=8,
        device=0,
        amp=False,
        workers=4,
        name='traffic_signs_model'
    )
    
    return results

# 生成提交文件
def generate_submission(model_path, test_dir='test/images', output_file='submission.csv'):
    # 加载模型
    model = YOLO(model_path)
    
    # 获取所有测试图片
    image_paths = sorted([p for p in Path(test_dir).iterdir() if p.is_file()])
    
    # 创建CSV文件
    with Path(output_file).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['image_id', 'class_id', 'x_center', 'y_center', 'width', 'height', 'confidence'])
        writer.writeheader()
        
        # 遍历每张图片进行预测
        for i, img_path in enumerate(image_paths):
            results = model.predict(source=str(img_path), conf=0.001, save=False, verbose=False)
            
            # 处理预测结果
            for result in results:
                image_id = img_path.name
                if result.boxes is None:
                    continue
                
                for box in result.boxes:
                    x_center, y_center, width, height = box.xywhn[0].tolist()
                    writer.writerow({
                        'image_id': image_id,
                        'class_id': int(box.cls[0].item()),
                        'x_center': x_center,
                        'y_center': y_center,
                        'width': width,
                        'height': height,
                        'confidence': float(box.conf[0].item()),
                    })
            
            if (i + 1) % 50 == 0:
                print(f'已处理 {i + 1}/{len(image_paths)} 张图片')
    
    print(f'\n提交文件已生成: {output_file}')
    return output_file

if __name__ == '__main__':
    print('开始训练模型...')
    results = train_model()
    
    # 获取最佳模型路径
    best_model_path = results.save_dir / 'weights' / 'best.pt'
    print(f'\n最佳模型已保存到: {best_model_path}')
    
    print('\n开始生成提交文件...')
    generate_submission(str(best_model_path))
    
    print('\n所有任务完成！')
