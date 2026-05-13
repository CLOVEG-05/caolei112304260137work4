import os
import csv
from pathlib import Path

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import ultralytics.utils.checks
original_check_font = ultralytics.utils.checks.check_font
ultralytics.utils.checks.check_font = lambda *args, **kwargs: None

from ultralytics import YOLO

def generate_submission(model_path, test_dir='test/images', output_file='submission.csv'):
    model = YOLO(model_path)
    
    image_paths = sorted([p for p in Path(test_dir).iterdir() if p.is_file()])
    
    with Path(output_file).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['image_id', 'class_id', 'x_center', 'y_center', 'width', 'height', 'confidence'])
        writer.writeheader()
        
        for i, img_path in enumerate(image_paths):
            results = model.predict(source=str(img_path), conf=0.001, save=False, verbose=False)
            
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
    print('开始生成提交文件...')
    model_path = 'runs/detect/traffic_signs_model-10/weights/best.pt'
    generate_submission(model_path)
    print('\n完成！')
