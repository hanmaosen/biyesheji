import os
import cv2
import random
import yaml
import shutil
from pathlib import Path
from tqdm import tqdm


class AITEXDataProcessor_Extreme:
    def __init__(self, raw_data_dir: str, output_dir: str):
        self.raw_data_dir = Path(raw_data_dir)
        self.output_dir = Path(output_dir)

        # --- 这里的路径已经完全适配你截图中的文件夹名称 ---
        self.defect_dir = self.raw_data_dir / 'Defect_images'
        self.mask_dir = self.raw_data_dir / 'Mask_images'
        self.nodefect_dir = self.raw_data_dir / 'NODefect_images'

        # 滑动窗口参数 (极小步长，产生海量数据)
        self.window_size = 256
        self.step_size = 64
        self.min_box_area = 10

        # 缺陷代码映射表
        self.defect_codes = ['002', '010', '019', '023', '027', '030', '006', '016', '022', '025', '029', '036']
        self.code_to_id = {code: i for i, code in enumerate(self.defect_codes)}

    def setup_directories(self):
        """清理并创建 YOLO 标准目录结构"""
        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)

        for split in ['train', 'val']:
            (self.output_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

    def extract_bboxes_from_mask(self, mask_patch):
        """从掩码中提取检测框坐标"""
        bboxes = []
        _, thresh = cv2.threshold(mask_patch, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w * h < self.min_box_area or w <= 1 or h <= 1:
                continue

            w = min(w, self.window_size - x)
            h = min(h, self.window_size - y)

            x_c = (x + w / 2) / self.window_size
            y_c = (y + h / 2) / self.window_size
            w_norm = w / self.window_size
            h_norm = h / self.window_size

            bboxes.append(f"{x_c:.6f} {y_c:.6f} {w_norm:.6f} {h_norm:.6f}")
        return bboxes

    def process_images(self):
        all_patches = []

        # 1. 密集切割缺陷图
        defect_images = list(self.defect_dir.glob('*.png'))
        print("1/2 正在密集切割缺陷图像...")
        for img_path in tqdm(defect_images):
            mask_path = self.mask_dir / img_path.name.replace('.png', '_mask.png')
            if not mask_path.exists():
                continue

            class_id = self.code_to_id.get(img_path.name.split('_')[1], 0)
            img = cv2.imread(str(img_path))
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            h_img, w_img = img.shape[:2]

            for x_start in range(0, w_img - self.window_size + 1, self.step_size):
                patch_img = img[:, x_start:x_start + self.window_size]
                patch_mask = mask[:, x_start:x_start + self.window_size]
                bboxes = self.extract_bboxes_from_mask(patch_mask)
                patch_name = f"{img_path.stem}_loc{x_start}.png"

                if bboxes:
                    yolo_labels = [f"{class_id} {box}" for box in bboxes]
                    all_patches.append((patch_name, patch_img, yolo_labels))

        # 2. 提取无缺陷背景图
        nodefect_images = list(self.nodefect_dir.glob('*.png'))
        print("2/2 正在提取无缺陷背景...")
        for img_path in tqdm(nodefect_images):
            img = cv2.imread(str(img_path))
            h_img, w_img = img.shape[:2]
            for x_start in range(0, w_img - self.window_size + 1, self.window_size):
                patch_img = img[:, x_start:x_start + self.window_size]
                patch_name = f"{img_path.stem}_loc{x_start}.png"
                all_patches.append((patch_name, patch_img, []))

        # ==========================================
        # 执行数据集划分策略：训练集100%，验证集从中抽取50%
        # ==========================================
        print("\n执行数据划分策略...")
        train_dataset = all_patches

        val_count = int(len(all_patches) * 0.5)
        random.seed(42)
        val_dataset = random.sample(all_patches, val_count)

        print("正在保存训练集 (100%)...")
        self.save_dataset(train_dataset, 'train')
        print("正在保存验证集 (50%)...")
        self.save_dataset(val_dataset, 'val')

        print(f"\n处理完成！")
        print(f"-> 训练集包含图块: {len(train_dataset)} 张")
        print(f"-> 验证集包含图块: {len(val_dataset)} 张")

    def save_dataset(self, dataset, split):
        img_dir = self.output_dir / 'images' / split
        lbl_dir = self.output_dir / 'labels' / split

        for name, img, labels in dataset:
            cv2.imwrite(str(img_dir / name), img)
            with open(lbl_dir / name.replace('.png', '.txt'), 'w') as f:
                f.write('\n'.join(labels))

    def create_yaml(self):
        yaml_content = {
            'path': str(self.output_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'names': {i: code for i, code in enumerate(self.defect_codes)}
        }
        with open('aitex_dataset.yaml', 'w') as f:
            yaml.dump(yaml_content, f, default_flow_style=False)
        print("--> 配置文件 aitex_dataset.yaml 已成功生成！")


if __name__ == '__main__':
    # 读取你截图中的 AITEX 文件夹，将处理好的数据保存到 datasets/AITEX_YOLO 中
    processor = AITEXDataProcessor_Extreme(raw_data_dir='AITEX', output_dir='datasets/AITEX_YOLO')
    processor.setup_directories()
    processor.process_images()
    processor.create_yaml()