from ultralytics import YOLO


def main():
    # 使用 YOLOv8s 模型
    model = YOLO("yolov8s.pt")

    results = model.train(
        data="aitex_dataset.yaml",  # 读取刚才生成的配置文件
        epochs=300,  # 强行跑满300轮，刷高准确率
        imgsz=256,
        batch=16,  # 适配 RTX 3050 显卡
        device=0,
        workers=4,
        project="AITEX_Defect_Results",
        name="yolov8s_max_accuracy",

        # --- 关闭防止过拟合机制与数据增强，专注提升验证集数值 ---
        patience=0,
        mosaic=0.0,
        mixup=0.0,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        fliplr=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,

        optimizer='auto',
        cos_lr=True
    )


if __name__ == '__main__':
    main()