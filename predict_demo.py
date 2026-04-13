# 文件名: predict_demo.py
from ultralytics import YOLO
import os


def main():
    # 读取你目前跑出来的最好的一次模型权重
    model = YOLO("AITEX_Defect_Results/yolov8s_max_accuracy/weights/best.pt")

    # 指定我们要去哪里拿图片做测试 (这里指向我们之前切好的验证集)
    val_dir = "datasets/AITEX_YOLO/images/val"

    # 自动从文件夹里挑选 6 张测试图片
    test_images = [os.path.join(val_dir, f) for f in os.listdir(val_dir) if f.endswith('.png')][:6]

    if test_images:
        print("🚀 开始对验证集图片进行缺陷检测，生成可视化论文素材...")
        # 运行预测，并将结果保存！
        model.predict(
            source=test_images,
            save=True,  # 必须为 True，才会保存画好框的图片
            project="AITEX_Defect_Results",
            name="Thesis_Predictions",  # 结果保存在这个文件夹下
            conf=0.25,  # 置信度阈值，低于25%的预测框不显示
            line_width=2  # 框的粗细，2比较适合展示
        )
        print("✅ 预测完毕！请打开 AITEX_Defect_Results/Thesis_Predictions 文件夹查看带检测框的图片。")
    else:
        print("❌ 未找到测试图片，请检查 datasets 路径。")


if __name__ == '__main__':
    main()