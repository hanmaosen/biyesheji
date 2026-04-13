# 文件名: generate_thesis_plots.py
import pandas as pd
import matplotlib.pyplot as plt
import os

# 设置中文字体，防止画图时中文变成方块（Windows常用黑体）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def plot_thesis_curves():
    # 读取你截图中的 CSV 文件
    csv_path = "AITEX_Defect_Results/yolov8s_max_accuracy/results.csv"
    if not os.path.exists(csv_path):
        print(f"未找到 {csv_path}，请检查路径！")
        return

    # YOLO的CSV列名经常带有空格，清理一下
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    epochs = df['epoch']

    # ==========================================
    # 第一张图：训练与验证的 Loss 下降曲线
    # ==========================================
    plt.figure(figsize=(10, 6), dpi=300)  # 300dpi 保证论文打印清晰
    plt.plot(epochs, df['train/box_loss'], label='训练集: 边界框损失 (Train Box Loss)', color='#1f77b4', linewidth=2)
    plt.plot(epochs, df['val/box_loss'], label='验证集: 边界框损失 (Val Box Loss)', color='#1f77b4', linestyle='--',
             linewidth=2)
    plt.plot(epochs, df['train/cls_loss'], label='训练集: 分类损失 (Train Cls Loss)', color='#ff7f0e', linewidth=2)
    plt.plot(epochs, df['val/cls_loss'], label='验证集: 分类损失 (Val Cls Loss)', color='#ff7f0e', linestyle='--',
             linewidth=2)

    plt.title('YOLOv8s 模型损失函数下降曲线', fontsize=16, fontweight='bold')
    plt.xlabel('训练轮数 (Epoch)', fontsize=14)
    plt.ylabel('损失值 (Loss)', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.savefig('AITEX_Defect_Results/Thesis_Loss_Curve.png', bbox_inches='tight')
    plt.close()
    print("✅ 成功生成论文配图 1：Thesis_Loss_Curve.png")

    # ==========================================
    # 第二张图：mAP 精度上升曲线
    # ==========================================
    plt.figure(figsize=(10, 6), dpi=300)
    plt.plot(epochs, df['metrics/mAP50(B)'], label='mAP @ 0.5 (标准精度)', color='#d62728', linewidth=2.5)
    plt.plot(epochs, df['metrics/mAP50-95(B)'], label='mAP @ 0.5:0.95 (严格精度)', color='#2ca02c', linewidth=2.5)

    plt.title('YOLOv8s 模型平均精度均值 (mAP) 上升曲线', fontsize=16, fontweight='bold')
    plt.xlabel('训练轮数 (Epoch)', fontsize=14)
    plt.ylabel('准确率 (mAP)', fontsize=14)
    plt.legend(fontsize=12, loc='lower right')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.savefig('AITEX_Defect_Results/Thesis_mAP_Curve.png', bbox_inches='tight')
    plt.close()
    print("✅ 成功生成论文配图 2：Thesis_mAP_Curve.png")


if __name__ == '__main__':
    plot_thesis_curves()