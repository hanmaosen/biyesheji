import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np
#streamlit run app.py
# ==========================================
# 1. 网页基础设置
# ==========================================
st.set_page_config(page_title="织物缺陷检测系统-专业版", page_icon="🔍", layout="wide")

st.title("🧶 织物表面缺陷深度学习检测系统 (全尺寸支持版)")
st.markdown("针对 $4096 \\times 256$ 工业长图进行了滑动窗口优化")

# 专业缺陷中文映射
DEFECT_MAP = {
    '002': '断经 (Broken end)', '006': '断纱 (Broken yarn)', '010': '断纬 (Broken pick)',
    '016': '卷纬/纬缩 (Weft curling)', '019': '毛球 (Fuzzy ball)', '022': '切边 (Cut selvage)',
    '023': '折痕 (Crease)', '025': '经球 (Warp Ball)', '027': '纱结 (Knots)',
    '029': '污染/油污 (Contamination)', '030': '棉结 (Nep)', '036': '纬裂 (Weft crack)'
}


@st.cache_resource
def load_model():
    # 确保路径指向你最好的模型
    return YOLO("AITEX_Defect_Results/yolov8s_max_accuracy/weights/best.pt")


try:
    model = load_model()
    st.sidebar.success("✅ AI 模型加载成功！")
except Exception as e:
    st.sidebar.error(f"❌ 模型加载失败: {e}")
    st.stop()


# ==========================================
# 2. 核心算法：滑动窗口推理
# ==========================================
def sliding_window_inference(img_array, model, conf_thresh):
    h, w = img_array.shape[:2]
    win_size = 256
    step = 200  # 步长略小于窗口大小，产生56像素重叠，防止切断缺陷

    # 准备一个用于绘制结果的底图
    display_img = img_array.copy()
    all_detections = []

    # 如果图片宽度很大，开启滑动窗口
    if w > win_size:
        progress_bar = st.progress(0)
        steps = list(range(0, w - win_size + 1, step))
        # 确保最后一块也被覆盖
        if steps[-1] != w - win_size:
            steps.append(w - win_size)

        for i, x in enumerate(steps):
            # 1. 裁剪窗口
            patch = img_array[:, x:x + win_size]
            # 2. 推理
            results = model.predict(patch, conf=conf_thresh, verbose=False)

            # 3. 提取结果并转换坐标
            for box in results[0].boxes:
                b = box.xyxy[0].cpu().numpy()  # 获取 [x1, y1, x2, y2]
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                # 关键：将局部坐标转换为全局坐标
                global_box = [b[0] + x, b[1], b[2] + x, b[3]]
                all_detections.append({'box': global_box, 'conf': conf, 'cls': cls_id})

                # 在大图上画框
                label = f"{DEFECT_MAP.get(model.names[cls_id], model.names[cls_id])} {conf:.2%}"
                cv2.rectangle(display_img, (int(global_box[0]), int(global_box[1])),
                              (int(global_box[2]), int(global_box[3])), (0, 0, 255), 2)
                cv2.putText(display_img, label, (int(global_box[0]), int(global_box[1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            progress_bar.progress((i + 1) / len(steps))
    else:
        # 小图直接检测
        results = model.predict(img_array, conf=conf_thresh)
        result = results[0]
        display_img = result.plot()
        for box in result.boxes:
            all_detections.append({'conf': float(box.conf[0]), 'cls': int(box.cls[0])})

    return display_img, all_detections


# ==========================================
# 3. 界面交互
# ==========================================
conf_threshold = st.sidebar.slider("置信度阈值", 0.01, 1.0, 0.25, 0.05)

uploaded_file = st.file_uploader("📂 上传织物图像 (支持原图或切片)", type=["png", "jpg"])

if uploaded_file:
    img = Image.open(uploaded_file).convert('RGB')
    img_np = np.array(img)

    st.subheader("🔍 检测展示")
    # 对于 4096 的图，由于太长，我们上下堆叠显示
    with st.spinner('AI 正在全量扫描图像...'):
        processed_img, detections = sliding_window_inference(img_np, model, conf_threshold)

    st.image(img, caption="原始输入图像", use_container_width=True)
    st.image(processed_img, caption="AI 全量检测结果", use_container_width=True)

    st.subheader("📊 统计报告")
    if not detections:
        st.success("✅ 未发现明显缺陷。")
    else:
        st.error(f"⚠️ 警告：检测到 {len(detections)} 处潜在缺陷！")
        for i, det in enumerate(detections):
            name = DEFECT_MAP.get(model.names[det['cls']], model.names[det['cls']])
            st.write(f"- 缺陷 {i + 1}: **{name}** (置信度: {det['conf']:.2%})")

st.markdown("---")
st.caption("提示：长图检测需要多次滑动推理，耗时比单张切片略长。")