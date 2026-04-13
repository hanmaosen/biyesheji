from graphviz import Digraph

def generate_research_flowchart():
    # 创建一个有向图，设置分辨率和字体
    dot = Digraph(name='Research Workflow', format='png', filename='Research_Flowchart')
    dot.attr(rankdir='TB', size='8,10', dpi='300') # TB表示从上到下布局，300dpi满足打印要求
    dot.attr('node', shape='box', fontname='Microsoft YaHei', fontsize='12', style='rounded,filled', fillcolor='white')
    dot.attr('edge', fontname='Microsoft YaHei', fontsize='10')

    # 第一阶段：数据
    with dot.subgraph(name='cluster_0') as c:
        c.attr(label='第一阶段：数据获取与分析', style='dashed', fontname='Microsoft YaHei')
        c.node('A', 'AITEX 织物图像数据库\n(12种典型疵点)')
        c.node('B', '数据痛点分析\n(4096x256高长宽比 / 样本稀缺)')
        c.edge('A', 'B')

    # 第二阶段：预处理 (核心创新)
    with dot.subgraph(name='cluster_1') as c:
        c.attr(label='第二阶段：预处理算法设计', style='dashed', fontname='Microsoft YaHei')
        c.node('C', '密集滑动窗口切分策略\n(窗口:256x256 | 步长:200)')
        c.node('D', '重叠率控制\n(防止边缘疵点截断)')
        c.node('E', '负样本增强\n(引入纯净背景图降低误报)')
        c.node('F', '标准 YOLO 格式数据集构建')
        c.edge('B', 'C')
        c.edge('C', 'D')
        c.edge('D', 'E')
        c.edge('E', 'F')

    # 第三阶段：模型训练
    with dot.subgraph(name='cluster_2') as c:
        c.attr(label='第三阶段：目标检测模型构建', style='dashed', fontname='Microsoft YaHei')
        c.node('G', 'YOLOv8s 模型初始化\n(轻量化选型设计)')
        c.node('H', '超参数微调与训练\n(AdamW优化器 / 余弦退火学习率)')
        c.node('I', '实验结果量化分析\n(局部切片准确率96.3% / mAP 87.3%)')
        c.edge('F', 'G')
        c.edge('G', 'H')
        c.edge('H', 'I')

    # 第四阶段：系统实现
    with dot.subgraph(name='cluster_3') as c:
        c.attr(label='第四阶段：全幅检测系统集成', style='dashed', fontname='Microsoft YaHei')
        c.node('J', '底层扫描推理引擎\n(自适应 4096 长图切割预测)')
        c.node('K', '全局坐标映射算法\n(局部预测框补偿还原)')
        c.node('L', 'Streamlit 可视化交互界面\n(中文标签翻译 / 结果汇总统计)')
        c.edge('I', 'J')
        c.edge('J', 'K')
        c.edge('K', 'L')

    # 渲染并保存
    print("正在生成高清研究流程图...")
    dot.render(cleanup=True)
    print("✅ 成功！已生成 Research_Flowchart.png 文件，请直接插入论文中。")

if __name__ == '__main__':
    generate_research_flowchart()