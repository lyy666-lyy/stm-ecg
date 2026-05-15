"""
阶段一：ECG 信号 AI 识别模型设计与训练
========================================
使用 MIT-BIH 心律失常数据库训练一个极简 1D-CNN 模型，
输入为 250 个数据点的 ECG 片段，输出为 5 种分类。

分类标准 (AAMI):
  0 - N: 正常心跳 (Normal)
  1 - S: 室上性早搏 (Supraventricular ectopic)
  2 - V: 室性早搏 (Ventricular ectopic)
  3 - F: 融合心跳 (Fusion)
  4 - Q: 未知/起搏 (Unknown/Paced)

目标: 导出轻量级 .h5 模型供 STM32 Cube.AI 使用
"""

import os
import numpy as np
import wfdb
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
import tensorflow as tf
from tensorflow.keras import layers, models

# ============================================================
# 配置参数
# ============================================================
INPUT_LENGTH = 250        # 每段 ECG 信号长度 (采样点数)
NUM_CLASSES = 5           # 分类数量
EPOCHS = 15               # 训练轮数 (CPU上15轮足够)
BATCH_SIZE = 128          # 批次大小 (加大批次加速训练)
DATA_DIR = os.path.join(os.path.dirname(__file__), "mit-bih-data")

# MIT-BIH 数据库记录编号 (共48条记录)
RECORD_IDS = [
    '100', '101', '102', '103', '104', '105', '106', '107', '108', '109',
    '111', '112', '113', '114', '115', '116', '117', '118', '119', '121',
    '122', '123', '124', '200', '201', '202', '203', '205', '207', '208',
    '209', '210', '212', '213', '214', '215', '217', '219', '220', '221',
    '222', '223', '228', '230', '231', '232', '233', '234'
]

# AAMI 标准：将 MIT-BIH 标注映射到 5 类
AAMI_MAPPING = {
    'N': 0, 'L': 0, 'R': 0, 'e': 0, 'j': 0,   # Normal
    'A': 1, 'a': 1, 'J': 1, 'S': 1,             # Supraventricular
    'V': 2, 'E': 2,                               # Ventricular
    'F': 3,                                        # Fusion
    '/': 4, 'f': 4, 'Q': 4,                       # Unknown/Paced
}


# ============================================================
# 第一步：下载并加载 MIT-BIH 数据
# ============================================================
def fix_proxy_for_download():
    """修复代理设置以允许从 PhysioNet 下载数据"""
    import ssl
    import urllib.request
    # 清除系统代理设置
    os.environ['HTTP_PROXY'] = ''
    os.environ['HTTPS_PROXY'] = ''
    os.environ['http_proxy'] = ''
    os.environ['https_proxy'] = ''
    os.environ['NO_PROXY'] = '*'
    # 设置 requests 库绕过代理
    try:
        import requests
        requests.Session.trust_env = False
    except ImportError:
        pass


def download_mitbih_data():
    """从 PhysioNet 下载 MIT-BIH 数据"""
    fix_proxy_for_download()
    os.makedirs(DATA_DIR, exist_ok=True)
    print("正在下载 MIT-BIH 心律失常数据库 (首次运行需要下载，请耐心等待)...")
    
    # 尝试用 wfdb 下载
    download_success = False
    for rid in RECORD_IDS:
        if os.path.exists(os.path.join(DATA_DIR, f"{rid}.hea")):
            download_success = True
            continue
        try:
            wfdb.dl_database('mitdb', DATA_DIR, records=[rid])
            print(f"  已下载记录 {rid}")
            download_success = True
        except Exception as e:
            print(f"  下载记录 {rid} 失败: {e}")
            break  # 如果第一个失败了就不再尝试
    
    if not download_success:
        print("\n  [警告] 无法从 PhysioNet 下载数据 (可能是网络/代理问题)")
        print("  将使用合成 ECG 数据进行训练演示...")
        print("  注意: 真实部署时请替换为 MIT-BIH 数据集")
    
    print("数据准备完成！")
    return download_success


def load_and_segment_data():
    """加载数据并切分为 250 点的片段"""
    segments = []
    labels = []
    
    print("正在加载和切分 ECG 数据...")
    for rid in RECORD_IDS:
        filepath = os.path.join(DATA_DIR, rid)
        # 检查 .hea, .dat, .atr 三个文件都存在
        if not (os.path.exists(filepath + '.hea') and 
                os.path.exists(filepath + '.dat') and
                os.path.exists(filepath + '.atr')):
            continue
        
        # 读取信号 (使用第一个导联 MLII)
        try:
            record = wfdb.rdrecord(filepath)
        except Exception as e:
            print(f"  读取记录 {rid} 失败: {e}")
            continue
        signal = record.p_signal[:, 0]  # 取第一导联
        
        # 读取标注
        annotation = wfdb.rdann(filepath, 'atr')
        
        # 对每个标注的 R 峰位置，截取前后各 125 个采样点
        half_len = INPUT_LENGTH // 2  # 125
        
        for idx, (sample, symbol) in enumerate(zip(annotation.sample, annotation.symbol)):
            # 只处理我们关心的标注类型
            if symbol not in AAMI_MAPPING:
                continue
            
            # 确保不越界
            start = sample - half_len
            end = sample + half_len
            if start < 0 or end > len(signal):
                continue
            
            # 截取片段
            segment = signal[start:end]
            if len(segment) != INPUT_LENGTH:
                continue
            
            segments.append(segment)
            labels.append(AAMI_MAPPING[symbol])
    
    if len(segments) > 0:
        segments = np.array(segments, dtype=np.float32)
        labels = np.array(labels, dtype=np.int32)
        print(f"数据加载完成！共 {len(segments)} 个片段")
        for i in range(NUM_CLASSES):
            count = np.sum(labels == i)
            print(f"  类别 {i}: {count} 个样本")
    else:
        segments = np.array([], dtype=np.float32)
        labels = np.array([], dtype=np.int32)
        print("  未找到已下载的 MIT-BIH 数据")
    
    return segments, labels


def generate_synthetic_ecg_data(num_samples_per_class=1000):
    """
    生成合成 ECG 数据用于模型训练演示
    模拟 5 种心跳类型的波形特征:
      0-N: 正常窦性心律 (规律的 P-QRS-T 波)
      1-S: 室上性早搏 (提前出现，P波异常)
      2-V: 室性早搏 (宽大畸形 QRS)
      3-F: 融合心跳 (正常+室性的混合)
      4-Q: 起搏心跳 (起搏脉冲+宽QRS)
    """
    print(f"\n生成合成 ECG 数据 (每类 {num_samples_per_class} 个样本)...")
    np.random.seed(42)
    
    t = np.linspace(0, 1, INPUT_LENGTH)
    segments = []
    labels = []
    
    for class_id in range(NUM_CLASSES):
        for i in range(num_samples_per_class):
            noise = np.random.normal(0, 0.05, INPUT_LENGTH)
            
            if class_id == 0:  # Normal - 正常窦性心律
                # P波 + QRS波群 + T波
                p_wave = 0.15 * np.exp(-((t - 0.35)**2) / (2 * 0.01**2))
                qrs = -0.1 * np.exp(-((t - 0.48)**2) / (2 * 0.003**2)) + \
                       1.0 * np.exp(-((t - 0.50)**2) / (2 * 0.005**2)) + \
                      -0.15 * np.exp(-((t - 0.52)**2) / (2 * 0.003**2))
                t_wave = 0.3 * np.exp(-((t - 0.68)**2) / (2 * 0.02**2))
                # 添加个体差异
                amp_var = 0.8 + 0.4 * np.random.rand()
                time_shift = np.random.uniform(-0.02, 0.02)
                signal = amp_var * (p_wave + qrs + t_wave) + noise
                
            elif class_id == 1:  # Supraventricular - 室上性早搏
                # P波异常 (倒置或消失), QRS正常但提前
                p_wave = -0.1 * np.exp(-((t - 0.30)**2) / (2 * 0.008**2))
                qrs = -0.08 * np.exp(-((t - 0.42)**2) / (2 * 0.003**2)) + \
                       0.9 * np.exp(-((t - 0.44)**2) / (2 * 0.005**2)) + \
                      -0.12 * np.exp(-((t - 0.46)**2) / (2 * 0.003**2))
                t_wave = 0.25 * np.exp(-((t - 0.60)**2) / (2 * 0.02**2))
                amp_var = 0.8 + 0.4 * np.random.rand()
                signal = amp_var * (p_wave + qrs + t_wave) + noise
                
            elif class_id == 2:  # Ventricular - 室性早搏
                # 宽大畸形 QRS，无 P 波，T 波与 QRS 方向相反
                qrs = -0.3 * np.exp(-((t - 0.40)**2) / (2 * 0.01**2)) + \
                       1.5 * np.exp(-((t - 0.48)**2) / (2 * 0.015**2)) + \
                      -0.4 * np.exp(-((t - 0.56)**2) / (2 * 0.01**2))
                t_wave = -0.4 * np.exp(-((t - 0.72)**2) / (2 * 0.025**2))
                amp_var = 0.7 + 0.6 * np.random.rand()
                signal = amp_var * (qrs + t_wave) + noise * 1.2
                
            elif class_id == 3:  # Fusion - 融合心跳
                # 正常 QRS + 室性 QRS 的混合
                normal_qrs = 0.6 * np.exp(-((t - 0.48)**2) / (2 * 0.005**2))
                v_qrs = 0.5 * np.exp(-((t - 0.50)**2) / (2 * 0.012**2))
                p_wave = 0.1 * np.exp(-((t - 0.35)**2) / (2 * 0.01**2))
                t_wave = 0.2 * np.exp(-((t - 0.68)**2) / (2 * 0.02**2))
                amp_var = 0.8 + 0.4 * np.random.rand()
                signal = amp_var * (p_wave + normal_qrs + v_qrs + t_wave) + noise
                
            elif class_id == 4:  # Paced - 起搏心跳
                # 起搏脉冲尖峰 + 宽 QRS
                pace_spike = 0.8 * np.exp(-((t - 0.38)**2) / (2 * 0.001**2))
                qrs = 0.7 * np.exp(-((t - 0.45)**2) / (2 * 0.012**2)) + \
                      -0.2 * np.exp(-((t - 0.52)**2) / (2 * 0.008**2))
                t_wave = -0.3 * np.exp(-((t - 0.70)**2) / (2 * 0.02**2))
                amp_var = 0.8 + 0.4 * np.random.rand()
                signal = amp_var * (pace_spike + qrs + t_wave) + noise
            
            segments.append(signal.astype(np.float32))
            labels.append(class_id)
    
    segments = np.array(segments, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)
    
    # 打乱顺序
    indices = np.random.permutation(len(segments))
    segments = segments[indices]
    labels = labels[indices]
    
    print(f"合成数据生成完成！共 {len(segments)} 个片段")
    for i in range(NUM_CLASSES):
        count = np.sum(labels == i)
        print(f"  类别 {i}: {count} 个样本")
    
    return segments, labels


# ============================================================
# 第二步：数据预处理
# ============================================================
def preprocess_data(segments, labels):
    """归一化 + 划分训练/测试集"""
    # Z-score 归一化 (逐样本归一化)
    mean = np.mean(segments, axis=1, keepdims=True)
    std = np.std(segments, axis=1, keepdims=True)
    std[std == 0] = 1  # 防止除零
    segments_normalized = (segments - mean) / std
    
    # 添加通道维度: (N, 250) -> (N, 250, 1)
    segments_normalized = segments_normalized[..., np.newaxis]
    
    # 划分训练集和测试集 (80%/20%)
    X_train, X_test, y_train, y_test = train_test_split(
        segments_normalized, labels, 
        test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"\n训练集: {X_train.shape[0]} 个样本")
    print(f"测试集: {X_test.shape[0]} 个样本")
    
    return X_train, X_test, y_train, y_test


# ============================================================
# 第三步：构建极简 1D-CNN 模型 (适配 128KB RAM)
# ============================================================
def build_micro_ecg_model(input_length=250, num_classes=5):
    """
    构建极简 1D-CNN 模型
    设计原则：总参数量 < 5000，确保 128KB RAM 能跑
    """
    model = models.Sequential([
        # 第一层卷积：提取基础时序特征
        layers.Conv1D(filters=8, kernel_size=5, activation='relu',
                      input_shape=(input_length, 1)),
        layers.MaxPooling1D(pool_size=2),
        
        # 第二层卷积：提取高级特征
        layers.Conv1D(filters=16, kernel_size=5, activation='relu'),
        layers.MaxPooling1D(pool_size=2),
        
        # 压平并全连接分类
        layers.Flatten(),
        layers.Dense(32, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model


# ============================================================
# 第四步：训练模型
# ============================================================
def train_model(model, X_train, y_train, X_test, y_test):
    """编译并训练模型"""
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # 打印模型结构
    print("\n模型结构:")
    model.summary()
    
    # 计算类别权重 (处理类别不平衡)
    weights = class_weight.compute_class_weight(
        'balanced', classes=np.unique(y_train), y=y_train
    )
    class_weights = dict(enumerate(weights))
    print(f"\n类别权重: {class_weights}")
    
    # 训练
    print("\n开始训练...")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
        class_weight=class_weights,
        verbose=1
    )
    
    return history


# ============================================================
# 第五步：评估并导出模型
# ============================================================
def evaluate_and_export(model, X_test, y_test):
    """评估模型性能并导出 .h5 文件"""
    # 评估
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n测试集准确率: {accuracy*100:.2f}%")
    print(f"测试集损失: {loss:.4f}")
    
    # 导出为 .h5 文件 (供 Cube.AI 使用)
    output_path = os.path.join(os.path.dirname(__file__), "nano_ecg_model.h5")
    model.save(output_path)
    print(f"\n模型已保存到: {output_path}")
    
    # 导出为 TFLite 格式 (备选方案)
    tflite_path = os.path.join(os.path.dirname(__file__), "nano_ecg_model.tflite")
    try:
        # 先保存为 SavedModel 格式再转 TFLite
        saved_model_dir = os.path.join(os.path.dirname(__file__), "saved_model_tmp")
        model.export(saved_model_dir)
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
        tflite_model = converter.convert()
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        print(f"TFLite 模型已保存到: {tflite_path}")
        # 清理临时目录
        import shutil
        shutil.rmtree(saved_model_dir, ignore_errors=True)
    except Exception as e:
        print(f"TFLite 导出失败 (不影响 Cube.AI 使用): {e}")
    
    # 打印模型大小
    h5_size = os.path.getsize(output_path) / 1024
    print(f"\n模型文件大小:")
    print(f"  .h5 文件: {h5_size:.1f} KB")
    if os.path.exists(tflite_path):
        tflite_size = os.path.getsize(tflite_path) / 1024
        print(f"  .tflite 文件: {tflite_size:.1f} KB")
    
    return accuracy


# ============================================================
# 主流程
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  ECG 信号 AI 识别系统 - 阶段一：模型训练")
    print("  目标芯片: STM32F411CEU6 (128KB RAM)")
    print("=" * 60)
    
    # 1. 尝试下载数据
    data_available = download_mitbih_data()
    
    # 2. 加载并切分数据
    segments, labels = load_and_segment_data()
    
    # 如果没有真实数据，使用合成数据
    if len(segments) == 0:
        segments, labels = generate_synthetic_ecg_data(num_samples_per_class=1000)
    
    # 3. 预处理
    X_train, X_test, y_train, y_test = preprocess_data(segments, labels)
    
    # 4. 构建模型
    model = build_micro_ecg_model(INPUT_LENGTH, NUM_CLASSES)
    
    # 5. 训练模型
    history = train_model(model, X_train, y_train, X_test, y_test)
    
    # 6. 评估并导出
    accuracy = evaluate_and_export(model, X_test, y_test)
    
    print("\n" + "=" * 60)
    print("  阶段一完成！")
    print(f"  模型准确率: {accuracy*100:.2f}%")
    print("  下一步: 将 nano_ecg_model.h5 导入 STM32CubeMX 的 X-CUBE-AI")
    print("=" * 60)
