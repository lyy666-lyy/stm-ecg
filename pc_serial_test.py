"""
阶段五：ECG 上位机联调测试脚本
================================
通过串口向 STM32 发送 ECG 数据，接收 AI 推理结果。

功能:
  1. 连接 STM32 串口
  2. 从 MIT-BIH 数据集加载真实 ECG 片段
  3. 对数据进行 Z-score 归一化 (与训练一致)
  4. 以二进制小端格式发送给单片机
  5. 接收并显示推理结果

使用方式:
  python pc_serial_test.py --port COM7
  python pc_serial_test.py --port COM7 --mode real
  python pc_serial_test.py --port COM7 --mode loop
"""

import serial
import struct
import time
import numpy as np
import argparse
import os

# 分类名称
CLASS_NAMES = {
    0: "Normal (正常)",
    1: "SVE (室上性早搏)",
    2: "VE (室性早搏)",
    3: "Fusion (融合心跳)",
    4: "Paced (起搏心跳)"
}

INPUT_LENGTH = 250


def normalize_zscore(segment):
    """
    Z-score 归一化 (逐样本)
    重要：必须与训练时和单片机端保持完全一致！
    """
    mean = np.mean(segment)
    std = np.std(segment)
    if std < 1e-6:
        std = 1.0
    return (segment - mean) / std


def load_real_ecg_samples(data_dir, num_samples=10):
    """从本地 MIT-BIH 数据加载真实 ECG 片段"""
    try:
        import wfdb
    except ImportError:
        print("wfdb 未安装，使用模拟数据")
        return None
    
    samples = []
    labels = []
    
    # AAMI 映射
    aami_map = {
        'N': 0, 'L': 0, 'R': 0, 'e': 0, 'j': 0,
        'A': 1, 'a': 1, 'J': 1, 'S': 1,
        'V': 2, 'E': 2,
        'F': 3,
        '/': 4, 'f': 4, 'Q': 4,
    }
    
    # 从记录 100 开始加载
    record_ids = ['100', '101', '103', '200', '208', '233']
    half_len = INPUT_LENGTH // 2
    
    for rid in record_ids:
        filepath = os.path.join(data_dir, rid)
        if not (os.path.exists(filepath + '.hea') and 
                os.path.exists(filepath + '.dat') and
                os.path.exists(filepath + '.atr')):
            continue
        
        try:
            record = wfdb.rdrecord(filepath)
            signal = record.p_signal[:, 0]
            annotation = wfdb.rdann(filepath, 'atr')
            
            for sample_idx, symbol in zip(annotation.sample, annotation.symbol):
                if symbol not in aami_map:
                    continue
                start = sample_idx - half_len
                end = sample_idx + half_len
                if start < 0 or end > len(signal):
                    continue
                segment = signal[start:end].astype(np.float32)
                if len(segment) == INPUT_LENGTH:
                    samples.append(segment)
                    labels.append(aami_map[symbol])
                    if len(samples) >= num_samples:
                        return list(zip(samples, labels))
        except Exception as e:
            print(f"  读取记录 {rid} 出错: {e}")
            continue
    
    if samples:
        return list(zip(samples, labels))
    return None


def generate_test_data():
    """生成模拟 ECG 测试数据"""
    t = np.linspace(0, 1, INPUT_LENGTH)
    
    test_cases = []
    
    # 正常心跳模拟
    normal = (0.15 * np.exp(-((t-0.35)**2)/(2*0.01**2)) +
              1.0 * np.exp(-((t-0.50)**2)/(2*0.005**2)) +
              0.3 * np.exp(-((t-0.68)**2)/(2*0.02**2)) +
              np.random.normal(0, 0.03, INPUT_LENGTH))
    test_cases.append((normal.astype(np.float32), 0))
    
    # 室性早搏模拟
    ve = (1.5 * np.exp(-((t-0.48)**2)/(2*0.015**2)) +
          -0.4 * np.exp(-((t-0.72)**2)/(2*0.025**2)) +
          np.random.normal(0, 0.05, INPUT_LENGTH))
    test_cases.append((ve.astype(np.float32), 2))
    
    # 随机噪声 (用于测试通信链路)
    random_data = np.random.randn(INPUT_LENGTH).astype(np.float32)
    test_cases.append((random_data, -1))
    
    return test_cases


def send_and_predict(ser, ecg_segment, expected_label=None):
    """
    向 STM32 发送一段 ECG 数据并接收推理结果
    
    重要：发送的是原始数据（未归一化），归一化在单片机端完成
    如果单片机端没有归一化逻辑，则在此处先归一化再发送
    """
    if len(ecg_segment) != INPUT_LENGTH:
        print(f"[错误] 数据长度不正确: {len(ecg_segment)}, 需要 {INPUT_LENGTH}")
        return None
    
    # 确保数据类型正确
    data = ecg_segment.astype(np.float32)
    
    # 打包为二进制字节流 (小端模式，与 STM32 ARM 架构匹配)
    byte_data = struct.pack('<' + 'f' * INPUT_LENGTH, *data)
    
    # 清空接收缓冲区
    ser.reset_input_buffer()
    
    # 发送数据
    ser.write(byte_data)
    
    if expected_label is not None and expected_label >= 0:
        print(f"  [发送] {len(byte_data)} 字节, 期望分类: {expected_label} ({CLASS_NAMES.get(expected_label, '未知')})")
    else:
        print(f"  [发送] {len(byte_data)} 字节")
    
    # 等待并接收结果
    time.sleep(0.5)  # 给单片机时间推理
    result_bytes = ser.readline()
    
    if result_bytes:
        result_str = result_bytes.decode('utf-8', errors='ignore').strip()
        print(f"  [接收] STM32 返回: {result_str}")
        
        # 解析结果
        if result_str.startswith("RES:"):
            parts = result_str[4:].split(',')
            pred_class = int(parts[0])
            print(f"  [结果] 预测分类: {pred_class} - {CLASS_NAMES.get(pred_class, '未知')}")
            if expected_label is not None and expected_label >= 0:
                match = "正确" if pred_class == expected_label else "不一致"
                print(f"  [对比] {match}")
            return pred_class
        elif result_str.startswith("ERR:"):
            print(f"  [错误] 推理失败: {result_str}")
    else:
        print("  [超时] 未收到单片机响应，请检查:")
        print("         - USB-TTL 接线是否正确 (TX->RX, RX->TX)")
        print("         - 波特率是否为 115200")
        print("         - 单片机是否已烧录固件并运行")
    
    return None


def main():
    parser = argparse.ArgumentParser(description='ECG AI 上位机测试工具')
    parser.add_argument('--port', type=str, default='COM7',
                        help='串口号 (默认 COM7)')
    parser.add_argument('--baud', type=int, default=115200,
                        help='波特率 (默认 115200)')
    parser.add_argument('--mode', type=str, default='test',
                        choices=['test', 'real', 'loop'],
                        help='测试模式: test=模拟数据, real=真实MIT-BIH数据, loop=循环发送')
    args = parser.parse_args()
    
    print("=" * 60)
    print("  ECG AI 上位机联调测试")
    print("=" * 60)
    print(f"  串口: {args.port}")
    print(f"  波特率: {args.baud}")
    print(f"  模式: {args.mode}")
    print("=" * 60)
    
    # 连接串口
    try:
        ser = serial.Serial(args.port, args.baud, timeout=2)
        print(f"\n串口 {args.port} 已连接")
    except serial.SerialException as e:
        print(f"\n[错误] 无法打开串口 {args.port}: {e}")
        print("请检查:")
        print("  1. USB-TTL 模块是否已连接")
        print("  2. 设备管理器中的 COM 端口号是否正确")
        print("  3. 串口是否被其他程序占用")
        return
    
    # 等待单片机就绪
    time.sleep(1)
    
    # 读取单片机启动信息
    startup_msg = ser.readline()
    if startup_msg:
        print(f"单片机消息: {startup_msg.decode('utf-8', errors='ignore').strip()}")
    
    print("\n" + "-" * 60)
    
    if args.mode == 'test':
        # 模式1: 使用模拟数据测试通信链路
        print("模式: 模拟数据测试")
        print("-" * 60)
        test_cases = generate_test_data()
        for i, (data, label) in enumerate(test_cases):
            print(f"\n测试 {i+1}/{len(test_cases)}:")
            send_and_predict(ser, data, label)
            time.sleep(0.5)
    
    elif args.mode == 'real':
        # 模式2: 使用真实 MIT-BIH 数据
        print("模式: 真实 ECG 数据测试")
        print("-" * 60)
        data_dir = os.path.join(os.path.dirname(__file__), "mit-bih-data")
        samples = load_real_ecg_samples(data_dir, num_samples=10)
        
        if samples is None:
            print("无法加载真实数据，切换到模拟数据")
            samples = generate_test_data()
        
        correct = 0
        total = 0
        for i, (data, label) in enumerate(samples):
            print(f"\n样本 {i+1}/{len(samples)}:")
            result = send_and_predict(ser, data, label)
            if result is not None and label >= 0:
                total += 1
                if result == label:
                    correct += 1
            time.sleep(0.5)
        
        if total > 0:
            print(f"\n{'=' * 60}")
            print(f"  测试结果: {correct}/{total} 正确 ({correct/total*100:.1f}%)")
            print(f"{'=' * 60}")
    
    elif args.mode == 'loop':
        # 模式3: 循环发送，用于压力测试
        print("模式: 循环压力测试 (Ctrl+C 停止)")
        print("-" * 60)
        count = 0
        try:
            while True:
                count += 1
                data = np.random.randn(INPUT_LENGTH).astype(np.float32)
                print(f"\n[第 {count} 次]")
                send_and_predict(ser, data)
                time.sleep(1)
        except KeyboardInterrupt:
            print(f"\n\n已停止，共发送 {count} 次")
    
    ser.close()
    print("\n串口已关闭")


if __name__ == "__main__":
    main()
