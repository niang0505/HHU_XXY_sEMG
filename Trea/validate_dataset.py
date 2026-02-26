import os
import numpy as np
from sEMG_fatigue_detection import SEMGFatigueDetector

# 数据集路径
data_dir = r"F:\大创\大创\Trea\Dataset EMG Fatigue\Dataset EMG Fatigue\Data as txt Files"

def load_subject_data(subject_file):
    """加载单个受试者的数据"""
    data = []
    with open(subject_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                values = list(map(float, line.split()))
                if len(values) == 8:  # 8通道数据
                    data.append(values)
    return np.array(data)

def generate_labels(data_length, fs=200, total_duration=120):
    """生成疲劳标签（前60秒非疲劳，后60秒疲劳）"""
    half_duration = total_duration / 2
    half_samples = int(half_duration * fs)
    labels = np.zeros(data_length)
    if data_length > half_samples:
        labels[half_samples:] = 1  # 后一半数据标记为疲劳
    return labels

def validate_algorithm_on_dataset():
    """在完整数据集上验证算法"""
    # 获取所有受试者文件
    subject_files = [f for f in os.listdir(data_dir) if f.endswith('.txt')]
    print(f"找到 {len(subject_files)} 个受试者文件")
    
    # 对每个受试者进行分析
    for i, subject_file in enumerate(subject_files):
        print(f"\n=== 处理受试者 {i+1}/{len(subject_files)}: {subject_file} ===")
        
        # 加载数据
        file_path = os.path.join(data_dir, subject_file)
        emg_data = load_subject_data(file_path)
        print(f"数据形状: {emg_data.shape}")
        
        if emg_data.shape[0] == 0:
            print("数据为空，跳过")
            continue
        
        # 生成标签
        labels = generate_labels(len(emg_data))
        
        # 创建检测器实例，调整采样率为200Hz，使用FG-NN模型
        detector = SEMGFatigueDetector(fs=200, window_size=0.5, model_type='fg_nn')
        
        # 预处理和特征提取
        all_features = []
        all_labels = []
        
        # 使用所有通道的数据
        total_channels = emg_data.shape[1]
        print(f"处理 {total_channels} 个通道...")
        
        # 为所有通道生成统一的标签
        window_size = int(detector.window_size * detector.fs)
        step = int(window_size * (1 - detector.overlap))
        
        window_labels = []
        for j in range(0, emg_data.shape[0] - window_size + 1, step):
            mid_point = j + window_size // 2
            if mid_point < len(labels):
                window_labels.append(labels[mid_point])
        
        # 处理每个通道并融合特征
        channel_features = []
        
        for channel in range(total_channels):
            print(f"处理通道 {channel+1}/{total_channels}...")
            channel_data = emg_data[:, channel]
            
            print("  预处理信号...")
            windows = detector.preprocess_signal(channel_data)
            
            print("  提取特征...")
            features = detector.extract_features(windows)
            
            # 确保特征和标签长度匹配
            min_len = min(len(features), len(window_labels))
            if min_len > 0:
                channel_features.append(features[:min_len])
                print(f"  通道 {channel+1} 处理完成，添加 {min_len} 个样本")
        
        # 融合所有通道的特征
        if channel_features:
            # 确保所有通道的特征长度一致
            min_channel_len = min(len(cf) for cf in channel_features)
            fused_features = []
            
            for i in range(min_channel_len):
                # 融合所有通道在该时间点的特征
                fused_feature = []
                for cf in channel_features:
                    fused_feature.extend(cf[i])
                fused_features.append(fused_feature)
            
            all_features = np.array(fused_features)
            all_labels = np.array(window_labels[:min_channel_len])
            print(f"特征融合完成，融合后的特征形状: {all_features.shape}")
        
        all_features = np.array(all_features)
        all_labels = np.array(all_labels)
        
        if len(all_features) == 0:
            print("无法提取特征，跳过")
            continue
        
        print(f"提取的特征形状: {all_features.shape}")
        print(f"标签形状: {all_labels.shape}")
        
        # 训练模型
        detector.train_model(all_features, all_labels)
        
        # 测试实时检测
        # 使用最后10秒数据进行测试，使用所有通道
        test_data = emg_data[-2000:, :]  # 最后10秒，所有通道
        
        # 对于多通道数据，需要分别处理每个通道并融合特征
        if detector.model_type == 'rna' or detector.model_type == 'fg_nn':
            # 处理每个通道
            test_channel_features = []
            for channel in range(test_data.shape[1]):
                channel_data = test_data[:, channel]
                windows = detector.preprocess_signal(channel_data)
                features = detector.extract_features(windows)
                test_channel_features.append(features)
            
            # 融合特征
            if test_channel_features:
                min_len = min(len(cf) for cf in test_channel_features)
                fused_test_features = []
                for i in range(min_len):
                    fused_feature = []
                    for cf in test_channel_features:
                        fused_feature.extend(cf[i])
                    fused_test_features.append(fused_feature)
                
                if detector.model_type == 'rna':
                    # 使用RNA模型直接预测
                    predictions = detector.model.predict(np.array(fused_test_features))
                    fatigue_score = np.mean(predictions)
                    is_fatigued = fatigue_score > 0.5
                    fatigue_level = detector.get_fatigue_level(fatigue_score)
                else:  # fg_nn
                    # 使用FG-NN模型预测（需要标准化）
                    features_scaled = detector.scaler.transform(np.array(fused_test_features))
                    predictions = detector.model.predict(features_scaled)
                    fatigue_score = np.mean(predictions)
                    is_fatigued = fatigue_score > 0.5
                    fatigue_level = detector.get_fatigue_level(fatigue_score)
        else:
            # 对于其他模型，使用第一个通道
            fatigue_score, is_fatigued = detector.detect_fatigue(test_data[:, 0])
            fatigue_level = detector.get_fatigue_level(fatigue_score)
        
        print(f"\n实时检测结果:")
        print(f"疲劳评分: {fatigue_score:.2f}")
        print(f"是否疲劳: {is_fatigued}")
        print(f"疲劳等级: {fatigue_level} ({['无疲劳', '轻度疲劳', '中度疲劳', '重度疲劳'][fatigue_level]})")

if __name__ == "__main__":
    validate_algorithm_on_dataset()
