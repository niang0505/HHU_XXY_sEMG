import numpy as np
import scipy.signal as signal
import scipy.stats as stats
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Flatten, Dropout
from relief_nosca_adaknn import RNA
from fg_nn import FGNN

class SEMGFatigueDetector:
    def __init__(self, fs=2000, lowcut=20, highcut=500, notch_freq=50, window_size=0.2, overlap=0.5, model_type='fg_nn'):
        """
        初始化表面肌电信号疲劳检测系统
        
        参数:
        fs: 采样率 (Hz)
        lowcut: 高通滤波截止频率 (Hz)
        highcut: 低通滤波截止频率 (Hz)
        notch_freq: 陷波频率 (Hz)
        window_size: 分析窗口大小 (秒)
        overlap: 窗口重叠率
        model_type: 模型类型 ('svm', 'deep_learning', 'rna' 或 'fg_nn')
        """
        self.fs = fs
        self.lowcut = lowcut
        self.highcut = highcut
        self.notch_freq = notch_freq
        self.window_size = window_size
        self.overlap = overlap
        self.scaler = StandardScaler()
        self.model_type = model_type
        
        if model_type == 'svm':
            self.model = SVC(kernel='rbf', C=1.0, gamma='scale')
        elif model_type == 'deep_learning':
            self.model = self._build_deep_learning_model()
        elif model_type == 'rna':
            self.model = RNA()
        else:  # fg_nn
            # 暂时不初始化，在train_model中根据输入特征维度初始化
            self.model = None
    
    def preprocess_signal(self, emg_data):
        """
        信号预处理
        
        参数:
        emg_data: 原始表面肌电信号
        
        返回:
        processed_data: 预处理后的信号
        """
        # 1. 带通滤波
        nyquist = 0.5 * self.fs
        
        # 确保频率在有效范围内
        lowcut = min(self.lowcut, nyquist * 0.999)
        highcut = min(self.highcut, nyquist * 0.999)
        
        # 确保低通频率大于高通频率
        if lowcut >= highcut:
            lowcut = nyquist * 0.01
            highcut = nyquist * 0.99
        
        # 归一化到0-1范围
        low = lowcut / nyquist
        high = highcut / nyquist
        
        # 确保频率在有效范围内
        low = max(0.001, min(0.999, low))
        high = max(0.001, min(0.999, high))
        
        b, a = signal.butter(4, [low, high], btype='band')
        filtered_data = signal.filtfilt(b, a, emg_data)
        
        # 2. 陷波滤波（去除50Hz工频干扰）
        b_notch, a_notch = signal.iirnotch(self.notch_freq, 30, self.fs)
        filtered_data = signal.filtfilt(b_notch, a_notch, filtered_data)
        
        # 3. 信号分割（滑动窗口）
        window_samples = int(self.window_size * self.fs)
        overlap_samples = int(window_samples * self.overlap)
        step = window_samples - overlap_samples
        
        windows = []
        for i in range(0, len(filtered_data) - window_samples + 1, step):
            window = filtered_data[i:i+window_samples]
            windows.append(window)
        
        return np.array(windows)
    
    def _build_deep_learning_model(self):
        """
        构建深度学习模型
        
        返回:
        model: 构建好的深度学习模型
        """
        model = Sequential([
            # 卷积层提取局部特征
            Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(100, 1)),
            MaxPooling1D(pool_size=2),
            Conv1D(filters=128, kernel_size=3, activation='relu'),
            MaxPooling1D(pool_size=2),
            
            # LSTM层提取时序特征
            LSTM(64, return_sequences=True),
            LSTM(32),
            
            # 全连接层
            Dense(64, activation='relu'),
            Dropout(0.5),
            Dense(32, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model
    
    def extract_features(self, windows):
        """
        特征提取
        
        参数:
        windows: 分割后的信号窗口
        
        返回:
        features: 提取的特征矩阵
        """
        if self.model_type == 'deep_learning':
            # 对于深度学习模型，直接返回窗口数据作为输入
            return windows.reshape(-1, windows.shape[1], 1)
        
        # 对于SVM和RNA模型，提取传统特征
        features = []
        
        for window in windows:
            # 时域特征
            rms = np.sqrt(np.mean(window**2))  # 均方根
            mav = np.mean(np.abs(window))  # 平均绝对值
            iemg = np.sum(np.abs(window))  # 积分肌电值
            var = np.var(window)  # 方差
            std = np.std(window)  # 标准差
            peak = np.max(np.abs(window))  # 峰值
            skewness = stats.skew(window)  # 偏度
            kurtosis = stats.kurtosis(window)  # 峰度
            
            # 修正的平均绝对值（MAV2）
            n = len(window)
            w = np.ones(n)
            w[(n//4):(3*n//4)] = 4
            w[(3*n//4):] = 0.25
            mav2 = np.mean(np.abs(window) * w)
            
            # 过零率（ZCR）
            zcr = 0
            for i in range(1, len(window)):
                if window[i-1] * window[i] < 0 and abs(window[i] - window[i-1]) >= 0.01:
                    zcr += 1
            
            # 斜率符号变化率（SSC）
            ssc = 0
            for i in range(1, len(window)-1):
                if (window[i] - window[i-1]) * (window[i+1] - window[i]) < 0 and abs(window[i+1] - window[i-1]) >= 0.01:
                    ssc += 1
            
            # 频域特征
            f, Pxx = signal.welch(window, self.fs, nperseg=len(window))
            
            # 平均功率频率（MPF）
            mpf = np.sum(f * Pxx) / np.sum(Pxx)
            
            # 中位频率（MF）
            cumsum_Pxx = np.cumsum(Pxx)
            mf_idx = np.argmax(cumsum_Pxx >= cumsum_Pxx[-1] // 2)
            mf = f[mf_idx]
            
            # 平均频率（MNF）
            mnf = np.sum(f * Pxx) / np.sum(Pxx)
            
            # 频域特征：频率标准差
            freq_std = np.sqrt(np.sum(((f - mpf) ** 2) * Pxx) / np.sum(Pxx))
            
            # 频域特征：高频能量比
            high_freq_idx = f > mpf
            high_freq_ratio = np.sum(Pxx[high_freq_idx]) / np.sum(Pxx)
            
            # 时频域特征（短时傅里叶变换）
            f_stft, t_stft, Zxx = signal.stft(window, self.fs, nperseg=128)
            stft_energy = np.mean(np.abs(Zxx)**2, axis=0)
            stft_mean = np.mean(stft_energy)
            stft_std = np.std(stft_energy)
            stft_max = np.max(stft_energy)
            stft_min = np.min(stft_energy)
            
            # 组合特征
            window_features = [
                rms, mav, iemg, var, std, peak, skewness, kurtosis, 
                mav2, zcr, ssc, 
                mpf, mf, mnf, freq_std, high_freq_ratio, 
                stft_mean, stft_std, stft_max, stft_min
            ]
            features.append(window_features)
        
        return np.array(features)
    
    def train_model(self, features, labels):
        """
        训练疲劳评估模型
        
        参数:
        features: 特征矩阵
        labels: 标签（0-未疲劳，1-疲劳）
        """
        if self.model_type == 'deep_learning':
            # 对于深度学习模型
            # 划分训练集和测试集
            X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)
            
            # 训练深度学习模型
            history = self.model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test), verbose=1)
            
            # 评估模型
            loss, accuracy = self.model.evaluate(X_test, y_test, verbose=0)
            print(f"深度学习模型准确率: {accuracy:.4f}")
            
            # 生成预测结果
            y_pred = (self.model.predict(X_test) > 0.5).astype(int).flatten()
            print("混淆矩阵:")
            print(confusion_matrix(y_test, y_pred))
            print("\n分类报告:")
            print(classification_report(y_test, y_pred))
        elif self.model_type == 'rna':
            # 对于RNA模型
            # 划分训练集和测试集
            X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)
            
            # 训练RNA模型
            self.model.fit(X_train, y_train)
            
            # 评估模型
            y_pred = self.model.predict(X_test)
            accuracy = np.mean(y_pred == y_test)
            print(f"RNA模型准确率: {accuracy:.4f}")
            
            print("混淆矩阵:")
            print(confusion_matrix(y_test, y_pred))
            print("\n分类报告:")
            print(classification_report(y_test, y_pred))
        elif self.model_type == 'fg_nn':
            # 对于FG-NN模型
            # 数据标准化
            features_scaled = self.scaler.fit_transform(features)
            labels = labels.reshape(-1, 1)  # 调整标签形状
            
            # 划分训练集和测试集
            X_train, X_test, y_train, y_test = train_test_split(features_scaled, labels, test_size=0.2, random_state=42)
            
            # 初始化FG-NN模型
            input_size = X_train.shape[1]
            hidden_size = max(16, input_size // 2)  # 根据输入特征维度确定隐藏层大小
            output_size = 1
            self.model = FGNN(input_size, hidden_size, output_size)
            
            # 训练FG-NN模型
            self.model.train(X_train, y_train)
            
            # 评估模型
            accuracy = self.model.evaluate(X_test, y_test)
            print(f"FG-NN模型准确率: {accuracy:.4f}")
            
            # 生成预测结果
            y_pred = (self.model.predict(X_test) > 0.5).astype(int).flatten()
            y_test = y_test.flatten()
            print("混淆矩阵:")
            print(confusion_matrix(y_test, y_pred))
            print("\n分类报告:")
            print(classification_report(y_test, y_pred))
        else:
            # 对于SVM模型
            # 数据标准化
            features_scaled = self.scaler.fit_transform(features)
            
            # 划分训练集和测试集
            X_train, X_test, y_train, y_test = train_test_split(features_scaled, labels, test_size=0.2, random_state=42)
            
            # 训练SVM模型
            self.model.fit(X_train, y_train)
            
            # 评估模型
            y_pred = self.model.predict(X_test)
            print("混淆矩阵:")
            print(confusion_matrix(y_test, y_pred))
            print("\n分类报告:")
            print(classification_report(y_test, y_pred))
    
    def detect_fatigue(self, emg_data):
        """
        实时检测疲劳状态
        
        参数:
        emg_data: 实时表面肌电信号
        
        返回:
        fatigue_score: 疲劳评分（0-1，值越大表示越疲劳）
        is_fatigued: 是否疲劳（布尔值）
        """
        # 预处理
        windows = self.preprocess_signal(emg_data)
        
        # 提取特征
        features = self.extract_features(windows)
        
        if self.model_type == 'deep_learning':
            # 对于深度学习模型
            # 预测疲劳状态
            predictions = self.model.predict(features)
            predictions = predictions.flatten()
        elif self.model_type == 'rna':
            # 对于RNA模型
            # 预测疲劳状态
            predictions = self.model.predict(features)
        elif self.model_type == 'fg_nn':
            # 对于FG-NN模型
            # 特征标准化
            features_scaled = self.scaler.transform(features)
            # 预测疲劳状态
            predictions = self.model.predict(features_scaled)
            predictions = predictions.flatten()
        else:
            # 对于SVM模型
            # 特征标准化
            features_scaled = self.scaler.transform(features)
            # 预测疲劳状态
            predictions = self.model.predict(features_scaled)
        
        # 计算疲劳评分
        fatigue_score = np.mean(predictions)
        is_fatigued = fatigue_score > 0.5
        
        # 基于频域特征的额外判断
        if self.model_type != 'deep_learning':
            mpf_values = features[:, 9]  # 平均功率频率
            mf_values = features[:, 10]   # 中位频率
            
            # 计算频率下降率
            if len(mpf_values) > 1:
                if mpf_values[0] > 0:
                    mpf_decline = (mpf_values[0] - mpf_values[-1]) / mpf_values[0]
                    if mpf_decline > 0.1:
                        fatigue_score = min(1.0, fatigue_score + 0.2)
                if mf_values[0] > 0:
                    mf_decline = (mf_values[0] - mf_values[-1]) / mf_values[0]
                    if mf_decline > 0.1:
                        fatigue_score = min(1.0, fatigue_score + 0.2)
        
        return fatigue_score, is_fatigued
    
    def get_fatigue_level(self, fatigue_score):
        """
        获取疲劳等级
        
        参数:
        fatigue_score: 疲劳评分
        
        返回:
        level: 疲劳等级（0-无疲劳，1-轻度疲劳，2-中度疲劳，3-重度疲劳）
        """
        if fatigue_score < 0.3:
            return 0  # 无疲劳
        elif fatigue_score < 0.5:
            return 1  # 轻度疲劳
        elif fatigue_score < 0.8:
            return 2  # 中度疲劳
        else:
            return 3  # 重度疲劳

# 示例用法
if __name__ == "__main__":
    # 生成模拟数据（实际应用中应替换为真实采集的sEMG数据）
    def generate_sEMG_data(fs=2000, duration=60, fatigue=True):
        """生成模拟的表面肌电信号"""
        t = np.linspace(0, duration, int(fs * duration))
        
        # 基础信号
        base_signal = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 150 * t)
        
        # 添加噪声
        noise = 0.1 * np.random.randn(len(t))
        
        # 疲劳状态下的信号变化
        if fatigue:
            # 随着时间推移，频率降低，振幅增加
            frequency_modulation = 50 * (1 - 0.3 * t / duration)
            amplitude_modulation = 1 + 0.5 * t / duration
            signal_with_fatigue = amplitude_modulation * np.sin(2 * np.pi * frequency_modulation * t)
            signal_with_fatigue += 0.5 * amplitude_modulation * np.sin(2 * np.pi * 3 * frequency_modulation * t)
            return signal_with_fatigue + noise
        else:
            return base_signal + noise
    
    # 创建检测器实例
    detector = SEMGFatigueDetector()
    
    # 生成训练数据
    non_fatigued_data = generate_sEMG_data(fatigue=False)
    fatigued_data = generate_sEMG_data(fatigue=True)
    
    # 预处理和特征提取
    non_fatigued_windows = detector.preprocess_signal(non_fatigued_data)
    fatigued_windows = detector.preprocess_signal(fatigued_data)
    
    non_fatigued_features = detector.extract_features(non_fatigued_windows)
    fatigued_features = detector.extract_features(fatigued_windows)
    
    # 构建训练数据集
    X = np.vstack([non_fatigued_features, fatigued_features])
    y = np.hstack([np.zeros(len(non_fatigued_features)), np.ones(len(fatigued_features))])
    
    # 训练模型
    detector.train_model(X, y)
    
    # 测试实时检测
    test_data = generate_sEMG_data(fatigue=True, duration=10)
    fatigue_score, is_fatigued = detector.detect_fatigue(test_data)
    fatigue_level = detector.get_fatigue_level(fatigue_score)
    
    print(f"\n实时检测结果:")
    print(f"疲劳评分: {fatigue_score:.2f}")
    print(f"是否疲劳: {is_fatigued}")
    print(f"疲劳等级: {fatigue_level} ({['无疲劳', '轻度疲劳', '中度疲劳', '重度疲劳'][fatigue_level]})")