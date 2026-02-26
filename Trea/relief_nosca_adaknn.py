import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

class ReliefF:
    """
    ReliefF算法用于特征评估
    """
    def __init__(self, n_features_to_keep=10, n_neighbors=5):
        self.n_features_to_keep = n_features_to_keep
        self.n_neighbors = n_neighbors
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.feature_scores = np.zeros(n_features)
        
        # 计算每个类别的样本
        classes = np.unique(y)
        class_samples = {c: X[y == c] for c in classes}
        
        # 对每个样本计算特征重要性
        # 限制样本数量以提高性能
        max_samples = min(n_samples, 1000)
        sample_indices = np.random.choice(n_samples, max_samples, replace=False)
        
        for i in sample_indices:
            sample = X[i]
            label = y[i]
            
            # 找到同一类的最近邻（Hit）
            same_class_samples = class_samples[label]
            if len(same_class_samples) > 1:
                # 计算到所有同类别样本的距离
                distances = np.linalg.norm(same_class_samples - sample, axis=1)
                # 找到最小距离的索引（排除自己）
                min_idx = np.argmin(distances)
                if distances[min_idx] > 0:  # 确保不是自己
                    hit = same_class_samples[min_idx]
                else:
                    # 如果最小距离是0（自己），找第二小的
                    sorted_indices = np.argsort(distances)
                    if len(sorted_indices) > 1:
                        hit = same_class_samples[sorted_indices[1]]
                    else:
                        continue
            else:
                continue
            
            # 找到不同类的最近邻（Miss）
            miss = None
            min_miss_dist = float('inf')
            for c in classes:
                if c != label:
                    other_class_samples = class_samples[c]
                    distances = np.linalg.norm(other_class_samples - sample, axis=1)
                    min_dist = np.min(distances)
                    if min_dist < min_miss_dist:
                        min_miss_dist = min_dist
                        miss = other_class_samples[np.argmin(distances)]
            
            # 更新特征得分
            if miss is not None:
                # 向量化计算，提高性能
                self.feature_scores += (np.abs(sample - hit) - np.abs(sample - miss))
        
        # 排序特征得分
        self.ranked_features = np.argsort(-self.feature_scores)
        return self
    
    def transform(self, X):
        return X[:, self.ranked_features[:self.n_features_to_keep]]

class NOSCA:
    """
    NOSCA算法用于特征选择
    """
    def __init__(self, n_features_to_select=10, max_iterations=100):
        self.n_features_to_select = n_features_to_select
        self.max_iterations = max_iterations
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # 限制样本数量以提高性能
        max_samples = min(n_samples, 500)  # 进一步减少样本数量
        sample_indices = np.random.choice(n_samples, max_samples, replace=False)
        X_sampled = X[sample_indices]
        y_sampled = y[sample_indices]
        
        # 初始化特征子集
        selected_features = []
        remaining_features = list(range(n_features))
        
        # 贪心选择初始特征（减少特征数量）
        max_selected = min(8, self.n_features_to_select)  # 最多选择8个特征
        while len(selected_features) < max_selected and remaining_features:
            best_score = -float('inf')
            best_feature = None
            
            # 限制评估的特征数量
            max_evaluate = min(15, len(remaining_features))
            evaluate_features = np.random.choice(remaining_features, max_evaluate, replace=False)
            
            for feature in evaluate_features:
                current_features = selected_features + [feature]
                score = self._evaluate_subset(X_sampled[:, current_features], y_sampled)
                if score > best_score:
                    best_score = score
                    best_feature = feature
            
            if best_feature is not None:
                selected_features.append(best_feature)
                remaining_features.remove(best_feature)
        
        # 局部搜索优化（进一步减少迭代次数）
        max_local_iterations = min(10, self.max_iterations)
        for _ in range(max_local_iterations):
            improved = False
            
            # 尝试替换特征
            for i in range(len(selected_features)):
                original_feature = selected_features[i]
                best_score = self._evaluate_subset(X_sampled[:, selected_features], y_sampled)
                best_replacement = None
                
                # 限制尝试的特征数量
                max_candidates = min(5, len(remaining_features))
                candidate_features = np.random.choice(remaining_features, max_candidates, replace=False)
                
                for feature in candidate_features:
                    temp_features = selected_features.copy()
                    temp_features[i] = feature
                    score = self._evaluate_subset(X_sampled[:, temp_features], y_sampled)
                    if score > best_score:
                        best_score = score
                        best_replacement = feature
                
                if best_replacement is not None:
                    selected_features[i] = best_replacement
                    remaining_features.remove(best_replacement)
                    remaining_features.append(original_feature)
                    improved = True
            
            if not improved:
                break
        
        self.selected_features = selected_features
        return self
    
    def _evaluate_subset(self, X_subset, y):
        """
        评估特征子集的性能
        """
        from sklearn.model_selection import cross_val_score
        from sklearn.neighbors import KNeighborsClassifier
        
        if X_subset.shape[1] == 0:
            return -float('inf')
        
        # 使用更少的交叉验证折数以提高性能
        clf = KNeighborsClassifier(n_neighbors=3)  # 减少k值
        scores = cross_val_score(clf, X_subset, y, cv=2)  # 从3折减少到2折
        return np.mean(scores)
    
    def transform(self, X):
        return X[:, self.selected_features]

class AdakNN:
    """
    自适应距离k近邻分类器
    """
    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors
        self.scaler = StandardScaler()
    
    def fit(self, X, y):
        self.X_train = self.scaler.fit_transform(X)
        self.y_train = y
        self.classes = np.unique(y)
        return self
    
    def predict(self, X):
        X_test = self.scaler.transform(X)
        y_pred = []
        
        for sample in X_test:
            # 计算到所有训练样本的距离
            distances = np.linalg.norm(self.X_train - sample, axis=1)
            
            # 找到最近的k个样本
            k_indices = np.argsort(distances)[:self.n_neighbors]
            k_labels = self.y_train[k_indices]
            
            # 自适应距离加权投票
            weights = 1.0 / (distances[k_indices] + 1e-10)
            class_weights = {c: 0 for c in self.classes}
            
            for label, weight in zip(k_labels, weights):
                class_weights[label] += weight
            
            # 预测类别
            y_pred.append(max(class_weights, key=class_weights.get))
        
        return np.array(y_pred)
    
    def predict_proba(self, X):
        X_test = self.scaler.transform(X)
        y_proba = []
        
        for sample in X_test:
            # 计算到所有训练样本的距离
            distances = np.linalg.norm(self.X_train - sample, axis=1)
            
            # 找到最近的k个样本
            k_indices = np.argsort(distances)[:self.n_neighbors]
            k_labels = self.y_train[k_indices]
            
            # 自适应距离加权投票
            weights = 1.0 / (distances[k_indices] + 1e-10)
            class_weights = {c: 0 for c in self.classes}
            
            for label, weight in zip(k_labels, weights):
                class_weights[label] += weight
            
            # 计算概率
            total_weight = sum(class_weights.values())
            proba = [class_weights[c] / total_weight for c in self.classes]
            y_proba.append(proba)
        
        return np.array(y_proba)

class RNA:
    """
    ReliefF-NOSCA-AdakNN算法
    """
    def __init__(self, n_features_relief=20, n_features_nosca=10, n_neighbors=5):
        self.relief = ReliefF(n_features_to_keep=n_features_relief)
        self.nosca = NOSCA(n_features_to_select=n_features_nosca)
        self.adaknn = AdakNN(n_neighbors=n_neighbors)
    
    def fit(self, X, y):
        # 1. 使用ReliefF评估特征
        X_relief = self.relief.fit(X, y).transform(X)
        
        # 2. 使用NOSCA选择特征
        X_nosca = self.nosca.fit(X_relief, y).transform(X_relief)
        
        # 3. 使用AdakNN训练分类器
        self.adaknn.fit(X_nosca, y)
        
        return self
    
    def predict(self, X):
        # 1. 使用ReliefF评估特征
        X_relief = self.relief.transform(X)
        
        # 2. 使用NOSCA选择特征
        X_nosca = self.nosca.transform(X_relief)
        
        # 3. 使用AdakNN预测
        return self.adaknn.predict(X_nosca)
    
    def predict_proba(self, X):
        # 1. 使用ReliefF评估特征
        X_relief = self.relief.transform(X)
        
        # 2. 使用NOSCA选择特征
        X_nosca = self.nosca.transform(X_relief)
        
        # 3. 使用AdakNN预测概率
        return self.adaknn.predict_proba(X_nosca)