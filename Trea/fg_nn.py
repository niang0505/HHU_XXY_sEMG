import numpy as np
import random
import math

class BPNeuralNetwork:
    """
    反向传播神经网络
    """
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # 初始化权重和偏置
        self.weights_input_hidden = np.random.randn(input_size, hidden_size)
        self.bias_hidden = np.zeros((1, hidden_size))
        self.weights_hidden_output = np.random.randn(hidden_size, output_size)
        self.bias_output = np.zeros((1, output_size))
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
    
    def sigmoid_derivative(self, x):
        return x * (1 - x)
    
    def forward(self, X):
        # 前向传播
        self.hidden_input = np.dot(X, self.weights_input_hidden) + self.bias_hidden
        self.hidden_output = self.sigmoid(self.hidden_input)
        self.final_input = np.dot(self.hidden_output, self.weights_hidden_output) + self.bias_output
        self.final_output = self.sigmoid(self.final_input)
        return self.final_output
    
    def backward(self, X, y, learning_rate):
        # 反向传播
        error = y - self.final_output
        d_final_output = error * self.sigmoid_derivative(self.final_output)
        
        error_hidden = d_final_output.dot(self.weights_hidden_output.T)
        d_hidden_output = error_hidden * self.sigmoid_derivative(self.hidden_output)
        
        # 更新权重和偏置
        self.weights_hidden_output += self.hidden_output.T.dot(d_final_output) * learning_rate
        self.bias_output += np.sum(d_final_output, axis=0, keepdims=True) * learning_rate
        self.weights_input_hidden += X.T.dot(d_hidden_output) * learning_rate
        self.bias_hidden += np.sum(d_hidden_output, axis=0, keepdims=True) * learning_rate
    
    def train(self, X, y, epochs, learning_rate):
        for epoch in range(epochs):
            output = self.forward(X)
            self.backward(X, y, learning_rate)
    
    def predict(self, X):
        return self.forward(X)
    
    def get_parameters(self):
        """
        获取模型参数
        """
        params = np.concatenate([
            self.weights_input_hidden.flatten(),
            self.bias_hidden.flatten(),
            self.weights_hidden_output.flatten(),
            self.bias_output.flatten()
        ])
        return params
    
    def set_parameters(self, params):
        """
        设置模型参数
        """
        idx = 0
        
        # 设置输入层到隐藏层的权重
        size = self.input_size * self.hidden_size
        self.weights_input_hidden = params[idx:idx+size].reshape(self.input_size, self.hidden_size)
        idx += size
        
        # 设置隐藏层偏置
        size = self.hidden_size
        self.bias_hidden = params[idx:idx+size].reshape(1, self.hidden_size)
        idx += size
        
        # 设置隐藏层到输出层的权重
        size = self.hidden_size * self.output_size
        self.weights_hidden_output = params[idx:idx+size].reshape(self.hidden_size, self.output_size)
        idx += size
        
        # 设置输出层偏置
        size = self.output_size
        self.bias_output = params[idx:idx+size].reshape(1, self.output_size)

class FOA:
    """
    果蝇优化算法
    """
    def __init__(self, population_size, max_iterations, problem_dimension, search_range):
        self.population_size = population_size
        self.max_iterations = max_iterations
        self.problem_dimension = problem_dimension
        self.search_range = search_range
    
    def optimize(self, fitness_function):
        # 初始化果蝇群体位置
        population = np.random.rand(self.population_size, self.problem_dimension) * self.search_range * 2 - self.search_range
        
        # 初始化最优解
        best_fitness = float('inf')
        best_position = None
        
        for iteration in range(self.max_iterations):
            # 计算每个果蝇的适应度
            fitness_values = np.array([fitness_function(individual) for individual in population])
            
            # 找到当前最优果蝇
            current_best_idx = np.argmin(fitness_values)
            current_best_fitness = fitness_values[current_best_idx]
            current_best_position = population[current_best_idx].copy()
            
            # 更新全局最优解
            if current_best_fitness < best_fitness:
                best_fitness = current_best_fitness
                best_position = current_best_position.copy()
            
            # 果蝇群体向最优位置靠近
            for i in range(self.population_size):
                # 随机飞行
                fly_distance = np.random.rand(self.problem_dimension) * 0.1
                fly_direction = np.random.choice([-1, 1], self.problem_dimension)
                population[i] = current_best_position + fly_distance * fly_direction
                
                # 边界检查
                population[i] = np.clip(population[i], -self.search_range, self.search_range)
        
        return best_position, best_fitness

class GA:
    """
    遗传算法
    """
    def __init__(self, population_size, max_iterations, problem_dimension, mutation_rate, crossover_rate):
        self.population_size = population_size
        self.max_iterations = max_iterations
        self.problem_dimension = problem_dimension
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
    
    def optimize(self, fitness_function):
        # 初始化种群
        population = np.random.randn(self.population_size, self.problem_dimension)
        
        # 初始化最优解
        best_fitness = float('inf')
        best_individual = None
        
        for iteration in range(self.max_iterations):
            # 计算适应度
            fitness_values = np.array([fitness_function(individual) for individual in population])
            
            # 找到当前最优个体
            current_best_idx = np.argmin(fitness_values)
            current_best_fitness = fitness_values[current_best_idx]
            current_best_individual = population[current_best_idx].copy()
            
            # 更新全局最优解
            if current_best_fitness < best_fitness:
                best_fitness = current_best_fitness
                best_individual = current_best_individual.copy()
            
            # 选择
            selected_indices = self._selection(fitness_values)
            selected_population = population[selected_indices]
            
            # 交叉
            offspring = self._crossover(selected_population)
            
            # 变异
            offspring = self._mutation(offspring)
            
            # 替换种群
            population = offspring
        
        return best_individual, best_fitness
    
    def _selection(self, fitness_values):
        # 轮盘赌选择
        fitness_sum = np.sum(fitness_values)
        if fitness_sum == 0:
            return np.random.choice(len(fitness_values), self.population_size)
        
        probabilities = 1 / fitness_values
        probabilities = probabilities / np.sum(probabilities)
        return np.random.choice(len(fitness_values), self.population_size, p=probabilities)
    
    def _crossover(self, population):
        offspring = []
        for i in range(0, len(population), 2):
            if i + 1 < len(population) and random.random() < self.crossover_rate:
                parent1 = population[i]
                parent2 = population[i+1]
                crossover_point = random.randint(1, len(parent1)-1)
                child1 = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
                child2 = np.concatenate([parent2[:crossover_point], parent1[crossover_point:]])
                offspring.extend([child1, child2])
            else:
                if i < len(population):
                    offspring.append(population[i])
                if i + 1 < len(population):
                    offspring.append(population[i+1])
        return np.array(offspring)
    
    def _mutation(self, population):
        for i in range(len(population)):
            if random.random() < self.mutation_rate:
                mutation_point = random.randint(0, len(population[i])-1)
                population[i][mutation_point] += np.random.randn() * 0.1
        return population

class FGNN:
    """
    基于FOA和GA优化的BP-NN模型
    """
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.nn = BPNeuralNetwork(input_size, hidden_size, output_size)
        
        # 计算参数数量
        self.param_count = (
            input_size * hidden_size + 
            hidden_size + 
            hidden_size * output_size + 
            output_size
        )
    
    def fitness_function(self, params):
        """
        适应度函数
        """
        self.nn.set_parameters(params)
        
        # 计算预测误差
        predictions = self.nn.predict(self.X_train)
        error = np.mean((self.y_train - predictions) ** 2)
        return error
    
    def train(self, X, y, foa_iterations=50, ga_iterations=50):
        self.X_train = X
        self.y_train = y
        
        # 步骤1: 使用FOA进行全局搜索
        print("使用FOA进行全局搜索...")
        foa = FOA(
            population_size=20,
            max_iterations=foa_iterations,
            problem_dimension=self.param_count,
            search_range=1.0
        )
        foa_best_params, foa_best_fitness = foa.optimize(self.fitness_function)
        print(f"FOA优化完成，最优适应度: {foa_best_fitness}")
        
        # 步骤2: 使用GA进行局部优化
        print("使用GA进行局部优化...")
        ga = GA(
            population_size=20,
            max_iterations=ga_iterations,
            problem_dimension=self.param_count,
            mutation_rate=0.1,
            crossover_rate=0.8
        )
        
        # 设置GA的初始种群为FOA的最优解附近
        initial_population = []
        for _ in range(20):
            noise = np.random.randn(self.param_count) * 0.1
            initial_population.append(foa_best_params + noise)
        
        # 定义GA的适应度函数
        def ga_fitness_function(params):
            return self.fitness_function(params)
        
        ga_best_params, ga_best_fitness = ga.optimize(ga_fitness_function)
        print(f"GA优化完成，最优适应度: {ga_best_fitness}")
        
        # 设置最优参数到神经网络
        self.nn.set_parameters(ga_best_params)
    
    def predict(self, X):
        return self.nn.predict(X)
    
    def evaluate(self, X, y):
        predictions = self.predict(X)
        predictions = (predictions > 0.5).astype(int)
        accuracy = np.mean(predictions == y)
        return accuracy