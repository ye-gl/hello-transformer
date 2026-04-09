# 1.1 神经网络基础

> 理解神经元、层、激活函数等核心概念

## 🧠 什么是神经网络？

想象你在 **整理衣柜**：看到一件衣服 → 判断类型 → 决定放哪。神经网络做的事情很像：看到数据 → 层层分析 → 给出结果。

它由大量**神经元**（节点）组成，这些神经元按层排列，通过**权重**连接。

### 神经元模型

单个神经元（感知机）的计算过程：

```
输出 = 激活函数(输入 × 权重 + 偏置)
```

用数学公式表示：

$$y = \sigma(\mathbf{w}^T \mathbf{x} + b)$$

其中：
- $\mathbf{x}$ 是输入向量
- $\mathbf{w}$ 是权重向量
- $b$ 是偏置
- $\sigma$ 是激活函数

### 神经网络结构

一个典型的神经网络包含：

```
输入层 → 隐藏层1 → 隐藏层2 → ... → 输出层
```

![Neural Network Structure](../../images/neural_network.png)

## 前向传播

前向传播（Forward Propagation）是数据从输入层流向输出层的过程：

### 单层计算

```python
import torch
import torch.nn.functional as F

# 输入数据 (batch_size=4, input_dim=10)
x = torch.randn(4, 10)

# 线性层参数
weight = torch.randn(10, 5)  # (input_dim, output_dim)
bias = torch.randn(5)

# 线性变换
z = x @ weight + bias

# 激活函数（ReLU）
output = F.relu(z)

print(f"输出形状: {output.shape}")  # torch.Size([4, 5])
```

### 多层网络

```python
class SimpleNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))  # 第一层 + ReLU
        x = F.relu(self.fc2(x))  # 第二层 + ReLU
        x = self.fc3(x)          # 输出层（无激活函数）
        return x

# 创建网络
model = SimpleNN(input_size=10, hidden_size=64, output_size=2)

# 前向传播
x = torch.randn(4, 10)
output = model(x)
print(f"输出形状: {output.shape}")  # torch.Size([4, 2])
```

## 常用激活函数

### ReLU (Rectified Linear Unit)

$$\text{ReLU}(x) = \max(0, x)$$

```python
x = torch.tensor([-2, -1, 0, 1, 2])
y = F.relu(x)
print(y)  # tensor([0, 0, 0, 1, 2])
```

**优点**：
- 计算简单
- 缓解梯度消失问题

**缺点**：
- Dead ReLU 问题（负数区域梯度为 0）

### Sigmoid

$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

```python
x = torch.tensor([-2, -1, 0, 1, 2], dtype=torch.float32)
y = torch.sigmoid(x)
print(y)  # tensor([0.1192, 0.2689, 0.5000, 0.7311, 0.8808])
```

**特点**：
- 输出范围 (0, 1)
- 常用于二分类输出层

### Tanh

$$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$$

```python
x = torch.tensor([-2, -1, 0, 1, 2], dtype=torch.float32)
y = torch.tanh(x)
print(y)  # tensor([-0.9640, -0.7616, 0.0000, 0.7616, 0.9640])
```

**特点**：
- 输出范围 (-1, 1)
- 零中心化，比 Sigmoid 更常用

## 损失函数

损失函数（Loss Function）衡量模型预测与真实值的差距。

### 均方误差（MSE）- 回归任务

$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

```python
criterion = nn.MSELoss()

predictions = torch.tensor([[2.5], [0.0], [2.1], [7.8]])
targets = torch.tensor([[3.0], [-0.5], [2.0], [7.0]])

loss = criterion(predictions, targets)
print(f"MSE Loss: {loss.item():.4f}")
```

### 交叉熵损失 - 分类任务

$$\text{CrossEntropy} = -\sum_{i=1}^{C} y_i \log(\hat{y}_i)$$

```python
criterion = nn.CrossEntropyLoss()

# logits (batch_size=2, num_classes=3)
logits = torch.randn(2, 3)
targets = torch.tensor([0, 2])  # 真实类别

loss = criterion(logits, targets)
print(f"CrossEntropy Loss: {loss.item():.4f}")
```

## 完整训练循环示例

```python
# 1. 准备数据
x_train = torch.randn(100, 10)
y_train = torch.randint(0, 2, (100,))

# 2. 创建模型
model = SimpleNN(input_size=10, hidden_size=32, output_size=2)

# 3. 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 4. 训练循环
epochs = 50
for epoch in range(epochs):
    # 前向传播
    outputs = model(x_train)
    loss = criterion(outputs, y_train)
    
    # 反向传播
    optimizer.zero_grad()  # 清零梯度
    loss.backward()        # 计算梯度
    optimizer.step()       # 更新参数
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
```

## 小结

- 神经网络由神经元按层排列组成，通过权重连接
- 前向传播是数据从输入到输出的计算过程
- 激活函数引入非线性，使网络能学习复杂模式
- 损失函数衡量预测质量，是优化的目标

---

**上一节**：[第一章概述](README.md) | **下一节**：[1.2 反向传播算法 →](backpropagation.md)
