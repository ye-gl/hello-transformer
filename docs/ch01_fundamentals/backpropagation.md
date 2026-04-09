# 1.2 反向传播算法

> 学习如何计算梯度并更新网络参数

## 什么是反向传播？

想象你在 **考试改错**：老师给了你一个分数（损失），你需要找出哪里做错了，然后反向推算每道题扣了多少分。

反向传播就是这个道理：**从结果往前推**，找出每个"知识点"（神经元权重）对错误的责任有多大，然后针对性改进。

### 核心思想

```
损失 → 输出层 → 隐藏层2 → 隐藏层1 → ... → 输入层
```

反向传播从输出开始，将误差逐层向后传播，计算每层参数的梯度。

## 链式法则

链式法则是反向传播的数学基础：

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial z} \cdot \frac{\partial z}{\partial w}$$

### 简单示例

假设有函数：$y = (x \cdot w + b)^2$

计算 $\frac{\partial y}{\partial w}$：

```python
import torch

# 定义变量（需要梯度）
x = torch.tensor(2.0)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

# 前向计算
z = x * w + b
y = z ** 2

# 反向传播
y.backward()

print(f"dy/dw = {w.grad}")  # 应该等于 2 * z * x = 2 * 7 * 2 = 28
print(f"dy/db = {b.grad}")  # 应该等于 2 * z * 1 = 14
```

## 神经网络中的反向传播

### 单层网络

考虑简单的前向传播：

$$z = \mathbf{w}^T \mathbf{x} + b$$
$$a = \sigma(z)$$
$$L = \frac{1}{2}(a - y)^2$$

反向传播计算梯度：

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial a} \cdot \frac{\partial a}{\partial z} \cdot \frac{\partial z}{\partial w}$$

### PyTorch 自动求导

PyTorch 使用 `autograd` 自动计算梯度：

```python
import torch
import torch.nn as nn

# 创建简单网络
model = nn.Linear(10, 5)

# 输入数据
x = torch.randn(4, 10)
targets = torch.randn(4, 5)

# 前向传播
output = model(x)
loss = nn.MSELoss()(output, targets)

# 反向传播
loss.backward()

# 查看梯度
print(f"weight gradient shape: {model.weight.grad.shape}")
print(f"bias gradient shape: {model.bias.grad.shape}")
```

## 梯度计算详解

### 线性层梯度

对于 $Z = XW + b$：

```
∂L/∂W = X^T · ∂L/∂Z
∂L/∂b = sum(∂L/∂Z, dim=0)
∂L/∂X = ∂L/∂Z · W^T
```

```python
# 手动验证梯度
x = torch.randn(4, 10, requires_grad=True)
w = torch.randn(10, 5, requires_grad=True)
b = torch.randn(5, requires_grad=True)

z = x @ w + b
loss = z.sum()

loss.backward()

print(f"dx shape: {x.grad.shape}")  # torch.Size([4, 10])
print(f"dw shape: {w.grad.shape}")  # torch.Size([10, 5])
print(f"db shape: {b.grad.shape}")  # torch.Size([5])
```

### 激活函数梯度

#### ReLU 梯度

$$\frac{\partial \text{ReLU}}{\partial x} = \begin{cases} 1, & x > 0 \\ 0, & x \leq 0 \end{cases}$$

```python
x = torch.tensor([-1.0, 0.0, 1.0, 2.0], requires_grad=True)
y = torch.relu(x)
y.sum().backward()

print(f"ReLU gradient: {x.grad}")  # tensor([0., 0., 1., 1.])
```

#### Sigmoid 梯度

$$\frac{\partial \sigma}{\partial x} = \sigma(x) \cdot (1 - \sigma(x))$$

```python
x = torch.tensor([0.0], requires_grad=True)
y = torch.sigmoid(x)
y.backward()

print(f"Sigmoid gradient at x=0: {x.grad.item()}")  # 0.25 (= 0.5 * 0.5)
```

## 梯度消失与爆炸

### 梯度消失

当网络很深时，梯度在反向传播过程中可能变得非常小：

```python
# 演示梯度消失
class DeepNetwork(nn.Module):
    def __init__(self, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(10, 10) for _ in range(num_layers)
        ])
        self.output = nn.Linear(10, 1)
    
    def forward(self, x):
        for layer in self.layers:
            x = torch.sigmoid(layer(x))  # Sigmoid 容易导致梯度消失
        return self.output(x)

# 创建深层网络
model = DeepNetwork(num_layers=20)
x = torch.randn(1, 10)
output = model(x)
loss = output.sum()
loss.backward()

# 检查梯度
for i, layer in enumerate(model.layers):
    grad = layer.weight.grad.norm().item()
    print(f"Layer {i+1} gradient norm: {grad:.6f}")
```

### 解决方案

1. **使用 ReLU 激活函数**
2. **Batch Normalization**
3. **Residual Connections（残差连接）**
4. **适当的权重初始化**

```python
# 使用 ReLU 缓解梯度消失
class BetterDeepNetwork(nn.Module):
    def __init__(self, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(10, 10) for _ in range(num_layers)
        ])
        self.output = nn.Linear(10, 1)
    
    def forward(self, x):
        for layer in self.layers:
            x = torch.relu(layer(x))  # 使用 ReLU
        return self.output(x)
```

## 计算图可视化

PyTorch 动态构建计算图：

```python
x = torch.tensor(2.0, requires_grad=True)
w1 = torch.tensor(3.0, requires_grad=True)
w2 = torch.tensor(4.0, requires_grad=True)

a = x * w1
b = a + w2
c = b ** 2
c.backward()

print(f"dc/dx = {x.grad}")
print(f"dc/dw1 = {w1.grad}")
print(f"dc/dw2 = {w2.grad}")
```

计算图结构：
```
    x ──┐
        ├─→ (*) → a ──┐
    w1 ─┘              ├─→ (+) → b ──→ (**) → c
              w2 ──────┘
```

## 实战：手动实现反向传播

```python
import torch

class ManualLinear:
    """手动实现线性层的前向和反向传播"""
    
    def __init__(self, in_features, out_features):
        self.weight = torch.randn(in_features, out_features) / in_features
        self.bias = torch.zeros(out_features)
        self.grad_weight = None
        self.grad_bias = None
        self.input = None
    
    def forward(self, x):
        self.input = x
        return x @ self.weight + self.bias
    
    def backward(self, grad_output):
        # 计算梯度
        self.grad_weight = self.input.t() @ grad_output
        self.grad_bias = grad_output.sum(dim=0)
        grad_input = grad_output @ self.weight.t()
        return grad_input

# 测试
layer = ManualLinear(10, 5)
x = torch.randn(4, 10)

# 前向传播
output = layer.forward(x)

# 模拟上游梯度
grad_output = torch.ones_like(output)

# 反向传播
grad_input = layer.backward(grad_output)

print(f"grad_input shape: {grad_input.shape}")
print(f"grad_weight shape: {layer.grad_weight.shape}")
print(f"grad_bias shape: {layer.grad_bias.shape}")
```

## 小结

- 反向传播使用链式法则高效计算梯度
- PyTorch 的 autograd 自动构建计算图并计算梯度
- 梯度消失是深层网络训练的主要问题
- ReLU、BatchNorm、残差连接等技术可以缓解梯度消失

---

**上一节**：[1.1 神经网络基础 ←](neural_network.md) | **下一节**：[1.3 梯度下降优化 →](gradient_descent.md)
