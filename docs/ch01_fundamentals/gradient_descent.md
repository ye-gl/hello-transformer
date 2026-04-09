# 1.3 梯度下降优化

> 掌握 SGD、Adam 等优化算法

## 什么是梯度下降？

想象你在 **爬山找最低点**：你在山上，蒙着眼，只能感觉到脚下的坡度。往下坡走一步，看看坡度再走下一步...慢慢你就走到山谷了。

梯度下降就是这个过程：算出"往哪个方向下坡"（梯度），然后迈出一步（更新参数），反复操作直到找到最低点（最优解）。

## 批量梯度下降（BGD）

使用**全部训练数据**计算梯度：

$$\theta = \theta - \eta \cdot \frac{1}{N}\sum_{i=1}^{N}\nabla_\theta L(f(x_i;\theta), y_i)$$

```python
import torch
import torch.nn as nn

# 简单示例
x = torch.randn(100, 10)
y = torch.randn(100, 1)

model = nn.Linear(10, 1)
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# BGD：使用全部数据
for epoch in range(100):
    optimizer.zero_grad()
    output = model(x)
    loss = criterion(output, y)
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
```

**优点**：
- 梯度估计准确
- 收敛稳定

**缺点**：
- 计算开销大
- 无法处理超大规模数据

## 随机梯度下降（SGD）

每次只用**一个样本**更新参数：

$$\theta = \theta - \eta \cdot \nabla_\theta L(f(x_i;\theta), y_i)$$

```python
# SGD 示例
for epoch in range(10):
    for i in range(len(x)):
        optimizer.zero_grad()
        output = model(x[i:i+1])
        loss = criterion(output, y[i:i+1])
        loss.backward()
        optimizer.step()
    
    print(f"Epoch {epoch+1} completed")
```

**优点**：
- 计算快速
- 可以在线学习

**缺点**：
- 梯度噪声大
- 收敛不稳定

## 小批量梯度下降（Mini-batch GD）

折中方案：使用**一小批样本**（通常 32、64、128、256）：

$$\theta = \theta - \eta \cdot \frac{1}{B}\sum_{i=1}^{B}\nabla_\theta L(f(x_i;\theta), y_i)$$

```python
from torch.utils.data import DataLoader, TensorDataset

# 创建数据集
dataset = TensorDataset(x, y)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# Mini-batch 训练
for epoch in range(10):
    for batch_x, batch_y in dataloader:
        optimizer.zero_grad()
        output = model(batch_x)
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()
    
    print(f"Epoch {epoch+1} completed")
```

**优点**：
- 兼顾速度和稳定性
- 可以利用 GPU 并行计算

**这是最常用的方式！**

## 动量法（Momentum）

引入动量项加速收敛并减少震荡：

$$v_t = \gamma v_{t-1} + \eta \cdot \nabla_\theta L(\theta_t)$$
$$\theta_{t+1} = \theta_t - v_t$$

其中 $\gamma$ 是动量系数（通常 0.9）

```python
# SGD with Momentum
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# 可视化动量效果
import matplotlib.pyplot as plt
import numpy as np

def rosenbrock(x, y):
    """Rosenbrock 函数（香蕉函数）"""
    return (1 - x)**2 + 100 * (y - x**2)**2

# 创建网格
x = np.linspace(-2, 2, 100)
y = np.linspace(-1, 3, 100)
X, Y = np.meshgrid(x, y)
Z = rosenbrock(X, Y)

plt.figure(figsize=(10, 8))
plt.contour(X, Y, Z, levels=50)
plt.xlabel('x')
plt.ylabel('y')
plt.title('Rosenbrock Function')
plt.colorbar()
plt.show()
```

## AdaGrad

自适应学习率，对频繁更新的参数使用较小的学习率：

$$G_t = G_{t-1} + \nabla_\theta L(\theta_t)^2$$
$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{G_t} + \epsilon} \cdot \nabla_\theta L(\theta_t)$$

```python
# AdaGrad 优化器
optimizer = torch.optim.Adagrad(model.parameters(), lr=0.01)
```

**优点**：
- 适合稀疏数据
- 不需要手动调整学习率

**缺点**：
- 学习率单调递减，可能过早停止学习

## RMSprop

解决 AdaGrad 学习率持续减小的问题，使用指数加权平均：

$$E[g^2]_t = \gamma E[g^2]_{t-1} + (1-\gamma)\nabla_\theta L(\theta_t)^2$$
$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{E[g^2]_t} + \epsilon} \cdot \nabla_\theta L(\theta_t)$$

```python
# RMSprop 优化器
optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001, alpha=0.99)
```

## Adam（最常用）

结合 Momentum 和 RMSprop 的优点：

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\nabla_\theta L(\theta_t)$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2)\nabla_\theta L(\theta_t)^2$$
$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^t}$$
$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \cdot \hat{m}_t$$

```python
# Adam 优化器（推荐）
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999))
```

**默认参数**：
- $\beta_1 = 0.9$（一阶矩指数衰减率）
- $\beta_2 = 0.999$（二阶矩指数衰减率）
- $\epsilon = 10^{-8}$（数值稳定性）

## 优化器对比

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# 创建简单任务
torch.manual_seed(42)
x = torch.randn(1000, 10)
true_w = torch.randn(10, 1)
y = x @ true_w + 0.1 * torch.randn(1000, 1)

# 测试不同优化器
optimizers_config = {
    'SGD': lambda params: torch.optim.SGD(params, lr=0.01),
    'SGD+Momentum': lambda params: torch.optim.SGD(params, lr=0.01, momentum=0.9),
    'Adam': lambda params: torch.optim.Adam(params, lr=0.001),
    'RMSprop': lambda params: torch.optim.RMSprop(params, lr=0.001),
}

results = {}

for name, opt_fn in optimizers_config.items():
    torch.manual_seed(42)
    model = nn.Linear(10, 1)
    criterion = nn.MSELoss()
    optimizer = opt_fn(model.parameters())
    
    losses = []
    for epoch in range(100):
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    
    results[name] = losses

# 绘制结果
plt.figure(figsize=(10, 6))
for name, losses in results.items():
    plt.plot(losses, label=name)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Optimizer Comparison')
plt.legend()
plt.grid(True)
plt.show()
```

## 学习率调度器

动态调整学习率可以提高收敛速度和最终性能：

### StepLR

每 step_size 个 epoch 衰减学习率：

```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

for epoch in range(100):
    train(...)
    scheduler.step()  # 更新学习率
```

### CosineAnnealingLR

余弦退火学习率：

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

for epoch in range(100):
    train(...)
    scheduler.step()
```

### ReduceLROnPlateau

当损失不再改善时降低学习率：

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5, verbose=True
)

for epoch in range(100):
    loss = train(...)
    scheduler.step(loss)  # 传入损失
```

## 实战：完整训练循环

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

def train_model(model, dataloader, criterion, optimizer, scheduler=None, epochs=50):
    """完整训练循环"""
    model.train()
    history = {'loss': [], 'lr': []}
    
    for epoch in range(epochs):
        epoch_loss = 0
        num_batches = 0
        
        for batch_x, batch_y in dataloader:
            # 前向传播
            output = model(batch_x)
            loss = criterion(output, batch_y)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        # 更新学习率
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(epoch_loss / num_batches)
            else:
                scheduler.step()
        
        # 记录历史
        avg_loss = epoch_loss / num_batches
        current_lr = optimizer.param_groups[0]['lr']
        history['loss'].append(avg_loss)
        history['lr'].append(current_lr)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, LR: {current_lr:.6f}")
    
    return history

# 使用示例
model = SimpleModel()
x = torch.randn(1000, 10)
y = torch.randn(1000, 1)

dataset = TensorDataset(x, y)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

history = train_model(model, dataloader, criterion, optimizer, scheduler, epochs=50)
```

## 超参数调优建议

| 超参数 | 推荐值 | 说明 |
|-------|-------|------|
| 学习率 | 0.001 (Adam), 0.01 (SGD) | 最重要的超参数 |
| Batch Size | 32, 64, 128 | 越大越稳定但需要更多内存 |
| 优化器 | Adam | 默认首选，SGD+Momentum 也可 |
| 权重衰减 | 1e-4, 1e-5 | 防止过拟合 |
| 学习率衰减 | CosineAnnealing | 提升最终性能 |

## 小结

- 梯度下降通过沿梯度反方向更新参数来最小化损失
- Mini-batch GD 是最常用的方式，兼顾速度和稳定性
- Adam 结合了 Momentum 和 RMSprop 的优点，是默认首选
- 学习率调度器可以显著提升训练效果
- 合理的超参数设置对训练至关重要

---

**上一节**：[1.2 反向传播算法 ←](backpropagation.md) | **下一章**：[第二章：注意力机制 →](../ch02_attention/README.md)
