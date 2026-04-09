# 5.1 Self-Attention 原理

> 深入理解自注意力机制的工作原理

## 什么是 Self-Attention？

Self-Attention 是一种机制，让序列中的每个位置都能**关注序列中的所有其他位置**，包括自己。

### 直观理解

想象你在阅读这句话：

```
"猫 坐 在 垫子 上 因为 它 累 了"
```

当你理解"它"指代什么时，你的大脑会：
- 高度关注"猫"（主语）
- 适度关注"坐"（动作）
- 忽略"了"（语气词）

这就是 Self-Attention 在做的事情！

## 数学公式

Scaled Dot-Product Attention：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

### 逐步分解

```
步骤 1: 计算相似度分数
Q @ K^T → 每个 query 对每个 key 的匹配程度

步骤 2: 缩放
除以 √d_k → 防止点积过大导致梯度消失

步骤 3: 归一化
softmax → 转换为概率分布（和为 1）

步骤 4: 加权求和
attention_weights @ V → 根据权重聚合 value
```

## QKV 的含义

### Query（查询）
- "我想找什么？"
- 当前位置的"查询向量"

### Key（键）
- "我有什么特征？"
- 所有位置的"索引向量"

### Value（值）
- "我实际提供什么？"
- 所有位置的"内容向量"

### 类比搜索引擎

```
搜索"机器学习教程"

Query = "机器学习教程"（你的查询）
Keys = [网页 1 标题，网页 2 标题，... ]（索引）
Values = [网页 1 内容，网页 2 内容，... ]（实际内容）

Attention 权重 = 搜索相关性分数
输出 = 相关性高的网页内容加权平均
```

## 为什么需要缩放？

当维度 $d_k$ 较大时，点积结果会很大：

```python
import torch
import torch.nn.functional as F

# 演示缩放的重要性
d_k_small = 16
d_k_large = 1024

# 小维度
q_small = torch.randn(1, d_k_small)
k_small = torch.randn(1, d_k_small)
dot_small = q_small @ k_small.T

# 大维度
q_large = torch.randn(1, d_k_large)
k_large = torch.randn(1, d_k_large)
dot_large = q_large @ k_large.T

print(f"Small d_k={d_k_small}: dot={dot_small.item():.2f}")
print(f"Large d_k={d_k_large}: dot={dot_large.item():.2f}")

# Softmax 后的梯度
softmax_small = torch.sigmoid(dot_small)
softmax_large = torch.sigmoid(dot_large)

grad_small = softmax_small * (1 - softmax_small)
grad_large = softmax_large * (1 - softmax_large)

print(f"\nGradient (small d_k): {grad_small.item():.4f}")
print(f"Gradient (large d_k): {grad_large.item():.6f}")
print("→ 大维度时梯度接近 0，导致梯度消失！")
```

## 计算复杂度分析

### 时间复杂度

对于序列长度 $n$，嵌入维度 $d$：

| 操作 | 复杂度 |
|------|--------|
| QK^T | $O(n^2 \cdot d)$ |
| Softmax | $O(n^2)$ |
| Attention @ V | $O(n^2 \cdot d)$ |
| **总计** | $O(n^2 \cdot d)$ |

### 空间复杂度

- 注意力矩阵：$O(n^2)$
- 输出：$O(n \cdot d)$

### 与 RNN 对比

| 模型 | 时间复杂度 | 空间复杂度 | 并行性 |
|------|-----------|-----------|--------|
| RNN | $O(n \cdot d^2)$ | $O(d)$ | 顺序 |
| Self-Attention | $O(n^2 \cdot d)$ | $O(n^2)$ | 完全并行 |

## Self-Attention 的类型

### 1. 全局 Self-Attention

每个位置关注所有位置：

```
位置 0: [1, 1, 1, 1, 1]  ← 关注所有
位置 1: [1, 1, 1, 1, 1]  ← 关注所有
位置 2: [1, 1, 1, 1, 1]  ← 关注所有
```

### 2. 掩码 Self-Attention

Decoder 中防止看到未来：

```
位置 0: [1, 0, 0, 0, 0]  ← 只能看自己
位置 1: [1, 1, 0, 0, 0]  ← 看自己和之前
位置 2: [1, 1, 1, 0, 0]  ← 看自己和之前
```

### 3. 稀疏 Self-Attention

只关注局部或特定位置（用于长序列）：

```
位置 0: [1, 1, 1, 0, 0]  ← 只关注邻近
位置 1: [1, 1, 1, 1, 0]  ← 只关注邻近
位置 2: [0, 1, 1, 1, 1]  ← 只关注邻近
```

## 注意力可视化

```python
import torch
import matplotlib.pyplot as plt
import seaborn as sns

# 模拟 Self-Attention 权重
sentence = ["The", "cat", "sat", "on", "the", "mat"]

# 模拟注意力分布（6x6 矩阵）
attention_weights = torch.tensor([
    [0.25, 0.15, 0.10, 0.10, 0.25, 0.15],  # The 关注
    [0.15, 0.20, 0.25, 0.10, 0.15, 0.15],  # cat 关注
    [0.10, 0.20, 0.25, 0.15, 0.10, 0.20],  # sat 关注
    [0.10, 0.10, 0.15, 0.30, 0.15, 0.20],  # on 关注
    [0.20, 0.15, 0.10, 0.10, 0.30, 0.15],  # the 关注
    [0.15, 0.20, 0.20, 0.15, 0.15, 0.15],  # mat 关注
])

# 绘制热力图
plt.figure(figsize=(8, 6))
sns.heatmap(attention_weights.numpy(),
            xticklabels=sentence,
            yticklabels=sentence,
            cmap="YlOrRd",
            annot=True,
            fmt=".2f")
plt.title("Self-Attention Weights")
plt.xlabel("Key")
plt.ylabel("Query")
plt.tight_layout()
plt.show()
```

## Self-Attention 的性质

### 1. 排列等变性（Permutation Equivariant）

输入顺序改变，输出顺序也相应改变：

```python
def test_permutation_equivariance():
    # 原始输入
    x1 = torch.randn(3, 64)  # 3 个位置，64 维
    
    # 打乱顺序
    perm = [2, 0, 1]
    x2 = x1[perm]
    
    # 计算 Self-Attention
    def self_attention(x):
        Q = K = V = x
        scores = Q @ K.T / (64 ** 0.5)
        attn = F.softmax(scores, dim=-1)
        return attn @ V
    
    y1 = self_attention(x1)
    y2 = self_attention(x2)
    
    # y2 应该等于 y1[perm]
    print(f"Permutation equivariant: {torch.allclose(y2, y1[perm])}")

test_permutation_equivariance()
```

### 2. 内容感知

注意力权重由内容决定，不是固定的：

```python
# 不同的输入产生不同的注意力模式
x1 = torch.randn(5, 64)
x2 = torch.randn(5, 64)

def get_attention_weights(x):
    Q = K = x
    scores = Q @ K.T / (64 ** 0.5)
    return F.softmax(scores, dim=-1)

attn1 = get_attention_weights(x1)
attn2 = get_attention_weights(x2)

print(f"Different inputs → Different attention: {not torch.allclose(attn1, attn2)}")
```

### 3. 长距离依赖

直接连接任意两个位置，不受距离影响：

```
RNN: 位置 0 → 位置 1 → 位置 2 → ... → 位置 n
     （需要 n 步才能传递信息）

Self-Attention: 位置 0 ←→ 位置 n
     （直接连接，1 步）
```

## 与 CNN 和 RNN 的对比

| 特性 | CNN | RNN | Self-Attention |
|------|-----|-----|----------------|
| 局部性 | ✓ | ✓ | ✗（需要位置编码） |
| 长距离依赖 | 困难 | 困难 | ✓ |
| 并行性 | ✓ | ✗ | ✓ |
| 感受野 | 有限 | 全局 | 全局 |
| 归纳偏置 | 强 | 中等 | 弱 |

## 小结

- Self-Attention 让序列中每个位置关注所有其他位置
- QKV 模型是理解 Attention 的核心
- 缩放防止梯度消失
- 计算复杂度 $O(n^2 \cdot d)$
- 完全并行，擅长捕获长距离依赖
- 需要位置编码注入位置信息

---

**上一节**：[第五章概述 ←](README.md) | **下一节**：[5.2 Self-Attention 实现 →](implementation.md)
