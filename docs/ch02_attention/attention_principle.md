# 2.1 Attention 原理

> 理解 Attention 机制的核心概念

## 什么是 Attention？

想象你在 **餐厅看菜单**：你会：
- 更关注招牌菜（高注意力）
- 忽略配料说明（低注意力）
- 根据自己口味做决定

Attention 机制让神经网络也能**有选择地关注重要信息**。

---

### 💡 Query-Key-Value 通俗解释

| 概念 | 生活例子 | 什么意思 |
|------|---------|---------|
| Query（查询） | 你想吃什么？ | 当前正在处理的词"想要找什么" |
| Key（键） | 菜单上的菜名 | 每个词的"特征标签" |
| Value（值） | 菜的详细内容 | 词的实际含义 |

**过程**：用 Query 和每个 Key 比一比（算相似度），相似度高的就多关注，然后把对应的 Value 加权求和。

### 数学表示

给定：
- Query 矩阵 $Q \in \mathbb{R}^{n \times d_k}$
- Key 矩阵 $K \in \mathbb{R}^{m \times d_k}$
- Value 矩阵 $V \in \mathbb{R}^{m \times d_v}$

注意力计算：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

### 矩阵维度详解

```
Q (Query):    (n, d_k)    - n个查询，每个d_k维
K (Key):      (m, d_k)    - m个键，每个d_k维
V (Value):    (m, d_v)    - m个值，每个d_v维

Q @ K^T:      (n, m)      - 每个查询对每个键的相似度
softmax:      (n, m)      - 归一化后的权重
结果 @ V:     (n, d_v)    - 加权求和后的输出
```

**维度含义**：
- `n` = 当前序列长度（Query 的数量）
- `m` = 上下文长度（Key/Value 的数量）
- `d_k` = Key 的维度（也是 Q 的维度）
- `d_v` = Value 的维度（通常 d_k = d_v）

### 点积的几何意义

$QK^T$ 是**点积**操作，衡量向量之间的相似度：

```python
import torch

# 两个向量
a = torch.tensor([1.0, 2.0])
b = torch.tensor([1.0, 2.0])

# 点积 = a·b = |a|·|b|·cos(θ)
dot = a @ b  # = 1*1 + 2*2 = 5

# 点积的本质
cos_sim = torch.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0))
print(f"点积: {dot.item()}")
print(f"cos相似度: {cos_sim.item()}")

# 点积 > 0 → 方向相近
# 点积 = 0 → 垂直（无关）
# 点积 < 0 → 方向相反
```

**点积的几何解释**：
- 点积 = 投影长度 × 向量长度
- 如果两个向量方向相同（夹角小），点积大 → 相似度高
- 如果两个向量垂直（夹角90°），点积=0 → 不相似
- 如果两个向量相反（夹角180°），点积为负 → 负相关

## Scaled Dot-Product Attention

这是 Transformer 使用的具体 Attention 实现：

### 计算步骤

1. **计算相似度**：$QK^T$（点积）
2. **缩放**：除以 $\sqrt{d_k}$（防止点积过大）
3. **Softmax**：归一化为概率分布
4. **加权求和**：乘以 $V$

### 为什么需要缩放？

当 $d_k$ 较大时，点积结果会很大，导致 softmax 梯度消失：

```python
import torch
import torch.nn.functional as F

# 演示缩放的重要性
d_k = 64
q = torch.randn(1, d_k)
k = torch.randn(1, d_k)

# 未缩放的点积
dot_product = q @ k.T
print(f"Dot product: {dot_product.item():.4f}")

# 缩放后的点积
scaled_dot = dot_product / (d_k ** 0.5)
print(f"Scaled dot product: {scaled_dot.item():.4f}")

# 如果 d_k 很大
d_k_large = 1024
q_large = torch.randn(1, d_k_large)
k_large = torch.randn(1, d_k_large)

dot_large = q_large @ k_large.T
scaled_large = dot_large / (d_k_large ** 0.5)

print(f"\nLarge d_k = {d_k_large}")
print(f"Dot product: {dot_large.item():.4f}")
print(f"Scaled dot product: {scaled_large.item():.4f}")
```

### Softmax 归一化

Softmax 将分数转换为概率分布（所有值在 0-1 之间，和为 1）：

$$\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

```python
# Softmax 示例
scores = torch.tensor([2.0, 1.0, 0.1])
weights = F.softmax(scores, dim=0)

print(f"Scores: {scores}")
print(f"Weights: {weights}")
print(f"Sum: {weights.sum().item()}")

# 输出：
# Scores: tensor([2.0000, 1.0000, 0.1000])
# Weights: tensor([0.6590, 0.2424, 0.0986])
# Sum: 1.0
```

## 可视化 Attention

```python
import torch
import matplotlib.pyplot as plt
import seaborn as sns

# 模拟注意力权重
# 句子："The cat sat on the mat"
words = ["The", "cat", "sat", "on", "the", "mat"]

# 模拟 attention 权重（6x6 矩阵）
attention_weights = torch.tensor([
    [0.30, 0.15, 0.10, 0.10, 0.20, 0.15],  # The 关注
    [0.10, 0.25, 0.20, 0.10, 0.15, 0.20],  # cat 关注
    [0.05, 0.15, 0.30, 0.20, 0.10, 0.20],  # sat 关注
    [0.10, 0.10, 0.15, 0.35, 0.15, 0.15],  # on 关注
    [0.25, 0.15, 0.10, 0.10, 0.25, 0.15],  # the 关注
    [0.10, 0.20, 0.20, 0.10, 0.15, 0.25],  # mat 关注
])

# 绘制热力图
plt.figure(figsize=(8, 6))
sns.heatmap(attention_weights.numpy(), 
            xticklabels=words, 
            yticklabels=words,
            cmap="YlOrRd",
            annot=True,
            fmt=".2f")
plt.title("Attention Weights Visualization")
plt.xlabel("Key")
plt.ylabel("Query")
plt.show()
```

## Attention 的直觉理解

### 示例：翻译任务

将英文翻译为中文：

```
英文: "The animal didn't cross the street because it was too tired"
中文: "动物没有过马路，因为它太累了"
```

当翻译 "it" 时，模型应该关注：
- 高权重：animal（确定 "it" 指代什么）
- 低权重：street, cross（上下文相关）
- 极低权重：The, didn't（语法词）

```python
# 模拟翻译 "it" 时的注意力分布
context_words = ["The", "animal", "didn't", "cross", "the", "street", "because", "it", "was", "too", "tired"]
attention_to_it = torch.tensor([0.02, 0.35, 0.03, 0.05, 0.02, 0.08, 0.05, 0.00, 0.05, 0.10, 0.25])

# 可视化
plt.figure(figsize=(12, 4))
plt.bar(context_words, attention_to_it.numpy(), color='steelblue')
plt.xticks(rotation=45, ha='right')
plt.ylabel("Attention Weight")
plt.title("Attention Distribution when translating 'it'")
plt.tight_layout()
plt.show()
```

## 不同类型的 Attention

### 1. Self-Attention（自注意力）

Query、Key、Value 来自**同一个序列**：

```python
# Self-Attention：输入和输出来自同一序列
# 用于捕获序列内部的关系
sentence = "I love machine learning"
# 每个词关注序列中的所有其他词
```

### 2. Cross-Attention（交叉注意力）

Query 来自一个序列，Key 和 Value 来自**另一个序列**：

```python
# Cross-Attention：用于 Encoder-Decoder 架构
# Decoder 的 Query 关注 Encoder 的输出
encoder_output = "我爱机器学习"
decoder_query = "I love ML"
```

### 3. Multi-Head Attention（多头注意力）

多个 Attention 并行工作，捕获不同类型的关系：

```python
# 不同的头关注不同的关系
# Head 1: 语法关系（主谓关系）
# Head 2: 语义关系（同义词）
# Head 3: 位置关系（相邻词）
# ...
```

## Attention vs RNN

| 特性 | RNN | Attention |
|------|-----|-----------|
| 计算方式 | 顺序 | 并行 |
| 长距离依赖 | 困难（梯度消失） | 直接连接 |
| 可解释性 | 低 | 高（可视化权重） |
| 计算复杂度 | $O(n)$ | $O(n^2)$ |
| 硬件利用 | 低 | 高（GPU 友好） |

## 小结

- Attention 允许模型有选择地关注重要信息
- QKV 模型是理解 Attention 的关键
- Scaled Dot-Product 通过点积、缩放、softmax 计算注意力
- Attention 权重可以可视化，提供可解释性
- 相比 RNN，Attention 支持并行计算和更好的长距离建模

---

**上一节**：[第二章概述 ←](README.md) | **下一节**：[2.2 Attention 实现 →](attention_implementation.md)
