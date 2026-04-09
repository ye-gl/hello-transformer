# 5.2 Self-Attention 实现

> 从零实现 Self-Attention 及其变体

## 核心概念补充

### QKV 是如何从输入生成的？

在代码中，我们使用三个线性层 `w_q`、`w_k`、`w_v` 将输入向量 x 转换为 Q、K、V：

```python
self.w_q = nn.Linear(d_model, d_model)  # 线性变换
self.w_k = nn.Linear(d_model, d_model)
self.w_v = nn.Linear(d_model, d_model)

Q = self.w_q(x)  # 通过矩阵乘法实现
K = self.w_k(x)
V = self.w_v(x)
```

**为什么需要线性变换？**

- 输入 `x` 是词嵌入向量（d_model 维），包含词的语义信息
- 通过可学习的线性变换，将同一个 x 投影到三个不同的"空间"：
  - `Q` = 我要找什么（查询）
  - `K` = 我有什么特征（键）
  - `V` = 我包含什么信息（值）

**类比**：就像同一个演员在不同电影中扮演不同角色。输入 x 是演员本人，通过三个不同的"化妆师"（线性层），变成三个角色：侦探(Q)、嫌疑人(K)、证人(V)。

### 维度变化详解

Self-Attention 中矩阵维度的变化：

```
输入 x:              (batch_size, seq_len, d_model)
                      ↓ 线性变换
Q, K, V:            (batch_size, seq_len, d_model)
                      ↓ Q @ K^T
scores:             (batch_size, seq_len, seq_len)
                      ↓ softmax
attention_weights:  (batch_size, seq_len, seq_len)  ← 每行和为1
                      ↓ attention @ V
输出:               (batch_size, seq_len, d_model)
```

**注意**：
- `Q @ K.transpose(-2, -1)` 中 `transpose(-2, -1)` 将 (batch, seq_len, d_model) 变为 (batch, d_model, seq_len)
- 最终矩阵乘法 (batch, seq_len, seq_len) @ (batch, seq_len, d_model) = (batch, seq_len, d_model)

### Softmax 的作用

```python
attention_weights = F.softmax(scores, dim=-1)
```

Softmax 将原始分数转换为概率分布：
- 所有值在 (0, 1) 之间
- 每一行（每个 Query 对应的所有 Key）的和为 1

```python
# 示例
scores = torch.tensor([2.0, 1.0, 0.1])
weights = F.softmax(scores, dim=0)
print(weights)  # tensor([0.6590, 0.2424, 0.0986])
print(weights.sum())  # tensor(1.0000)
```

**直观理解**：Softmax 就像"投票"，每个 Key 给当前 Query 投票，权重之和为 1。分数高的 Key 获得更多"票数"。

## 基础实现

### 从零开始

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SelfAttention(nn.Module):
    """Self-Attention 基础实现"""
    
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        
        # 线性投影
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        """
        Args:
            x: (batch_size, seq_len, d_model)
            mask: 可选的掩码
        
        Returns:
            output: (batch_size, seq_len, d_model)
            attention_weights: (batch_size, seq_len, seq_len)
        """
        batch_size, seq_len, _ = x.shape
        
        # 计算 Q, K, V
        Q = self.w_q(x)  # (batch, seq_len, d_model)
        K = self.w_k(x)  # (batch, seq_len, d_model)
        V = self.w_v(x)  # (batch, seq_len, d_model)
        
        # 计算注意力分数 QK^T
        scores = Q @ K.transpose(-2, -1)  # (batch, seq_len, seq_len)
        
        # 缩放
        scores = scores / math.sqrt(self.d_model)
        
        # 应用掩码
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Softmax 归一化
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 加权求和
        output = attention_weights @ V  # (batch, seq_len, d_model)
        
        return output, attention_weights

# 测试
d_model = 512
attention = SelfAttention(d_model)

x = torch.randn(32, 20, d_model)  # batch=32, seq_len=20
output, weights = attention(x)

print(f"Input: {x.shape}")
print(f"Output: {output.shape}")
print(f"Weights: {weights.shape}")
print(f"Weights sum (first row): {weights[0, 0, :].sum().item():.4f}")
```

## 带掩码的 Self-Attention

### 掩码（Mask）详解

在 Attention 中使用 `-1e9` 的原理：

```python
scores = scores.masked_fill(mask == 0, -1e9)
```

**为什么 -1e9 能让权重变成 0？**

- Softmax 函数：$softmax(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$
- 当 $x = -1e9$ 时：$e^{-1000000000} \approx 0$
- 所以 $softmax(-1e9) \approx 0$

**可视化 Padding Mask 的实际形式**：

```python
import matplotlib.pyplot as plt
import numpy as np

# 模拟 padding mask
key_padding_mask = torch.tensor([
    [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],  # 样本1：前7个有效，后3个padding
    [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]   # 样本2：前5个有效，后5个padding
])

# 可视化
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.imshow(key_padding_mask.numpy(), cmap='gray', aspect='auto')
plt.title('Padding Mask (白=1有效, 黑=0 padding)')
plt.xlabel('Position')
plt.ylabel('Sample')

# 广播后的 mask (batch, seq_len, seq_len)
# 每个样本的 mask 会广播到整个注意力矩阵
plt.subplot(1, 2, 2)
mask_3d = key_padding_mask.unsqueeze(1).expand(2, 10, 10)
plt.imshow(mask_3d[0].numpy(), cmap='gray', aspect='auto')
plt.title('Sample 1 的 Attention Mask (10x10)')
plt.xlabel('Key')
plt.ylabel('Query')

plt.tight_layout()
plt.show()

print("解读：mask=0的位置对应的注意力权重会被设为很小的值，接近0")
```

### Look-ahead Mask（Decoder）可视化

```python
import torch
import matplotlib.pyplot as plt
import seaborn as sns

def create_look_ahead_mask(seq_len):
    """创建 look-ahead 掩码"""
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
    return mask == 0  # 上三角为 False（被mask掉）

# 可视化 5x5 的 look-ahead mask
seq_len = 5
mask = create_look_ahead_mask(seq_len).float()

plt.figure(figsize=(8, 3))

plt.subplot(1, 2, 1)
sns.heatmap(mask.numpy(), cmap='RdYlGn', annot=True, fmt='.0f',
            xticklabels=range(seq_len), yticklabels=range(seq_len))
plt.title('Look-ahead Mask\n(绿=1可看, 红=0看不到)')

# 实际注意力权重
plt.subplot(1, 2, 2)
causal_attention = CausalSelfAttention(d_model=512)
x = torch.randn(1, 5, 512)
_, weights = causal_attention(x)
sns.heatmap(weights[0].detach().numpy(), cmap='viridis', annot=True, fmt='.2f',
            xticklabels=range(seq_len), yticklabels=range(seq_len))
plt.title('实际注意力权重\n(下三角关注, 上三角接近0)')

plt.tight_layout()
plt.show()

print("解读：位置i只能看到位置0到i，无法看到未来位置")
```

### Padding Mask

```python
def create_padding_mask(seq, pad_idx=0):
    """创建 padding 掩码"""
    return (seq != pad_idx).float().unsqueeze(1).unsqueeze(2)

class MaskedSelfAttention(nn.Module):
    """支持 Padding Mask 的 Self-Attention"""
    
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, key_padding_mask=None):
        """
        Args:
            x: (batch_size, seq_len, d_model)
            key_padding_mask: (batch_size, seq_len) - 1 为有效，0 为 padding
        """
        Q = self.w_q(x)
        K = self.w_k(x)
        V = self.w_v(x)
        
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_model)
        
        # 扩展掩码到 (batch, 1, 1, seq_len)
        if key_padding_mask is not None:
            # (batch, seq_len) → (batch, 1, 1, seq_len)
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            # 广播到 (batch, seq_len, seq_len)
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 在 value 上应用 padding mask
        if key_padding_mask is not None:
            V = V * key_padding_mask.unsqueeze(-1)
        
        output = attention_weights @ V
        
        return output, attention_weights

# 测试
attention = MaskedSelfAttention(d_model=512)

x = torch.randn(2, 10, 512)
# 模拟 padding：第一个样本后 3 个是 padding，第二个样本后 5 个是 padding
key_padding_mask = torch.tensor([
    [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
    [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
])

output, weights = attention(x, key_padding_mask)

print(f"Attention weights for padding positions:")
print(f"Sample 1, position 0: {weights[0, 0, 7:].detach().numpy()}")
print(f"Sample 2, position 0: {weights[1, 0, 5:].detach().numpy()}")
print("→ 应该接近 0（被 mask 掉了）")
```

### Look-ahead Mask（Decoder）

```python
def create_look_ahead_mask(seq_len, device='cpu'):
    """创建 look-ahead 掩码（防止看到未来）"""
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
    return mask == 0  # 上三角为 0（mask 掉），下三角为 1

class CausalSelfAttention(nn.Module):
    """因果 Self-Attention（用于 Decoder）"""
    
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, d_model)
        """
        seq_len = x.size(1)
        
        Q = self.w_q(x)
        K = self.w_k(x)
        V = self.w_v(x)
        
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_model)
        
        # 应用 look-ahead mask
        look_ahead_mask = create_look_ahead_mask(seq_len, x.device)
        scores = scores.masked_fill(look_ahead_mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = attention_weights @ V
        
        return output, attention_weights

# 测试
causal_attention = CausalSelfAttention(d_model=512)

x = torch.randn(2, 5, 512)
output, weights = causal_attention(x)

print("Look-ahead mask visualization:")
print(weights[0].detach().numpy())
print("→ 上三角应该接近 0（看不到未来）")
```

## 高效实现

### 使用 PyTorch 内置 MultiheadAttention

```python
class EfficientSelfAttention(nn.Module):
    """使用 PyTorch 优化的 Self-Attention"""
    
    def __init__(self, d_model, num_heads=8, dropout=0.1):
        super().__init__()
        
        # 使用 PyTorch 内置实现（支持 Flash Attention）
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
            add_bias_kv=True
        )
    
    def forward(self, x, key_padding_mask=None, attn_mask=None):
        """
        Args:
            x: (batch_size, seq_len, d_model)
            key_padding_mask: (batch_size, seq_len) - True 为 padding
            attn_mask: (seq_len, seq_len) - attention mask
        """
        # Self-Attention: Q=K=V=x
        output, attention_weights = self.attention(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            need_weights=True
        )
        
        return output, attention_weights

# 测试
efficient_attention = EfficientSelfAttention(d_model=512, num_heads=8)

x = torch.randn(32, 50, 512)
key_padding_mask = torch.zeros(32, 50, dtype=torch.bool)
key_padding_mask[:, 40:] = True  # 后 10 个是 padding

output, weights = efficient_attention(x, key_padding_mask)

print(f"Efficient Self-Attention:")
print(f"Input: {x.shape}")
print(f"Output: {output.shape}")
print(f"Weights: {weights.shape}")
```

### Flash Attention（PyTorch 2.0+）

```python
class FlashSelfAttention(nn.Module):
    """使用 Flash Attention 加速"""
    
    def __init__(self, d_model, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        self.w_qkv = nn.Linear(d_model, d_model * 3)  # Q, K, V 一起投影
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        
        # 一次性计算 Q, K, V
        qkv = self.w_qkv(x)  # (batch, seq_len, 3*d_model)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 使用 scaled_dot_product_attention（PyTorch 2.0+）
        # 自动选择 Flash Attention（如果可用）
        output = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout.p if self.training else 0.0
        )  # (batch, heads, seq_len, head_dim)
        
        # 合并多头
        output = output.transpose(1, 2).reshape(batch_size, seq_len, d_model)
        output = self.w_o(output)
        
        return output

# 测试
flash_attention = FlashSelfAttention(d_model=512, num_heads=8)

x = torch.randn(32, 128, 512)
output = flash_attention(x)

print(f"Flash Self-Attention output: {output.shape}")
```

## Self-Attention 变体

### 1. 稀疏 Self-Attention

只关注局部窗口内的位置：

```python
class WindowedSelfAttention(nn.Module):
    """窗口化 Self-Attention（只关注局部）"""
    
    def __init__(self, d_model, window_size=5, dropout=0.1):
        super().__init__()
        self.window_size = window_size
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        
        Q = self.w_q(x)
        K = self.w_k(x)
        V = self.w_v(x)
        
        scores = Q @ K.transpose(-2, -1) / math.sqrt(d_model)
        
        # 创建窗口掩码
        mask = torch.zeros(seq_len, seq_len, device=x.device)
        for i in range(seq_len):
            left = max(0, i - self.window_size)
            right = min(seq_len, i + self.window_size + 1)
            mask[i, left:right] = 1
        
        scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = attention_weights @ V
        
        return output, attention_weights

# 测试
windowed_attention = WindowedSelfAttention(d_model=512, window_size=3)

x = torch.randn(2, 20, 512)
output, weights = windowed_attention(x)

print(f"Windowed attention pattern (position 10):")
print(weights[0, 10, :].detach().numpy())
print("→ 只有窗口内的位置有非零权重")
```

### 2. 线性 Attention

降低计算复杂度到 $O(n)$：

```python
class LinearAttention(nn.Module):
    """线性复杂度 Attention（近似）"""
    
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        
        # 使用 ReLU 作为 kernel 函数
        self.kernel = nn.ReLU()
    
    def forward(self, x):
        Q = self.kernel(self.w_q(x))
        K = self.kernel(self.w_k(x))
        V = self.w_v(x)
        
        # 分子：Q @ (K^T @ V)
        # 分母：Q @ (K^T @ 1)
        kv = K.transpose(-2, -1) @ V  # (batch, d_model, d_model)
        kv_normalizer = K.transpose(-2, -1) @ torch.ones_like(V)  # (batch, d_model, seq_len)
        
        numerator = Q @ kv  # (batch, seq_len, d_model)
        denominator = Q @ kv_normalizer  # (batch, seq_len, seq_len)
        
        output = numerator / (denominator + 1e-6)
        
        return output, None

# 测试
linear_attention = LinearAttention(d_model=512)

x = torch.randn(32, 1000, 512)  # 长序列
output = linear_attention(x)

print(f"Linear Attention handles long sequences efficiently: {output[0].shape}")
```

### 3. 相对位置 Self-Attention

编码相对位置信息：

```python
class RelativePositionSelfAttention(nn.Module):
    """带相对位置编码的 Self-Attention"""
    
    def __init__(self, d_model, max_relative_pos=32, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.max_relative_pos = max_relative_pos
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        
        # 相对位置嵌入
        num_relative_positions = 2 * max_relative_pos - 1
        self.relative_embeddings = nn.Embedding(num_relative_positions, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def _relative_position_indices(self, seq_len):
        """生成相对位置索引"""
        indices = torch.arange(seq_len).unsqueeze(1) - torch.arange(seq_len).unsqueeze(0)
        indices = indices + self.max_relative_pos - 1
        indices = torch.clamp(indices, 0, 2 * self.max_relative_pos - 2)
        return indices
    
    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        
        Q = self.w_q(x)
        K = self.w_k(x)
        V = self.w_v(x)
        
        # 标准注意力分数
        scores = Q @ K.transpose(-2, -1) / math.sqrt(d_model)
        
        # 相对位置嵌入
        rel_pos_indices = self._relative_position_indices(seq_len).to(x.device)
        rel_pos_embeddings = self.relative_embeddings(rel_pos_indices)  # (seq_len, seq_len, d_model)
        
        # 相对位置注意力：Q @ rel_pos
        rel_pos_scores = torch.einsum('bld,ldk->blk', Q, rel_pos_embeddings) / math.sqrt(d_model)
        
        # 合并
        scores = scores + rel_pos_scores
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = attention_weights @ V
        
        return output, attention_weights

# 测试
rel_pos_attention = RelativePositionSelfAttention(d_model=512, max_relative_pos=16)

x = torch.randn(2, 20, 512)
output, weights = rel_pos_attention(x)

print(f"Relative Position Self-Attention: {output.shape}")
```

## 实战：完整 Self-Attention 层

```python
class CompleteSelfAttentionLayer(nn.Module):
    """完整的 Self-Attention 层（包含所有组件）"""
    
    def __init__(self, d_model, num_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        
        # Multi-Head Self-Attention
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        
        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None, key_padding_mask=None):
        """
        Args:
            x: (batch_size, seq_len, d_model)
            mask: look-ahead mask (seq_len, seq_len)
            key_padding_mask: padding mask (batch_size, seq_len)
        """
        # Self-Attention + 残差 + LayerNorm
        attn_output, attn_weights = self.self_attn(
            x, x, x,
            attn_mask=mask,
            key_padding_mask=key_padding_mask
        )
        x = self.norm1(x + self.dropout(attn_output))
        
        # FFN + 残差 + LayerNorm
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        
        return x, attn_weights

# 测试
layer = CompleteSelfAttentionLayer(d_model=512, num_heads=8, d_ff=2048)

x = torch.randn(32, 50, 512)
key_padding_mask = torch.zeros(32, 50, dtype=torch.bool)
key_padding_mask[:, 40:] = True

output, weights = layer(x, key_padding_mask=key_padding_mask)

print(f"Complete Self-Attention Layer:")
print(f"Input: {x.shape}")
print(f"Output: {output.shape}")
print(f"Weights: {weights.shape}")
```

## 注意力可视化

```python
def visualize_self_attention(sentence, attention_weights):
    """可视化 Self-Attention 权重"""
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    words = sentence.split()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(attention_weights.detach().numpy(),
                xticklabels=words,
                yticklabels=words,
                cmap='viridis',
                annot=True,
                fmt='.2f')
    plt.title('Self-Attention Weights')
    plt.xlabel('Key')
    plt.ylabel('Query')
    plt.tight_layout()
    plt.show()

# 示例
sentence = "the cat sat on the mat"
attention = SelfAttention(d_model=64)

# 模拟输入（简单起见用随机向量）
x = torch.randn(1, len(sentence.split()), 64)
_, weights = attention(x)

visualize_self_attention(sentence, weights[0])
```

## 小结

- Self-Attention 可以通过 QKV 投影高效实现
- Mask 处理 padding 和防止信息泄露
- PyTorch 内置实现支持 Flash Attention 加速
- 稀疏、线性、相对位置等变体适用于不同场景
- 可视化帮助理解注意力模式

---

**上一节**：[5.1 Self-Attention 原理 ←](principle.md) | **下一章**：[第六章：多头注意力 →](../ch06_multihead_attention/README.md)
