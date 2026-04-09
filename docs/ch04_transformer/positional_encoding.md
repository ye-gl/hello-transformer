# 4.2 位置编码

> 为 Transformer 注入位置信息

## 为什么需要位置编码？

Transformer 的 Self-Attention 是**位置无关**的：

```python
# Attention 不关心位置
QK^T 的计算只看内容，不看位置

句子 1: "I love you"
句子 2: "You love I"

# 对于 Attention 来说，这两个句子的表示可能很相似！
```

RNN 天然有位置信息（按顺序处理），但 Transformer 没有这个机制。

### 解决方案

**注入位置信息**：给每个 token 加上位置编码

```
最终表示 = 词嵌入 + 位置编码
```

## 正弦余弦位置编码

原始论文使用不同频率的正弦和余弦函数：

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

其中：
- $pos$ 是位置（0, 1, 2, ...）
- $i$ 是维度索引（0, 1, 2, ...）
- $d_{model}$ 是嵌入维度

### 为什么是 10000？

公式中的 **10000** 是经验值（来自原论文）：

1. **覆盖不同频率**：
   - 低维度（i=0）：频率低，周期长 → 关注相邻位置
   - 高维度（i 接近 d_model/2）：频率高，周期短 → 关注远距离位置

2. **可视化理解**：
```python
# 不同维度的周期
d_model = 512
for i in [0, 10, 100, 250]:
    period = 2 * np.pi * (10000 ** (2 * i / d_model))
    print(f"维度 {2*i}: 周期 ≈ {period:.0f} 个位置")
# 低维度周期很长，高维度周期很短
```

3. **为什么选 10000？**
   - 不能太小（高频维度周期太短）
   - 不能太大（低频维度周期太长，占用太多维度）
   - 10000 是实验效果较好的经验值

### register_buffer 的作用

```python
self.register_buffer('pe', pe)
```

**register_buffer** 详解：

1. **不是模型参数**：不会参与梯度更新
2. **会随模型移动**：gpu、save、load 都会包含它
3. **用途**：存储非学习但需要持久化的数据

```python
# 对比：Parameter vs Buffer
self.weight = nn.Parameter(...)  # 可学习参数，梯度会更新
self.register_buffer('pe', ...)  # 非学习参数，梯度不更新

# 在模型保存/加载时都会包含
model.state_dict()  # 包含 buffer
```

**为什么不使用 nn.Parameter？**

- 位置编码是**固定的**（由公式计算），不需要学习
- 如果用 Parameter，训练时会更新，破坏位置编码的数学性质
- register_buffer 保持编码的确定性

### 实现

```python
import torch
import torch.nn as nn
import math
import matplotlib.pyplot as plt

class PositionalEncoding(nn.Module):
    """正弦余弦位置编码"""
    
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        # 创建位置编码矩阵 (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        
        # 位置 (max_len, 1)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # 除数项 (d_model/2)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        # 计算正弦和余弦
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度用 sin
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度用 cos
        
        # (1, max_len, d_model) - 方便加到 batch 数据上
        pe = pe.unsqueeze(0)
        
        # 注册为 buffer（不是模型参数，但会随模型移动）
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# 测试
d_model = 512
pos_encoding = PositionalEncoding(d_model, max_len=100)

x = torch.randn(2, 20, d_model)  # batch_size=2, seq_len=20
output = pos_encoding(x)

print(f"Input: {x.shape}")
print(f"Output: {output.shape}")
print(f"Positional encoding shape: {pos_encoding.pe.shape}")
```

### 可视化位置编码

```python
import seaborn as sns

# 创建位置编码
d_model = 512
pe = PositionalEncoding(d_model, max_len=100)
pe_tensor = pe.pe[0].numpy()  # (max_len, d_model)

# 可视化前 50 个位置，前 64 个维度
plt.figure(figsize=(12, 6))
sns.heatmap(pe_tensor[:50, :64], cmap='viridis', cbar=True)
plt.title("Positional Encoding (first 50 positions, first 64 dimensions)")
plt.xlabel("Dimension")
plt.ylabel("Position")
plt.show()

# 可视化不同维度的正弦曲线
plt.figure(figsize=(12, 4))
positions = range(100)

# 低频维度
plt.plot(positions, pe_tensor[:100, 0], label='Dim 0 (sin)')
plt.plot(positions, pe_tensor[:100, 1], label='Dim 1 (cos)')

# 高频维度
plt.plot(positions, pe_tensor[:100, 100], label='Dim 100 (sin)')
plt.plot(positions, pe_tensor[:100, 101], label='Dim 101 (cos)')

plt.xlabel('Position')
plt.ylabel('Value')
plt.title('Positional Encoding at Different Dimensions')
plt.legend()
plt.grid(True)
plt.show()
```

## 位置编码的性质

### 1. 唯一性

每个位置都有唯一的编码：

```python
# 验证不同位置的编码不同
pe_tensor = pe.pe[0]

pos_0 = pe_tensor[0]
pos_1 = pe_tensor[1]
pos_2 = pe_tensor[2]

print(f"Position 0 and 1 similarity: {F.cosine_similarity(pos_0, pos_1, dim=0).item():.4f}")
print(f"Position 0 and 2 similarity: {F.cosine_similarity(pos_0, pos_2, dim=0).item():.4f}")
print(f"Position 1 and 2 similarity: {F.cosine_similarity(pos_1, pos_2, dim=0).item():.4f}")
```

### 2. 相对位置关系

位置编码允许模型学习相对位置关系：

$$PE_{pos+k} = PE_{pos} \cdot M_k$$

其中 $M_k$ 是只依赖于相对位置 $k$ 的线性变换。

```python
# 演示相对位置关系
pos_0 = pe_tensor[0]
pos_5 = pe_tensor[5]
pos_10 = pe_tensor[10]

# pos_5 - pos_0 应该类似于 pos_10 - pos_5（相对位置都是 5）
diff_1 = pos_5 - pos_0
diff_2 = pos_10 - pos_5

print(f"Relative position similarity: {F.cosine_similarity(diff_1, diff_2, dim=0).item():.4f}")
```

## 可学习的位置编码

除了固定的正弦余弦编码，还可以**学习**位置编码：

```python
class LearnablePositionalEncoding(nn.Module):
    """可学习的位置编码"""
    
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        # 可学习的位置编码
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.01)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# 测试
learnable_pe = LearnablePositionalEncoding(d_model=512, max_len=100)

x = torch.randn(2, 20, 512)
output = learnable_pe(x)

print(f"Learnable PE shape: {learnable_pe.pe.shape}")
print(f"Output: {output.shape}")
```

### 对比

| 特性 | 正弦余弦 PE | 可学习 PE |
|------|------------|----------|
| 外推性 | 可以处理更长序列 | 受限于训练长度 |
| 参数 | 无 | 需要学习 |
| 灵活性 | 固定模式 | 可以学习任意模式 |
| 使用场景 | 原始 Transformer | BERT、GPT-2 |

## 旋转位置编码（RoPE）

RoPE 是近年流行的位置编码方式，通过旋转矩阵注入位置信息：

```python
class RotaryPositionalEncoding(nn.Module):
    """旋转位置编码（RoPE）"""
    
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        # 计算频率
        theta = 1.0 / (10000 ** (torch.arange(0, d_model, 2).float() / d_model))
        self.register_buffer('theta', theta)
        
        # 预计算旋转矩阵
        m = torch.arange(max_len)
        m_theta = m.unsqueeze(1) * theta.unsqueeze(0)  # (max_len, d_model/2)
        
        # 旋转角度
        self.register_buffer('sin', torch.sin(m_theta))
        self.register_buffer('cos', torch.cos(m_theta))
    
    def rotate_half(self, x):
        """旋转一半维度"""
        x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
        return torch.cat([-x2, x1], dim=-1)
    
    def apply_rotary_pos_emb(self, q, k):
        """应用旋转位置编码到 Q 和 K"""
        # q, k: (batch, seq_len, d_model)
        sin = self.sin[:q.size(1), :].unsqueeze(0).unsqueeze(2)
        cos = self.cos[:q.size(1), :].unsqueeze(0).unsqueeze(2)
        
        q_rot = q * cos + self.rotate_half(q) * sin
        k_rot = k * cos + self.rotate_half(k) * sin
        
        return q_rot, k_rot

# 测试
rope = RotaryPositionalEncoding(d_model=512)

q = torch.randn(2, 20, 512)
k = torch.randn(2, 20, 512)

q_rot, k_rot = rope.apply_rotary_pos_emb(q, k)

print(f"Q rotated: {q_rot.shape}")
print(f"K rotated: {k_rot.shape}")
```

## 相对位置编码

直接编码相对位置关系：

```python
class RelativePositionalEncoding(nn.Module):
    """相对位置编码"""
    
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model
        
        # 相对位置范围：-(max_len-1) 到 (max_len-1)
        self.embedding = nn.Embedding(2 * max_len - 1, d_model)
        self.max_len = max_len
    
    def forward(self, seq_len):
        """
        生成相对位置编码
        
        Returns:
            relative_positions: (seq_len, seq_len, d_model)
        """
        # 计算相对位置矩阵
        positions = torch.arange(seq_len)
        relative_positions = positions.unsqueeze(1) - positions.unsqueeze(0)
        
        # 裁剪到范围内
        relative_positions = torch.clamp(
            relative_positions + self.max_len - 1, 
            0, 
            2 * self.max_len - 2
        )
        
        return self.embedding(relative_positions)

# 测试
relative_pe = RelativePositionalEncoding(d_model=64, max_len=100)
relative_positions = relative_pe(20)

print(f"Relative positions shape: {relative_positions.shape}")
print(f"Relative positions[0, :]: {relative_positions[0, :5, :5]}")
```

## 位置编码在 Transformer 中的使用

```python
class TransformerWithPE(nn.Module):
    """展示如何使用位置编码的 Transformer"""
    
    def __init__(self, vocab_size, d_model, num_heads, num_layers, max_len=5000):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 选择位置编码类型
        self.positional_encoding = PositionalEncoding(d_model, max_len)
        # 或者使用可学习的：
        # self.positional_encoding = LearnablePositionalEncoding(d_model, max_len)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
    
    def forward(self, x):
        # 词嵌入
        x = self.embedding(x)
        
        # 加位置编码
        x = self.positional_encoding(x)
        
        # Encoder
        x = self.encoder(x)
        
        return x

# 测试
model = TransformerWithPE(
    vocab_size=10000,
    d_model=512,
    num_heads=8,
    num_layers=6
)

x = torch.randint(0, 10000, (32, 50))
output = model(x)

print(f"Input: {x.shape}")
print(f"Output: {output.shape}")
```

## 位置编码的可视化分析

```python
import numpy as np

def visualize_attention_with_pe(model, sentence, src_vocab):
    """可视化带位置编码的注意力"""
    model.eval()
    
    # 数值化
    indices = src_vocab.numericalize(sentence)
    indices = [src_vocab.word2idx["<SOS>"]] + indices + [src_vocab.word2idx["<EOS>"]]
    x = torch.tensor([indices])
    
    # 获取 embedding + PE
    with torch.no_grad():
        emb = model.embedding(x)
        pe_output = model.positional_encoding(emb)
        
        # 计算 QK^T（简化版）
        # 实际应该通过 attention 层
        q = pe_output
        k = pe_output
        
        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(q.size(-1))
        attention = F.softmax(scores, dim=-1)
    
    # 可视化
    words = ['<SOS>'] + src_vocab.tokenize(sentence) + ['<EOS>']
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(attention[0].detach().numpy(), 
                xticklabels=words, 
                yticklabels=words,
                cmap='viridis',
                annot=True,
                fmt='.2f')
    plt.title("Self-Attention with Positional Encoding")
    plt.xlabel("Key")
    plt.ylabel("Query")
    plt.show()

# 测试
sentence = "the cat sat on the mat"
visualize_attention_with_pe(model, sentence, src_vocab)
```

## 小结

- Transformer 的 Attention 是位置无关的，需要位置编码
- 正弦余弦编码使用不同频率的三角函数
- 可学习的位置编码更灵活但受限于训练长度
- RoPE 通过旋转矩阵注入位置信息
- 相对位置编码直接建模位置关系
- 位置编码 = 词嵌入 + 位置信息

---

**上一节**：[4.1 整体架构 ←](architecture.md) | **下一节**：[4.3 Transformer 实现 →](transformer_implementation.md)
