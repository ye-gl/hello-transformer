# 4.1 整体架构

> 深入理解 Transformer 的 Encoder-Decoder 结构

## Transformer 架构图

```
         ┌─────────────────┐
         │    Output       │
         │   Embedding     │
         └────────┬────────┘
                  │
         ┌────────▼────────┐
         │  Positional     │
         │  Encoding       │
         └────────┬────────┘
                  │
         ┌────────▼────────┐      ┌─────────────────┐
         │  Masked Multi-  │      │  Multi-Head     │
    ┌───►│  Head Attention │      │  Attention      │
    │    └────────┬────────┘      └────────┬────────┘
    │             │                        │
    │    ┌────────▼────────┐      ┌────────▼────────┐
    │    │  Add & Norm     │      │  Add & Norm     │
    │    └────────┬────────┘      └────────┬────────┘
    │             │                        │
    │             │               ┌────────▼────────┐
    │             │               │  Multi-Head     │
    │             │               │  Attention      │
    │             │               │  (Cross)        │
    │             │               └────────┬────────┘
    │             │                        │
    │    ┌────────▼────────┐      ┌────────▼────────┐
    │    │  Add & Norm     │◄─────┤  Add & Norm     │
    │    └────────┬────────┘      └────────┬────────┘
    │             │                        │
    │    ┌────────▼────────┐      ┌────────▼────────┐
    │    │  Feed Forward   │      │  Feed Forward   │
    │    └────────┬────────┘      └────────┬────────┘
    │             │                        │
    │    ┌────────▼────────┐      ┌────────▼────────┐
    │    │  Add & Norm     │      │  Add & Norm     │
    │    └─────────────────┘      └─────────────────┘
    │                                  │
    └──────────────────────────────────┘
                                       │
                              ┌────────▼────────┐
                              │  Linear + Softmax│
                              └─────────────────┘
                                       │
                              ┌────────▼────────┐
                              │    Output       │
                              │  Probabilities  │
                              └─────────────────┘

    ◄─── Encoder ───►     ◄─── Decoder ───►
```

## Encoder 结构

Encoder 由 N=6 个相同层堆叠而成，每层包含：

1. **Multi-Head Self-Attention**
2. **Feed-Forward Network**
3. **残差连接 + Layer Normalization**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class TransformerEncoderLayer(nn.Module):
    """Transformer Encoder 单层"""
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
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
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        """
        Args:
            src: (batch_size, seq_len, d_model)
            src_mask: attention mask
            src_key_padding_mask: padding mask
        """
        # Self-Attention + 残差连接 + LayerNorm
        attn_output, _ = self.self_attn(
            src, src, src,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask
        )
        src = self.norm1(src + self.dropout1(attn_output))
        
        # FFN + 残差连接 + LayerNorm
        ffn_output = self.ffn(src)
        src = self.norm2(src + self.dropout2(ffn_output))
        
        return src

class TransformerEncoder(nn.Module):
    """完整的 Transformer Encoder"""
    
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len=5000, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        
        # 词嵌入
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        # Encoder 层
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # LayerNorm
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        """
        Args:
            src: (batch_size, seq_len)
        """
        # 词嵌入 * sqrt(d_model) + 位置编码
        src = self.embedding(src) * math.sqrt(self.d_model)
        src = self.positional_encoding(src)
        
        # 通过所有 encoder 层
        for layer in self.layers:
            src = layer(src, src_mask, src_key_padding_mask)
        
        return self.norm(src)
```

## Decoder 结构

Decoder 也由 N=6 个相同层堆叠而成，但每层包含**两个** Multi-Head Attention：

1. **Masked Multi-Head Self-Attention**（防止看到未来）
2. **Multi-Head Cross-Attention**（关注 Encoder 输出）
3. **Feed-Forward Network**
4. **残差连接 + Layer Normalization**

```python
class TransformerDecoderLayer(nn.Module):
    """Transformer Decoder 单层"""
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        
        # Masked Self-Attention
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Cross-Attention
        self.cross_attn = nn.MultiheadAttention(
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
        self.norm3 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
    
    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None):
        """
        Args:
            tgt: (batch_size, tgt_len, d_model)
            memory: (batch_size, src_len, d_model) - encoder 输出
        """
        # Masked Self-Attention
        self_attn_output, _ = self.self_attn(
            tgt, tgt, tgt,
            attn_mask=tgt_mask,
            key_padding_mask=tgt_key_padding_mask
        )
        tgt = self.norm1(tgt + self.dropout1(self_attn_output))
        
        # Cross-Attention
        cross_attn_output, _ = self.cross_attn(
            tgt, memory, memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask
        )
        tgt = self.norm2(tgt + self.dropout2(cross_attn_output))
        
        # FFN
        ffn_output = self.ffn(tgt)
        tgt = self.norm3(tgt + self.dropout3(ffn_output))
        
        return tgt

class TransformerDecoder(nn.Module):
    """完整的 Transformer Decoder"""
    
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len=5000, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        
        # 词嵌入
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        # Decoder 层
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # LayerNorm
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None):
        """
        Args:
            tgt: (batch_size, tgt_len)
            memory: (batch_size, src_len, d_model) - encoder 输出
        """
        # 词嵌入 * sqrt(d_model) + 位置编码
        tgt = self.embedding(tgt) * math.sqrt(self.d_model)
        tgt = self.positional_encoding(tgt)
        
        # 通过所有 decoder 层
        for layer in self.layers:
            tgt = layer(
                tgt, memory,
                tgt_mask, memory_mask,
                tgt_key_padding_mask, memory_key_padding_mask
            )
        
        return self.norm(tgt)
```

## 完整的 Transformer 模型

```python
class Transformer(nn.Module):
    """完整的 Transformer 模型"""
    
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8, 
                 d_ff=2048, num_layers=6, max_len=5000, dropout=0.1):
        super().__init__()
        
        self.encoder = TransformerEncoder(
            src_vocab_size, d_model, num_heads, d_ff, num_layers, max_len, dropout
        )
        
        self.decoder = TransformerDecoder(
            tgt_vocab_size, d_model, num_heads, d_ff, num_layers, max_len, dropout
        )
        
        # 输出层
        self.output_layer = nn.Linear(d_model, tgt_vocab_size)
        
        # 初始化参数
        self._init_parameters()
    
    def _init_parameters(self):
        """Xavier 初始化"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None,
                src_key_padding_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None):
        """
        Args:
            src: (batch_size, src_len)
            tgt: (batch_size, tgt_len)
        """
        # Encoder
        memory = self.encoder(src, src_mask, src_key_padding_mask)
        
        # Decoder
        decoder_output = self.decoder(
            tgt, memory,
            tgt_mask, None,
            tgt_key_padding_mask, memory_key_padding_mask
        )
        
        # 输出层
        logits = self.output_layer(decoder_output)
        
        return logits
    
    def encode(self, src, src_mask=None, src_key_padding_mask=None):
        """仅编码"""
        return self.encoder(src, src_mask, src_key_padding_mask)
    
    def decode(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None,
               memory_key_padding_mask=None):
        """仅解码"""
        return self.decoder(
            tgt, memory,
            tgt_mask, None,
            tgt_key_padding_mask, memory_key_padding_mask
        )

# 测试
model = Transformer(
    src_vocab_size=10000,
    tgt_vocab_size=10000,
    d_model=512,
    num_heads=8,
    d_ff=2048,
    num_layers=6,
    dropout=0.1
)

src = torch.randint(0, 10000, (32, 20))
tgt = torch.randint(0, 10000, (32, 25))

output = model(src, tgt)

print(f"Source: {src.shape}")
print(f"Target: {tgt.shape}")
print(f"Output: {output.shape}")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
```

## 掩码创建

```python
def create_masks(src, tgt, pad_idx=0):
    """
    创建所有需要的掩码
    
    Returns:
        src_key_padding_mask: (batch_size, src_len)
        tgt_key_padding_mask: (batch_size, tgt_len)
        memory_key_padding_mask: (batch_size, src_len)
        tgt_mask: (tgt_len, tgt_len)
    """
    # Padding masks
    src_key_padding_mask = (src == pad_idx)
    tgt_key_padding_mask = (tgt == pad_idx)
    memory_key_padding_mask = src_key_padding_mask
    
    # Look-ahead mask for decoder
    tgt_len = tgt.size(1)
    tgt_mask = torch.triu(torch.ones(tgt_len, tgt_len) * float('-inf'), diagonal=1)
    
    return src_key_padding_mask, tgt_key_padding_mask, memory_key_padding_mask, tgt_mask

# 测试
src = torch.tensor([
    [1, 2, 3, 4, 5, 0, 0],
    [1, 2, 3, 4, 5, 6, 7]
])

tgt = torch.tensor([
    [1, 2, 3, 0, 0],
    [1, 2, 3, 4, 5]
])

src_mask, tgt_pad_mask, mem_mask, tgt_mask = create_masks(src, tgt, pad_idx=0)

print(f"src_key_padding_mask: {src_mask}")
print(f"tgt_mask (look-ahead):\n{tgt_mask}")
```

## 残差连接和 Layer Normalization

### 残差连接详解

Transformer 大量使用残差连接和 LayerNorm：

```python
class ResidualConnection(nn.Module):
    """残差连接 + Layer Normalization"""
    
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, sublayer):
        """
        Args:
            x: 输入
            sublayer: 子层（attention 或 ffn）
        """
        return x + self.dropout(sublayer(self.norm(x)))

# 使用示例
d_model = 512
residual = ResidualConnection(d_model)

# 模拟子层
attn_layer = nn.MultiheadAttention(d_model, 8, batch_first=True)
x = torch.randn(32, 20, d_model)

# 残差连接
output = residual(x, lambda x: attn_layer(x, x, x)[0])

print(f"Input: {x.shape}")
print(f"Output: {output.shape}")
```

### 残差连接的工作流程

```
原始实现：
    x → norm → sublayer → dropout → + → 输出
    
实际顺序（Pre-LN）：
    x → + ← norm ← sublayer ←
```

**Pre-LN vs Post-LN**：
- Post-LN（原始论文）：`norm(x + sublayer(x))` - 训练不稳定
- Pre-LN（更常用）：`x + sublayer(norm(x))` - 训练更稳定

## 前馈网络（FFN）

### FFN 为什么要两层？维度含义

```python
self.ffn = nn.Sequential(
    nn.Linear(d_model, d_ff),   # 512 → 2048（扩展）
    nn.ReLU(),                   # 非线性变换
    nn.Linear(d_ff, d_model),    # 2048 → 512（压缩回原维度）
    nn.Dropout(dropout)
)
```

**为什么需要两次线性变换？**

- **第一层（扩展）**：d_model → d_ff，将每个位置的表示从 d_model 维扩展到 d_ff 维
  - d_ff 通常是 d_model 的 4 倍（512 → 2048）
  - 这给了模型更大的"容量"来学习更复杂的特征组合
- **第二层（压缩）**：d_ff → d_model，将高维表示压缩回原始维度
  - 类似于"压缩提取精华"

**类比**：就像先扩张阅读更多书籍（扩展），再总结提炼成自己的理解（压缩）。

**为什么是 4 倍？**

- 原论文推荐值：d_ff = 4 × d_model
- 这是经验值，太小容量不够，太大则参数量过多
- 后续研究有使用 2-8 倍的变体

### ReLU 的作用

```python
nn.ReLU()  # max(0, x)
```

- ReLU 将负值变为 0，引入**非线性**
- 如果没有非线性，多层线性变换等价于一层（矩阵乘法的结合律）
- ReLU 让 FFN 能拟合任意非线性函数

```python
# 无 ReLU：两个线性层 = 一个线性层
# Linear(W1) → Linear(W2) = Linear(W2 @ W1)

# 有 ReLU：引入非线性，无法简化
# Linear → ReLU → Linear
```

### 残差连接的作用

```python
x = self.norm1(x + self.dropout(attn_output))  # 残差连接
```

**残差连接（Residual Connection）**的核心思想：$y = x + F(x)$

**为什么能解决梯度问题？**

1. **梯度流动路径**：反向传播时，梯度可以直接通过"直连"传回
   - $\frac{\partial y}{\partial x} = 1 + \frac{\partial F(x)}{\partial x}$
   - 即使 $F(x)$ 的梯度很小，也有 "1" 保证梯度不会消失

2. **直观理解**：即使子层（FFN/Attention）没学到任何东西，输出至少等于输入，不会变差

```python
# 无残差：深层网络梯度逐层衰减
# x → layer1 → layer2 → ... → 输出

# 有残差：梯度有直达通道
# x → + → layer → + → layer → + → 输出
#       ↑___________________|___________________↓
```

### Layer Normalization vs Batch Normalization

```python
self.norm = nn.LayerNorm(d_model)  # 对最后一个维度归一化
```

**Batch Normalization**（在 RNN/CNN 中常用）：
- 对 batch 维度做归一化
- 需要 running statistics（训练和推理行为不同）
- 适合 batch 较大的场景

**Layer Normalization**（Transformer 常用）：
- 对特征维度做归一化，不依赖 batch
- 训练和推理行为一致
- 适合序列模型（不同样本长度可能不同）

```python
# 假设 x shape: (batch, seq_len, d_model)
# LayerNorm(d_model) 对每个 (seq_len,) 位置独立做归一化

x = torch.randn(32, 20, 512)
ln = nn.LayerNorm(512)
output = ln(x)
# output shape: (32, 20, 512) - 每一位置的512维独立归一化
```

**为什么 Transformer 用 LayerNorm？**

1. 序列长度可能变化，不同 batch 的有效 token 数量不同
2. LayerNorm 更稳定，不受 batch 大小影响
3. 便于模型并行计算

### FFN 在 Transformer 中的位置

FFN 是每个 Transformer 层的第二个子层：

```
输入 → Self-Attention → Add & Norm → FFN → Add & Norm → 输出
```

FFN 的作用：
1. 引入非线性，提取更复杂的特征
2. 每个位置独立处理（不像 Attention 交互）
3. 增加模型的表达能力

```python
class PositionwiseFeedForward(nn.Module):
    """位置前馈网络"""
    
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.ffn(x)

# 测试
ffn = PositionwiseFeedForward(d_model=512, d_ff=2048)
x = torch.randn(32, 20, 512)
output = ffn(x)

print(f"Input: {x.shape}")
print(f"Output: {output.shape}")
print(f"Parameters: {sum(p.numel() for p in ffn.parameters()):,}")
```

## 小结

- Transformer 由 Encoder 和 Decoder 组成
- Encoder 将输入编码为上下文表示
- Decoder 从上下文生成输出序列
- 每层包含 Self-Attention、Cross-Attention、FFN
- 残差连接和 LayerNorm 稳定训练
- 掩码处理 padding 和防止信息泄露

---

**上一节**：[第四章概述 ←](README.md) | **下一节**：[4.2 位置编码 →](positional_encoding.md)
