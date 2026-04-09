# 2.2 Attention 实现

> 使用 PyTorch 实现 Attention 机制

## 从零实现 Scaled Dot-Product Attention

### 基础实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ScaledDotProductAttention(nn.Module):
    """Scaled Dot-Product Attention"""
    
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: (batch_size, seq_len_q, d_k)
            key: (batch_size, seq_len_k, d_k)
            value: (batch_size, seq_len_v, d_v)
            mask: 可选的掩码
        
        Returns:
            output: (batch_size, seq_len_q, d_v)
            attention_weights: (batch_size, seq_len_q, seq_len_k)
        """
        d_k = query.size(-1)
        
        # 1. 计算 QK^T
        # (batch, seq_len_q, d_k) @ (batch, d_k, seq_len_k) -> (batch, seq_len_q, seq_len_k)
        scores = query @ key.transpose(-2, -1)
        
        # 2. 缩放
        scores = scores / math.sqrt(d_k)
        
        # 3. 应用掩码（如果有）
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 4. Softmax 归一化
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 5. 加权求和
        # (batch, seq_len_q, seq_len_k) @ (batch, seq_len_k, d_v) -> (batch, seq_len_q, d_v)
        output = attention_weights @ value
        
        return output, attention_weights

# 测试
attention = ScaledDotProductAttention()

batch_size = 2
seq_len_q = 4
seq_len_k = 6
d_k = 8
d_v = 16

query = torch.randn(batch_size, seq_len_q, d_k)
key = torch.randn(batch_size, seq_len_k, d_k)
value = torch.randn(batch_size, seq_len_k, d_v)

output, weights = attention(query, key, value)

print(f"Query shape: {query.shape}")
print(f"Key shape: {key.shape}")
print(f"Value shape: {value.shape}")
print(f"Output shape: {output.shape}")
print(f"Attention weights shape: {weights.shape}")
```

## 完整 Attention 层实现

包含线性投影的完整 Attention 实现：

```python
class AttentionLayer(nn.Module):
    """完整的 Attention 层，包含线性投影"""
    
    def __init__(self, d_model, d_k, d_v, dropout=0.1):
        super().__init__()
        
        # 线性投影层
        self.w_q = nn.Linear(d_model, d_k)
        self.w_k = nn.Linear(d_model, d_k)
        self.w_v = nn.Linear(d_model, d_v)
        self.w_o = nn.Linear(d_v, d_model)
        
        self.attention = ScaledDotProductAttention(dropout)
    
    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: (batch_size, seq_len_q, d_model)
            key: (batch_size, seq_len_k, d_model)
            value: (batch_size, seq_len_k, d_model)
        """
        # 线性投影
        Q = self.w_q(query)
        K = self.w_k(key)
        V = self.w_v(value)
        
        # 计算 attention
        output, weights = self.attention(Q, K, V, mask)
        
        # 输出投影
        output = self.w_o(output)
        
        return output, weights

# 测试
d_model = 64
attention_layer = AttentionLayer(d_model, d_k=32, d_v=32)

query = torch.randn(2, 10, d_model)
key = torch.randn(2, 15, d_model)
value = torch.randn(2, 15, d_model)

output, weights = attention_layer(query, key, value)

print(f"Input shape: {query.shape}")
print(f"Output shape: {output.shape}")
print(f"Weights shape: {weights.shape}")
```

## Self-Attention 实现

Self-Attention 是 Q、K、V 来自同一输入的特殊情况：

```python
class SelfAttention(nn.Module):
    """Self-Attention：Q, K, V 来自同一输入"""
    
    def __init__(self, d_model, d_k, d_v, dropout=0.1):
        super().__init__()
        self.attention_layer = AttentionLayer(d_model, d_k, d_v, dropout)
    
    def forward(self, x, mask=None):
        """
        Args:
            x: (batch_size, seq_len, d_model)
        """
        # Q, K, V 都是 x
        output, weights = self.attention_layer(
            query=x,
            key=x,
            value=x,
            mask=mask
        )
        return output, weights

# 测试
self_attention = SelfAttention(d_model=64, d_k=32, d_v=32)

x = torch.randn(2, 10, 64)  # batch_size=2, seq_len=10, d_model=64
output, weights = self_attention(x)

print(f"Input: {x.shape}")
print(f"Output: {output.shape}")
print(f"Weights: {weights.shape}")

# 查看第一个样本的注意力权重分布
print(f"\nAttention weights for first sample, first head:")
print(weights[0, 0, :])
print(f"Sum: {weights[0, 0, :].sum().item():.4f}")
```

## Cross-Attention 实现

Cross-Attention 中 Q 来自一个序列，K、V 来自另一个序列：

```python
class CrossAttention(nn.Module):
    """Cross-Attention：Q 来自 decoder，K、V 来自 encoder"""
    
    def __init__(self, d_model, d_k, d_v, dropout=0.1):
        super().__init__()
        self.attention_layer = AttentionLayer(d_model, d_k, d_v, dropout)
    
    def forward(self, query, key_value, mask=None):
        """
        Args:
            query: (batch_size, seq_len_q, d_model) - decoder 输出
            key_value: (batch_size, seq_len_kv, d_model) - encoder 输出
        """
        output, weights = self.attention_layer(
            query=query,
            key=key_value,
            value=key_value,
            mask=mask
        )
        return output, weights

# 测试
cross_attention = CrossAttention(d_model=64, d_k=32, d_v=32)

decoder_output = torch.randn(2, 8, 64)   # decoder seq_len=8
encoder_output = torch.randn(2, 12, 64)  # encoder seq_len=12

output, weights = cross_attention(decoder_output, encoder_output)

print(f"Decoder output: {decoder_output.shape}")
print(f"Encoder output: {encoder_output.shape}")
print(f"Cross-attention output: {output.shape}")
print(f"Weights: {weights.shape}")
```

## 带掩码的 Attention

### Padding Mask

处理变长序列时，需要 mask 掉 padding 位置：

```python
def create_padding_mask(seq, pad_idx=0):
    """
    创建 padding mask
    
    Args:
        seq: (batch_size, seq_len)
        pad_idx: padding 的索引
    
    Returns:
        mask: (batch_size, 1, 1, seq_len)
    """
    # (batch_size, seq_len) -> (batch_size, 1, 1, seq_len)
    mask = (seq != pad_idx).unsqueeze(1).unsqueeze(2)
    return mask.float()

# 示例
sentences = torch.tensor([
    [1, 2, 3, 4, 5, 0, 0],  # 实际长度 5，padding 2
    [1, 2, 3, 0, 0, 0, 0],  # 实际长度 3，padding 4
    [1, 2, 3, 4, 5, 6, 7],  # 实际长度 7，无 padding
])

mask = create_padding_mask(sentences, pad_idx=0)
print(f"Sentences shape: {sentences.shape}")
print(f"Mask shape: {mask.shape}")
print(f"Mask for first sentence: {mask[0, 0, 0, :]}")
```

### Look-ahead Mask

Decoder 训练时防止看到未来位置：

```python
def create_look_ahead_mask(seq_len):
    """
    创建 look-ahead mask（上三角为 0）
    
    Args:
        seq_len: 序列长度
    
    Returns:
        mask: (1, seq_len, seq_len)
    """
    # 创建下三角矩阵（全 1）
    mask = torch.tril(torch.ones(seq_len, seq_len))
    # (1, seq_len, seq_len)
    return mask.unsqueeze(0)

# 示例
seq_len = 5
mask = create_look_ahead_mask(seq_len)

print("Look-ahead mask:")
print(mask[0])

# 可视化
import matplotlib.pyplot as plt

plt.figure(figsize=(5, 5))
plt.imshow(mask[0].numpy(), cmap='gray')
plt.title("Look-ahead Mask")
plt.xlabel("Key positions")
plt.ylabel("Query positions")
plt.colorbar()
plt.show()
```

### 组合掩码

```python
def create_combined_mask(decoder_input, encoder_output, pad_idx=0):
    """
    创建 decoder 的组合掩码（padding + look-ahead）
    """
    # Padding mask
    pad_mask = create_padding_mask(decoder_input, pad_idx)
    
    # Look-ahead mask
    seq_len = decoder_input.size(1)
    look_ahead_mask = create_look_ahead_mask(seq_len)
    
    # 组合：两个 mask 都为 1 的位置才为 1
    combined_mask = torch.max(pad_mask, look_ahead_mask)
    
    return combined_mask
```

## 实战：文本摘要中的 Attention

```python
class TextSummarizationWithAttention(nn.Module):
    """使用 Attention 的简单文本摘要模型"""
    
    def __init__(self, vocab_size, d_model, d_k, d_v, max_len=100):
        super().__init__()
        
        # 词嵌入
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # Self-Attention
        self.self_attention = SelfAttention(d_model, d_k, d_v)
        
        # 输出层
        self.fc = nn.Linear(d_model, vocab_size)
        
        # 位置编码（简化版）
        self.position_encoding = self._create_position_encoding(max_len, d_model)
    
    def _create_position_encoding(self, max_len, d_model):
        """创建简单的位置编码"""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        return pe.unsqueeze(0)  # (1, max_len, d_model)
    
    def forward(self, x, mask=None):
        """
        Args:
            x: (batch_size, seq_len) - 输入文本
        """
        # 词嵌入 + 位置编码
        seq_len = x.size(1)
        x = self.embedding(x) + self.position_encoding[:, :seq_len, :]
        
        # Self-Attention
        output, attention_weights = self.self_attention(x, mask)
        
        # 输出层
        logits = self.fc(output)
        
        return logits, attention_weights

# 测试
vocab_size = 10000
model = TextSummarizationWithAttention(vocab_size, d_model=64, d_k=32, d_v=32)

# 模拟输入文本
input_text = torch.randint(0, vocab_size, (2, 20))  # batch_size=2, seq_len=20

# 创建 padding mask
mask = create_padding_mask(input_text, pad_idx=0)

# 前向传播
logits, attention_weights = model(input_text, mask)

print(f"Input: {input_text.shape}")
print(f"Logits: {logits.shape}")
print(f"Attention weights: {attention_weights.shape}")

# 可视化注意力
import seaborn as sns

# 假设有一些词汇
words = ["the", "cat", "sat", "on", "the", "mat", "and", "slept"]

plt.figure(figsize=(8, 6))
sns.heatmap(attention_weights[0].detach().numpy()[:8, :8],
            xticklabels=words[:8],
            yticklabels=words[:8],
            cmap="YlOrRd",
            annot=True,
            fmt=".2f")
plt.title("Self-Attention Weights")
plt.xlabel("Key")
plt.ylabel("Query")
plt.show()
```

## 使用 PyTorch 内置的 MultiheadAttention

PyTorch 提供了优化的 MultiheadAttention 实现：

```python
# PyTorch 内置实现
pytorch_attention = nn.MultiheadAttention(
    embed_dim=64,      # d_model
    num_heads=8,       # 头数
    dropout=0.1,
    batch_first=True   # (batch, seq, feature) 而不是 (seq, batch, feature)
)

# Self-Attention
query = torch.randn(2, 10, 64)
output, attn_weights = pytorch_attention(
    query=query,
    key=query,
    value=query
)

print(f"PyTorch MultiheadAttention output: {output.shape}")
print(f"Attention weights: {attn_weights.shape}")

# Cross-Attention
decoder_output = torch.randn(2, 8, 64)
encoder_output = torch.randn(2, 12, 64)

output, attn_weights = pytorch_attention(
    query=decoder_output,
    key=encoder_output,
    value=encoder_output
)

print(f"Cross-attention output: {output.shape}")
```

## 性能优化技巧

### 1. 使用 Flash Attention

```python
# PyTorch 2.0+ 支持 Flash Attention（更快、更省内存）
model = nn.MultiheadAttention(64, 8, batch_first=True)

# 启用优化
with torch.backends.cuda.sdp_kernel(
    enable_flash=True,
    enable_math=False,
    enable_mem_efficient=True
):
    output, weights = model(query, key, value)
```

### 2. 批量矩阵乘法优化

```python
# 确保张量在 GPU 上（如果可用）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
query = query.to(device)
key = key.to(device)
value = value.to(device)

# 使用 half precision（如果 GPU 支持）
if torch.cuda.is_available():
    query = query.half()
    key = key.half()
    value = value.half()
```

## 小结

- Scaled Dot-Product Attention 通过 QK^T、缩放、softmax、加权求和计算
- Self-Attention 的 Q、K、V 来自同一输入
- Cross-Attention 的 Q 来自一个序列，K、V 来自另一序列
- Mask 用于处理 padding 和防止信息泄露
- PyTorch 提供了优化的 MultiheadAttention 实现

---

**上一节**：[2.1 Attention 原理 ←](attention_principle.md) | **下一章**：[第三章：序列到序列模型 →](../ch03_seq2seq/README.md)
