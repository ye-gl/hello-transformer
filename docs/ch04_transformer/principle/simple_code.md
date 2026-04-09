# 4.5 简化代码实现

> 用最简代码实现一个 Transformer

## 🎯 学习目标

- 理解 Transformer 各组件的代码实现
- 能看懂完整的 Transformer 前向传播
- 知道各部分的输入输出形状

---

## 📝 最简 Transformer（约 80 行）

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerLayer(nn.Module):
    """单个 Transformer 层（简化版 Encoder）"""
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model)
        )
    
    def forward(self, x):
        # Multi-Head Attention + 残差 + Norm
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        
        # FFN + 残差 + Norm
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        
        return x


class SimpleTransformer(nn.Module):
    """简化版 Transformer"""
    def __init__(self, vocab_size, d_model=32, num_heads=4, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([TransformerLayer(d_model, num_heads) for _ in range(num_layers)])
        self.output = nn.Linear(d_model, vocab_size)
    
    def forward(self, x):
        # 1. 词嵌入 + 位置编码
        x = self.embedding(x) * math.sqrt(x.size(-1))
        x = self.pos_encoding(x)
        
        # 2. 通过多层 Transformer
        for layer in self.layers:
            x = layer(x)
        
        # 3. 输出预测
        return self.output(x)


# ==================== 测试 ====================

model = SimpleTransformer(vocab_size=100, d_model=32, num_heads=4, num_layers=2)
x = torch.tensor([[1, 2, 3, 4], [5, 6, 0, 0]])  # batch=2, seq=4

output = model(x)

print(f"输入: {x.shape}")
print(f"输出: {output.shape}")  # (2, 4, 100)
```

---

## 📊 各组件的输入输出

| 组件 | 输入 | 输出 |
|------|------|------|
| Embedding | (batch, seq) | (batch, seq, d_model) |
| PositionalEncoding | (batch, seq, d) | (batch, seq, d) |
| MultiHeadAttention | (batch, seq, d) | (batch, seq, d) |
| FFN | (batch, seq, d) | (batch, seq, d) |
| 最终 Linear | (batch, seq, d) | (batch, seq, vocab) |

---

## 🔍 关键参数

```python
# 原始论文参数
d_model = 512      # 隐藏层维度
num_heads = 8      # 注意力头数
num_layers = 6    # Encoder/Decoder 层数
d_ff = 2048       # FFN 中间维度

# 简化参数（我们用）
d_model = 32
num_heads = 4
num_layers = 2
```

---

## 📌 本节小结

- ✅ **Embedding**：词 → 向量
- ✅ **PositionalEncoding**：加入位置信息
- ✅ **TransformerLayer**：Attention + FFN + Norm
- ✅ **输出**：通过 Linear 预测下一个词

---

## 🎓 练习

1. 把 d_model 改成 64，看看效果
2. 尝试添加简单的 Mask 处理 padding

---

**上一节**：[4.4 残差连接与 LayerNorm ←](residual_layernorm.md) | **下一节**：[位置编码 →](../positional_encoding.md)

---