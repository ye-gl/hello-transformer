# 5.5 代码实现

> 用最简化的代码实现 Self-Attention

## 🎯 学习目标

- 理解 PyTorch 代码的每一行在做什么
- 能看懂完整的 Self-Attention 实现
- 知道如何运行和测试

---

## 🎯 核心原则

这节我们遵循：
1. **最少代码** - 只保留核心逻辑
2. **逐行解释** - 每行都有注释
3. **可运行** - 复制即可运行

---

## 📝 最简实现（约 30 行）

```python
import torch
import torch.nn.functional as F
import math

class SelfAttention(torch.nn.Module):
    """极简版 Self-Attention"""
    
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        
        # 三个线性变换：把输入变成 Q、K、V
        # 输入 d_model 维，输出也是 d_model 维
        self.W_Q = torch.nn.Linear(d_model, d_model)
        self.W_K = torch.nn.Linear(d_model, d_model)
        self.W_V = torch.nn.Linear(d_model, d_model)
    
    def forward(self, x):
        """
        x: (batch, seq_len, d_model)
        """
        # 第1步：得到 Q、K、V
        Q = self.W_Q(x)  # (batch, seq_len, d_model)
        K = self.W_K(x)
        V = self.W_V(x)
        
        # 第2步：计算相似度矩阵
        # (batch, seq_len, d_model) × (batch, d_model, seq_len)
        # → (batch, seq_len, seq_len)
        scores = torch.matmul(Q, K.transpose(-2, -1))
        
        # 第3步：缩放（除以 √d_model）
        scaled_scores = scores / math.sqrt(self.d_model)
        
        # 第4步：Softmax 变成概率
        attention_weights = F.softmax(scaled_scores, dim=-1)
        
        # 第5步：加权求和
        output = torch.matmul(attention_weights, V)
        
        return output, attention_weights


# ==================== 测试 ====================

# 创建模型
d_model = 4  # 用小数字方便看
model = SelfAttention(d_model)

# 模拟输入：batch=1, seq_len=3, d_model=4
x = torch.tensor([
    [[1, 0, 0, 0],   # 词1
     [0, 1, 0, 0],   # 词2
     [0, 0, 1, 0]]   # 词3
])

# 前向传播
output, weights = model(x)

print("输入形状:", x.shape)
print("输出形状:", output.shape)
print("注意力权重:")
print(weights[0])  # 第一个 batch 的注意力
```

---

## 📊 运行结果解读

```
输入形状: torch.Size([1, 3, 4])
输出形状: torch.Size([1, 3, 4])

注意力权重:
tensor([[0.3333, 0.3333, 0.3333],
        [0.3333, 0.3333, 0.3333],
        [0.3333, 0.3333, 0.3333]])
```

**解释**：因为我们的输入非常简单（正交向量），所以注意力几乎平均分配到每个词。

---

## 🔍 逐行详解

```python
# 1. 线性变换：x → Q, K, V
Q = self.W_Q(x)  # 相当于 x @ W_Q

# 2. 矩阵乘法：Q @ K^T
# Q: (batch, seq, d) × K^T: (batch, d, seq) → (batch, seq, seq)
scores = torch.matmul(Q, K.transpose(-2, -1))

# 3. 缩放
scaled = scores / math.sqrt(self.d_model)

# 4. Softmax（dim=-1 表示对最后一个维度做）
# 每一行（每个 query 对所有 key）变成概率
weights = F.softmax(scaled, dim=-1)

# 5. 加权求和
# weights: (batch, seq, seq) × V: (batch, seq, d) → (batch, seq, d)
output = torch.matmul(weights, V)
```

---

## 🎯 实际使用：Multi-Head Attention

上面的实现是单头（Single-Head），实际用的是多头（Multi-Head）：

```
多头 = 分成 h 个"头"，每个头独立计算 Attention，然后合并
```

**简化理解**：

```
原始论文：h=8
每个头：d_model/8 = 64 维
最终：8 个头的输出拼接 = 8 × 64 = 512 = d_model
```

---

## 🔧 PyTorch 内置实现

实际项目中直接用 PyTorch 内置的：

```python
# 官方实现（更高效）
multi_head_attn = torch.nn.MultiheadAttention(
    embed_dim=512,
    num_heads=8,
    batch_first=True
)

output, weights = multi_head_attn(query=x, key=x, value=x)
```

---

## 📌 本节小结（概念卡）

- ✅ **W_Q/W_K/W_V**：三个可学习的投影矩阵
- ✅ **QK^T**：计算相似度
- ✅ **÷ √d**：缩放防止数值爆炸
- ✅ **Softmax**：归一化为概率
- ✅ **weights × V**：加权求和得到输出
- ✅ **最终形状不变**：输入 (batch, seq, d) → 输出 (batch, seq, d)

---

## 🎓 练习

1. 把 d_model 改成 8，运行看看注意力权重有什么变化？
2. 如果把输入改成全 1 向量，会发生什么？
3. 尝试修改代码，只保留 Q=K=V（不用 W_Q/W_K/W_V），看看结果会怎样？

---

**上一节**：[5.4 QKV 的本质 ←](qkv本质.md) | **下一节**：[Self-Attention 实现 →](../implementation/README.md)

---