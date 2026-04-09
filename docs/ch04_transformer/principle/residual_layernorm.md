# 4.4 残差连接与 LayerNorm

> 理解 Transformer 训练稳定的关键技术

## 🎯 学习目标

- 理解残差连接的作用
- 理解 LayerNorm 的作用
- 知道为什么它们让训练更稳定

---

## 🏠 例子：抄作业

想象你抄同学的作业，但担心抄错了。

### 传统方法：直接改
```
你的答案 → 直接改成同学答案
风险：如果同学错了，你也就错了
```

### 残差连接：保留原答案
```
你的答案 + 同学的修改 = 最终答案
好处：即使同学错了，你还有正确答案的"备份"
```

---

## 🔑 残差连接（Residual Connection）

### 公式

```
输出 = 输入 + 子层(输入)
```

### 可视化

```
x → norm → sublayer → dropout → + → output
          ↑_____________________|
              残差连接
```

### 为什么有用？

**1. 梯度更容易传回去**

```
无残差：d(L)/dx = d(L)/dx' × d(x')/dx  ← 可能很小
有残差：d(L)/dx = d(L)/dx' × d(x')/dx + 1  ← 至少有1
```

**2. 深层网络也不怕**

即使 12 层、24 层，梯度也能传到最底层。

---

## 🔑 Layer Normalization

### 公式

```
mean = mean(x)
var = var(x)
output = (x - mean) / sqrt(var + ε) × γ + β
```

**简单理解**：把数据变成"平均0，方差1"，再学习缩放

### 可视化

```
输入: [0.5, 1.2, -0.3, 0.8]  ← 平均可能不是0
  ↓ LayerNorm
输出: [0.2, 0.8, -0.6, 0.1]  ← 平均=0, 方差=1
```

### 为什么用 LayerNorm？

| BatchNorm | LayerNorm |
|-----------|-----------|
| 对 batch 维度 | 对特征维度 |
| 需要 running stats | 不需要 |
| 适合 CNN | 适合 Transformer |

**Transformer 用 LayerNorm 的原因**：
- 序列长度可能不同
- 更稳定，不依赖 batch 大小

---

## 📐 在 Transformer 中的位置

### Encoder 单层

```
输入
  ↓
Multi-Head Attention → Add & Norm
  ↓
FFN → Add & Norm
  ↓
输出
```

### Add & Norm 详解

```python
# 伪代码
def AddNorm(x, sublayer):
    # 残差连接
    output = x + sublayer(x)
    # LayerNorm
    output = LayerNorm(output)
    return output
```

---

## 📌 本节小结

- ✅ **残差连接**：x + sublayer(x)，梯度更容易传
- ✅ **LayerNorm**：标准化数据，训练更稳定
- ✅ **组合**：让很深的 Transformer 也能正常训练

---

**下一节**：[4.5 简化代码实现 →](simple_code.md)

---