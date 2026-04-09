# 4.3 Decoder 详解

> 理解 Decoder 是如何生成输出的

## 🎯 学习目标

- 理解 Decoder 的作用
- 知道 Decoder 和 Encoder 的区别
- 理解为什么需要 Mask

---

## 🏠 例子：写作文

想象你在写作文，已经写了上半句，要续写下半句。

**Decoder 的作用 = "续写"**

- 根据已经写的内容，预测下一个词
- 不能"偷看"还没写的内容

---

## 📐 Decoder 的结构

### 单层 Decoder

```
输入 → 词嵌入 + 位置编码 
       ↓
Masked Multi-Head Attention → Add & Norm  ← 不能看未来
       ↓
Cross Attention → Add & Norm               ← 看 Encoder 输出
       ↓
FFN → Add & Norm
       ↓
输出
```

### 和 Encoder 的区别

| Encoder | Decoder |
|---------|---------|
| 普通 Attention | Masked Attention（看不到未来） |
| 只看输入 | 额外看 Encoder 的输出 |

---

## 🔑 关键：Masked Attention

### 为什么要 Mask？

生成句子时，**不能看到未来的词**：

```
已生成: "The cat"        ← 只能看这些
正在生成: ???            ← 不能偷看
还没生成: sat on the mat  ← 完全不能看
```

### Mask 的效果

```
位置 0: 只能看位置 0
位置 1: 只能看位置 0,1
位置 2: 只能看位置 0,1,2
...
```

可视化：

```
          Key位置
        0   1   2   3
Query 0 ✓   ✗   ✗   ✗   ← 只能看自己
Query 1 ✓   ✓   ✗   ✗   ← 只能看自己和之前
Query 2 ✓   ✓   ✓   ✗   ← 只能看自己和之前
Query 3 ✓   ✓   ✓   ✓   ← 都能看
```

---

## 🔍 Cross Attention

### 作用

Decoder 需要"参考" Encoder 的输出：

```
Decoder 的 Query ← 来自当前 Decoder
Encoder 的 Key/Value ← 来自 Encoder 输出
```

### 工作流程

```
1. Decoder 问："这个词应该对应 Encoder 的哪个词？"
2. Encoder 回答："这个词可能对应 'The cat'"
3. Decoder 得到相关信息，继续生成
```

---

## 📊 Decoder 的工作流程（翻译为例）

**输入**: "The cat sat on the mat" (英文)
**输出**: "猫 坐在 垫子上" (中文)

```
Step 1: 输入 <start>
Step 2: 生成 "猫"
Step 3: 输入 <start> 猫
Step 4: 生成 "坐在"
Step 5: 输入 <start> 猫 坐在
Step 6: 生成 "垫子上"
...
```

**每一步**：
1. 看看之前生成的所有词（Masked Attention）
2. 看看英文原文（Cross Attention）
3. 预测下一个词

---

## 📌 本节小结

- ✅ **Decoder**：根据输入，生成输出
- ✅ **Masked Attention**：防止看到未来
- ✅ **Cross Attention**：参考 Encoder 输出
- ✅ **逐词生成**：一次只预测一个词

---

**下一节**：[4.4 残差连接与 LayerNorm →](residual_layernorm.md)

---