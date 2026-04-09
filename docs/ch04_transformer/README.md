# 第四章：Transformer 架构

> 编码器-解码器、位置编码

## 本章目录

- [4.1 整体架构](architecture.md)
- [4.2 位置编码](positional_encoding.md)
- [4.3 Transformer 实现](transformer_implementation.md)

## 什么是 Transformer？

Transformer 是 2017 年提出的**一种完全用注意力机制**工作的模型。之前大家用 RNN 来处理文字，但 RNN 要一个词一个词顺序处理，很慢。Transformer 出现了，说："不用 RNN 了，全用注意力吧！"效果反而更好。

这就是论文标题 **"Attention Is All You Need"** 的意思。

### 简单理解

| 之前（RNN） | Transformer |
|----------|-------------|
| 排队打饭（顺序处理） | 自助餐（同时看所有菜） |
| 一个词一个词读 | 一眼看完整个句子 |
| 慢，容易忘前面的 | 快，能记住全部 |

### 为什么这么重要？

- **GPT、BERT** 都是它的后代
- 不仅能处理文字，还能处理图片、声音
- 现在几乎所有大模型的基础

## Transformer vs RNN

| 特性 | RNN | Transformer |
|------|-----|-------------|
| 计算方式 | 顺序 | 并行 |
| 长距离依赖 | 困难 | 直接连接 |
| 训练速度 | 慢 | 快 |
| 硬件利用 | 低 | 高 |
| 可解释性 | 低 | 高 |

## 架构总览

```
                    Transformer
                         │
        ┌────────────────┴────────────────┐
        │                                 │
    Encoder                            Decoder
        │                                 │
    ┌───┴───┐                        ┌────┴────┐
    │ N 层  │                        │  N 层   │
    └───┬───┘                        └────┬────┘
        │                                 │
    ┌───┴─────────────────────────────────┴───┐
    │         Multi-Head Attention            │
    │         Feed-Forward Network            │
    │         Add & Norm                      │
    │         Positional Encoding             │
    └─────────────────────────────────────────┘
```

---

**上一章**：[第三章：序列到序列模型 ←](../ch03_seq2seq/README.md) | **下一章**：[4.1 整体架构 →](architecture.md)
