# 第五章：Self-Attention 详解

> 自注意力机制深入解析

## 本章目录

- [5.1 Self-Attention 原理](principle.md)
- [5.2 Self-Attention 实现](implementation.md)

## 什么是 Self-Attention？

想象你在读这句话："**小猫把杯子推到了地上，因为它太调皮了**"

读到"它"的时候，你的大脑会：
- 立刻想到"它 = 小猫"（而不是"杯子"）
- 因为"小猫"和"太调皮了"有关联

**Self-Attention 就是让每个词都能"看到"句子里的所有其他词**，然后决定该关注谁。

---

**上一章**：[第四章：Transformer 架构 ←](../ch04_transformer/README.md) | **下一章**：[5.1 Self-Attention 原理 →](principle.md)
