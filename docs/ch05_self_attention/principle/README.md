# 第五章：Self-Attention 详解

> 从零开始，深入理解自注意力机制

## 📚 本章导航

| 章节 | 内容 | 难度 |
|------|------|------|
| [5.1 什么是 Attention？](principle/01_what_is_attention.md) | 生活例子引入核心概念 | ⭐ |
| [5.2 手动计算 Attention](principle/simple_example.md) | 用数字手算一遍 | ⭐⭐ |
| [5.3 图解矩阵运算](principle/matrix_visualization.md) | 可视化矩阵变化 | ⭐⭐⭐ |
| [5.4 QKV 的本质](principle/qkv本质.md) | 深入理解三个向量 | ⭐⭐⭐ |
| [5.5 代码实现](principle/code_implementation.md) | 最小化代码实现 | ⭐⭐⭐ |
| [5.6 完整实现](implementation/README.md) | PyTorch 完整代码 | ⭐⭐⭐⭐ |

---

## 🎯 学习路径建议

```
新手入门：
5.1 → 5.2 → 5.3 → 5.4 → 5.5 → 5.6

有一定基础：
5.1 → 5.3 → 5.5 → 5.6
```

---

## 📖 每节内容简介

### 5.1 什么是 Attention？
- 餐厅点菜的生活例子
- Query、Key、Value 概念引入
- 一句话解释 Attention

### 5.2 手动计算 Attention
- 3个词的手算示例
- 点积 → Softmax → 加权求和
- 每步都有具体数字

### 5.3 图解矩阵运算
- 矩阵形状变化
- 可视化每一步
- 完整的流程图

### 5.4 QKV 的本质
- 图书馆找书比喻
- 为什么要分三个向量
- 投影空间的理解

### 5.5 代码实现
- 最简实现（30行）
- 逐行解释
- 可运行测试

### 5.6 完整实现
- 完整的 PyTorch 代码
- Mask 处理
- 变体介绍

---

## 🎓 学完本章后，你应该掌握：

- [ ] 理解 Attention 的核心思想
- [ ] 能手推 Attention 的计算过程
- [ ] 理解 Q、K、V 各自的角色
- [ ] 能看懂 PyTorch 的 Attention 代码
- [ ] 理解矩阵运算的形状变化

---