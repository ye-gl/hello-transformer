# 第一章：深度学习基础

> 神经网络、反向传播、梯度下降

## 本章目录

- [1.1 神经网络入门](neural_network.md)
- [1.2 反向传播算法](backpropagation.md)
- [1.3 梯度下降优化](gradient_descent.md)

## 概述

在深入 Transformer 之前，我们需要掌握深度学习的基础知识。本章将介绍：

1. **神经网络基础**：理解神经元、层、激活函数等核心概念
2. **反向传播算法**：学习如何计算梯度并更新网络参数
3. **梯度下降优化**：掌握 SGD、Adam 等优化算法

## 为什么需要基础？

Transformer 是一个复杂的神经网络架构，理解其工作原理需要扎实的基础：

```
基础知识 → 理解 Attention → 理解 Transformer → 应用和改进模型
```

## 学习目标

完成本章后，你将能够：

- ✓ 解释神经网络的前向传播过程
- ✓ 推导反向传播的梯度计算公式
- ✓ 实现简单的梯度下降优化器
- ✓ 理解学习率、batch size 等超参数的作用

## 环境准备

确保已安装 PyTorch：

```python
import torch
import torch.nn as nn
import torch.optim as optim

print(f"PyTorch version: {torch.__version__}")
```

---

**下一章**：[第二章：注意力机制 →](../ch02_attention/README.md)
