# 第二章：注意力机制

> Attention 机制详解

## 本章目录

- [2.1 Attention 原理](attention_principle.md)
- [2.2 Attention 实现](attention_implementation.md)

## 什么是 Attention？

想象你在 **嘈杂的咖啡厅里听朋友讲话**：你会自动忽略背景噪音（"那桌在聊八卦"），重点关注朋友说的内容（"他今天加班"）。

这就是 Attention：**不是所有信息都同等重要**，要有选择地关注关键信息。

Transformer 就是靠这个机制，在处理一段文字时，让每个词都知道"该关注哪些上下文"。

## 应用场景

- 机器翻译：关注源语言的相关词汇
- 文本摘要：关注关键句子
- 图像描述：关注图像的相关区域
- 语音识别：关注相关的音频片段

---

**上一章**：[第一章：深度学习基础 ←](../ch01_fundamentals/README.md) | **下一章**：[2.1 Attention 原理 →](attention_principle.md)
