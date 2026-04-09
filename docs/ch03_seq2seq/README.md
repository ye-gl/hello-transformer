# 第三章：序列到序列模型

> Seq2Seq 与 Encoder-Decoder 架构

## 本章目录

- [3.1 Encoder-Decoder 架构](encoder_decoder.md)
- [3.2 Seq2Seq 实现](seq2seq_implementation.md)

## 什么是 Seq2Seq？

想象 **同声传译**：演讲者说英文 → 译员先理解意思（Encoder）→ 用中文说出来（Decoder）。

这就是 Seq2Seq：不管输入多长、输出多长，都能处理。

### 典型应用

- **机器翻译**：英文 → 中文
- **文本摘要**：长文章 → 一句话
- **对话系统**：用户问题 → 机器人回答
- **语音识别**：声音 → 文字

### 核心思想

```
输入序列 → Encoder → 上下文向量 → Decoder → 输出序列
```

Encoder 将输入编码为固定长度的向量，Decoder 从该向量解码出输出序列。

## 为什么需要 Seq2Seq？

传统的神经网络要求输入和输出长度固定，但很多任务中：
- 输入和输出长度都变化
- 输入和输出长度不同

Seq2Seq 完美解决了这个问题！

---

**上一章**：[第二章：注意力机制 ←](../ch02_attention/README.md) | **下一章**：[3.1 Encoder-Decoder 架构 →](encoder_decoder.md)
