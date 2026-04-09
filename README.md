# Hello Transformer

动画图解、一键运行的 Transformer 教程，支持 Python (PyTorch) 实现。

[在线阅读](https://example.com) | [下载 PDF](https://example.com)

![Transformer Animation](images/animation.gif)

![Running Code](images/running_code.gif)

[![Python](https://img.shields.io/badge/Python-3.8+-snow?logo=python&logoColor=3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-snow?logo=pytorch&logoColor=EE4C2C)](https://pytorch.org/)

## 关于本书

本项目旨在打造一本开源免费、新手友好的 Transformer 入门教程。

- 全书采用动画图解，内容清晰易懂、学习曲线平滑，引导初学者探索 Transformer 的知识地图
- 所有代码基于 PyTorch 实现，可一键运行，帮助读者在练习中提升编程技能
- 从深度学习基础到多头注意力机制，循序渐进地讲解 Transformer 核心原理
- 提倡读者互助学习，欢迎大家在评论区提出问题与分享见解，在交流讨论中共同进步

若本书对您有所帮助，请在页面右上角点个 Star ⭐ 支持一下，谢谢！

## 目录

### 第一阶段：基础

- [第一章：深度学习基础](docs/ch01_fundamentals/README.md) - 神经网络、反向传播、梯度下降
- [第二章：注意力机制](docs/ch02_attention/README.md) - Attention 机制详解
- [第三章：序列到序列模型](docs/ch03_seq2seq/README.md) - Seq2Seq 与 Encoder-Decoder 架构

### 第二阶段：核心

- [第四章：Transformer 架构](docs/ch04_transformer/README.md) - 编码器-解码器、位置编码
- [第五章：Self-Attention 详解](docs/ch05_self_attention/README.md) - 自注意力机制深入解析
- [第六章：多头注意力](docs/ch06_multihead_attention/README.md) - Multi-Head Attention 实现与优化

## 环境配置

```bash
# 安装依赖
pip install -r requirements.txt

# 运行代码示例
python codes/ch04_transformer/transformer.py
```

## 贡献

本开源书仍在持续更新之中，欢迎您参与本项目，一同为读者提供更优质的学习内容。

- 内容修正：请您协助修正或在评论区指出语法错误、内容缺失、文字歧义、无效链接或代码 bug 等问题
- 代码优化：欢迎提出更好的代码实现方式
- 补充章节：帮助我们完善教程内容

感谢您的贡献和建议！如有任何问题或建议，请提交 Issues。

## License

本项目的文本、代码、图片和视频采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可证。
