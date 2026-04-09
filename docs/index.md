# Hello Transformer 首页

> 动画图解、一键运行的 Transformer 教程

## 关于本教程

本项目旨在打造一本开源免费、新手友好的 Transformer 入门教程，风格参考 [Hello Algo](https://github.com/krahets/hello-algo)。

### 特色

- 📖 **动画图解** - 复杂概念用可视化方式呈现
- 💻 **一键运行** - 所有代码基于 PyTorch，可直接执行
- 📚 **循序渐进** - 从深度学习基础到 Transformer 完整架构
- 🤝 **开源免费** - 欢迎贡献和分享

## 课程目录

### 第一阶段：基础

| 章节 | 主题 | 内容 |
|------|------|------|
| 第一章 | [深度学习基础](ch01_fundamentals/README.md) | 神经网络、反向传播、梯度下降 |
| 第二章 | [注意力机制](ch02_attention/README.md) | Attention 原理与实现 |
| 第三章 | [序列到序列模型](ch03_seq2seq/README.md) | Seq2Seq 与 Encoder-Decoder |

### 第二阶段：核心

| 章节 | 主题 | 内容 |
|------|------|------|
| 第四章 | [Transformer 架构](ch04_transformer/README.md) | 整体架构、位置编码、完整实现 |
| 第五章 | [Self-Attention 详解](ch05_self_attention/README.md) | 自注意力原理与实现 |

> 第六章：多头注意力（待完成）

## 快速开始

### 环境配置

```bash
# 克隆项目
git clone https://github.com/hello-transformer/hello-transformer.git
cd hello-transformer

# 安装依赖
pip install -r requirements.txt
```

### 运行代码示例

```python
# 第一章：神经网络示例
python codes/ch01_fundamentals/neural_network.py

# 第二章：Attention 示例
python codes/ch02_attention/attention.py

# 第四章：Transformer 示例
python codes/ch04_transformer/transformer.py
```

### 在线文档

```bash
# 本地构建文档
mkdocs serve

# 访问 http://localhost:8000
```

## 项目结构

```
hello-transformer/
├── README.md                 # 项目说明
├── requirements.txt          # Python 依赖
├── mkdocs.yml               # 文档配置
├── docs/                    # 文档目录
│   ├── ch01_fundamentals/   # 第一章
│   ├── ch02_attention/      # 第二章
│   ├── ch03_seq2seq/        # 第三章
│   ├── ch04_transformer/    # 第四章
│   ├── ch05_self_attention/ # 第五章
│   └── ch06_multihead_attention/  # 第六章
├── codes/                   # 代码示例
│   ├── ch01_fundamentals/
│   ├── ch02_attention/
│   ├── ch03_seq2seq/
│   ├── ch04_transformer/
│   ├── ch05_self_attention/
│   └── ch06_multihead_attention/
└── images/                  # 图片资源
```

## 技术栈

- **Python 3.8+**
- **PyTorch 2.0+**
- **NumPy**
- **Matplotlib/Seaborn**（可视化）
- **MkDocs**（文档构建）

## 贡献

欢迎参与本项目：

- 🐛 报告问题
- 📝 修正内容
- 💡 提出建议
- 🔧 贡献代码

## License

CC BY-NC-SA 4.0

---

**开始学习**：[第一章：深度学习基础 →](ch01_fundamentals/README.md)
