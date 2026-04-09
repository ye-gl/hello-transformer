# 附录

## 环境配置

### Python 环境

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 验证安装

```python
import torch
import numpy as np
import matplotlib.pyplot as plt

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"NumPy: {np.__version__}")
```

## 常用资源

### 论文

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Transformer 原始论文
- [BERT](https://arxiv.org/abs/1810.04805) - Pre-training of Deep Bidirectional Transformers
- [GPT](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) - Improving Language Understanding by Generative Pre-Training

### 博客

- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/) - Jay Alammar
- [Attention? Attention!](https://lilianweng.github.io/posts/2018-06-24-attention/) - Lilian Weng

### 代码库

- [fairseq](https://github.com/facebookresearch/fairseq) - Facebook AI Research Sequence-to-Sequence Toolkit
- [Hugging Face Transformers](https://github.com/huggingface/transformers) - State-of-the-art Machine Learning for PyTorch and TensorFlow

## 贡献指南

### 内容修正

发现错误请：
1. 提交 Issue 描述问题
2. 或直接提交 Pull Request

### 代码规范

- 遵循 PEP 8
- 添加类型注解
- 包含文档字符串
- 提供测试用例

## 常见问题

### Q: 需要 GPU 吗？

A: 学习基础概念不需要 GPU，但训练大型模型建议使用 GPU。

### Q: 数学基础要求？

A: 基础线性代数和微积分知识即可，教程会解释必要的数学概念。

### Q: 学完后能做什么？

A: 理解 Transformer 原理，可以进一步学习 BERT、GPT 等预训练模型，或从事 NLP 相关工作。
