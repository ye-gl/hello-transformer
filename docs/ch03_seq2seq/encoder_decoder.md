# 3.1 Encoder-Decoder 架构

> 理解 Encoder-Decoder 的核心概念

## 什么是 Encoder-Decoder？

Encoder-Decoder 是一种处理序列到序列任务的通用架构：

```
输入序列                输出序列
   │                      ▲
   ▼                      │
┌─────────┐         ┌─────────┐
│ Encoder │ ──C──→  │ Decoder │
└─────────┘         └─────────┘
```

- **Encoder**：将变长输入编码为固定长度的上下文向量 C
- **Decoder**：从上下文向量 C 解码生成输出序列

## Encoder

Encoder 通常使用 RNN（如 LSTM、GRU）处理输入序列：

### RNN Encoder

```python
import torch
import torch.nn as nn

class RNNEncoder(nn.Module):
    """基于 RNN 的 Encoder"""
    
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers=1, dropout=0.1):
        super().__init__()
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embed_size)
        
        # RNN 层（LSTM）
        self.rnn = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, lengths=None):
        """
        Args:
            x: (batch_size, seq_len) - 输入序列
            lengths: (batch_size,) - 每个序列的实际长度
        
        Returns:
            outputs: (batch_size, seq_len, hidden_size) - 所有时间步的输出
            hidden: (num_layers, batch_size, hidden_size) - 最终隐藏状态
            cell: (num_layers, batch_size, hidden_size) - 最终细胞状态（LSTM）
        """
        # 词嵌入
        embedded = self.dropout(self.embedding(x))  # (batch, seq_len, embed_size)
        
        # RNN 前向传播
        outputs, (hidden, cell) = self.rnn(embedded)
        
        return outputs, hidden, cell

# 测试
vocab_size = 10000
encoder = RNNEncoder(vocab_size, embed_size=128, hidden_size=256, num_layers=2)

# 模拟输入
x = torch.randint(0, vocab_size, (32, 20))  # batch_size=32, seq_len=20
outputs, hidden, cell = encoder(x)

print(f"Input: {x.shape}")
print(f"Outputs: {outputs.shape}")
print(f"Hidden: {hidden.shape}")
print(f"Cell: {cell.shape}")
```

### Encoder 的上下文向量

Encoder 的最终隐藏状态作为**上下文向量**，包含整个输入序列的信息：

```python
# 上下文向量是 encoder 的最后一个隐藏状态
context = hidden[-1]  # (batch_size, hidden_size)

print(f"Context vector shape: {context.shape}")
print(f"This vector encodes the entire input sequence!")
```

## Decoder

Decoder 也是 RNN，它从上下文向量开始生成输出序列：

### RNN Decoder

```python
class RNNDecoder(nn.Module):
    """基于 RNN 的 Decoder"""
    
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers=1, dropout=0.1):
        super().__init__()
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embed_size)
        
        # RNN 层（LSTM）
        self.rnn = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 输出层
        self.fc = nn.Linear(hidden_size, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, hidden, cell):
        """
        Args:
            x: (batch_size, 1) - 当前时间步的输入（上一个生成的词）
            hidden: (num_layers, batch_size, hidden_size) - 上一个隐藏状态
            cell: (num_layers, batch_size, hidden_size) - 上一个细胞状态
        
        Returns:
            output: (batch_size, vocab_size) - 词汇表上的概率分布
            hidden: 新的隐藏状态
            cell: 新的细胞状态
        """
        # 词嵌入
        x = x.unsqueeze(1)  # (batch_size, 1)
        embedded = self.dropout(self.embedding(x))
        
        # RNN 前向传播
        output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
        
        # 输出层
        prediction = self.fc(output.squeeze(1))  # (batch_size, vocab_size)
        
        return prediction, hidden, cell

# 测试
decoder = RNNDecoder(vocab_size, embed_size=128, hidden_size=256, num_layers=2)

# 模拟输入（从 encoder 获取的初始状态）
x = torch.randint(0, vocab_size, (32,))  # 起始 token
hidden = torch.randn(2, 32, 256)
cell = torch.randn(2, 32, 256)

output, new_hidden, new_cell = decoder(x, hidden, cell)

print(f"Input token: {x.shape}")
print(f"Output logits: {output.shape}")
print(f"New hidden: {new_hidden.shape}")
```

## 训练过程：Teacher Forcing

训练时使用**真实标签**作为下一步输入，而不是模型预测：

```python
def train_encoder_decoder(encoder, decoder, source, target, teacher_forcing_ratio=0.5):
    """
    训练一个时间步
    
    Args:
        source: (batch_size, src_len) - 源序列
        target: (batch_size, tgt_len) - 目标序列
        teacher_forcing_ratio: 使用 teacher forcing 的概率
    """
    batch_size = source.size(0)
    target_len = target.size(1)
    vocab_size = decoder.fc.out_features
    
    # 存储输出
    outputs = torch.zeros(batch_size, target_len, vocab_size)
    
    # 编码源序列
    _, hidden, cell = encoder(source)
    
    # Decoder 的第一个输入是 <sos> token
    decoder_input = target[:, 0]  # <sos>
    
    for t in range(1, target_len):
        # Decoder 前向传播
        output, hidden, cell = decoder(decoder_input, hidden, cell)
        outputs[:, t] = output
        
        # Teacher forcing：使用真实标签或预测作为下一步输入
        top1 = output.argmax(1)
        
        # 以 teacher_forcing_ratio 的概率使用真实标签
        use_teacher_forcing = torch.rand(1).item() < teacher_forcing_ratio
        
        if use_teacher_forcing:
            decoder_input = target[:, t]
        else:
            decoder_input = top1
    
    return outputs

# 测试
source = torch.randint(0, vocab_size, (32, 20))
target = torch.randint(0, vocab_size, (32, 25))

outputs = train_encoder_decoder(encoder, decoder, source, target, teacher_forcing_ratio=0.5)
print(f"Training outputs: {outputs.shape}")
```

## 推理过程：自回归生成

推理时没有真实标签，模型必须使用**自己的预测**作为下一步输入：

```python
@torch.no_grad()
def translate(encoder, decoder, source, max_len=50, sos_idx=1, eos_idx=2):
    """
    翻译单个句子
    
    Args:
        source: (1, src_len) - 源序列
        max_len: 最大生成长度
        sos_idx: 起始 token 索引
        eos_idx: 结束 token 索引
    """
    encoder.eval()
    decoder.eval()
    
    # 编码源序列
    _, hidden, cell = encoder(source)
    
    # 初始输入
    decoder_input = torch.tensor([sos_idx])
    translations = []
    
    for _ in range(max_len):
        # Decoder 前向传播
        output, hidden, cell = decoder(decoder_input, hidden, cell)
        
        # 选择最可能的词
        top1 = output.argmax(1).item()
        
        # 如果是结束 token，停止生成
        if top1 == eos_idx:
            break
        
        translations.append(top1)
        decoder_input = torch.tensor([top1])
    
    return translations

# 测试
source_sentence = torch.randint(0, vocab_size, (1, 15))
translation = translate(encoder, decoder, source_sentence)
print(f"Generated translation: {translation}")
```

## 完整 Seq2Seq 模型

```python
class Seq2Seq(nn.Module):
    """完整的 Seq2Seq 模型"""
    
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
    
    def forward(self, source, target, teacher_forcing_ratio=0.5):
        """
        Args:
            source: (batch_size, src_len)
            target: (batch_size, tgt_len)
        """
        return train_encoder_decoder(
            self.encoder, 
            self.decoder, 
            source, 
            target, 
            teacher_forcing_ratio
        )
    
    @torch.no_grad()
    def translate(self, source, max_len=50, sos_idx=1, eos_idx=2):
        return translate(self.encoder, self.decoder, source, max_len, sos_idx, eos_idx)

# 创建完整模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

encoder = RNNEncoder(vocab_size=10000, embed_size=128, hidden_size=256, num_layers=2)
decoder = RNNDecoder(vocab_size=10000, embed_size=128, hidden_size=256, num_layers=2)

model = Seq2Seq(encoder, decoder, device)
print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
```

## Encoder-Decoder 的问题

### 信息瓶颈

上下文向量 C 是**固定长度**的，可能无法捕获长序列的所有信息：

```
短序列：[词1, 词2, 词3] → Encoder → [C] → Decoder → 输出 ✓
长序列：[词1, 词2, ..., 词100] → Encoder → [C] → Decoder → 输出 ✗（信息丢失）
```

### 解决方案：Attention

引入 Attention 机制，让 Decoder 可以关注 Encoder 的**所有隐藏状态**，而不仅仅是最后一个：

```
Encoder outputs: [h1, h2, h3, ..., hT]
                      ↓
Decoder 在每一步关注不同的 encoder 输出
                      ↓
            动态上下文向量 C_t
```

这将在下一章详细讲解！

## 小结

- Encoder 将输入序列编码为上下文向量
- Decoder 从上下文向量解码生成输出序列
- Teacher Forcing 加速训练收敛
- 推理时模型自回归生成
- 固定长度的上下文向量是信息瓶颈
- Attention 机制可以解决这个问题

---

**上一节**：[第三章概述 ←](README.md) | **下一节**：[3.2 Seq2Seq 实现 →](seq2seq_implementation.md)
