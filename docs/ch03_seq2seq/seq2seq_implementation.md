# 3.2 Seq2Seq 实现

> 完整的 Seq2Seq 训练和推理实现

## 数据预处理

### 构建词汇表

```python
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import re

class Vocabulary:
    """词汇表类"""
    
    def __init__(self, freq_threshold=1):
        self.freq_threshold = freq_threshold
        self.word2idx = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.idx2word = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
    
    def build_vocabulary(self, sentences):
        """从句子构建词汇表"""
        word_freq = Counter()
        
        for sentence in sentences:
            words = self.tokenize(sentence)
            word_freq.update(words)
        
        idx = len(self.word2idx)
        for word, freq in word_freq.items():
            if freq >= self.freq_threshold:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1
    
    def tokenize(self, sentence):
        """简单分词（可按需替换为更复杂的分词器）"""
        sentence = sentence.lower().strip()
        sentence = re.sub(r'[^\w\s]', '', sentence)
        return sentence.split()
    
    def numericalize(self, sentence):
        """将句子转换为索引序列"""
        tokens = self.tokenize(sentence)
        return [self.word2idx.get(token, self.word2idx["<UNK>"]) for token in tokens]
    
    def denumericalize(self, indices):
        """将索引序列转换为句子"""
        return [self.idx2word.get(idx, "<UNK>") for idx in indices]
    
    def __len__(self):
        return len(self.word2idx)

# 测试
src_sentences = [
    "I love machine learning",
    "Deep learning is amazing",
    "Natural language processing is fun",
    "Transformer models are powerful"
]

src_vocab = Vocabulary(freq_threshold=1)
src_vocab.build_vocabulary(src_sentences)

print(f"Vocabulary size: {len(src_vocab)}")
print(f"Word2idx: {src_vocab.word2idx}")

# 转换句子
sentence = "I love deep learning"
indices = src_vocab.numericalize(sentence)
print(f"\nSentence: {sentence}")
print(f"Indices: {indices}")
print(f"Back to words: {src_vocab.denumericalize(indices)}")
```

### 数据集类

```python
class TranslationDataset(Dataset):
    """翻译数据集"""
    
    def __init__(self, src_sentences, tgt_sentences, src_vocab, tgt_vocab):
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        
        # 转换为索引序列
        self.src_data = [self._add_special_tokens(src_vocab.numericalize(s)) for s in src_sentences]
        self.tgt_data = [self._add_special_tokens(tgt_vocab.numericalize(s)) for s in tgt_sentences]
    
    def _add_special_tokens(self, indices):
        """添加 <SOS> 和 <EOS>"""
        return [self.src_vocab.word2idx["<SOS>"]] + indices + [self.src_vocab.word2idx["<EOS>"]]
    
    def __len__(self):
        return len(self.src_data)
    
    def __getitem__(self, idx):
        return self.src_data[idx], self.tgt_data[idx]

def collate_fn(batch):
    """
    自定义 collate 函数，处理变长序列
    """
    src_batch, tgt_batch = zip(*batch)
    
    # 填充到 batch 内最长序列
    src_lengths = [len(s) for s in src_batch]
    tgt_lengths = [len(t) for t in tgt_batch]
    
    max_src_len = max(src_lengths)
    max_tgt_len = max(tgt_lengths)
    
    # 填充
    src_padded = torch.zeros(len(src_batch), max_src_len, dtype=torch.long)
    tgt_padded = torch.zeros(len(tgt_batch), max_tgt_len, dtype=torch.long)
    
    for i, (src, tgt) in enumerate(batch):
        src_padded[i, :src_lengths[i]] = torch.tensor(src)
        tgt_padded[i, :tgt_lengths[i]] = torch.tensor(tgt)
    
    return src_padded, tgt_padded, src_lengths, tgt_lengths

# 测试
tgt_sentences = [
    "我喜欢机器学习",
    "深度学习很棒",
    "自然语言处理很有趣",
    "Transformer 模型很强大"
]

tgt_vocab = Vocabulary(freq_threshold=1)
tgt_vocab.build_vocabulary(tgt_sentences)

dataset = TranslationDataset(src_sentences, tgt_sentences, src_vocab, tgt_vocab)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)

src_batch, tgt_batch, src_lens, tgt_lens = next(iter(dataloader))

print(f"Src batch shape: {src_batch.shape}")
print(f"Tgt batch shape: {tgt_batch.shape}")
print(f"Src lengths: {src_lens}")
print(f"Tgt lengths: {tgt_lens}")
```

## 改进的 Encoder（支持 Padding）

```python
class EncoderWithPacking(nn.Module):
    """支持序列打包的 Encoder（更高效）"""
    
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers=1, dropout=0.1):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, lengths):
        """
        Args:
            x: (batch_size, seq_len)
            lengths: (batch_size,) - 实际序列长度
        """
        embedded = self.dropout(self.embedding(x))
        
        # 打包序列（跳过 padding）
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, 
            lengths.cpu(), 
            batch_first=True, 
            enforce_sorted=False
        )
        
        # RNN 前向传播
        packed_outputs, (hidden, cell) = self.rnn(packed)
        
        # 解包
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)
        
        return outputs, hidden, cell

# 测试
encoder = EncoderWithPacking(vocab_size=100, embed_size=64, hidden_size=128, num_layers=2)

x = torch.tensor([
    [1, 2, 3, 4, 5, 0, 0],
    [1, 2, 3, 0, 0, 0, 0]
])
lengths = [5, 3]

outputs, hidden, cell = encoder(x, lengths)

print(f"Outputs shape: {outputs.shape}")
print(f"Hidden shape: {hidden.shape}")
```

## 带 Attention 的 Decoder

```python
class AttentionDecoder(nn.Module):
    """带 Attention 的 Decoder"""
    
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers=1, dropout=0.1):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.LSTM(
            input_size=embed_size + hidden_size,  # 输入 = 词嵌入 + 上下文
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention 能量计算
        self.energy = nn.Linear(hidden_size * 2, 1)
        
        # 输出层
        self.fc = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, hidden, cell, encoder_outputs, mask=None):
        """
        Args:
            x: (batch_size,) - 当前输入 token
            hidden: (num_layers, batch_size, hidden_size)
            cell: (num_layers, batch_size, hidden_size)
            encoder_outputs: (batch_size, src_len, hidden_size)
            mask: (batch_size, src_len) - padding mask
        """
        x = x.unsqueeze(1)  # (batch_size, 1)
        
        # 词嵌入
        embedded = self.dropout(self.embedding(x))
        
        # 计算 attention weights
        # 使用最后一个层的 hidden state
        hidden_last = hidden[-1].unsqueeze(1)  # (batch_size, 1, hidden_size)
        
        # 复制 hidden state 到每个 encoder 位置
        batch_size = encoder_outputs.size(0)
        src_len = encoder_outputs.size(1)
        hidden_repeated = hidden_last.repeat(1, src_len, 1)  # (batch, src_len, hidden)
        
        # 计算能量
        energy_input = torch.cat([hidden_repeated, encoder_outputs], dim=2)
        energy = self.energy(energy_input).squeeze(2)  # (batch, src_len)
        
        # 应用 mask
        if mask is not None:
            energy = energy.masked_fill(mask == 0, -1e10)
        
        # Attention weights
        attention = torch.softmax(energy, dim=1)  # (batch, src_len)
        
        # 上下文向量
        context = torch.bmm(attention.unsqueeze(1), encoder_outputs)  # (batch, 1, hidden)
        
        # RNN 输入 = 词嵌入 + 上下文
        rnn_input = torch.cat([embedded, context], dim=2)
        
        # RNN 前向传播
        output, (hidden, cell) = self.rnn(rnn_input, (hidden, cell))
        
        # 预测
        prediction = self.fc(output.squeeze(1))
        
        return prediction, hidden, cell, attention

# 测试
decoder = AttentionDecoder(vocab_size=100, embed_size=64, hidden_size=128, num_layers=2)

x = torch.tensor([1, 1])  # batch_size=2
hidden = torch.randn(2, 2, 128)
cell = torch.randn(2, 2, 128)
encoder_outputs = torch.randn(2, 10, 128)  # src_len=10

prediction, new_hidden, new_cell, attention = decoder(x, hidden, cell, encoder_outputs)

print(f"Prediction shape: {prediction.shape}")
print(f"Attention shape: {attention.shape}")
print(f"Attention weights (first sample): {attention[0]}")
print(f"Attention sum: {attention[0].sum().item():.4f}")
```

## 完整训练循环

```python
class Seq2SeqTrainer:
    """Seq2Seq 训练器"""
    
    def __init__(self, encoder, decoder, device, clip=1.0):
        self.encoder = encoder.to(device)
        self.decoder = decoder.to(device)
        self.device = device
        self.clip = clip
        
        # 优化器
        self.encoder_optimizer = torch.optim.Adam(encoder.parameters(), lr=1e-3)
        self.decoder_optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-3)
        
        # 损失函数（忽略 padding）
        pad_idx = 0
        self.criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    
    def train_epoch(self, dataloader, teacher_forcing_ratio=0.5):
        """训练一个 epoch"""
        self.encoder.train()
        self.decoder.train()
        
        epoch_loss = 0
        
        for src, tgt, src_lens, tgt_lens in dataloader:
            src = src.to(self.device)
            tgt = tgt.to(self.device)
            
            # 清零梯度
            self.encoder_optimizer.zero_grad()
            self.decoder_optimizer.zero_grad()
            
            # 前向传播
            loss = self._train_batch(src, tgt, src_lens, teacher_forcing_ratio)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), self.clip)
            torch.nn.utils.clip_grad_norm_(self.decoder.parameters(), self.clip)
            
            # 更新参数
            self.encoder_optimizer.step()
            self.decoder_optimizer.step()
            
            epoch_loss += loss.item()
        
        return epoch_loss / len(dataloader)
    
    def _train_batch(self, src, tgt, src_lens, teacher_forcing_ratio):
        """训练一个 batch"""
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = self.decoder.fc.out_features
        
        # 编码
        encoder_outputs, hidden, cell = self.encoder(src, src_lens)
        
        # Decoder 输入
        decoder_input = tgt[:, 0]  # <SOS>
        
        # 存储输出
        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size).to(self.device)
        
        # 创建 mask
        mask = (src != 0).float()
        
        for t in range(1, tgt_len):
            # Decoder 前向传播
            output, hidden, cell, attention = self.decoder(
                decoder_input, hidden, cell, encoder_outputs, mask
            )
            
            outputs[:, t] = output
            
            # Teacher forcing
            top1 = output.argmax(1)
            use_tf = torch.rand(1).item() < teacher_forcing_ratio
            decoder_input = tgt[:, t] if use_tf else top1
        
        # 计算损失（忽略 <SOS>）
        output_dim = outputs.shape[-1]
        outputs = outputs[:, 1:].reshape(-1, output_dim)
        tgt = tgt[:, 1:].reshape(-1)
        
        loss = self.criterion(outputs, tgt)
        
        return loss
    
    def save_checkpoint(self, path):
        """保存检查点"""
        torch.save({
            'encoder_state_dict': self.encoder.state_dict(),
            'decoder_state_dict': self.decoder.state_dict(),
            'encoder_optimizer_state_dict': self.encoder_optimizer.state_dict(),
            'decoder_optimizer_state_dict': self.decoder_optimizer.state_dict(),
        }, path)
    
    def load_checkpoint(self, path):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.encoder.load_state_dict(checkpoint['encoder_state_dict'])
        self.decoder.load_state_dict(checkpoint['decoder_state_dict'])
        self.encoder_optimizer.load_state_dict(checkpoint['encoder_optimizer_state_dict'])
        self.decoder_optimizer.load_state_dict(checkpoint['decoder_optimizer_state_dict'])

# 训练示例
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

encoder = EncoderWithPacking(vocab_size=len(src_vocab), embed_size=128, hidden_size=256, num_layers=2)
decoder = AttentionDecoder(vocab_size=len(tgt_vocab), embed_size=128, hidden_size=256, num_layers=2)

trainer = Seq2SeqTrainer(encoder, decoder, device)

# 训练循环
num_epochs = 10
best_loss = float('inf')

for epoch in range(num_epochs):
    # 动态调整 teacher forcing ratio
    tf_ratio = max(0.5, 1.0 - epoch * 0.1)
    
    loss = trainer.train_epoch(dataloader, teacher_forcing_ratio=tf_ratio)
    
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss:.4f}, TF Ratio: {tf_ratio:.2f}")
    
    # 保存最佳模型
    if loss < best_loss:
        best_loss = loss
        trainer.save_checkpoint('best_model.pt')
        print(f"  → Saved best model with loss {best_loss:.4f}")
```

## 推理和评估

```python
@torch.no_grad()
def translate_sentence(sentence, src_vocab, tgt_vocab, encoder, decoder, device, max_len=50):
    """翻译单个句子"""
    encoder.eval()
    decoder.eval()
    
    # 数值化
    src_indices = src_vocab.numericalize(sentence)
    src_indices = [src_vocab.word2idx["<SOS>"]] + src_indices + [src_vocab.word2idx["<EOS>"]]
    
    src_tensor = torch.tensor([src_indices]).to(device)
    src_len = [len(src_indices)]
    
    # 编码
    encoder_outputs, hidden, cell = encoder(src_tensor, src_len)
    
    # Decoder 输入
    decoder_input = torch.tensor([tgt_vocab.word2idx["<SOS>"]]).to(device)
    
    translations = []
    attentions = []
    
    for _ in range(max_len):
        # 创建 mask
        mask = (src_tensor != 0).float()
        
        # Decoder 前向传播
        output, hidden, cell, attention = decoder(
            decoder_input, hidden, cell, encoder_outputs, mask
        )
        
        # 选择最可能的词
        top1 = output.argmax(1).item()
        
        # 保存注意力权重
        attentions.append(attention.cpu().numpy())
        
        # 检查是否结束
        if top1 == tgt_vocab.word2idx["<EOS>"]:
            break
        
        translations.append(top1)
        decoder_input = torch.tensor([top1]).to(device)
    
    # 转换为文本
    translated_words = tgt_vocab.denumericalize(translations)
    
    return translated_words, attentions

# 测试翻译
sentence = "I love machine learning"
translation, attentions = translate_sentence(
    sentence, src_vocab, tgt_vocab, encoder, decoder, device
)

print(f"Source: {sentence}")
print(f"Translation: {' '.join(translation)}")
```

## 注意力可视化

```python
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_attention(sentence, translation, attentions, src_vocab, tgt_vocab):
    """绘制注意力热力图"""
    # 获取源句子 tokens
    src_tokens = src_vocab.tokenize(sentence)
    src_tokens = ['<SOS>'] + src_tokens + ['<EOS>']
    
    # 限制长度
    max_len = min(len(translation), attentions.shape[1])
    translation = translation[:max_len]
    attentions = attentions[:max_len, :len(src_tokens)]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    im = ax.imshow(attentions, cmap='viridis', aspect='auto')
    
    ax.set_xticks(range(len(src_tokens)))
    ax.set_xticklabels(src_tokens, rotation=45, ha='right')
    ax.set_yticks(range(len(translation)))
    ax.set_yticklabels(translation)
    
    ax.set_xlabel("Source")
    ax.set_ylabel("Target")
    ax.set_title("Attention Weights")
    
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    plt.show()

# 可视化
plot_attention(sentence, translation, np.array(attentions), src_vocab, tgt_vocab)
```

## 小结

- 数据预处理需要处理变长序列和 padding
- 序列打包可以提高 RNN 训练效率
- Attention Decoder 可以关注 encoder 的所有输出
- Teacher Forcing 加速训练，推理时自回归生成
- 注意力权重可以可视化，提供可解释性

---

**上一节**：[3.1 Encoder-Decoder 架构 ←](encoder_decoder.md) | **下一章**：[第四章：Transformer 架构 →](../ch04_transformer/README.md)
