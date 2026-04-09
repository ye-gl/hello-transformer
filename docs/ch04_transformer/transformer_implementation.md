# 4.3 Transformer 实现

> 完整的 Transformer 训练和推理代码

## 完整训练流程

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
import math
import time

class TransformerTrainer:
    """Transformer 训练器"""
    
    def __init__(self, model, device, clip=1.0):
        self.model = model.to(device)
        self.device = device
        self.clip = clip
        
        # 优化器（使用 Adam 并设置 warmup）
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=1e-4,
            betas=(0.9, 0.98),
            eps=1e-9
        )
        
        # 学习率调度器（带 warmup）
        self.scheduler = WarmupScheduler(self.optimizer, d_model=512, warmup_steps=4000)
        
        # 损失函数
        self.pad_idx = 0
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.pad_idx)
    
    def train_epoch(self, dataloader):
        """训练一个 epoch"""
        self.model.train()
        epoch_loss = 0
        num_batches = 0
        
        for src, tgt, _, _ in dataloader:
            src = src.to(self.device)
            tgt = tgt.to(self.device)
            
            # 清零梯度
            self.optimizer.zero_grad()
            
            # 创建掩码
            src_key_padding_mask = (src == self.pad_idx)
            tgt_key_padding_mask = (tgt == self.pad_idx)
            memory_key_padding_mask = src_key_padding_mask
            
            tgt_len = tgt.size(1)
            tgt_mask = torch.triu(
                torch.ones(tgt_len, tgt_len) * float('-inf'),
                diagonal=1
            ).to(self.device)
            
            # 前向传播
            logits = self.model(
                src, tgt[:, :-1],  # 去掉最后一个 token
                src_key_padding_mask=src_key_padding_mask,
                tgt_key_padding_mask=tgt_key_padding_mask[:, :-1],
                memory_key_padding_mask=memory_key_padding_mask
            )
            
            # 计算损失
            logits = logits.reshape(-1, logits.size(-1))
            tgt_flat = tgt[:, 1:].reshape(-1)  # 去掉 <SOS>
            
            loss = self.criterion(logits, tgt_flat)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
            
            # 更新参数
            self.optimizer.step()
            self.scheduler.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        return epoch_loss / num_batches
    
    @torch.no_grad()
    def evaluate(self, dataloader):
        """评估模型"""
        self.model.eval()
        epoch_loss = 0
        num_batches = 0
        
        for src, tgt, _, _ in dataloader:
            src = src.to(self.device)
            tgt = tgt.to(self.device)
            
            # 创建掩码
            src_key_padding_mask = (src == self.pad_idx)
            tgt_key_padding_mask = (tgt == self.pad_idx)
            memory_key_padding_mask = src_key_padding_mask
            
            tgt_len = tgt.size(1)
            tgt_mask = torch.triu(
                torch.ones(tgt_len, tgt_len) * float('-inf'),
                diagonal=1
            ).to(self.device)
            
            # 前向传播
            logits = self.model(
                src, tgt[:, :-1],
                src_key_padding_mask=src_key_padding_mask,
                tgt_key_padding_mask=tgt_key_padding_mask[:, :-1],
                memory_key_padding_mask=memory_key_padding_mask
            )
            
            # 计算损失
            logits = logits.reshape(-1, logits.size(-1))
            tgt_flat = tgt[:, 1:].reshape(-1)
            
            loss = self.criterion(logits, tgt_flat)
            
            epoch_loss += loss.item()
            num_batches += 1
        
        return epoch_loss / num_batches
    
    def translate(self, sentence, src_vocab, tgt_vocab, max_len=50):
        """翻译单个句子"""
        self.model.eval()
        
        # 数值化
        src_indices = src_vocab.numericalize(sentence)
        src_indices = [src_vocab.word2idx["<SOS>"]] + src_indices + [src_vocab.word2idx["<EOS>"]]
        
        src_tensor = torch.tensor([src_indices]).to(self.device)
        src_key_padding_mask = (src_tensor == self.pad_idx)
        
        # 编码
        with torch.no_grad():
            memory = self.model.encode(src_tensor, src_key_padding_mask=src_key_padding_mask)
        
        # 自回归解码
        translations = [tgt_vocab.word2idx["<SOS>"]]
        
        for _ in range(max_len):
            tgt_tensor = torch.tensor([translations]).to(self.device)
            tgt_key_padding_mask = (tgt_tensor == self.pad_idx)
            
            tgt_len = tgt_tensor.size(1)
            tgt_mask = torch.triu(
                torch.ones(tgt_len, tgt_len) * float('-inf'),
                diagonal=1
            ).to(self.device)
            
            with torch.no_grad():
                decoder_output = self.model.decode(
                    tgt_tensor, memory,
                    tgt_mask=tgt_mask,
                    tgt_key_padding_mask=tgt_key_padding_mask,
                    memory_key_padding_mask=src_key_padding_mask
                )
                
                logits = self.model.output_layer(decoder_output[:, -1, :])
                next_token = logits.argmax(-1).item()
            
            if next_token == tgt_vocab.word2idx["<EOS>"]:
                break
            
            translations.append(next_token)
        
        # 转换为文本
        translated_words = tgt_vocab.denumericalize(translations[1:])  # 去掉 <SOS>
        
        return translated_words
    
    def save_checkpoint(self, path, epoch, loss):
        """保存检查点"""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'loss': loss,
        }, path)
    
    def load_checkpoint(self, path):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        return checkpoint['epoch'], checkpoint['loss']

class WarmupScheduler:
    """带 warmup 的学习率调度器"""
    
    def __init__(self, optimizer, d_model, warmup_steps=4000):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0
    
    def step(self):
        self.step_num += 1
        
        # 计算学习率
        lr = self.d_model ** (-0.5) * min(
            self.step_num ** (-0.5),
            self.step_num * self.warmup_steps ** (-1.5)
        )
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    
    def state_dict(self):
        return {'step_num': self.step_num}
    
    def load_state_dict(self, state_dict):
        self.step_num = state_dict['step_num']

# 训练示例
def train_transformer(model, train_dataloader, val_dataloader, src_vocab, tgt_vocab, 
                      num_epochs=10, device='cuda'):
    """完整的训练流程"""
    
    trainer = TransformerTrainer(model, device)
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # 训练
        train_loss = trainer.train_epoch(train_dataloader)
        
        # 验证
        val_loss = trainer.evaluate(val_dataloader)
        
        elapsed = time.time() - start_time
        
        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Time: {elapsed:.1f}s")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            trainer.save_checkpoint('best_transformer.pt', epoch, val_loss)
            print(f"  → Saved best model!")
        
        # 示例翻译
        if (epoch + 1) % 2 == 0:
            sentence = "I love machine learning"
            translation = trainer.translate(sentence, src_vocab, tgt_vocab)
            print(f"  Example: {sentence} → {' '.join(translation)}")
    
    return trainer

# 创建并训练模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = Transformer(
    src_vocab_size=10000,
    tgt_vocab_size=10000,
    d_model=512,
    num_heads=8,
    d_ff=2048,
    num_layers=6,
    dropout=0.1
)

print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# 训练（需要实际数据）
# trainer = train_transformer(model, train_dataloader, val_dataloader, 
#                            src_vocab, tgt_vocab, num_epochs=10, device=device)
```

## 使用 PyTorch 内置 Transformer

PyTorch 提供了优化的 Transformer 实现：

```python
class PyTorchTransformer(nn.Module):
    """使用 PyTorch 内置 Transformer"""
    
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, nhead=8,
                 num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048,
                 max_len=5000, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        
        # 词嵌入
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        # Transformer
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        
        # 输出层
        self.output_layer = nn.Linear(d_model, tgt_vocab_size)
        
        self._init_parameters()
    
    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None,
                src_key_padding_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None):
        
        # 嵌入 + 位置编码
        src = self.positional_encoding(self.src_embedding(src) * math.sqrt(self.d_model))
        tgt = self.positional_encoding(self.tgt_embedding(tgt) * math.sqrt(self.d_model))
        
        # Transformer
        output = self.transformer(
            src, tgt,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask
        )
        
        return self.output_layer(output)

# 测试
model = PyTorchTransformer(
    src_vocab_size=10000,
    tgt_vocab_size=10000,
    d_model=512,
    nhead=8,
    num_encoder_layers=6,
    num_decoder_layers=6
)

src = torch.randint(0, 10000, (32, 20))
tgt = torch.randint(0, 10000, (32, 25))

output = model(src, tgt)

print(f"PyTorch Transformer output: {output.shape}")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
```

## 推理优化

### 1. 缓存解码（KV Cache）

```python
class TransformerWithCache(nn.Module):
    """支持 KV Cache 的 Transformer（加速推理）"""
    
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, nhead=8,
                 num_layers=6, max_len=5000):
        super().__init__()
        
        self.d_model = d_model
        
        # 简化的实现（实际应该修改 attention 层支持 cache）
        self.embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2048,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        self.output_layer = nn.Linear(d_model, tgt_vocab_size)
    
    def forward(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None, cache=None):
        """
        Args:
            cache: 可选的 KV cache
        """
        tgt = self.embedding(tgt) * math.sqrt(self.d_model)
        tgt = self.positional_encoding(tgt)
        
        output = self.decoder(
            tgt, memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask
        )
        
        return self.output_layer(output)

# KV Cache 可以显著加速自回归生成
# 每次只需要处理新 token，不需要重新计算所有历史
```

### 2. 批量推理

```python
@torch.no_grad()
def batch_translate(model, sentences, src_vocab, tgt_vocab, device, max_len=50):
    """批量翻译"""
    model.eval()
    
    # 编码所有源句子
    src_indices = []
    src_lengths = []
    
    for sent in sentences:
        indices = src_vocab.numericalize(sent)
        indices = [src_vocab.word2idx["<SOS>"]] + indices + [src_vocab.word2idx["<EOS>"]]
        src_indices.append(indices)
        src_lengths.append(len(indices))
    
    # 填充
    max_src_len = max(src_lengths)
    src_tensor = torch.zeros(len(sentences), max_src_len, dtype=torch.long)
    
    for i, indices in enumerate(src_indices):
        src_tensor[i, :len(indices)] = torch.tensor(indices)
    
    src_tensor = src_tensor.to(device)
    src_key_padding_mask = (src_tensor == 0)
    
    # 编码
    memory = model.encode(src_tensor, src_key_padding_mask=src_key_padding_mask)
    
    # 自回归解码
    translations = [[tgt_vocab.word2idx["<SOS>"]] for _ in sentences]
    finished = [False] * len(sentences)
    
    for _ in range(max_len):
        tgt_tensor = torch.zeros(len(sentences), max(len(t) for t in translations), 
                                 dtype=torch.long).to(device)
        
        for i, trans in enumerate(translations):
            tgt_tensor[i, :len(trans)] = torch.tensor(trans)
        
        tgt_key_padding_mask = (tgt_tensor == 0)
        tgt_len = tgt_tensor.size(1)
        tgt_mask = torch.triu(
            torch.ones(tgt_len, tgt_len) * float('-inf'),
            diagonal=1
        ).to(device)
        
        decoder_output = model.decode(
            tgt_tensor, memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask
        )
        
        # 获取最后一个位置的输出
        logits = model.output_layer(decoder_output[:, -1, :])
        next_tokens = logits.argmax(-1).tolist()
        
        # 更新翻译
        for i, next_token in enumerate(next_tokens):
            if not finished[i]:
                if next_token == tgt_vocab.word2idx["<EOS>"]:
                    finished[i] = True
                else:
                    translations[i].append(next_token)
        
        if all(finished):
            break
    
    # 转换为文本
    results = []
    for trans in translations:
        words = tgt_vocab.denumericalize(trans[1:])
        results.append(' '.join(words))
    
    return results

# 测试
sentences = [
    "I love machine learning",
    "Deep learning is amazing",
    "Transformer models are powerful"
]

translations = batch_translate(model, sentences, src_vocab, tgt_vocab, device)

for src, tgt in zip(sentences, translations):
    print(f"Source: {src}")
    print(f"Translation: {tgt}\n")
```

## 性能分析

```python
import time

def benchmark_model(model, src, tgt, device, num_runs=10):
    """基准测试模型性能"""
    model.to(device)
    model.eval()
    
    src = src.to(device)
    tgt = tgt.to(device)
    
    # 创建掩码
    src_key_padding_mask = (src == 0)
    tgt_key_padding_mask = (tgt == 0)
    memory_key_padding_mask = src_key_padding_mask
    
    tgt_len = tgt.size(1)
    tgt_mask = torch.triu(
        torch.ones(tgt_len, tgt_len) * float('-inf'),
        diagonal=1
    ).to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            _ = model(src, tgt, src_key_padding_mask=src_key_padding_mask,
                     tgt_key_padding_mask=tgt_key_padding_mask[:, :-1],
                     memory_key_padding_mask=memory_key_padding_mask)
    
    # 测试前向传播
    torch.cuda.synchronize()
    start = time.time()
    
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(src, tgt, src_key_padding_mask=src_key_padding_mask,
                     tgt_key_padding_mask=tgt_key_padding_mask[:, :-1],
                     memory_key_padding_mask=memory_key_padding_mask)
    
    torch.cuda.synchronize()
    forward_time = (time.time() - start) / num_runs
    
    # 测试推理
    torch.cuda.synchronize()
    start = time.time()
    
    with torch.no_grad():
        for _ in range(num_runs):
            memory = model.encode(src, src_key_padding_mask=src_key_padding_mask)
            for i in range(20):  # 生成 20 个 token
                tgt_partial = tgt[:, :i+1]
                tgt_mask_partial = torch.triu(
                    torch.ones(i+1, i+1) * float('-inf'),
                    diagonal=1
                ).to(device)
                _ = model.decode(tgt_partial, memory, tgt_mask=tgt_mask_partial)
    
    torch.cuda.synchronize()
    inference_time = (time.time() - start) / num_runs
    
    print(f"Forward pass: {forward_time*1000:.2f} ms")
    print(f"Inference (20 tokens): {inference_time*1000:.2f} ms")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Memory: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")

# 运行基准测试
src = torch.randint(0, 10000, (32, 50))
tgt = torch.randint(0, 10000, (32, 50))

benchmark_model(model, src, tgt, device)
```

## 小结

- 完整的 Transformer 训练需要处理掩码、梯度裁剪、学习率调度
- Warmup 学习率策略对 Transformer 训练很重要
- PyTorch 提供了内置的 Transformer 实现
- KV Cache 可以加速自回归推理
- 批量推理提高效率
- 性能分析帮助优化模型

---

**上一节**：[4.2 位置编码 ←](positional_encoding.md) | **下一章**：[第五章：Self-Attention 详解 →](../ch05_self_attention/README.md)
