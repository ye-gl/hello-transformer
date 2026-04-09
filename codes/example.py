"""
Hello Transformer - 代码示例合集
动画图解、一键运行的 Transformer 教程
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

print("=" * 60)
print("Hello Transformer - 代码示例")
print("=" * 60)

# ============================================================
# 1. 神经网络基础（第一章）
# ============================================================
print("\n【1. 神经网络基础】")

class SimpleNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

model = SimpleNN(10, 64, 2)
x = torch.randn(4, 10)
output = model(x)
print(f"神经网络输出形状：{output.shape}")

# ============================================================
# 2. Self-Attention（第二章、第五章）
# ============================================================
print("\n【2. Self-Attention】")

class SelfAttention(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        Q = self.w_q(x)
        K = self.w_k(x)
        V = self.w_v(x)
        
        scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.size(-1))
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = attention_weights @ V
        return output, attention_weights

d_model = 512
attention = SelfAttention(d_model)
x = torch.randn(2, 20, d_model)
output, weights = attention(x)
print(f"Self-Attention 输出形状：{output.shape}")
print(f"注意力权重形状：{weights.shape}")
print(f"注意力权重和（验证 softmax）: {weights[0, 0, :].sum().item():.4f}")

# ============================================================
# 3. 位置编码（第四章）
# ============================================================
print("\n【3. 位置编码】")

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

pos_encoding = PositionalEncoding(d_model=512)
x = torch.randn(2, 20, 512)
output = pos_encoding(x)
print(f"位置编码输出形状：{output.shape}")

# ============================================================
# 4. Transformer Encoder（第四章）
# ============================================================
print("\n【4. Transformer Encoder】")

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        attn_output, _ = self.self_attn(src, src, src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)
        src = self.norm1(src + self.dropout1(attn_output))
        ffn_output = self.ffn(src)
        src = self.norm2(src + self.dropout2(ffn_output))
        return src

encoder_layer = TransformerEncoderLayer(d_model=512, num_heads=8, d_ff=2048)
x = torch.randn(32, 20, 512)
output = encoder_layer(x)
print(f"Transformer Encoder 输出形状：{output.shape}")

# ============================================================
# 5. 完整 Transformer（第四章）
# ============================================================
print("\n【5. 完整 Transformer】")

class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8, 
                 d_ff=2048, num_layers=6, max_len=5000, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        
        self.encoder_embedding = nn.Embedding(src_vocab_size, d_model)
        self.decoder_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        encoder_layer = TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
        self.encoder = nn.ModuleList([encoder_layer for _ in range(num_layers)])
        
        decoder_layer = nn.TransformerDecoderLayer(d_model, num_heads, d_ff, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        self.output_layer = nn.Linear(d_model, tgt_vocab_size)
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        src_embed = self.positional_encoding(self.encoder_embedding(src) * math.sqrt(self.d_model))
        tgt_embed = self.positional_encoding(self.decoder_embedding(tgt) * math.sqrt(self.d_model))
        
        for layer in self.encoder:
            src_embed = layer(src_embed, src_mask)
        
        decoder_output = self.decoder(tgt_embed, src_embed, tgt_mask=tgt_mask)
        logits = self.output_layer(decoder_output)
        
        return logits

model = Transformer(src_vocab_size=10000, tgt_vocab_size=10000, d_model=512, num_heads=8)
src = torch.randint(0, 10000, (4, 20))
tgt = torch.randint(0, 10000, (4, 25))
output = model(src, tgt)

print(f"完整 Transformer 输出形状：{output.shape}")
print(f"模型参数量：{sum(p.numel() for p in model.parameters()):,}")

# ============================================================
print("\n" + "=" * 60)
print("所有示例运行成功！")
print("=" * 60)
