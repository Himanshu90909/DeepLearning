"""
GeeksforGeeks Deep Learning Course - Week 14, Day 97
Topic: Transformer Encoder & Decoder Architecture

Description:
This script builds complete Transformer Encoder and Decoder blocks. It details residual 
connections, Layer Normalization, Position-wise Feed-Forward Networks (FFN), and causal 
masking for autoregressive decoding.

Key Concepts:
- Transformer Encoder Block: Multi-Head Self-Attention + Residual Add & LayerNorm + FFN + Residual Add & LayerNorm.
- Causal Mask (Look-Ahead Mask): Upper-triangular mask of -inf ensuring token t only attends to tokens <= t.
- Transformer Decoder Block: Masked Self-Attention + Encoder-Decoder Cross-Attention + FFN.
- Position-Wise FFN: Two linear transformations with ReLU/GELU activation in between: FFN(x) = max(0, xW_1 + b_1)W_2 + b_2.

Frameworks: PyTorch and Keras
"""

import os
os.environ["KERAS_BACKEND"] = "torch"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import math
import numpy as np
import keras
import torch
import torch.nn as nn
import torch.optim as optim

np.random.seed(42)
torch.manual_seed(42)

# ==========================================
# 1. Custom Transformer Encoder Layer (PyTorch)
# ==========================================
print("=== 1. Building Custom Transformer Encoder Block ===")

class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionWiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(self.relu(self.fc1(x))))

class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(TransformerEncoderBlock, self).__init__()
        self.mha = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = PositionWiseFeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 1. Self-Attention with Residual & LayerNorm
        attn_out, _ = self.mha(x, x, x, attn_mask=mask)
        x1 = self.norm1(x + self.dropout(attn_out))

        # 2. Feed-Forward Network with Residual & LayerNorm
        ffn_out = self.ffn(x1)
        x2 = self.norm2(x1 + self.dropout(ffn_out))
        return x2

encoder_block = TransformerEncoderBlock(d_model=32, num_heads=4, d_ff=64)
sample_tensor = torch.randn(2, 8, 32)
enc_output = encoder_block(sample_tensor)

print(f"Input Shape to Encoder Block:  {sample_tensor.shape}")
print(f"Output Shape from Encoder Block: {enc_output.shape}")


# ==========================================
# 2. Causal Mask & Transformer Decoder Block
# ==========================================
print("\n=== 2. Causal Masking & Transformer Decoder Block ===")

def create_causal_mask(seq_len):
    """Generates upper-triangular mask with -inf for future sequence positions."""
    mask = torch.triu(torch.full((seq_len, seq_len), float('-inf')), diagonal=1)
    return mask

seq_len = 5
causal_mask = create_causal_mask(seq_len)
print(f"Causal Look-Ahead Mask ({seq_len}x{seq_len}):\n", causal_mask)

class TransformerDecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(TransformerDecoderBlock, self).__init__()
        self.self_mha = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.cross_mha = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = PositionWiseFeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, causal_mask=None):
        # 1. Masked Self-Attention
        self_attn_out, _ = self.self_mha(x, x, x, attn_mask=causal_mask)
        x1 = self.norm1(x + self.dropout(self_attn_out))

        # 2. Cross-Attention (Decoder attends to Encoder Memory)
        cross_attn_out, _ = self.cross_mha(query=x1, key=memory, value=memory)
        x2 = self.norm2(x1 + self.dropout(cross_attn_out))

        # 3. Feed-Forward
        ffn_out = self.ffn(x2)
        x3 = self.norm3(x2 + self.dropout(ffn_out))
        return x3

decoder_block = TransformerDecoderBlock(d_model=32, num_heads=4, d_ff=64)
target_tensor = torch.randn(2, 5, 32)
c_mask = create_causal_mask(5)
dec_output = decoder_block(target_tensor, memory=enc_output, causal_mask=c_mask)

print(f"Target Shape to Decoder Block: {target_tensor.shape}")
print(f"Output Shape from Decoder Block: {dec_output.shape}")


# ==========================================
# 3. Complete PyTorch Transformer Classifier
# ==========================================
print("\n=== 3. End-to-End PyTorch Transformer Model Training ===")

class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, d_model=32, num_heads=4, d_ff=64, num_classes=2):
        super(TransformerClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, 100, d_model) * 0.1)
        self.encoder_block = TransformerEncoderBlock(d_model, num_heads, d_ff)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        seq_len = x.size(1)
        emb = self.embedding(x) + self.pos_encoder[:, :seq_len, :]
        enc = self.encoder_block(emb)
        # Mean pooling across sequence length
        pooled = enc.mean(dim=1)
        out = self.fc(pooled)
        return out

vocab_size = 50
X_synth = torch.randint(1, vocab_size, (100, 10))
y_synth = torch.randint(0, 2, (100,))

model = TransformerClassifier(vocab_size=vocab_size)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.005)

model.train()
for epoch in range(1, 11):
    optimizer.zero_grad()
    logits = model(X_synth)
    loss = criterion(logits, y_synth)
    loss.backward()
    optimizer.step()
    if epoch % 5 == 0:
        print(f"Epoch {epoch:02d}/10 - Transformer Classification Loss: {loss.item():.4f}")


# ==========================================
# 4. Keras Transformer Encoder Layer
# ==========================================
print("\n=== 4. Keras Transformer Encoder Implementation ===")

def create_keras_transformer_encoder(vocab_size, max_len, d_model, num_heads, d_ff):
    inputs = keras.layers.Input(shape=(max_len,))
    embedding_layer = keras.layers.Embedding(input_dim=vocab_size, output_dim=d_model)(inputs)
    
    # Self Attention
    attn_output = keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model)(
        embedding_layer, embedding_layer
    )
    x1 = keras.layers.LayerNormalization(epsilon=1e-6)(embedding_layer + attn_output)
    
    # Feed Forward Network
    ffn = keras.Sequential([
        keras.layers.Dense(d_ff, activation="relu"),
        keras.layers.Dense(d_model),
    ])
    ffn_output = ffn(x1)
    x2 = keras.layers.LayerNormalization(epsilon=1e-6)(x1 + ffn_output)
    
    # Pooling & Output
    pooled = keras.layers.GlobalAveragePooling1D()(x2)
    outputs = keras.layers.Dense(1, activation="sigmoid")(pooled)
    
    return keras.Model(inputs=inputs, outputs=outputs)

keras_trans = create_keras_transformer_encoder(vocab_size=50, max_len=10, d_model=32, num_heads=4, d_ff=64)
keras_trans.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

X_np = X_synth.numpy()
y_np = y_synth.numpy().astype(np.float32)

k_hist = keras_trans.fit(X_np, y_np, epochs=5, batch_size=16, verbose=0)
print(f"Keras Transformer Encoder Final Loss: {k_hist.history['loss'][-1]:.4f}")

print("=== Day 97 Completed Successfully ===")
