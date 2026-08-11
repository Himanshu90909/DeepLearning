"""
GeeksforGeeks Deep Learning Course - Week 14, Day 96
Topic: Architecture and Working of Transformers

Description:
This script covers the core building blocks of Transformer architectures:
1. Scaled Dot-Product Attention
2. Sinusoidal Positional Encoding
3. Multi-Head Attention (MHA)

Key Concepts:
- Scaled Dot-Product Attention: Softmax(Q * K^T / sqrt(d_k)) * V
- Scaling Factor (1/sqrt(d_k)): Prevents large dot products from pushing softmax into regions with extremely small gradients.
- Positional Encoding: Injects sequence order information since self-attention is permutation-invariant.
- Multi-Head Attention: Allows the model to jointly attend to information from different representation subspaces.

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
import torch.nn.functional as F

np.random.seed(42)
torch.manual_seed(42)

# ==========================================
# 1. Scaled Dot-Product Attention (PyTorch & Math)
# ==========================================
print("=== 1. Scaled Dot-Product Attention Step-by-Step ===")

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Computes Scaled Dot-Product Attention:
    Attention(Q, K, V) = Softmax(Q * K^T / sqrt(d_k)) * V
    
    Q, K, V shapes: (batch_size, num_heads, seq_len, d_k)
    """
    d_k = Q.size(-1)
    # Compute similarity scores: Q * K^T / sqrt(d_k)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
        
    attn_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, V)
    return output, attn_weights

# Demo Scaled Dot-Product Attention
batch_size, seq_len, d_k = 2, 5, 8
Q_demo = torch.randn(batch_size, 1, seq_len, d_k)
K_demo = torch.randn(batch_size, 1, seq_len, d_k)
V_demo = torch.randn(batch_size, 1, seq_len, d_k)

out, weights = scaled_dot_product_attention(Q_demo, K_demo, V_demo)
print(f"Q, K, V shape: {Q_demo.shape}")
print(f"Attention Output shape: {out.shape}")
print(f"Attention Weights shape: {weights.shape}")
print(f"Attention Weights sum across keys (should be 1.0): {weights[0, 0, 0].sum().item():.4f}")


# ==========================================
# 2. Sinusoidal Positional Encoding
# ==========================================
print("\n=== 2. Sinusoidal Positional Encoding ===")

class PositionalEncoding(nn.Module):
    """
    PE_(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE_(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    """
    def __init__(self, d_model, max_len=100):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        x = x + self.pe[:, :x.size(1)]
        return x

d_model = 16
pe_layer = PositionalEncoding(d_model=d_model, max_len=20)
dummy_input = torch.zeros(1, 10, d_model)
encoded_input = pe_layer(dummy_input)

print(f"Dummy Input shape: {dummy_input.shape}")
print(f"Positional Encoded shape: {encoded_input.shape}")
print(f"First position encoding vector[:6]: {encoded_input[0, 0, :6].detach().numpy().round(4)}")


# ==========================================
# 3. Custom Multi-Head Attention (PyTorch)
# ==========================================
print("\n=== 3. Custom Multi-Head Attention Module (PyTorch) ===")

class MultiHeadAttentionPyTorch(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttentionPyTorch, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)

        # Linear projections & split into heads
        # Shape: (batch_size, num_heads, seq_len, d_k)
        Q_proj = self.W_q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K_proj = self.W_k(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V_proj = self.W_v(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # Scaled Dot-Product Attention
        attn_out, attn_weights = scaled_dot_product_attention(Q_proj, K_proj, V_proj, mask)

        # Concatenate heads & project
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(attn_out)
        
        return output, attn_weights

mha_pt = MultiHeadAttentionPyTorch(d_model=32, num_heads=4)
x_seq = torch.randn(2, 6, 32)
out_mha, attn_w = mha_pt(x_seq, x_seq, x_seq)

print(f"Multi-Head Attention Input Shape:  {x_seq.shape}")
print(f"Multi-Head Attention Output Shape: {out_mha.shape}")
print(f"Attention Weights Shape:           {attn_w.shape}")


# ==========================================
# 4. Keras MultiHeadAttention Layer
# ==========================================
print("\n=== 4. Keras MultiHeadAttention Layer ===")

mha_keras = keras.layers.MultiHeadAttention(num_heads=4, key_dim=8)
q_k_v = np.random.randn(2, 6, 32).astype(np.float32)

k_out, k_weights = mha_keras(q_k_v, q_k_v, return_attention_scores=True)

print(f"Keras MHA Output Shape: {k_out.shape}")
print(f"Keras MHA Score Shape:  {k_weights.shape}")

print("=== Day 96 Completed Successfully ===")
