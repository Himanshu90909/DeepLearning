"""
GeeksforGeeks Deep Learning Course - Week 14, Day 98
Topic: Sequence-to-Sequence (seq2seq) Models with Attention

Description:
This script implements a Sequence-to-Sequence (seq2seq) Encoder-Decoder model with 
Bahdanau (Additive) Attention mechanism. It demonstrates sequence translation / reversal,
Teacher Forcing training strategy, and autoregressive inference decoding.

Key Concepts:
- Seq2Seq Architecture: Encoder compresses variable-length input sequence into hidden representations; Decoder generates target sequence step-by-step.
- Bahdanau Attention: Dynamically aligns decoder hidden state s_{t-1} with encoder states h_1..h_N using score = v_a^T * tanh(W_a * s_{t-1} + U_a * h_i).
- Context Vector (c_t): Weighted sum of encoder hidden states c_t = sum(alpha_{t,i} * h_i).
- Teacher Forcing: Feeding the true target token as input to the decoder at step t during training to stabilize convergence.

Frameworks: PyTorch and Keras
"""

import os
os.environ["KERAS_BACKEND"] = "torch"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import random
import numpy as np
import keras
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

np.random.seed(42)
torch.manual_seed(42)
random.seed(42)

# ==========================================
# 1. Synthetic Translation / Sequence Task
# ==========================================
print("=== 1. Creating Synthetic Sequence Reversal Task ===")

# Task: Given input sequence [a, b, c, d], generate reversed sequence [d, c, b, a]
vocab = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "A": 3, "B": 4, "C": 5, "D": 6, "E": 7}
idx_to_vocab = {v: k for k, v in vocab.items()}
vocab_size = len(vocab)

def generate_sample():
    seq_len = random.randint(3, 5)
    tokens = [random.choice([3, 4, 5, 6, 7]) for _ in range(seq_len)]
    target_tokens = tokens[::-1]
    
    enc_input = tokens + [0] * (5 - len(tokens))
    dec_input = [vocab["<SOS>"]] + target_tokens + [0] * (5 - len(target_tokens))
    dec_target = target_tokens + [vocab["<EOS>"]] + [0] * (5 - len(target_tokens))
    
    return enc_input, dec_input, dec_target

X_enc, X_dec, Y_target = [], [], []
for _ in range(200):
    e_in, d_in, d_tgt = generate_sample()
    X_enc.append(e_in)
    X_dec.append(d_in)
    Y_target.append(d_tgt)

X_enc_t = torch.tensor(X_enc, dtype=torch.long)
X_dec_t = torch.tensor(X_dec, dtype=torch.long)
Y_target_t = torch.tensor(Y_target, dtype=torch.long)

print(f"Sample Input Tokens:  {[idx_to_vocab[i] for i in X_enc[0] if i != 0]}")
print(f"Sample Target Tokens: {[idx_to_vocab[i] for i in Y_target[0] if i != 0]}")


# ==========================================
# 2. PyTorch Encoder, Attention & Decoder Modules
# ==========================================
print("\n=== 2. Building PyTorch Seq2Seq with Bahdanau Attention ===")

class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super(Encoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)

    def forward(self, x):
        embedded = self.embedding(x)
        outputs, hidden = self.gru(embedded)
        return outputs, hidden

class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(BahdanauAttention, self).__init__()
        self.W_a = nn.Linear(hidden_dim, hidden_dim)
        self.U_a = nn.Linear(hidden_dim, hidden_dim)
        self.v_a = nn.Linear(hidden_dim, 1)

    def forward(self, hidden, encoder_outputs):
        # hidden: (1, batch_size, hidden_dim) -> (batch_size, 1, hidden_dim)
        hidden_proj = self.W_a(hidden.permute(1, 0, 2))
        encoder_proj = self.U_a(encoder_outputs)
        
        # Energy: tanh(W_a * hidden + U_a * encoder_outputs)
        energy = torch.tanh(hidden_proj + encoder_proj)
        scores = self.v_a(energy).squeeze(-1) # (batch_size, seq_len)
        
        attn_weights = F.softmax(scores, dim=-1).unsqueeze(1) # (batch_size, 1, seq_len)
        context = torch.bmm(attn_weights, encoder_outputs)    # (batch_size, 1, hidden_dim)
        return context, attn_weights

class AttentionDecoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super(AttentionDecoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention = BahdanauAttention(hidden_dim)
        self.gru = nn.GRU(embed_dim + hidden_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden, encoder_outputs):
        # x shape: (batch_size, 1)
        embedded = self.embedding(x) # (batch_size, 1, embed_dim)
        context, attn_weights = self.attention(hidden, encoder_outputs)
        
        gru_input = torch.cat((embedded, context), dim=-1)
        output, hidden = self.gru(gru_input, hidden)
        logits = self.fc(output.squeeze(1))
        return logits, hidden, attn_weights

# ==========================================
# 3. Seq2Seq Training with Teacher Forcing
# ==========================================
print("\n=== 3. Training Seq2Seq Model with Teacher Forcing ===")

embed_dim, hidden_dim = 16, 32
encoder = Encoder(vocab_size, embed_dim, hidden_dim)
decoder = AttentionDecoder(vocab_size, embed_dim, hidden_dim)

params = list(encoder.parameters()) + list(decoder.parameters())
optimizer = optim.Adam(params, lr=0.01)
criterion = nn.CrossEntropyLoss(ignore_index=0)

teacher_forcing_ratio = 0.5

for epoch in range(1, 21):
    encoder.train()
    decoder.train()
    optimizer.zero_grad()
    
    batch_size = X_enc_t.size(0)
    encoder_outputs, hidden = encoder(X_enc_t)
    
    loss = 0.0
    # First decoder input is <SOS>
    decoder_input = X_dec_t[:, 0].unsqueeze(1)
    
    for t in range(X_dec_t.size(1)):
        logits, hidden, _ = decoder(decoder_input, hidden, encoder_outputs)
        target = Y_target_t[:, t]
        loss += criterion(logits, target)
        
        # Teacher forcing: decision to feed ground truth vs predicted token
        use_tf = random.random() < teacher_forcing_ratio
        if use_tf and t + 1 < X_dec_t.size(1):
            decoder_input = X_dec_t[:, t + 1].unsqueeze(1)
        else:
            top1 = logits.argmax(1).unsqueeze(1)
            decoder_input = top1
            
    loss.backward()
    optimizer.step()
    
    if epoch % 5 == 0:
        print(f"Epoch {epoch:02d}/20 - Seq2Seq Loss: {loss.item() / X_dec_t.size(1):.4f}")


# ==========================================
# 4. Evaluation & Prediction Walkthrough
# ==========================================
print("\n=== 4. Testing Seq2Seq Model Inference ===")

encoder.eval()
decoder.eval()

with torch.no_grad():
    sample_enc = X_enc_t[0:1]
    enc_out, hidden = encoder(sample_enc)
    dec_in = torch.tensor([[vocab["<SOS>"]]], dtype=torch.long)
    
    pred_tokens = []
    for _ in range(6):
        logits, hidden, _ = decoder(dec_in, hidden, enc_out)
        next_tok = logits.argmax(1).item()
        if next_tok == vocab["<EOS>"] or next_tok == 0:
            break
        pred_tokens.append(next_tok)
        dec_in = torch.tensor([[next_tok]], dtype=torch.long)

input_str = [idx_to_vocab[i] for i in X_enc[0] if i != 0]
target_str = [idx_to_vocab[i] for i in Y_target[0] if i != 0 and i != vocab["<EOS>"]]
pred_str = [idx_to_vocab[i] for i in pred_tokens]

print(f"Input Sequence:    {' '.join(input_str)}")
print(f"Expected Target:   {' '.join(target_str)}")
print(f"Predicted Output:  {' '.join(pred_str)}")

print("=== Day 98 Completed Successfully ===")
