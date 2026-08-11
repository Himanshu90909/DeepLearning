"""
GeeksforGeeks Deep Learning Course - Week 14, Day 94
Topic: Bidirectional LSTM (BiLSTM) & Text Generation

Description:
This script covers Bidirectional Long Short-Term Memory networks (BiLSTM) and 
autoregressive sequence generation. BiLSTM processes inputs from left-to-right 
and right-to-left to capture full contextual representations. The script also 
implements character-level text generation with temperature-scaled softmax sampling.

Key Concepts:
- Bidirectional LSTM: Combines forward hidden state h_forward and backward hidden state h_backward.
- Sequence Modeling: Learning conditional distributions P(x_t | x_1, ..., x_{t-1}).
- Temperature Sampling: Softmax logit scaling z / T to control randomness vs determinism.
- Text Generation Loop: Autoregressively feeding generated tokens back as input.

Frameworks: PyTorch and Keras
"""

import os
os.environ["KERAS_BACKEND"] = "torch"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import keras
import torch
import torch.nn as nn
import torch.optim as optim

np.random.seed(42)
torch.manual_seed(42)

# ==========================================
# 1. Bidirectional LSTM (BiLSTM) Classification
# ==========================================
print("=== 1. Bidirectional LSTM (BiLSTM) Architecture Demonstration ===")

# Create synthetic sequence classification dataset
# Signal: Sequence where pattern in the middle or end determines target class
seq_len = 12
feature_dim = 8
n_samples = 200

X_bilstm = np.random.randn(n_samples, seq_len, feature_dim).astype(np.float32)
# Label depends on sum of first two and last two steps (requiring both forward and backward context)
y_bilstm = ((X_bilstm[:, 0, 0] + X_bilstm[:, -1, 0]) > 0).astype(np.float32).reshape(-1, 1)

print(f"BiLSTM Input Shape: {X_bilstm.shape}")

# Keras BiLSTM
keras_bilstm = keras.Sequential([
    keras.layers.Input(shape=(seq_len, feature_dim)),
    keras.layers.Bidirectional(keras.layers.LSTM(16, return_sequences=False)),
    keras.layers.Dense(1, activation='sigmoid')
])

keras_bilstm.compile(optimizer=keras.optimizers.Adam(0.01), loss='binary_crossentropy', metrics=['accuracy'])
k_hist = keras_bilstm.fit(X_bilstm, y_bilstm, epochs=10, batch_size=16, verbose=0)
print(f"Keras BiLSTM Training Loss: {k_hist.history['loss'][-1]:.4f}, Accuracy: {k_hist.history['accuracy'][-1]:.4f}")

# PyTorch BiLSTM
class PyTorchBiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes=1):
        super(PyTorchBiLSTM, self).__init__()
        self.bilstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        # Note: hidden output dimension is 2 * hidden_dim due to bidirectional concatenation
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        lstm_out, _ = self.bilstm(x)
        # Pooling or using final hidden step
        last_out = lstm_out[:, -1, :] # Concatenated [h_forward_N, h_backward_1]
        out = self.sigmoid(self.fc(last_out))
        return out

pt_bilstm = PyTorchBiLSTM(input_dim=feature_dim, hidden_dim=16)
criterion = nn.BCELoss()
optimizer = optim.Adam(pt_bilstm.parameters(), lr=0.01)

X_t = torch.tensor(X_bilstm, dtype=torch.float32)
y_t = torch.tensor(y_bilstm, dtype=torch.float32)

pt_bilstm.train()
for epoch in range(1, 11):
    optimizer.zero_grad()
    preds = pt_bilstm(X_t)
    loss = criterion(preds, y_t)
    loss.backward()
    optimizer.step()

print(f"PyTorch BiLSTM Final Loss: {loss.item():.4f}")


# ==========================================
# 2. Text Generation with Character-level LSTM
# ==========================================
print("\n=== 2. Character-Level Text Generation with LSTM & Temperature Sampling ===")

# Corpus for training text generation
corpus = """deep learning is a subset of machine learning based on artificial neural networks.
recurrent neural networks and long short term memory networks are powerful sequence models.
transformers and attention mechanisms have revolutionized natural language processing.
generative adversarial networks and autoencoders generate creative content and realistic synthetic data."""

chars = sorted(list(set(corpus)))
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}
vocab_size = len(chars)

print(f"Corpus Length: {len(corpus)} characters")
print(f"Unique Characters (Vocab Size): {vocab_size}")

# Build training sequence sliding windows
window_size = 20
step = 3
sentences = []
next_chars = []

for i in range(0, len(corpus) - window_size, step):
    sentences.append(corpus[i : i + window_size])
    next_chars.append(corpus[i + window_size])

num_sequences = len(sentences)
print(f"Number of training sequences created: {num_sequences}")

X_gen = np.zeros((num_sequences, window_size, vocab_size), dtype=np.float32)
y_gen = np.zeros((num_sequences, vocab_size), dtype=np.float32)

for i, sentence in enumerate(sentences):
    for t, char in enumerate(sentence):
        X_gen[i, t, char_to_idx[char]] = 1.0
    y_gen[i, char_to_idx[next_chars[i]]] = 1.0

# Build PyTorch LSTM Text Generator
class PyTorchTextGenerator(nn.Module):
    def __init__(self, vocab_size, hidden_dim=64):
        super(PyTorchTextGenerator, self).__init__()
        self.lstm = nn.LSTM(vocab_size, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        logits = self.fc(out[:, -1, :])
        return logits

gen_model = PyTorchTextGenerator(vocab_size, hidden_dim=64)
gen_optimizer = optim.Adam(gen_model.parameters(), lr=0.01)
gen_criterion = nn.CrossEntropyLoss()

X_gen_tensor = torch.tensor(X_gen, dtype=torch.float32)
y_gen_tensor = torch.tensor(y_gen.argmax(axis=1), dtype=torch.long)

print("\nTraining PyTorch Character-level Text Generator...")
gen_model.train()
for epoch in range(1, 41):
    gen_optimizer.zero_grad()
    logits = gen_model(X_gen_tensor)
    loss = gen_criterion(logits, y_gen_tensor)
    loss.backward()
    gen_optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch:02d}/40 - Generator Loss: {loss.item():.4f}")

def sample_with_temperature(logits, temperature=1.0):
    """
    Applies temperature scaling to logits before softmax sampling.
    Low temp (< 1.0) = deterministic & focused; High temp (> 1.0) = diverse & random.
    """
    logits = np.asarray(logits).astype('float64')
    if temperature <= 0.0:
        return np.argmax(logits)
    scaled_logits = logits / temperature
    exp_logits = np.exp(scaled_logits - np.max(scaled_logits))
    probs = exp_logits / np.sum(exp_logits)
    multinomial = np.random.multinomial(1, probs, 1)
    return np.argmax(multinomial)

def generate_text(model, seed_text, gen_length=50, temperature=0.7):
    model.eval()
    generated = seed_text
    curr_seq = seed_text[-window_size:] if len(seed_text) >= window_size else seed_text.rjust(window_size)
    
    with torch.no_grad():
        for _ in range(gen_length):
            x_pred = np.zeros((1, window_size, vocab_size), dtype=np.float32)
            for t, char in enumerate(curr_seq):
                if char in char_to_idx:
                    x_pred[0, t, char_to_idx[char]] = 1.0
            
            logits = model(torch.tensor(x_pred, dtype=torch.float32)).numpy()[0]
            next_idx = sample_with_temperature(logits, temperature)
            next_char = idx_to_char[next_idx]
            
            generated += next_char
            curr_seq = curr_seq[1:] + next_char

    return generated

# Demonstrate generation under different temperatures
seed = "deep learning is a "
print("\n--- Text Generation Samples ---")
print(f"Seed Text: '{seed}'")
for temp in [0.2, 0.7, 1.2]:
    text_out = generate_text(gen_model, seed, gen_length=45, temperature=temp)
    print(f"\n[Temperature = {temp:.1f}]:\n  {text_out}")

print("\n=== Day 94 Completed Successfully ===")
