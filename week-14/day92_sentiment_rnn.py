"""
GeeksforGeeks Deep Learning Course - Week 14, Day 92
Topic: Sentiment Analysis with Recurrent Neural Networks (RNN)

Description:
This file demonstrates sentiment analysis using simple RNNs in both TensorFlow/Keras 
and PyTorch. It covers the full NLP pipeline: text preprocessing, vocabulary construction,
sequence padding, embedding layers, recurrent sequence modeling, and sentiment classification.

Key Concepts:
- Text Preprocessing: Tokenization, Vocabulary Building, Word-to-Index mapping.
- Sequence Padding: Handling variable length inputs with zero padding.
- Word Embedding: Dense vector representations for words (Embedding Layer).
- Recurrent Neural Networks (RNN): Passing hidden states across time steps.
- Classification: Binary sentiment output (Positive / Negative).

Frameworks: Keras (PyTorch backend) & Native PyTorch
"""

import os
os.environ["KERAS_BACKEND"] = "torch"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import keras
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# ==========================================
# 1. Synthetic Data & Preprocessing Pipeline
# ==========================================
print("=== 1. Creating Synthetic Sentiment Dataset ===")

raw_sentences = [
    "i love this movie it is absolutely wonderful and great",
    "amazing plot fantastic acting highly recommended",
    "best film of the year brilliant performance",
    "really enjoyed this beautiful story and great characters",
    "excellent direction awesome visual effects superb",
    "terrible movie worst acting ever waste of time",
    "horrible plot predictable stupid and boring",
    "i hated this film completely disappointing and bad",
    "awful storyline poor direction do not watch",
    "disaster rubbish waste of money worst film"
]
labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]  # 1: Positive, 0: Negative

# Build Vocabulary
words = set()
for sent in raw_sentences:
    for word in sent.lower().split():
        words.add(word)

vocab = {"<PAD>": 0, "<UNK>": 1}
for i, w in enumerate(sorted(words), start=2):
    vocab[w] = i

vocab_size = len(vocab)
max_length = 10
print(f"Vocabulary Size: {vocab_size}")
print(f"Max Sequence Length: {max_length}")

def text_to_sequence(text, vocab, max_len):
    """Converts raw text string into padded integer sequence."""
    tokens = text.lower().split()
    seq = [vocab.get(token, vocab["<UNK>"]) for token in tokens]
    if len(seq) < max_len:
        seq = seq + [vocab["<PAD>"]] * (max_len - len(seq))
    else:
        seq = seq[:max_len]
    return seq

X_seq = np.array([text_to_sequence(s, vocab, max_length) for s in raw_sentences])
y_labels = np.array(labels, dtype=np.float32)

print("Sample Tokenized & Padded Input Shape:", X_seq.shape)
print("Sample Token Sequence:", X_seq[0])

# ==========================================
# 2. Keras Implementation
# ==========================================
print("\n=== 2. Sentiment Analysis with RNN in Keras ===")

embedding_dim = 16
hidden_dim = 32

keras_model = keras.Sequential([
    keras.layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim),
    keras.layers.SimpleRNN(units=hidden_dim, return_sequences=False),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])

keras_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\n--- Keras Model Summary ---")
keras_model.summary()

print("\nTraining Keras RNN...")
k_history = keras_model.fit(X_seq, y_labels, epochs=20, batch_size=2, verbose=0)
print(f"Final Keras Loss: {k_history.history['loss'][-1]:.4f}, Final Keras Accuracy: {k_history.history['accuracy'][-1]:.4f}")

# Predict on new test sample
test_sentence = "great movie with amazing acting"
test_seq = np.array([text_to_sequence(test_sentence, vocab, max_length)])
k_pred = keras_model.predict(test_seq, verbose=0)[0][0]
print(f"Test Sentence: '{test_sentence}' -> Keras Sentiment Score: {k_pred:.4f} ({'Positive' if k_pred > 0.5 else 'Negative'})")

# ==========================================
# 3. PyTorch Implementation
# ==========================================
print("\n=== 3. Sentiment Analysis with RNN in PyTorch ===")

class PyTorchRNNClassifier(nn.Module):
    """
    PyTorch Simple RNN Module for Text Sentiment Classification.
    Equation: h_t = tanh(W_ih * x_t + b_ih + W_hh * h_{t-1} + b_hh)
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
        super(PyTorchRNNClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.fc1 = nn.Linear(hidden_dim, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, output_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: (batch_size, seq_len)
        embedded = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        out, h_n = self.rnn(embedded) # out: (batch_size, seq_len, hidden_dim), h_n: (1, batch_size, hidden_dim)
        # Use final hidden state from the last time step
        last_hidden = h_n.squeeze(0)  # (batch_size, hidden_dim)
        dense1 = self.relu(self.fc1(last_hidden))
        out = self.sigmoid(self.fc2(dense1))
        return out

pt_model = PyTorchRNNClassifier(vocab_size, embedding_dim, hidden_dim, 1)
criterion = nn.BCELoss()
optimizer = optim.Adam(pt_model.parameters(), lr=0.01)

# Dataset & DataLoader
X_tensor = torch.tensor(X_seq, dtype=torch.long)
y_tensor = torch.tensor(y_labels, dtype=torch.float32).unsqueeze(1)
dataset = TensorDataset(X_tensor, y_tensor)
loader = DataLoader(dataset, batch_size=2, shuffle=True)

print("\nTraining PyTorch RNN...")
pt_model.train()
for epoch in range(1, 21):
    total_loss = 0.0
    for batch_x, batch_y in loader:
        optimizer.zero_grad()
        preds = pt_model(batch_x)
        loss = criterion(preds, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch_x.size(0)
    
    if epoch % 5 == 0:
        avg_loss = total_loss / len(X_seq)
        print(f"Epoch {epoch:02d}/20 - Loss: {avg_loss:.4f}")

# Evaluation on PyTorch Model
pt_model.eval()
with torch.no_grad():
    test_tensor = torch.tensor(test_seq, dtype=torch.long)
    pt_pred = pt_model(test_tensor).item()

print(f"\nTest Sentence: '{test_sentence}' -> PyTorch Sentiment Score: {pt_pred:.4f} ({'Positive' if pt_pred > 0.5 else 'Negative'})")
print("=== Day 92 Completed Successfully ===")
