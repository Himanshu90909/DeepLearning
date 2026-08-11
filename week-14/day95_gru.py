"""
GeeksforGeeks Deep Learning Course - Week 14, Day 95
Topic: Gated Recurrent Unit (GRU) Networks

Description:
This script covers Gated Recurrent Unit (GRU) architectures, comparing GRU to LSTM.
It includes mathematical step-by-step gate calculations (Reset and Update gates),
implementations in both Keras and PyTorch, and a performance/parameter benchmark 
comparing GRU vs. LSTM.

Key Concepts:
- Reset Gate (r_t): Controls how much previous hidden state h_{t-1} to forget.
- Update Gate (z_t): Controls how much new candidate hidden state to combine with h_{t-1}.
- Candidate Hidden State (~h_t): Tanh(W_h * x_t + U_h * (r_t * h_{t-1}) + b_h).
- Hidden State Update (h_t): (1 - z_t) * h_{t-1} + z_t * ~h_t.
- GRU vs LSTM: GRU has 2 gates vs LSTM's 3 gates; no separate cell state; ~25% fewer parameters.

Frameworks: NumPy (Custom Cell), Keras, PyTorch
"""

import os
os.environ["KERAS_BACKEND"] = "torch"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import time
import numpy as np
import keras
import torch
import torch.nn as nn
import torch.optim as optim

np.random.seed(42)
torch.manual_seed(42)

# ==========================================
# 1. Custom Step-by-Step GRU Cell (NumPy)
# ==========================================
print("=== 1. Custom GRU Cell Math & Equations (NumPy) ===")

class CustomGRUCellNumPy:
    """Explicit NumPy implementation of GRU equations."""
    def __init__(self, input_dim, hidden_dim):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Reset gate weights & bias
        self.W_r = np.random.randn(hidden_dim, input_dim) * 0.1
        self.U_r = np.random.randn(hidden_dim, hidden_dim) * 0.1
        self.b_r = np.zeros((hidden_dim, 1))

        # Update gate weights & bias
        self.W_z = np.random.randn(hidden_dim, input_dim) * 0.1
        self.U_z = np.random.randn(hidden_dim, hidden_dim) * 0.1
        self.b_z = np.zeros((hidden_dim, 1))

        # Candidate hidden state weights & bias
        self.W_h = np.random.randn(hidden_dim, input_dim) * 0.1
        self.U_h = np.random.randn(hidden_dim, hidden_dim) * 0.1
        self.b_h = np.zeros((hidden_dim, 1))

    @staticmethod
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def forward_step(self, x_t, h_prev):
        """
        x_t: (input_dim, 1)
        h_prev: (hidden_dim, 1)
        """
        # 1. Reset Gate: r_t = sigmoid(W_r * x_t + U_r * h_{t-1} + b_r)
        r_t = self.sigmoid(np.dot(self.W_r, x_t) + np.dot(self.U_r, h_prev) + self.b_r)

        # 2. Update Gate: z_t = sigmoid(W_z * x_t + U_z * h_{t-1} + b_z)
        z_t = self.sigmoid(np.dot(self.W_z, x_t) + np.dot(self.U_z, h_prev) + self.b_z)

        # 3. Candidate Hidden State: ~h_t = tanh(W_h * x_t + U_h * (r_t * h_{t-1}) + b_h)
        h_tilde = np.tanh(np.dot(self.W_h, x_t) + np.dot(self.U_h, r_t * h_prev) + self.b_h)

        # 4. Hidden State Update: h_t = (1 - z_t) * h_{t-1} + z_t * ~h_t
        h_t = (1.0 - z_t) * h_prev + z_t * h_tilde

        return h_t, {"r_t": r_t, "z_t": z_t, "h_tilde": h_tilde}

input_dim, hidden_dim = 5, 4
gru_cell = CustomGRUCellNumPy(input_dim, hidden_dim)

x_sample = np.random.randn(input_dim, 1)
h_0 = np.zeros((hidden_dim, 1))

h_1, info = gru_cell.forward_step(x_sample, h_0)

print(f"Reset Gate r_t mean: {info['r_t'].mean():.4f}")
print(f"Update Gate z_t mean: {info['z_t'].mean():.4f}")
print(f"Output Hidden State h_1 shape: {h_1.shape}")


# ==========================================
# 2. Synthetic Time Series Classification
# ==========================================
print("\n=== 2. Creating Synthetic Sequence Classification Task ===")

seq_len, num_features = 20, 10
n_samples = 400

X_data = np.random.randn(n_samples, seq_len, num_features).astype(np.float32)
# Non-linear synthetic decision rule
y_data = ((np.sin(X_data[:, :, 0]).sum(axis=1) + np.cos(X_data[:, :, 1]).sum(axis=1)) > 0).astype(np.float32).reshape(-1, 1)

print(f"Dataset Shape: X={X_data.shape}, y={y_data.shape}")


# ==========================================
# 3. GRU vs. LSTM Comparison in Keras
# ==========================================
print("\n=== 3. Keras GRU vs LSTM Performance Comparison ===")

# Build GRU Model
keras_gru = keras.Sequential([
    keras.layers.Input(shape=(seq_len, num_features)),
    keras.layers.GRU(32, return_sequences=False),
    keras.layers.Dense(1, activation='sigmoid')
])
keras_gru.compile(optimizer=keras.optimizers.Adam(0.01), loss='binary_crossentropy', metrics=['accuracy'])

# Build LSTM Model for comparison
keras_lstm = keras.Sequential([
    keras.layers.Input(shape=(seq_len, num_features)),
    keras.layers.LSTM(32, return_sequences=False),
    keras.layers.Dense(1, activation='sigmoid')
])
keras_lstm.compile(optimizer=keras.optimizers.Adam(0.01), loss='binary_crossentropy', metrics=['accuracy'])

t0 = time.time()
gru_hist = keras_gru.fit(X_data, y_data, epochs=15, batch_size=32, verbose=0)
t_gru = time.time() - t0

t0 = time.time()
lstm_hist = keras_lstm.fit(X_data, y_data, epochs=15, batch_size=32, verbose=0)
t_lstm = time.time() - t0

print(f"GRU  Model -> Params: {keras_gru.count_params():,d} | Train Time: {t_gru:.3f}s | Final Accuracy: {gru_hist.history['accuracy'][-1]:.4f}")
print(f"LSTM Model -> Params: {keras_lstm.count_params():,d} | Train Time: {t_lstm:.3f}s | Final Accuracy: {lstm_hist.history['accuracy'][-1]:.4f}")


# ==========================================
# 4. PyTorch GRU Implementation
# ==========================================
print("\n=== 4. PyTorch GRU Network ===")

class PyTorchGRUClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes=1):
        super(PyTorchGRUClassifier, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        gru_out, h_n = self.gru(x)
        # h_n shape: (1, batch_size, hidden_dim)
        out = self.sigmoid(self.fc(h_n.squeeze(0)))
        return out

pt_gru = PyTorchGRUClassifier(input_dim=num_features, hidden_dim=32)
criterion = nn.BCELoss()
optimizer = optim.Adam(pt_gru.parameters(), lr=0.01)

X_t = torch.tensor(X_data, dtype=torch.float32)
y_t = torch.tensor(y_data, dtype=torch.float32)

pt_gru.train()
for epoch in range(1, 16):
    optimizer.zero_grad()
    preds = pt_gru(X_t)
    loss = criterion(preds, y_t)
    loss.backward()
    optimizer.step()
    if epoch % 5 == 0:
        acc = ((preds > 0.5).float() == y_t).float().mean().item()
        print(f"Epoch {epoch:02d}/15 - PyTorch GRU Loss: {loss.item():.4f}, Acc: {acc:.4f}")

print("=== Day 95 Completed Successfully ===")
