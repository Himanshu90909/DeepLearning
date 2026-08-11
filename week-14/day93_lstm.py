"""
GeeksforGeeks Deep Learning Course - Week 14, Day 93
Topic: Long Short-Term Memory (LSTM) Architecture & Implementation

Description:
This script provides a comprehensive breakdown and implementation of LSTM networks.
It includes a custom step-by-step mathematical implementation of the LSTM Cell 
to explicitly show gate computations (Forget, Input, Candidate, Output, Cell state, 
and Hidden state), alongside full sequence models in Keras and PyTorch.

Key Concepts:
- Forget Gate (f_t): Sigmoid(W_f * [h_{t-1}, x_t] + b_f) - Decides what to throw away from cell state.
- Input Gate (i_t): Sigmoid(W_i * [h_{t-1}, x_t] + b_i) - Decides which values to update.
- Candidate Cell State (~c_t): Tanh(W_c * [h_{t-1}, x_t] + b_c) - New candidate values.
- Cell State Update (c_t): f_t * c_{t-1} + i_t * ~c_t - Updated long-term memory.
- Output Gate (o_t): Sigmoid(W_o * [h_{t-1}, x_t] + b_o) - Decides next hidden state.
- Hidden State (h_t): o_t * Tanh(c_t) - Output and short-term memory.

Frameworks: NumPy (Custom Cell), Keras, and PyTorch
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
# 1. Manual Custom LSTM Cell (NumPy Math Step)
# ==========================================
print("=== 1. Custom Step-by-Step LSTM Cell Implementation (Mathematical Proof) ===")

class CustomLSTMCellNumPy:
    """Explicit NumPy implementation of an LSTM Cell to demonstrate gate mathematics."""
    def __init__(self, input_dim, hidden_dim):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        concat_dim = input_dim + hidden_dim

        # Weights for Forget, Input, Candidate, Output gates
        self.W_f = np.random.randn(hidden_dim, concat_dim) * 0.1
        self.b_f = np.zeros((hidden_dim, 1))

        self.W_i = np.random.randn(hidden_dim, concat_dim) * 0.1
        self.b_i = np.zeros((hidden_dim, 1))

        self.W_c = np.random.randn(hidden_dim, concat_dim) * 0.1
        self.b_c = np.zeros((hidden_dim, 1))

        self.W_o = np.random.randn(hidden_dim, concat_dim) * 0.1
        self.b_o = np.zeros((hidden_dim, 1))

    @staticmethod
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def forward_step(self, x_t, h_prev, c_prev):
        """
        x_t: (input_dim, 1)
        h_prev: (hidden_dim, 1)
        c_prev: (hidden_dim, 1)
        """
        # Concatenate previous hidden state and current input
        concat = np.vstack((h_prev, x_t))  # (input_dim + hidden_dim, 1)

        # 1. Forget Gate
        f_t = self.sigmoid(np.dot(self.W_f, concat) + self.b_f)

        # 2. Input Gate & Candidate State
        i_t = self.sigmoid(np.dot(self.W_i, concat) + self.b_i)
        c_tilde_t = np.tanh(np.dot(self.W_c, concat) + self.b_c)

        # 3. New Cell State
        c_t = f_t * c_prev + i_t * c_tilde_t

        # 4. Output Gate & New Hidden State
        o_t = self.sigmoid(np.dot(self.W_o, concat) + self.b_o)
        h_t = o_t * np.tanh(c_t)

        return h_t, c_t, {"f_t": f_t, "i_t": i_t, "c_tilde": c_tilde_t, "o_t": o_t}

# Walkthrough single step with custom cell
input_dim, hidden_dim = 4, 3
custom_cell = CustomLSTMCellNumPy(input_dim, hidden_dim)

x_sample = np.random.randn(input_dim, 1)
h_0 = np.zeros((hidden_dim, 1))
c_0 = np.zeros((hidden_dim, 1))

h_1, c_1, gates = custom_cell.forward_step(x_sample, h_0, c_0)

print(f"Input Vector x_t shape: {x_sample.shape}")
print(f"Forget Gate f_t mean activation: {gates['f_t'].mean():.4f}")
print(f"Input Gate i_t mean activation:  {gates['i_t'].mean():.4f}")
print(f"Output Gate o_t mean activation: {gates['o_t'].mean():.4f}")
print(f"New Cell State c_1 shape: {c_1.shape}")
print(f"New Hidden State h_1 shape: {h_1.shape}")


# ==========================================
# 2. Generating Synthetic Time Series Data
# ==========================================
print("\n=== 2. Creating Synthetic Sequence Signal Data ===")

# Predict sine wave next values from sequence window
def generate_sine_data(seq_len=20, n_samples=200):
    X, y = [], []
    for _ in range(n_samples):
        start = np.random.uniform(0, 10)
        t = np.linspace(start, start + 2 * np.pi, seq_len + 1)
        signal = np.sin(t)
        X.append(signal[:seq_len].reshape(-1, 1))
        y.append(signal[seq_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32).reshape(-1, 1)

X_train, y_train = generate_sine_data(seq_len=15, n_samples=300)
print(f"X_train Shape: {X_train.shape}, y_train Shape: {y_train.shape}")


# ==========================================
# 3. Keras LSTM Implementation
# ==========================================
print("\n=== 3. Training Keras LSTM Model ===")

keras_lstm = keras.Sequential([
    keras.layers.Input(shape=(15, 1)),
    keras.layers.LSTM(32, return_sequences=False),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(1)
])

keras_lstm.compile(optimizer=keras.optimizers.Adam(0.01), loss='mse')
k_hist = keras_lstm.fit(X_train, y_train, epochs=15, batch_size=16, verbose=0)
print(f"Final Keras LSTM Training MSE Loss: {k_hist.history['loss'][-1]:.6f}")

test_sample = X_train[0:1]
true_val = y_train[0][0]
k_pred = keras_lstm.predict(test_sample, verbose=0)[0][0]
print(f"Sample Prediction -> True Value: {true_val:.4f}, Keras Predicted: {k_pred:.4f}")


# ==========================================
# 4. PyTorch LSTM Implementation
# ==========================================
print("\n=== 4. Training PyTorch LSTM Model ===")

class PyTorchLSTMRegressor(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=1):
        super(PyTorchLSTMRegressor, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc1 = nn.Linear(hidden_dim, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        lstm_out, (h_n, c_n) = self.lstm(x)
        # Use last hidden state output
        last_out = lstm_out[:, -1, :]
        dense = self.relu(self.fc1(last_out))
        out = self.fc2(dense)
        return out

pt_lstm = PyTorchLSTMRegressor(input_dim=1, hidden_dim=32)
criterion = nn.MSELoss()
optimizer = optim.Adam(pt_lstm.parameters(), lr=0.01)

X_t = torch.tensor(X_train, dtype=torch.float32)
y_t = torch.tensor(y_train, dtype=torch.float32)

pt_lstm.train()
for epoch in range(1, 16):
    optimizer.zero_grad()
    predictions = pt_lstm(X_t)
    loss = criterion(predictions, y_t)
    loss.backward()
    optimizer.step()
    if epoch % 5 == 0:
        print(f"Epoch {epoch:02d}/15 - PyTorch MSE Loss: {loss.item():.6f}")

pt_lstm.eval()
with torch.no_grad():
    pt_pred = pt_lstm(torch.tensor(test_sample, dtype=torch.float32)).item()

print(f"Sample Prediction -> True Value: {true_val:.4f}, PyTorch Predicted: {pt_pred:.4f}")
print("=== Day 93 Completed Successfully ===")
