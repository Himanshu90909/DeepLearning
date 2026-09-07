"""
Day 89: Introduction to Recurrent Neural Networks
Topic: Sequential data, recurrence relation, BPTT
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# --- RNN from scratch ---
class RNNCell:
    def __init__(self, input_size, hidden_size):
        self.Wx = np.random.randn(hidden_size, input_size) * 0.01
        self.Wh = np.random.randn(hidden_size, hidden_size) * 0.01
        self.b = np.zeros(hidden_size)
    def forward(self, x_seq):
        h = np.zeros(self.Wh.shape[0])
        states = [h]
        for x in x_seq:
            h = np.tanh(self.Wx @ x + self.Wh @ h + self.b)
            states.append(h)
        return states

rnn = RNNCell(input_size=4, hidden_size=8)
seq = [np.random.randn(4) for _ in range(10)]
states = rnn.forward(seq)
print(f"RNN: {len(seq)} timesteps, {len(states)} hidden states")
print(f"Final state: {states[-1].round(3)}")

# --- Keras SimpleRNN ---
model = models.Sequential([
    layers.SimpleRNN(64, input_shape=(10, 4), return_sequences=True),
    layers.SimpleRNN(32),
    layers.Dense(1)
])
model.summary()

# --- Vanishing gradient demo ---
print("\nVanishing Gradient (0.9^t):")
for t in [0, 10, 19]:
    print(f"  t={t:2d}: gradient = {0.9**t:.6f}")

print("\nBPTT: h_t = tanh(W_x @ x_t + W_h @ h_{t-1} + b)")
print("Backprop through unrolled timesteps, gradient vanishes for long sequences")
print("\nKey: RNN maintains hidden state across timesteps")
