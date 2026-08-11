'''
GeeksforGeeks Deep Learning Course
Day 77: Optimization Fundamentals - GD, SGD, Momentum, Mini-Batch, Learning Rate Scheduling

Overview:
This module covers fundamental optimization techniques used in training neural networks.
We implement Gradient Descent variants from scratch and compare learning rate scheduling strategies
using PyTorch, TensorFlow/Keras, and NumPy.
'''

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tensorflow as tf
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# 1. Synthetic Data Generation
# ---------------------------------------------------------
print("=" * 60)
print("1. Generating Synthetic Regression Dataset")
print("=" * 60)
X_raw, y_raw = make_regression(n_samples=1000, n_features=10, noise=0.1, random_state=42)
y_raw = y_raw.reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X_raw, y_raw, test_size=0.2, random_state=42)
print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}, Features: {X_train.shape[1]}")

# ---------------------------------------------------------
# 2. Gradient Descent Variants From Scratch (NumPy)
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("2. Optimization Algorithms From Scratch (NumPy)")
print("=" * 60)

class NumPyOptimizers:
    def __init__(self, X, y):
        self.X = np.hstack([np.ones((X.shape[0], 1)), X]) # Add bias column
        self.y = y
        self.n_samples, self.n_features = self.X.shape

    def batch_gd(self, lr=0.01, epochs=50):
        weights = np.zeros((self.n_features, 1))
        history = []
        for epoch in range(epochs):
            predictions = self.X @ weights
            errors = predictions - self.y
            gradients = (2 / self.n_samples) * (self.X.T @ errors)
            weights -= lr * gradients
            loss = np.mean(errors ** 2)
            history.append(loss)
        return weights, history

    def sgd(self, lr=0.01, epochs=10):
        weights = np.zeros((self.n_features, 1))
        history = []
        for epoch in range(epochs):
            indices = np.random.permutation(self.n_samples)
            for idx in indices:
                xi = self.X[idx:idx+1]
                yi = self.y[idx:idx+1]
                prediction = xi @ weights
                error = prediction - yi
                gradient = 2 * (xi.T @ error)
                weights -= lr * gradient
            epoch_loss = np.mean((self.X @ weights - self.y) ** 2)
            history.append(epoch_loss)
        return weights, history

    def mini_batch_gd(self, lr=0.01, batch_size=32, epochs=50):
        weights = np.zeros((self.n_features, 1))
        history = []
        for epoch in range(epochs):
            indices = np.random.permutation(self.n_samples)
            for i in range(0, self.n_samples, batch_size):
                batch_idx = indices[i:i+batch_size]
                X_b, y_b = self.X[batch_idx], self.y[batch_idx]
                predictions = X_b @ weights
                errors = predictions - y_b
                gradients = (2 / len(batch_idx)) * (X_b.T @ errors)
                weights -= lr * gradients
            epoch_loss = np.mean((self.X @ weights - self.y) ** 2)
            history.append(epoch_loss)
        return weights, history

    def sgd_momentum(self, lr=0.01, beta=0.9, batch_size=32, epochs=50):
        weights = np.zeros((self.n_features, 1))
        velocity = np.zeros((self.n_features, 1))
        history = []
        for epoch in range(epochs):
            indices = np.random.permutation(self.n_samples)
            for i in range(0, self.n_samples, batch_size):
                batch_idx = indices[i:i+batch_size]
                X_b, y_b = self.X[batch_idx], self.y[batch_idx]
                predictions = X_b @ weights
                errors = predictions - y_b
                gradients = (2 / len(batch_idx)) * (X_b.T @ errors)
                velocity = beta * velocity + lr * gradients
                weights -= velocity
            epoch_loss = np.mean((self.X @ weights - self.y) ** 2)
            history.append(epoch_loss)
        return weights, history

opt_runner = NumPyOptimizers(X_train, y_train)
_, bgd_hist = opt_runner.batch_gd(lr=0.01, epochs=30)
_, sgd_hist = opt_runner.sgd(lr=0.005, epochs=10)
_, mbgd_hist = opt_runner.mini_batch_gd(lr=0.01, batch_size=32, epochs=30)
_, mom_hist = opt_runner.sgd_momentum(lr=0.01, beta=0.9, batch_size=32, epochs=30)

print(f"Batch GD Final Loss (Epoch 30): {bgd_hist[-1]:.4f}")
print(f"SGD Final Loss (Epoch 10):      {sgd_hist[-1]:.4f}")
print(f"Mini-Batch GD Final Loss (E30): {mbgd_hist[-1]:.4f}")
print(f"SGD Momentum Final Loss (E30):  {mom_hist[-1]:.4f}")

# ---------------------------------------------------------
# 3. Learning Rate Scheduling in PyTorch
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("3. Learning Rate Scheduling in PyTorch")
print("=" * 60)

X_tensor = torch.tensor(X_train, dtype=torch.float32)
y_tensor = torch.tensor(y_train, dtype=torch.float32)

model_pytorch = nn.Linear(10, 1)
optimizer = optim.SGD(model_pytorch.parameters(), lr=0.1)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

print("Epoch | Learning Rate | Loss")
print("-" * 30)
for epoch in range(1, 31):
    optimizer.zero_grad()
    predictions = model_pytorch(X_tensor)
    loss = nn.MSELoss()(predictions, y_tensor)
    loss.backward()
    optimizer.step()
    current_lr = scheduler.get_last_lr()[0]
    scheduler.step()
    if epoch % 5 == 0 or epoch == 1:
        print(f"{epoch:5d} | {current_lr:13.6f} | {loss.item():.4f}")

# ---------------------------------------------------------
# 4. Learning Rate Scheduling in TensorFlow/Keras
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("4. Learning Rate Scheduling in TensorFlow/Keras")
print("=" * 60)

lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=0.1,
    decay_steps=100,
    decay_rate=0.9,
    staircase=True
)

tf_model = tf.keras.Sequential([
    tf.keras.layers.Dense(1, input_shape=(10,))
])
tf_optimizer = tf.keras.optimizers.SGD(learning_rate=lr_schedule)
tf_model.compile(optimizer=tf_optimizer, loss='mse')

history = tf_model.fit(X_train, y_train, epochs=15, batch_size=32, verbose=0)
print(f"Keras Model Final MSE Loss: {history.history['loss'][-1]:.4f}")
print("Day 77 Optimization Script Completed Successfully!")
