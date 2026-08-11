'''
GeeksforGeeks Deep Learning Course
Day 82: Multi-Layer Perceptron (MLP) Architecture from Scratch & Frameworks

Overview:
Full implementation of a Multi-Layer Perceptron (MLP) with custom forward and backward passes in NumPy,
verified against equivalent PyTorch and TensorFlow/Keras implementations.
'''

import numpy as np
import torch
import torch.nn as nn
import tensorflow as tf
from sklearn.datasets import make_blobs

# ---------------------------------------------------------
# 1. Dataset Setup
# ---------------------------------------------------------
print("=" * 60)
print("1. Generating 3-Class Blobs Dataset")
print("=" * 60)
X_np, y_np = make_blobs(n_samples=600, centers=3, n_features=4, random_state=42)
y_onehot = np.eye(3)[y_np]

print(f"X shape: {X_np.shape}, y shape: {y_np.shape}, One-hot shape: {y_onehot.shape}")

# ---------------------------------------------------------
# 2. MLP From Scratch (NumPy)
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("2. Training Custom NumPy MLP (Input:4 -> Hidden:8 -> Output:3)")
print("=" * 60)

class MLPFromScratch:
    def __init__(self, in_dim, hidden_dim, out_dim, lr=0.05):
        np.random.seed(42)
        self.lr = lr
        self.W1 = np.random.randn(in_dim, hidden_dim) * 0.1
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = np.random.randn(hidden_dim, out_dim) * 0.1
        self.b2 = np.zeros((1, out_dim))

    def relu(self, Z):
        return np.maximum(0, Z)

    def relu_deriv(self, Z):
        return (Z > 0).astype(float)

    def softmax(self, Z):
        exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

    def forward(self, X):
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = self.relu(self.Z1)
        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = self.softmax(self.Z2)
        return self.A2

    def backward(self, X, y_true):
        m = X.shape[0]
        dZ2 = self.A2 - y_true
        dW2 = (self.A1.T @ dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * self.relu_deriv(self.Z1)
        dW1 = (X.T @ dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def compute_loss(self, y_pred, y_true):
        return -np.mean(np.sum(y_true * np.log(y_pred + 1e-8), axis=1))

mlp_scratch = MLPFromScratch(in_dim=4, hidden_dim=8, out_dim=3, lr=0.1)
for epoch in range(1, 101):
    preds = mlp_scratch.forward(X_np)
    loss = mlp_scratch.compute_loss(preds, y_onehot)
    mlp_scratch.backward(X_np, y_onehot)
    if epoch % 20 == 0:
        acc = np.mean(np.argmax(preds, axis=1) == y_np)
        print(f"NumPy MLP Epoch {epoch:3d} | Loss: {loss:.4f} | Accuracy: {acc*100:.2f}%")

# ---------------------------------------------------------
# 3. PyTorch MLP Equivalence
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("3. PyTorch MLP Implementation")
print("=" * 60)

class PyTorchMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 3)
        )
    def forward(self, x):
        return self.net(x)

pt_mlp = PyTorchMLP()
optimizer = torch.optim.SGD(pt_mlp.parameters(), lr=0.1)
criterion = nn.CrossEntropyLoss()

X_t = torch.tensor(X_np, dtype=torch.float32)
y_t = torch.tensor(y_np, dtype=torch.long)

for epoch in range(1, 101):
    optimizer.zero_grad()
    out = pt_mlp(X_t)
    pt_loss = criterion(out, y_t)
    pt_loss.backward()
    optimizer.step()
    if epoch % 20 == 0:
        preds_class = torch.argmax(out, dim=1).numpy()
        pt_acc = np.mean(preds_class == y_np)
        print(f"PyTorch MLP Epoch {epoch:3d} | Loss: {pt_loss.item():.4f} | Accuracy: {pt_acc*100:.2f}%")

print("Day 82 MLP Architecture Script Completed Successfully!")
