'''
GeeksforGeeks Deep Learning Course
Day 78: SGD & Mini-batch Gradient Descent Deep Dive

Overview:
Detailed comparison between Full-Batch Gradient Descent, Pure Stochastic Gradient Descent (SGD),
and Mini-Batch Gradient Descent from scratch and using framework DataLoaders (PyTorch & TensorFlow).
'''

import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import tensorflow as tf
from sklearn.datasets import make_classification

# ---------------------------------------------------------
# 1. Data Setup
# ---------------------------------------------------------
print("=" * 60)
print("1. Generating Synthetic Classification Dataset")
print("=" * 60)
X_np, y_np = make_classification(n_samples=2000, n_features=20, n_informative=15, random_state=42)
y_np = y_np.astype(np.float32).reshape(-1, 1)

print(f"Dataset shape: X={X_np.shape}, y={y_np.shape}")

# ---------------------------------------------------------
# 2. Batch Generator & Custom SGD vs Mini-batch Loop
# ---------------------------------------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -25, 25)))

def train_custom_logistic(X, y, batch_size, lr=0.01, epochs=10):
    n_samples, n_features = X.shape
    weights = np.zeros((n_features, 1))
    bias = 0.0
    
    start_time = time.time()
    for epoch in range(epochs):
        indices = np.random.permutation(n_samples)
        for i in range(0, n_samples, batch_size):
            b_idx = indices[i:i+batch_size]
            X_b, y_b = X[b_idx], y[b_idx]
            
            z = np.dot(X_b, weights) + bias
            preds = sigmoid(z)
            
            err = preds - y_b
            dw = np.dot(X_b.T, err) / len(b_idx)
            db = np.sum(err) / len(b_idx)
            
            weights -= lr * dw
            bias -= lr * db
            
    elapsed = time.time() - start_time
    final_preds = sigmoid(np.dot(X, weights) + bias)
    final_loss = -np.mean(y * np.log(final_preds + 1e-8) + (1 - y) * np.log(1 - final_preds + 1e-8))
    return final_loss, elapsed

print("\n" + "=" * 60)
print("2. Batch Size Comparison (NumPy Scratch Implementation)")
print("=" * 60)
for bs in [1, 32, 128, 2000]:
    loss, duration = train_custom_logistic(X_np, y_np, batch_size=bs, lr=0.01, epochs=10)
    name = "Pure SGD" if bs == 1 else ("Full Batch" if bs == 2000 else f"Mini-batch ({bs})")
    print(f"Mode: {name:15s} | Batch Size: {bs:4d} | Loss: {loss:.4f} | Time: {duration*1000:.2f} ms")

# ---------------------------------------------------------
# 3. PyTorch DataLoader & SGD Optimizations
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("3. PyTorch Mini-batch DataLoader Benchmark")
print("=" * 60)

X_torch = torch.tensor(X_np, dtype=torch.float32)
y_torch = torch.tensor(y_np, dtype=torch.float32)

dataset = TensorDataset(X_torch, y_torch)

for bs in [32, 256]:
    loader = DataLoader(dataset, batch_size=bs, shuffle=True)
    model = nn.Sequential(nn.Linear(20, 1), nn.Sigmoid())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    criterion = nn.BCELoss()
    
    start_time = time.time()
    for epoch in range(5):
        for bx, by in loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
    elapsed = time.time() - start_time
    print(f"PyTorch Batch Size {bs:3d} | 5 Epochs Loss: {loss.item():.4f} | Time: {elapsed*1000:.2f} ms")

# ---------------------------------------------------------
# 4. TensorFlow tf.data.Dataset Pipeline
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("4. TensorFlow tf.data.Dataset Pipeline")
print("=" * 60)

tf_dataset = tf.data.Dataset.from_tensor_slices((X_np, y_np)).shuffle(buffer_size=2000).batch(64)

tf_model = tf.keras.Sequential([
    tf.keras.layers.Dense(1, activation='sigmoid', input_shape=(20,))
])
tf_model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.05), loss='binary_crossentropy')

tf_model.fit(tf_dataset, epochs=5, verbose=0)
loss_val = tf_model.evaluate(X_np, y_np, verbose=0)
print(f"TensorFlow Model Final Binary Crossentropy Loss: {loss_val:.4f}")
print("Day 78 SGD & Mini-batch Script Completed Successfully!")
