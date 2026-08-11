'''
GeeksforGeeks Deep Learning Course
Day 81: Adam & AdamW Optimizers & Comparative Optimizer Benchmark

Overview:
Comprehensive exploration of Adam (Adaptive Moment Estimation) and AdamW (Decoupled Weight Decay).
Includes from-scratch implementations and a comparative benchmark across SGD, Momentum, AdaGrad, RMSProp, Adam, and AdamW.
'''

import numpy as np
import torch
import torch.nn as nn
import tensorflow as tf
from sklearn.datasets import make_classification

# ---------------------------------------------------------
# 1. Custom Adam & AdamW from Scratch
# ---------------------------------------------------------
print("=" * 60)
print("1. Custom Adam & AdamW Implementation from Scratch")
print("=" * 60)

class AdamScratch:
    def __init__(self, shape, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, is_adamw=False):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.is_adamw = is_adamw
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.t = 0

    def step(self, w, grad):
        self.t += 1
        
        if self.is_adamw and self.weight_decay > 0:
            w = w * (1 - self.lr * self.weight_decay)
        elif not self.is_adamw and self.weight_decay > 0:
            grad = grad + self.weight_decay * w

        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * (grad ** 2)

        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)

        w_new = w - (self.lr / (np.sqrt(v_hat) + self.eps)) * m_hat
        return w_new

w_adam = np.ones(5)
w_adamw = np.ones(5)
g_dummy = np.array([0.5, -0.2, 0.1, 0.8, -0.4])

opt_adam = AdamScratch(shape=(5,), lr=0.01, weight_decay=0.01, is_adamw=False)
opt_adamw = AdamScratch(shape=(5,), lr=0.01, weight_decay=0.01, is_adamw=True)

w_adam = opt_adam.step(w_adam, g_dummy)
w_adamw = opt_adamw.step(w_adamw, g_dummy)
print(f"Adam  weights after 1 step: {w_adam.round(5)}")
print(f"AdamW weights after 1 step: {w_adamw.round(5)}")

# ---------------------------------------------------------
# 2. Comprehensive Benchmark across Optimizers in PyTorch
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("2. Optimizer Benchmark in PyTorch (Classification Task)")
print("=" * 60)

X_data, y_data = make_classification(n_samples=1000, n_features=20, random_state=42)
X_t = torch.tensor(X_data, dtype=torch.float32)
y_t = torch.tensor(y_data, dtype=torch.float32).unsqueeze(1)

optimizers_dict = {
    'SGD': lambda p: torch.optim.SGD(p, lr=0.01),
    'Momentum': lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9),
    'AdaGrad': lambda p: torch.optim.Adagrad(p, lr=0.05),
    'RMSProp': lambda p: torch.optim.RMSprop(p, lr=0.005),
    'Adam': lambda p: torch.optim.Adam(p, lr=0.005),
    'AdamW': lambda p: torch.optim.AdamW(p, lr=0.005, weight_decay=0.01)
}

print(f"{'Optimizer':12s} | {'Initial Loss':12s} | {'Final Loss (20 Epochs)':22s}")
print("-" * 55)

for name, opt_fn in optimizers_dict.items():
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(20, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())
    optimizer = opt_fn(model.parameters())
    criterion = nn.BCELoss()

    initial_loss = criterion(model(X_t), y_t).item()
    for epoch in range(20):
        optimizer.zero_grad()
        preds = model(X_t)
        loss = criterion(preds, y_t)
        loss.backward()
        optimizer.step()
    
    print(f"{name:12s} | {initial_loss:12.4f} | {loss.item():22.4f}")

print("Day 81 Adam & AdamW Script Completed Successfully!")
