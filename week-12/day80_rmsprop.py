'''
GeeksforGeeks Deep Learning Course
Day 80: RMSProp Optimizer

Overview:
Detailed implementation and theory behind RMSProp (Root Mean Square Propagation).
Demonstrates how exponential moving averages of squared gradients resolve AdaGrad's diminishing learning rate problem.
'''

import numpy as np
import torch
import torch.nn as nn
import tensorflow as tf

# ---------------------------------------------------------
# 1. Custom RMSProp from Scratch (NumPy)
# ---------------------------------------------------------
print("=" * 60)
print("1. Custom RMSProp Optimizer from Scratch")
print("=" * 60)

class RMSPropScratch:
    def __init__(self, lr=0.01, beta=0.9, epsilon=1e-8):
        self.lr = lr
        self.beta = beta
        self.epsilon = epsilon
        self.v = None

    def update(self, params, grads):
        if self.v is None:
            self.v = np.zeros_like(grads)
        
        self.v = self.beta * self.v + (1 - self.beta) * (grads ** 2)
        params -= (self.lr / (np.sqrt(self.v) + self.epsilon)) * grads
        return params

def func(w):
    return w**4 - 3*w**3 + 2

def grad(w):
    return 4*w**3 - 9*w**2

w_param = 3.0
optimizer = RMSPropScratch(lr=0.1, beta=0.9)
print("Step | Parameter Value | Loss Value")
print("-" * 35)
for step in range(1, 11):
    g = grad(w_param)
    w_param = optimizer.update(w_param, g)
    print(f"{step:4d} | {w_param:15.6f} | {func(w_param):10.6f}")

# ---------------------------------------------------------
# 2. Framework Comparisons: PyTorch & TensorFlow
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("2. Framework Comparison on Synthetic Linear Regression")
print("=" * 60)

X_data = np.random.randn(100, 5)
w_true = np.array([[1.5], [-2.0], [3.0], [0.5], [-1.0]])
y_data = X_data @ w_true + 0.1 * np.random.randn(100, 1)

X_torch = torch.tensor(X_data, dtype=torch.float32)
y_torch = torch.tensor(y_data, dtype=torch.float32)
pt_model = nn.Linear(5, 1, bias=False)
pt_opt = torch.optim.RMSprop(pt_model.parameters(), lr=0.01, alpha=0.9)

for epoch in range(100):
    pt_opt.zero_grad()
    out = pt_model(X_torch)
    loss = nn.MSELoss()(out, y_torch)
    loss.backward()
    pt_opt.step()
print(f"PyTorch RMSprop Final Loss: {loss.item():.6f}")

tf_model = tf.keras.Sequential([tf.keras.layers.Dense(1, use_bias=False, input_shape=(5,))])
tf_model.compile(optimizer=tf.keras.optimizers.RMSprop(learning_rate=0.01, rho=0.9), loss='mse')
hist = tf_model.fit(X_data, y_data, epochs=100, verbose=0)
print(f"TensorFlow RMSprop Final Loss: {hist.history['loss'][-1]:.6f}")

print("Day 80 RMSProp Script Completed Successfully!")
