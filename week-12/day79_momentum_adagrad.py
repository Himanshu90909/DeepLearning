'''
GeeksforGeeks Deep Learning Course
Day 79: Momentum & AdaGrad Optimizers

Overview:
Mathematical and empirical breakdown of Momentum, Nesterov Accelerated Gradient (NAG),
and AdaGrad optimizers. Demonstrates handling of anisotropic loss surfaces / ill-conditioned gradients.
'''

import numpy as np
import torch
import torch.nn as nn
import tensorflow as tf

# ---------------------------------------------------------
# 1. Anisotropic Objective Function (Loss Surface)
# f(x, y) = 0.1 * x^2 + 2.0 * y^2
# ---------------------------------------------------------
print("=" * 60)
print("1. Optimizing Anisotropic Bowl: f(x, y) = 0.1*x^2 + 2.0*y^2")
print("=" * 60)

def grad_f(x, y):
    return np.array([0.2 * x, 4.0 * y])

# ---------------------------------------------------------
# 2. Custom Implementations from Scratch
# ---------------------------------------------------------
def run_sgd(init_pos, lr=0.1, steps=20):
    pos = np.array(init_pos, dtype=float)
    history = [pos.copy()]
    for _ in range(steps):
        g = grad_f(pos[0], pos[1])
        pos -= lr * g
        history.append(pos.copy())
    return np.array(history)

def run_momentum(init_pos, lr=0.1, beta=0.9, steps=20):
    pos = np.array(init_pos, dtype=float)
    v = np.zeros(2)
    history = [pos.copy()]
    for _ in range(steps):
        g = grad_f(pos[0], pos[1])
        v = beta * v + lr * g
        pos -= v
        history.append(pos.copy())
    return np.array(history)

def run_adagrad(init_pos, lr=0.5, eps=1e-8, steps=20):
    pos = np.array(init_pos, dtype=float)
    G = np.zeros(2)
    history = [pos.copy()]
    for _ in range(steps):
        g = grad_f(pos[0], pos[1])
        G += g ** 2
        pos -= (lr / (np.sqrt(G) + eps)) * g
        history.append(pos.copy())
    return np.array(history)

init_p = [10.0, 10.0]
sgd_path = run_sgd(init_p)
mom_path = run_momentum(init_p)
ada_path = run_adagrad(init_p)

print(f"Initial Position: {init_p}")
print(f"SGD      Pos after 20 steps: {sgd_path[-1].round(4)}")
print(f"Momentum Pos after 20 steps: {mom_path[-1].round(4)}")
print(f"AdaGrad  Pos after 20 steps: {ada_path[-1].round(4)}")

# ---------------------------------------------------------
# 3. Framework Implementations (PyTorch)
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("3. PyTorch Momentum & AdaGrad Validation")
print("=" * 60)

p_mom = torch.tensor([10.0, 10.0], requires_grad=True)
opt_mom = torch.optim.SGD([p_mom], lr=0.1, momentum=0.9)
for _ in range(20):
    opt_mom.zero_grad()
    loss = 0.1 * p_mom[0]**2 + 2.0 * p_mom[1]**2
    loss.backward()
    opt_mom.step()
print(f"PyTorch Momentum Final Pos: {p_mom.detach().numpy().round(4)}")

p_ada = torch.tensor([10.0, 10.0], requires_grad=True)
opt_ada = torch.optim.Adagrad([p_ada], lr=0.5)
for _ in range(20):
    opt_ada.zero_grad()
    loss = 0.1 * p_ada[0]**2 + 2.0 * p_ada[1]**2
    loss.backward()
    opt_ada.step()
print(f"PyTorch AdaGrad  Final Pos: {p_ada.detach().numpy().round(4)}")

# ---------------------------------------------------------
# 4. Framework Implementations (TensorFlow)
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("4. TensorFlow/Keras Momentum & AdaGrad Validation")
print("=" * 60)

v_mom = tf.Variable([10.0, 10.0])
tf_opt_mom = tf.keras.optimizers.SGD(learning_rate=0.1, momentum=0.9)
for _ in range(20):
    with tf.GradientTape() as tape:
        loss = 0.1 * v_mom[0]**2 + 2.0 * v_mom[1]**2
    grads = tape.gradient(loss, [v_mom])
    tf_opt_mom.apply_gradients(zip(grads, [v_mom]))
print(f"TensorFlow Momentum Final Pos: {v_mom.numpy().round(4)}")

print("Day 79 Momentum & AdaGrad Script Completed Successfully!")
