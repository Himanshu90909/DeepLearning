'''
GeeksforGeeks Deep Learning Course
Day 83: Backpropagation, Chain Rule & Gradient Checking

Overview:
Step-by-step mathematical decomposition of backpropagation. Builds a scalar auto-grad engine in NumPy
and performs finite difference numerical gradient verification against PyTorch.
'''

import numpy as np
import torch

# ---------------------------------------------------------
# 1. Micro Scalar Autograd Node (Computation Graph)
# ---------------------------------------------------------
print("=" * 60)
print("1. Custom Scalar Computational Graph & Backprop Engine")
print("=" * 60)

class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), 'ReLU')
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

x_val, w1_val, b1_val, w2_val = 2.0, -1.5, 4.0, 3.0

x = Value(x_val)
w1 = Value(w1_val)
b1 = Value(b1_val)
w2 = Value(w2_val)

z1 = w1 * x + b1
a1 = z1.relu()
L = a1 * w2

L.backward()

print(f"Forward Result L: {L.data}")
print(f"Analytical Gradients from Custom Graph Engine:")
print(f"  dL/dw1: {w1.grad}")
print(f"  dL/db1: {b1.grad}")
print(f"  dL/dw2: {w2.grad}")

# ---------------------------------------------------------
# 2. PyTorch Autograd Verification
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("2. PyTorch Autograd Verification")
print("=" * 60)

pt_x = torch.tensor(x_val, requires_grad=False)
pt_w1 = torch.tensor(w1_val, requires_grad=True)
pt_b1 = torch.tensor(b1_val, requires_grad=True)
pt_w2 = torch.tensor(w2_val, requires_grad=True)

pt_z1 = pt_w1 * pt_x + pt_b1
pt_a1 = torch.relu(pt_z1)
pt_L = pt_a1 * pt_w2

pt_L.backward()

print(f"PyTorch Gradients:")
print(f"  dL/dw1: {pt_w1.grad.item()}")
print(f"  dL/db1: {pt_b1.grad.item()}")
print(f"  dL/dw2: {pt_w2.grad.item()}")

# ---------------------------------------------------------
# 3. Numerical Gradient Checking (Finite Difference)
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("3. Finite Difference Numerical Gradient Check")
print("=" * 60)

eps = 1e-6
def eval_L(w1_v, b1_v, w2_v):
    return max(0.0, w1_v * x_val + b1_v) * w2_v

num_grad_w1 = (eval_L(w1_val + eps, b1_val, w2_val) - eval_L(w1_val - eps, b1_val, w2_val)) / (2 * eps)
num_grad_b1 = (eval_L(w1_val, b1_val + eps, w2_val) - eval_L(w1_val, b1_val - eps, w2_val)) / (2 * eps)
num_grad_w2 = (eval_L(w1_val, b1_val, w2_val + eps) - eval_L(w1_val, b1_val, w2_val - eps)) / (2 * eps)

print(f"Numerical Gradients:")
print(f"  dL/dw1: {num_grad_w1:.6f} | Match Diff: {abs(num_grad_w1 - w1.grad):.8f}")
print(f"  dL/db1: {num_grad_b1:.6f} | Match Diff: {abs(num_grad_b1 - b1.grad):.8f}")
print(f"  dL/dw2: {num_grad_w2:.6f} | Match Diff: {abs(num_grad_w2 - w2.grad):.8f}")

print("Day 83 Backpropagation Script Completed Successfully!")
