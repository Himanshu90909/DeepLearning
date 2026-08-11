"""
================================================================================
GeeksforGeeks Deep Learning Course
Week 11 - Day 73: PyTorch
================================================================================
Topic: PyTorch Basics, Tensors, Autograd, and Dynamic Computation Graph

Key Concepts Covered:
1. PyTorch Tensor Creation, Data Types, and NumPy Interoperability
2. Tensor Manipulations (view, reshape, transpose, matmul)
3. Autograd Engine & Automatic Differentiation (requires_grad, backward, grad)
4. Dynamic Computation Graph (Dynamic Graph execution & Control Flow)
5. Optimization Loop with Raw PyTorch Autograd
================================================================================
"""

import torch
import numpy as np


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(f" {title.upper()} ")
    print("=" * 80)


# ==============================================================================
# SECTION 1: PyTorch Tensors & NumPy Interoperability
# ==============================================================================
def demo_tensor_basics():
    print_header("1. PyTorch Tensor Creation and NumPy Interoperability")

    # Creating Tensors
    t_scalar = torch.tensor(3.14159)
    t_1d = torch.tensor([1.0, 2.0, 3.0, 4.0])
    t_zeros = torch.zeros((2, 3), dtype=torch.float32)
    t_ones = torch.ones((3, 2), dtype=torch.float32)
    t_rand = torch.randn((2, 2))

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Scalar Tensor: {t_scalar.item():.4f}, Shape: {t_scalar.shape}")
    print(f"1D Tensor: {t_1d}, Device: {t_1d.device}")
    print(f"Random 2x2 Tensor:\n{t_rand}")
    print(f"Target Device: {device}")

    # NumPy Interoperability (Zero-copy memory sharing)
    np_arr = np.array([10.0, 20.0, 30.0])
    torch_from_np = torch.from_numpy(np_arr)
    print(f"\nNumPy Array: {np_arr}")
    print(f"Torch Tensor from NumPy: {torch_from_np}")

    # Modifying in-place shows memory sharing
    np_arr[0] = 99.0
    print(f"After modifying NumPy array -> Torch Tensor reflects change: {torch_from_np}")


# ==============================================================================
# SECTION 2: Tensor Operations and Reshaping
# ==============================================================================
def demo_tensor_operations():
    print_header("2. Tensor Operations, Reshaping, and Views")

    A = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    B = torch.tensor([[5.0, 6.0], [7.0, 8.0]])

    # Matrix multiplication
    matmul_res = torch.matmul(A, B)  # or A @ B
    print(f"Matrix Multiplication (A @ B):\n{matmul_res}")

    # Reshaping with view() and reshape()
    x = torch.arange(12)
    x_view = x.view(3, 4)  # Contiguous memory required
    x_reshaped = x.reshape(2, 6)
    print(f"\nOriginal 1D Tensor: {x}")
    print(f"Reshaped View (3x4):\n{x_view}")
    print(f"Reshaped Tensor (2x6):\n{x_reshaped}")

    # Slicing and indexing
    print(f"First row: {x_view[0, :]}")
    print(f"Last column: {x_view[:, -1]}")


# ==============================================================================
# SECTION 3: Autograd & Automatic Differentiation
# ==============================================================================
def demo_autograd():
    print_header("3. PyTorch Autograd Engine")

    # Define variables with requires_grad=True
    x = torch.tensor(3.0, requires_grad=True)
    y = torch.tensor(4.0, requires_grad=True)

    # Forward pass: z = 2*x^2 + 3*y^3
    z = 2 * (x ** 2) + 3 * (y ** 3)

    print(f"Computation: z = 2*x^2 + 3*y^3 at x={x.item()}, y={y.item()}")
    print(f"z value: {z.item()}")

    # Backward pass to compute dz/dx and dz/dy
    z.backward()

    print(f"dz/dx (Analytical 4*x = 12): {x.grad.item()}")
    print(f"dz/dy (Analytical 9*y^2 = 144): {y.grad.item()}")

    # Context manager torch.no_grad() disables gradient tracking
    with torch.no_grad():
        w = x * 2
        print(f"\nInside torch.no_grad(): w.requires_grad = {w.requires_grad}")


# ==============================================================================
# SECTION 4: Dynamic Computation Graph
# ==============================================================================
def demo_dynamic_graph():
    print_header("4. Dynamic Computation Graph (Define-by-Run)")

    def dynamic_computation(x):
        # Python control flow changes the computation graph dynamically
        state = x
        if state.sum() > 0:
            state = state * 2
        else:
            state = state / 2

        for i in range(3):
            state = state + i
        return state

    x1 = torch.tensor([1.0, 2.0], requires_grad=True)
    out1 = dynamic_computation(x1)
    out1.sum().backward()
    print("Graph 1 (x1 > 0): out1 =", out1.detach().numpy(), "| x1.grad =", x1.grad.numpy())

    x2 = torch.tensor([-1.0, -2.0], requires_grad=True)
    out2 = dynamic_computation(x2)
    out2.sum().backward()
    print("Graph 2 (x2 <= 0): out2 =", out2.detach().numpy(), "| x2.grad =", x2.grad.numpy())


# ==============================================================================
# SECTION 5: Parameter Optimization Loop with PyTorch Autograd
# ==============================================================================
def demo_pytorch_optimization():
    print_header("5. Linear Regression with PyTorch Autograd")

    # Target ground truth: y = 2.5 * x + 1.2
    torch.manual_seed(42)
    X = torch.rand(100, 1)
    noise = torch.randn(100, 1) * 0.05
    Y = 2.5 * X + 1.2 + noise

    # Trainable weights initialized randomly
    w = torch.randn(1, requires_grad=True)
    b = torch.randn(1, requires_grad=True)
    lr = 0.2

    print("Initial parameters: w = {:.4f}, b = {:.4f} (True w=2.5, b=1.2)".format(w.item(), b.item()))
    print("-" * 50)

    for epoch in range(1, 101):
        # Forward pass
        predictions = X @ w + b
        loss = torch.mean((predictions - Y) ** 2)

        # Backward pass
        loss.backward()

        # Update weights inside torch.no_grad()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad

            # Manually zero the gradients after step
            w.grad.zero_()
            b.grad.zero_()

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | Loss: {loss.item():.6f} | w: {w.item():.4f} | b: {b.item():.4f}")

    print("-" * 50)
    print(f"Final Model: y = {w.item():.4f} * x + {b.item():.4f}")


# ==============================================================================
# Main Execution
# ==============================================================================
if __name__ == "__main__":
    demo_tensor_basics()
    demo_tensor_operations()
    demo_autograd()
    demo_dynamic_graph()
    demo_pytorch_optimization()
    print("\n[Day 73 Execution Completed Successfully!]")
