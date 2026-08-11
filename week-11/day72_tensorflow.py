"""
================================================================================
GeeksforGeeks Deep Learning Course
Week 11 - Day 72: TensorFlow
================================================================================
Topic: TensorFlow Basics, Tensors, Operations, Variables, and Automatic Differentiation

Key Concepts Covered:
1. TensorFlow Tensor Creation & Properties (Rank, Shape, Dtype)
2. Mathematical Operations, Reshaping, and Broadcasting
3. tf.constant vs tf.Variable & In-place Updates
4. Automatic Differentiation with tf.GradientTape
5. Linear Regression Parameter Optimization using tf.GradientTape
================================================================================
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF logging warnings
import tensorflow as tf
import numpy as np


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(f" {title.upper()} ")
    print("=" * 80)


# ==============================================================================
# SECTION 1: Tensor Creation and Properties
# ==============================================================================
def demo_tensor_basics():
    print_header("1. Tensor Creation and Properties")

    # Scalars, Vectors, Matrices, and Higher-Dimensional Tensors
    scalar = tf.constant(42)
    vector = tf.constant([1.0, 2.0, 3.0, 4.0])
    matrix = tf.constant([[1, 2], [3, 4]], dtype=tf.float32)
    tensor_3d = tf.random.normal(shape=(2, 3, 4), mean=0.0, stddev=1.0)

    print(f"Scalar Tensor: {scalar.numpy()}, Rank: {scalar.ndim}, Shape: {scalar.shape}")
    print(f"Vector Tensor: {vector.numpy()}, Rank: {vector.ndim}, Dtype: {vector.dtype}")
    print(f"Matrix Tensor:\n{matrix.numpy()}\nShape: {matrix.shape}")
    print(f"3D Tensor Shape: {tensor_3d.shape}, Rank: {tensor_3d.ndim}")

    # Special tensor initializers
    ones = tf.ones((2, 3))
    zeros = tf.zeros((3, 2))
    filled = tf.fill((2, 2), 7)
    print(f"\nOnes (2x3):\n{ones.numpy()}")
    print(f"Filled (2x2 with 7):\n{filled.numpy()}")


# ==============================================================================
# SECTION 2: Operations, Reshaping, and Broadcasting
# ==============================================================================
def demo_tensor_operations():
    print_header("2. Tensor Math, Reshaping, and Broadcasting")

    A = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    B = tf.constant([[5.0, 6.0], [7.0, 8.0]])

    # Element-wise operations
    print(f"Element-wise Addition (A + B):\n{(A + B).numpy()}")
    print(f"Element-wise Multiplication (A * B):\n{(A * B).numpy()}")

    # Matrix Multiplication
    C = tf.matmul(A, B)
    print(f"Matrix Multiplication (A @ B):\n{C.numpy()}")

    # Reshaping
    X = tf.range(12)
    X_reshaped = tf.reshape(X, (3, 4))
    print(f"\nOriginal 1D Range: {X.numpy()}")
    print(f"Reshaped to (3, 4):\n{X_reshaped.numpy()}")

    # Broadcasting
    v = tf.constant([10.0, 20.0])
    broadcast_sum = A + v
    print(f"\nBroadcasting (2x2 Matrix + 1x2 Vector):\n{broadcast_sum.numpy()}")


# ==============================================================================
# SECTION 3: tf.constant vs tf.Variable
# ==============================================================================
def demo_variables():
    print_header("3. tf.constant vs tf.Variable")

    # Constants are immutable
    const = tf.constant([1.0, 2.0, 3.0])
    print(f"Constant Tensor: {const.numpy()}")

    # Variables are mutable (used for neural network trainable weights)
    var = tf.Variable([1.0, 2.0, 3.0], dtype=tf.float32)
    print(f"Initial Variable: {var.numpy()}")

    # Assign new values
    var.assign([10.0, 20.0, 30.0])
    print(f"After .assign():   {var.numpy()}")

    # In-place addition
    var.assign_add([1.0, 1.0, 1.0])
    print(f"After .assign_add(): {var.numpy()}")


# ==============================================================================
# SECTION 4: Automatic Differentiation with tf.GradientTape
# ==============================================================================
def demo_gradient_tape():
    print_header("4. Automatic Differentiation with tf.GradientTape")

    # Example 1: f(x) = x^2 + 3x + 5 -> df/dx = 2x + 3
    x = tf.Variable(3.0)
    with tf.GradientTape() as tape:
        y = x**2 + 3 * x + 5

    grad = tape.gradient(y, x)
    print(f"Function: y = x^2 + 3x + 5 at x = {x.numpy()}")
    print(f"Calculated Gradient (dy/dx): {grad.numpy()}")
    print(f"Analytical Expected (2*3 + 3): {2 * 3.0 + 3}")

    # Example 2: Higher-order derivatives (d2y/dx2)
    with tf.GradientTape() as tape_outer:
        with tf.GradientTape() as tape_inner:
            y = x**3
        dy_dx = tape_inner.gradient(y, x)
    d2y_dx2 = tape_outer.gradient(dy_dx, x)
    print(f"\nFunction: y = x^3 at x = {x.numpy()}")
    print(f"First Derivative (dy/dx = 3x^2): {dy_dx.numpy()}")
    print(f"Second Derivative (d2y/dx2 = 6x): {d2y_dx2.numpy()}")


# ==============================================================================
# SECTION 5: Parameter Optimization Loop with tf.GradientTape
# ==============================================================================
def demo_linear_regression_optimization():
    print_header("5. Linear Regression Parameter Optimization")

    # True relationship: y = 3.0 * x + 2.0
    np.random.seed(42)
    x_train = tf.constant(np.random.rand(100, 1), dtype=tf.float32)
    noise = tf.constant(np.random.randn(100, 1) * 0.05, dtype=tf.float32)
    y_train = 3.0 * x_train + 2.0 + noise

    # Trainable Parameters
    w = tf.Variable(0.0, dtype=tf.float32)
    b = tf.Variable(0.0, dtype=tf.float32)
    lr = 0.2

    print("Initial parameters: w = 0.0, b = 0.0 (True w=3.0, b=2.0)")
    print("-" * 50)

    for epoch in range(1, 101):
        with tf.GradientTape() as tape:
            y_pred = w * x_train + b
            loss = tf.reduce_mean(tf.square(y_pred - y_train))

        # Compute gradients wrt trainable variables
        dw, db = tape.gradient(loss, [w, b])

        # Manual Gradient Descent Step
        w.assign_sub(lr * dw)
        b.assign_sub(lr * db)

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | Loss: {loss.numpy():.6f} | w: {w.numpy():.4f} | b: {b.numpy():.4f}")

    print("-" * 50)
    print(f"Final Trained Model: y = {w.numpy():.4f} * x + {b.numpy():.4f}")


# ==============================================================================
# Main Execution
# ==============================================================================
if __name__ == "__main__":
    demo_tensor_basics()
    demo_tensor_operations()
    demo_variables()
    demo_gradient_tape()
    demo_linear_regression_optimization()
    print("\n[Day 72 Execution Completed Successfully!]")
