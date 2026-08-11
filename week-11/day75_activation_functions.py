"""
================================================================================
GeeksforGeeks Deep Learning Course
Week 11 - Day 75: Activation Functions
================================================================================
Topic: Sigmoid, Tanh, ReLU, Leaky ReLU, Softmax, ELU, GELU with Derivatives & Plots

Key Concepts Covered:
1. Mathematical Definitions and First Derivatives of Common Activation Functions
2. Vanishing and Exploding Gradient Analysis
3. Non-saturating Activations (ReLU, Leaky ReLU, ELU, GELU)
4. Plotting and Visualization saving to file
================================================================================
"""

import matplotlib
matplotlib.use('Agg')  # Headless backend for image saving
import matplotlib.pyplot as plt
import numpy as np


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(f" {title.upper()} ")
    print("=" * 80)


# ==============================================================================
# SECTION 1: Mathematical Activation Implementations and Derivatives
# ==============================================================================
class ActivationFunctions:
    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    @staticmethod
    def sigmoid_grad(z: np.ndarray) -> np.ndarray:
        s = ActivationFunctions.sigmoid(z)
        return s * (1.0 - s)

    @staticmethod
    def tanh(z: np.ndarray) -> np.ndarray:
        return np.tanh(z)

    @staticmethod
    def tanh_grad(z: np.ndarray) -> np.ndarray:
        return 1.0 - np.tanh(z) ** 2

    @staticmethod
    def relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0, z)

    @staticmethod
    def relu_grad(z: np.ndarray) -> np.ndarray:
        return np.where(z > 0, 1.0, 0.0)

    @staticmethod
    def leaky_relu(z: np.ndarray, alpha: float = 0.1) -> np.ndarray:
        return np.where(z > 0, z, alpha * z)

    @staticmethod
    def leaky_relu_grad(z: np.ndarray, alpha: float = 0.1) -> np.ndarray:
        return np.where(z > 0, 1.0, alpha)

    @staticmethod
    def elu(z: np.ndarray, alpha: float = 1.0) -> np.ndarray:
        return np.where(z > 0, z, alpha * (np.exp(np.clip(z, -500, 500)) - 1.0))

    @staticmethod
    def elu_grad(z: np.ndarray, alpha: float = 1.0) -> np.ndarray:
        e = ActivationFunctions.elu(z, alpha)
        return np.where(z > 0, 1.0, e + alpha)

    @staticmethod
    def gelu(z: np.ndarray) -> np.ndarray:
        # High precision approximation of GELU
        return 0.5 * z * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (z + 0.044715 * (z ** 3))))

    @staticmethod
    def gelu_grad(z: np.ndarray) -> np.ndarray:
        # Finite difference derivative for exact numerical gradient of GELU
        eps = 1e-5
        return (ActivationFunctions.gelu(z + eps) - ActivationFunctions.gelu(z - eps)) / (2 * eps)

    @staticmethod
    def softmax(z: np.ndarray) -> np.ndarray:
        exp_z = np.exp(z - np.max(z, axis=-1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


# ==============================================================================
# SECTION 2: Evaluation and Visual Comparison
# ==============================================================================
def plot_activation_functions(output_path: str = "deeplearning/week-11/day75_activations.png"):
    print_header("1. Generating Activation Function Plots & Derivatives")

    z = np.linspace(-5, 5, 500)
    af = ActivationFunctions

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("Deep Learning Activation Functions & Their Derivatives", fontsize=16, fontweight='bold')

    activations = [
        ("Sigmoid", af.sigmoid(z), af.sigmoid_grad(z), axes[0, 0]),
        ("Tanh", af.tanh(z), af.tanh_grad(z), axes[0, 1]),
        ("ReLU", af.relu(z), af.relu_grad(z), axes[0, 2]),
        ("Leaky ReLU (α=0.1)", af.leaky_relu(z), af.leaky_relu_grad(z), axes[1, 0]),
        ("ELU (α=1.0)", af.elu(z), af.elu_grad(z), axes[1, 1]),
        ("GELU", af.gelu(z), af.gelu_grad(z), axes[1, 2]),
    ]

    for title, y, grad, ax in activations:
        ax.plot(z, y, label="f(z)", color="blue", linewidth=2)
        ax.plot(z, grad, label="f'(z)", color="red", linestyle="--", linewidth=2)
        ax.axhline(0, color="gray", linestyle=":", alpha=0.6)
        ax.axvline(0, color="gray", linestyle=":", alpha=0.6)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")
        ax.set_xlabel("z")
        ax.set_ylabel("Activation / Gradient")

    plt.tight_layout()
    plt.subplots_adjust(top=0.9)
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Plot saved successfully to '{output_path}'")


# ==============================================================================
# SECTION 3: Summary Comparison Table
# ==============================================================================
def summarize_activations():
    print_header("2. Activation Functions Comparison Summary")

    summary = """
    +---------------+-------------------------------+----------------+-------------------------------------+
    | Function      | Output Range                  | Zero-Centered? | Primary Use Case / Characteristics  |
    +---------------+-------------------------------+----------------+-------------------------------------+
    | Sigmoid       | (0, 1)                        | No             | Binary Classification Output Layer  |
    | Tanh          | (-1, 1)                       | Yes            | Hidden Layers (Saturates at extremes|
    | ReLU          | [0, ∞)                        | No             | Standard Hidden Layers (Fast, Sparse)|
    | Leaky ReLU    | (-∞, ∞)                       | Near Zero      | Prevents "Dying ReLU" neuron problem|
    | ELU           | (-α, ∞)                       | Near Zero      | Smooth negative regime, robust noise|
    | GELU          | (~-0.17, ∞)                   | Near Zero      | Modern Transformers (BERT, GPT, ViT)|
    | Softmax       | (0, 1) [Sum across dim = 1.0] | No             | Multiclass Classification Output    |
    +---------------+-------------------------------+----------------+-------------------------------------+
    """
    print(summary)


# ==============================================================================
# Main Execution
# ==============================================================================
if __name__ == "__main__":
    plot_activation_functions()
    summarize_activations()
    print("\n[Day 75 Execution Completed Successfully!]")
