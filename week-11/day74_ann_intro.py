"""
================================================================================
GeeksforGeeks Deep Learning Course
Week 11 - Day 74: Introduction to Artificial Neural Networks
================================================================================
Topic: ANN Architecture, Layer Operations, Vectorized Forward Pass, and Loss Functions

Key Concepts Covered:
1. Artificial Neural Network (ANN) Structural Components
2. Vectorized Forward Pass Equations from Scratch in NumPy
3. Custom Modular Layer & Network Classes
4. Loss Functions: MSE, Binary Cross-Entropy (BCE), Categorical Cross-Entropy (CCE)
5. Forward Pass Inference on Synthetic Multiclass Dataset
================================================================================
"""

import numpy as np


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(f" {title.upper()} ")
    print("=" * 80)


# ==============================================================================
# SECTION 1: Activation Functions & Loss Functions from Scratch
# ==============================================================================
def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0, z)


def softmax(z: np.ndarray) -> np.ndarray:
    exp_z = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)))


def categorical_cross_entropy(y_true_onehot: np.ndarray, y_pred: np.ndarray) -> float:
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return float(-np.mean(np.sum(y_true_onehot * np.log(y_pred), axis=-1)))


# ==============================================================================
# SECTION 2: Modular Neural Network Layer Implementation
# ==============================================================================
class DenseLayer:
    """
    Fully Connected (Dense) Layer:
    Performs affine transformation: Z = X @ W + b
    followed by activation function A = activation(Z)
    """
    def __init__(self, in_features: int, out_features: int, activation: str = "relu"):
        # He / Xavier initialization
        if activation in ["relu", "leaky_relu"]:
            limit = np.sqrt(2.0 / in_features)
        else:
            limit = np.sqrt(1.0 / in_features)

        self.W = np.random.randn(in_features, out_features) * limit
        self.b = np.zeros((1, out_features))
        self.activation_name = activation

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.Z = np.dot(X, self.W) + self.b
        if self.activation_name == "relu":
            self.A = relu(self.Z)
        elif self.activation_name == "sigmoid":
            self.A = sigmoid(self.Z)
        elif self.activation_name == "softmax":
            self.A = softmax(self.Z)
        elif self.activation_name == "linear":
            self.A = self.Z
        else:
            raise ValueError(f"Unknown activation: {self.activation_name}")
        return self.A


class ArtificialNeuralNetwork:
    """
    Modular Artificial Neural Network assembled from DenseLayers
    """
    def __init__(self):
        self.layers = []

    def add(self, layer: DenseLayer) -> None:
        self.layers.append(layer)

    def forward(self, X: np.ndarray) -> np.ndarray:
        out = X
        for i, layer in enumerate(self.layers):
            out = layer.forward(out)
        return out


# ==============================================================================
# SECTION 3: Demonstrating Forward Pass & Loss Computation
# ==============================================================================
def demo_ann_forward_pass():
    print_header("1. Vectorized Forward Pass from Scratch")

    np.random.seed(42)

    # Synthetic Dataset: 5 samples, 4 features
    num_samples = 5
    num_features = 4
    num_classes = 3

    X = np.random.randn(num_samples, num_features)
    y_true_labels = np.array([0, 1, 2, 0, 1])
    y_true_onehot = np.eye(num_classes)[y_true_labels]

    print(f"Input Data X shape: {X.shape}")
    print(f"Ground Truth Labels: {y_true_labels}")

    # Build 3-Layer ANN Architecture: 4 -> 8 (ReLU) -> 6 (ReLU) -> 3 (Softmax)
    model = ArtificialNeuralNetwork()
    model.add(DenseLayer(in_features=4, out_features=8, activation="relu"))
    model.add(DenseLayer(in_features=8, out_features=6, activation="relu"))
    model.add(DenseLayer(in_features=6, out_features=3, activation="softmax"))

    # Execute Forward Pass
    y_pred_probs = model.forward(X)

    print("\nLayer Dimensions:")
    for i, layer in enumerate(model.layers):
        print(f"  Layer {i+1}: W={layer.W.shape}, b={layer.b.shape}, Activation={layer.activation_name}")

    print("\nPredicted Output Probabilities (Softmax):")
    print(np.round(y_pred_probs, 4))
    print(f"Row sums (check softmax normalization): {np.sum(y_pred_probs, axis=1)}")

    # Predicted class labels
    predicted_classes = np.argmax(y_pred_probs, axis=1)
    print(f"Predicted Class Indices: {predicted_classes}")

    # Compute Categorical Cross Entropy Loss
    loss = categorical_cross_entropy(y_true_onehot, y_pred_probs)
    print(f"Categorical Cross-Entropy Loss: {loss:.6f}")


# ==============================================================================
# SECTION 4: Loss Functions Comparison
# ==============================================================================
def demo_loss_functions():
    print_header("2. Loss Functions Evaluation")

    # Target binary values
    y_true_bin = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    y_pred_bin_good = np.array([0.9, 0.1, 0.85, 0.95, 0.05])
    y_pred_bin_bad = np.array([0.1, 0.9, 0.2, 0.1, 0.8])

    print("Binary Classification Scenario:")
    print(f"  Good Predictions BCE Loss: {binary_cross_entropy(y_true_bin, y_pred_bin_good):.4f}")
    print(f"  Bad Predictions BCE Loss:  {binary_cross_entropy(y_true_bin, y_pred_bin_bad):.4f}")

    print("\nRegression Scenario (MSE):")
    y_true_reg = np.array([10.0, 20.0, 30.0])
    y_pred_reg = np.array([11.0, 19.5, 28.0])
    print(f"  True Values: {y_true_reg}")
    print(f"  Pred Values: {y_pred_reg}")
    print(f"  MSE Loss:    {mean_squared_error(y_true_reg, y_pred_reg):.4f}")


# ==============================================================================
# Main Execution
# ==============================================================================
if __name__ == "__main__":
    demo_ann_forward_pass()
    demo_loss_functions()
    print("\n[Day 74 Execution Completed Successfully!]")
