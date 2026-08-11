"""
================================================================================
GeeksforGeeks Deep Learning Course
Week 11 - Day 71: Neural Networks
================================================================================
Topic: Biological vs Artificial Neurons, McCulloch-Pitts Model, Perceptron from Scratch

Key Concepts Covered:
1. Biological vs Artificial Neurons (Structural & Functional Analogy)
2. McCulloch-Pitts (MP) Neuron Model (Threshold Logic Unit)
3. Rosenblatt Perceptron Implementation from Scratch
4. Training Perceptron on Linearly Separable Gates (AND, OR)
5. Non-linear Separability & The XOR Problem Limitation
================================================================================
"""

import numpy as np


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(f" {title.upper()} ")
    print("=" * 80)


# ==============================================================================
# SECTION 1: Biological vs Artificial Neurons
# ==============================================================================
def discuss_biological_vs_artificial():
    print_header("1. Biological vs Artificial Neurons")
    comparison = """
    +-----------------------+----------------------------------+------------------------------------+
    | Component             | Biological Neuron                | Artificial Neuron (Node)           |
    +-----------------------+----------------------------------+------------------------------------+
    | Input Handler         | Dendrites                        | Inputs (x1, x2, ..., xn)           |
    | Signal Weighting      | Synaptic Strengths               | Weights (w1, w2, ..., wn)          |
    | Integration Center    | Soma / Cell Body                 | Weighted Sum + Bias (z = ∑w_i*x_i + b)
    | Processing / Trigger  | Action Potential Threshold       | Activation Function σ(z)           |
    | Output Transmission   | Axon / Axon Terminals            | Output / Activation (a = σ(z))     |
    +-----------------------+----------------------------------+------------------------------------+
    """
    print(comparison)


# ==============================================================================
# SECTION 2: McCulloch-Pitts (MP) Neuron Implementation
# ==============================================================================
class McCullochPittsNeuron:
    """
    McCulloch-Pitts (1943) Neuron:
    - Inputs: Binary (0 or 1)
    - Weights: Fixed (+1 for excitatory, -1 or inhibitory)
    - Aggregation: Sum of binary inputs
    - Output: 1 if sum >= threshold theta, else 0
    """
    def __init__(self, threshold: int, inhibit_indices: list = None):
        self.threshold = threshold
        self.inhibit_indices = inhibit_indices if inhibit_indices else []

    def predict(self, x: np.ndarray) -> int:
        # If any inhibitory input is active (1), output is 0 immediately
        for idx in self.inhibit_indices:
            if x[idx] == 1:
                return 0
        total = np.sum(x)
        return 1 if total >= self.threshold else 0


def demo_mcculloch_pitts():
    print_header("2. McCulloch-Pitts Neuron Model")
    
    # 2-input AND gate: threshold = 2
    and_neuron = McCullochPittsNeuron(threshold=2)
    # 2-input OR gate: threshold = 1
    or_neuron = McCullochPittsNeuron(threshold=1)
    # NOT gate: 1 input with inhibitory behavior
    not_neuron = McCullochPittsNeuron(threshold=0, inhibit_indices=[0])

    inputs_2bit = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

    print("--- MP Neuron: AND Gate ---")
    for x in inputs_2bit:
        print(f"Input: {x} -> Output: {and_neuron.predict(x)}")

    print("\n--- MP Neuron: OR Gate ---")
    for x in inputs_2bit:
        print(f"Input: {x} -> Output: {or_neuron.predict(x)}")

    print("\n--- MP Neuron: NOT Gate ---")
    inputs_1bit = np.array([[0], [1]])
    for x in inputs_1bit:
        print(f"Input: {x} -> Output: {not_neuron.predict(x)}")


# ==============================================================================
# SECTION 3: Rosenblatt Perceptron from Scratch
# ==============================================================================
class Perceptron:
    """
    Rosenblatt (1958) Perceptron:
    - Real-valued inputs and weights
    - Learnable weights and bias via gradient-like update rule
    - Step Activation Function: f(z) = 1 if z >= 0 else 0
    """
    def __init__(self, input_dim: int, learning_rate: float = 0.1, epochs: int = 20):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = np.zeros(input_dim)
        self.bias = 0.0

    def step_activation(self, z: np.ndarray) -> np.ndarray:
        return np.where(z >= 0, 1, 0)

    def forward(self, X: np.ndarray) -> np.ndarray:
        z = np.dot(X, self.weights) + self.bias
        return self.step_activation(z)

    def fit(self, X: np.ndarray, y: np.ndarray) -> list:
        history = []
        for epoch in range(self.epochs):
            total_error = 0
            for xi, target in zip(X, y):
                output = self.forward(xi)
                error = target - output
                total_error += abs(error)
                
                # Weight update rule: w = w + lr * (y - y_hat) * x
                self.weights += self.lr * error * xi
                self.bias += self.lr * error
            history.append(total_error)
            if total_error == 0:
                print(f"Converged at epoch {epoch + 1}!")
                break
        return history


def demo_perceptron():
    print_header("3. Rosenblatt Perceptron Training")

    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    
    # Train on AND Gate
    y_and = np.array([0, 0, 0, 1])
    print("\nTraining Perceptron on AND Gate:")
    p_and = Perceptron(input_dim=2, learning_rate=0.1, epochs=20)
    history_and = p_and.fit(X, y_and)
    print(f"Final Weights: {p_and.weights}, Final Bias: {p_and.bias:.4f}")
    print(f"Predictions: {p_and.forward(X)} (Targets: {y_and})")

    # Train on OR Gate
    y_or = np.array([0, 1, 1, 1])
    print("\nTraining Perceptron on OR Gate:")
    p_or = Perceptron(input_dim=2, learning_rate=0.1, epochs=20)
    history_or = p_or.fit(X, y_or)
    print(f"Final Weights: {p_or.weights}, Final Bias: {p_or.bias:.4f}")
    print(f"Predictions: {p_or.forward(X)} (Targets: {y_or})")


# ==============================================================================
# SECTION 4: The XOR Limitation (Non-linear Separability)
# ==============================================================================
def demo_xor_limitation():
    print_header("4. Limitation of Perceptron: XOR Problem")
    
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_xor = np.array([0, 1, 1, 0])

    print("Attempting to train Single Perceptron on XOR Gate...")
    p_xor = Perceptron(input_dim=2, learning_rate=0.1, epochs=20)
    history_xor = p_xor.fit(X, y_xor)

    predictions = p_xor.forward(X)
    accuracy = np.mean(predictions == y_xor) * 100

    print(f"Final Predictions: {predictions}")
    print(f"True Targets:     {y_xor}")
    print(f"Accuracy: {accuracy:.1f}%")
    print("\nExplanation:")
    print("A single perceptron creates a linear decision boundary (w1*x1 + w2*x2 + b = 0).")
    print("XOR is NOT linearly separable, so a single perceptron fails to converge.")
    print("Solution: Multi-Layer Perceptrons (MLP) with non-linear activation functions.")


# ==============================================================================
# Main Execution
# ==============================================================================
if __name__ == "__main__":
    discuss_biological_vs_artificial()
    demo_mcculloch_pitts()
    demo_perceptron()
    demo_xor_limitation()
    print("\n[Day 71 Execution Completed Successfully!]")
