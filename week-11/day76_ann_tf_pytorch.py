"""
================================================================================
GeeksforGeeks Deep Learning Course
Week 11 - Day 76: ANN in TensorFlow and PyTorch
================================================================================
Topic: Building and Benchmarking Identical Artificial Neural Networks in TF & PyTorch

Key Concepts Covered:
1. Equivalent Architecture Definition: TF Sequential API vs PyTorch nn.Module
2. Data Preprocessing & Batch Iteration
3. Training Loops, Loss Calculation, & Optimization in Both Frameworks
4. Performance Metrics & Convergence Comparison Table
================================================================================
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['OMP_NUM_THREADS'] = '1'

import time
import numpy as np
import tensorflow as tf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(f" {title.upper()} ")
    print("=" * 80)


# ==============================================================================
# SECTION 1: Synthetic Dataset Generation
# ==============================================================================
def create_synthetic_data():
    np.random.seed(42)
    torch.manual_seed(42)
    tf.random.set_seed(42)

    num_samples = 1200
    num_features = 20
    num_classes = 10

    # Generate synthetic multiclass data
    X = np.random.randn(num_samples, num_features).astype(np.float32)
    W_true = np.random.randn(num_features, num_classes).astype(np.float32)
    logits = X @ W_true
    y = np.argmax(logits, axis=1)

    # Train-test split (1000 train, 200 test)
    X_train, X_test = X[:1000], X[1000:]
    y_train, y_test = y[:1000], y[1000:]

    return X_train, y_train, X_test, y_test


# ==============================================================================
# SECTION 2: TensorFlow / Keras Implementation
# ==============================================================================
def build_and_train_tf(X_train, y_train, X_test, y_test, epochs=10, batch_size=32):
    print_header("1. TensorFlow / Keras Model Training")

    tf_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(20,)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(10)  # Logits output
    ])

    tf_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )

    print("TensorFlow Architecture Summary:")
    tf_model.summary()

    start_time = time.time()
    history = tf_model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0
    )
    total_time = time.time() - start_time

    test_loss, test_acc = tf_model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTensorFlow Training Completed in {total_time:.4f}s")
    print(f"Final Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}%")

    return history.history['loss'], history.history['accuracy'], total_time, test_acc


# ==============================================================================
# SECTION 3: PyTorch Implementation
# ==============================================================================
class PyTorchANN(nn.Module):
    def __init__(self, in_features=20, hidden1=64, hidden2=32, out_classes=10):
        super(PyTorchANN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(in_features, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, out_classes)
        )

    def forward(self, x):
        return self.network(x)


def build_and_train_pytorch(X_train, y_train, X_test, y_test, epochs=10, batch_size=32):
    print_header("2. PyTorch Model Training")

    device = torch.device("cpu")
    model = PyTorchANN().to(device)

    # Convert data to PyTorch Tensors
    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    X_test_tensor = torch.from_numpy(X_test).to(device)
    y_test_tensor = torch.from_numpy(y_test).long().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    print("PyTorch Architecture Structure:\n", model)

    loss_history = []
    acc_history = []

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * batch_X.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == batch_y).sum().item()
            total += batch_y.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        loss_history.append(epoch_loss)
        acc_history.append(epoch_acc)

    total_time = time.time() - start_time

    # Evaluate on test set
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_tensor)
        test_loss = criterion(test_outputs, y_test_tensor).item()
        _, test_preds = torch.max(test_outputs, 1)
        test_acc = (test_preds == y_test_tensor).float().mean().item()

    print(f"\nPyTorch Training Completed in {total_time:.4f}s")
    print(f"Final Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}%")

    return loss_history, acc_history, total_time, test_acc


# ==============================================================================
# SECTION 4: Framework Comparison Matrix
# ==============================================================================
def compare_frameworks():
    X_train, y_train, X_test, y_test = create_synthetic_data()

    epochs = 15
    tf_losses, tf_accs, tf_time, tf_test_acc = build_and_train_tf(X_train, y_train, X_test, y_test, epochs=epochs)
    pt_losses, pt_accs, pt_time, pt_test_acc = build_and_train_pytorch(X_train, y_train, X_test, y_test, epochs=epochs)

    print_header("3. Framework Comparison Summary")
    header = f"{'Epoch':<6} | {'TF Loss':<10} | {'PT Loss':<10} | {'TF Train Acc':<12} | {'PT Train Acc':<12}"
    print(header)
    print("-" * len(header))

    for ep in range(epochs):
        print(f"{ep+1:<6d} | {tf_losses[ep]:<10.4f} | {pt_losses[ep]:<10.4f} | {tf_accs[ep]*100:<11.2f}% | {pt_accs[ep]*100:<11.2f}%")

    print("-" * len(header))
    print(f"Total Time  | TF: {tf_time:.4f}s | PyTorch: {pt_time:.4f}s")
    print(f"Test Acc    | TF: {tf_test_acc*100:.2f}% | PyTorch: {pt_test_acc*100:.2f}%")


# ==============================================================================
# Main Execution
# ==============================================================================
if __name__ == "__main__":
    compare_frameworks()
    print("\n[Day 76 Execution Completed Successfully!]")
