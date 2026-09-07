"""
Day 90: Bidirectional RNNs
Topic: Forward and backward processing
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

model = models.Sequential([
    layers.Bidirectional(layers.SimpleRNN(64, return_sequences=True), input_shape=(10, 8)),
    layers.Bidirectional(layers.SimpleRNN(32)),
    layers.Dense(5, activation='softmax')
])
model.summary()

np.random.seed(42)
X = np.random.randn(200, 15, 8)
y = np.random.randint(0, 5, 200)

uni = models.Sequential([layers.SimpleRNN(64, input_shape=(15, 8)), layers.Dense(5, activation='softmax')])
uni.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
uni.fit(X, y, epochs=5, verbose=0)
print(f"Unidirectional accuracy: {uni.evaluate(X, y, verbose=0)[1]:.4f}")

bi = models.Sequential([layers.Bidirectional(layers.SimpleRNN(64), input_shape=(15, 8)), layers.Dense(5, activation='softmax')])
bi.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
bi.fit(X, y, epochs=5, verbose=0)
print(f"Bidirectional accuracy: {bi.evaluate(X, y, verbose=0)[1]:.4f}")

print("\nKey: Bidirectional reads both directions, each position has past+future context")
print("Use for: text classification, NER, sentiment (NOT real-time generation)")
