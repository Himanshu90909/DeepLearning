"""
Day 86: Building CNN
Topic: CNN architecture in TF/Keras on CIFAR-10
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
X_train, y_train = X_train[:5000], y_train[:5000]
X_test, y_test = X_test[:1000], y_test[:1000]

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()
model.fit(X_train, y_train, epochs=5, batch_size=64, validation_split=0.15, verbose=1)
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc:.4f}")

# --- PyTorch CNN equivalent ---
print("\nPyTorch CNN equivalent:")
print("  Conv2d(3,32,3) -> ReLU -> MaxPool2d(2)")
print("  Conv2d(32,64,3) -> ReLU -> MaxPool2d(2)")
print("  Conv2d(64,64,3) -> ReLU -> Flatten")
print("  Linear(64*8*8, 64) -> ReLU -> Dropout(0.5) -> Linear(64, 10)")
print("\nKey: Conv->Pool->Conv->Pool->Conv->Flatten->Dense->Output")
