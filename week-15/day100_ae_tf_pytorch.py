"""
Day 100: AutoEncoder with TensorFlow & PyTorch
Topic: Autoencoder implementation in both frameworks
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

(X_train, _), (X_test, _) = tf.keras.datasets.mnist.load_data()
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
X_train_f = X_train.reshape(-1, 784)
X_test_f = X_test.reshape(-1, 784)

encoder = models.Sequential([
    layers.Dense(256, activation='relu', input_shape=(784,)),
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu')
])
decoder = models.Sequential([
    layers.Dense(64, activation='relu', input_shape=(32,)),
    layers.Dense(128, activation='relu'),
    layers.Dense(256, activation='relu'),
    layers.Dense(784, activation='sigmoid')
])
autoencoder = models.Sequential([encoder, decoder])
autoencoder.compile(optimizer='adam', loss='mse')
print("TensorFlow Autoencoder: 784->256->128->64->32->64->128->256->784")
autoencoder.fit(X_train_f, X_train_f, epochs=10, batch_size=256, validation_split=0.1, verbose=1)

reconstructed = autoencoder.predict(X_test_f[:10])
mse = np.mean((X_test_f[:10] - reconstructed) ** 2)
print(f"Reconstruction MSE: {mse:.6f}")
latent = encoder.predict(X_test_f[:5])
print(f"Latent space shape: {latent.shape}")

print("\nPyTorch equivalent:")
print("  encoder = nn.Sequential(Linear(784,256), ReLU(), Linear(256,128), ReLU(), Linear(128,64), ReLU(), Linear(64,32))")
print("  decoder = nn.Sequential(Linear(32,64), ReLU(), Linear(64,128), ReLU(), Linear(128,256), ReLU(), Linear(256,784), Sigmoid())")
print("\nKey: Encoder compresses, Decoder reconstructs, Bottleneck forces meaningful representations")
