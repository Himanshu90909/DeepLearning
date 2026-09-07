"""
Day 101: Types of Autoencoders
Topic: Denoising, Sparse, Variational (VAE), Contractive autoencoders
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

(X_train, _), (_, _) = tf.keras.datasets.mnist.load_data()
X_train = X_train.astype('float32') / 255.0
X_train_f = X_train.reshape(-1, 784)[:5000]

# --- 1. Denoising Autoencoder ---
noise = 0.3
X_noisy = X_train_f + noise * np.random.randn(*X_train_f.shape)
X_noisy = np.clip(X_noisy, 0, 1)

dae = models.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),
    layers.Dense(64, activation='relu'),
    layers.Dense(128, activation='relu'),
    layers.Dense(784, activation='sigmoid')
])
dae.compile(optimizer='adam', loss='binary_crossentropy')
dae.fit(X_noisy, X_train_f, epochs=5, batch_size=128, verbose=1)
print("Denoising AE: trained to remove noise from corrupted inputs")

# --- 2. Sparse Autoencoder (L1 regularization) ---
sae = models.Sequential([
    layers.Dense(64, activation='relu', activity_regularizer=tf.keras.regularizers.l1(1e-4), input_shape=(784,)),
    layers.Dense(784, activation='sigmoid')
])
sae.compile(optimizer='adam', loss='mse')
sae.fit(X_train_f, X_train_f, epochs=5, batch_size=128, verbose=1)
print("Sparse AE: L1 penalty encourages sparse latent representations")

# --- 3. Variational Autoencoder (VAE) ---
latent_dim = 32

class VAE(tf.keras.Model):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.encoder_dense = layers.Dense(128, activation='relu')
        self.z_mean = layers.Dense(latent_dim)
        self.z_log_var = layers.Dense(latent_dim)
        self.decoder = models.Sequential([
            layers.Dense(128, activation='relu', input_shape=(latent_dim,)),
            layers.Dense(784, activation='sigmoid')
        ])
    def call(self, x):
        h = self.encoder_dense(x)
        z_mean = self.z_mean(h)
        z_log_var = self.z_log_var(h)
        eps = tf.random.normal(tf.shape(z_mean))
        z = z_mean + tf.exp(0.5 * z_log_var) * eps
        return self.decoder(z)

vae = VAE(latent_dim)
vae.compile(optimizer='adam', loss='mse')
vae.fit(X_train_f, X_train_f, epochs=5, batch_size=128, verbose=1)
print("VAE: learns probability distribution (mean + variance) in latent space")

print("\nKey Concepts:")
print("- Denoising AE: input corrupted with noise, target is clean input")
print("- Sparse AE: L1/L2 penalty on hidden activations for sparse coding")
print("- VAE: probabilistic latent space, KL divergence + reconstruction loss")
print("- Contractive AE: penalizes sensitivity to input variations (Jacobian norm)")
print("- VAE can generate new samples by sampling from learned distribution")
