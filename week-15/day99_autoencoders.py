"""
GeeksforGeeks Deep Learning Course - Week 15, Day 99
Topic: Autoencoders Architecture & Latent Representation

Description:
This script provides a foundational implementation of Autoencoders. Autoencoders are 
unsupervised neural networks that compress inputs into a low-dimensional bottleneck 
latent space and then reconstruct the original input from that representation.

Key Concepts:
- Encoder Network: Mapping high-dimensional input x -> low-dimensional latent representation z = f_enc(x).
- Latent Space Bottleneck: Forces the network to learn a compressed, informative summary of data manifold.
- Decoder Network: Mapping latent code z -> reconstructed output x_hat = f_dec(z).
- Reconstruction Loss: Measures dissimilarity between x and x_hat (e.g. Mean Squared Error or Binary Cross-Entropy).

Frameworks: PyTorch and Keras
"""

import os
os.environ["KERAS_BACKEND"] = "torch"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import keras
import torch
import torch.nn as nn
import torch.optim as optim

np.random.seed(42)
torch.manual_seed(42)

# ==========================================
# 1. Synthetic High-Dimensional Data
# ==========================================
print("=== 1. Generating High-Dimensional Synthetic Data ===")

# Synthetic data generated from 3 underlying latent factors expanded into 20 dimensions
n_samples = 500
input_dim = 20
latent_dim = 3

factors = np.random.randn(n_samples, latent_dim).astype(np.float32)
projection = np.random.randn(latent_dim, input_dim).astype(np.float32)
X_raw = np.dot(factors, projection) + np.random.normal(0, 0.1, (n_samples, input_dim)).astype(np.float32)

# Normalize data to [0, 1] range
X_scaled = (X_raw - X_raw.min(axis=0)) / (X_raw.max(axis=0) - X_raw.min(axis=0) + 1e-8)

print(f"Original Input Matrix Shape: {X_scaled.shape}")
print(f"Target Latent Compression Dim: {latent_dim}")


# ==========================================
# 2. PyTorch Autoencoder Implementation
# ==========================================
print("\n=== 2. PyTorch Autoencoder Implementation ===")

class PyTorchAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(PyTorchAutoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 12),
            nn.ReLU(),
            nn.Linear(12, latent_dim),
            nn.ReLU()
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 12),
            nn.ReLU(),
            nn.Linear(12, input_dim),
            nn.Sigmoid()  # Reconstructs normalized values in range [0, 1]
        )

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z

pt_ae = PyTorchAutoencoder(input_dim, latent_dim)
criterion = nn.MSELoss()
optimizer = optim.Adam(pt_ae.parameters(), lr=0.01)

X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

print("\nTraining PyTorch Autoencoder...")
pt_ae.train()
for epoch in range(1, 21):
    optimizer.zero_grad()
    x_recon, z_code = pt_ae(X_tensor)
    loss = criterion(x_recon, X_tensor)
    loss.backward()
    optimizer.step()
    if epoch % 5 == 0:
        print(f"Epoch {epoch:02d}/20 - PyTorch Reconstruction MSE Loss: {loss.item():.6f}")

# Extract sample latent code and reconstruction error
pt_ae.eval()
with torch.no_grad():
    sample_x = X_tensor[0:1]
    recon_sample, latent_code = pt_ae(sample_x)

print(f"\nSample Input Vector (first 5 features):        {sample_x[0, :5].numpy().round(4)}")
print(f"Reconstructed Vector (first 5 features):       {recon_sample[0, :5].numpy().round(4)}")
print(f"Latent Representation Code z (dim={latent_dim}): {latent_code[0].numpy().round(4)}")


# ==========================================
# 3. Keras Autoencoder Implementation
# ==========================================
print("\n=== 3. Keras Autoencoder Implementation ===")

# Encoder
inputs = keras.layers.Input(shape=(input_dim,))
encoded = keras.layers.Dense(12, activation='relu')(inputs)
latent_space = keras.layers.Dense(latent_dim, activation='relu', name='latent_bottleneck')(encoded)

# Decoder
decoded = keras.layers.Dense(12, activation='relu')(latent_space)
outputs = keras.layers.Dense(input_dim, activation='sigmoid')(decoded)

keras_ae = keras.Model(inputs=inputs, outputs=outputs, name="Autoencoder")
keras_encoder = keras.Model(inputs=inputs, outputs=latent_space, name="Encoder")

keras_ae.compile(optimizer=keras.optimizers.Adam(0.01), loss='mse')

print("\n--- Keras Model Summary ---")
keras_ae.summary()

k_hist = keras_ae.fit(X_scaled, X_scaled, epochs=20, batch_size=32, verbose=0)
print(f"Final Keras Autoencoder Training Loss: {k_hist.history['loss'][-1]:.6f}")

k_recon = keras_ae.predict(X_scaled[0:1], verbose=0)
k_latent = keras_encoder.predict(X_scaled[0:1], verbose=0)

print(f"\nKeras Reconstructed Sample (first 5 features): {k_recon[0, :5].round(4)}")
print(f"Keras Latent Vector z:                        {k_latent[0].round(4)}")

print("=== Day 99 Completed Successfully ===")
