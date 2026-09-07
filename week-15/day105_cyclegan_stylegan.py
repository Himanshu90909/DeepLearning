"""
Day 105: CycleGAN & StyleGAN
Topic: Cycle consistency, style transfer GAN architecture
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

print("CycleGAN Architecture:")
print("=" * 50)
print("""
Goal: Translate between two domains (horses <-> zebras) without paired data

Components:
  G_A2B: Generator (domain A -> B)
  G_B2A: Generator (domain B -> A)
  D_A:   Discriminator for domain A
  D_B:   Discriminator for domain B

Losses:
  1. Adversarial: G fools D (both directions)
  2. Cycle consistency: G_B2A(G_A2B(x)) = x and G_A2B(G_B2A(y)) = y
  3. Identity: G_A2B(y) = y (optional, preserves color)

Cycle consistency is key: ensures content preservation during style transfer
""")

# --- Simple CycleGAN generator with residual blocks ---
def build_generator():
    inputs = layers.Input(shape=(128, 128, 3))
    x = layers.Conv2D(64, 4, strides=2, padding='same', activation='relu')(inputs)
    x = layers.Conv2D(128, 4, strides=2, padding='same', activation='relu')(x)
    x = layers.Conv2D(256, 4, strides=2, padding='same', activation='relu')(x)
    for _ in range(3):
        residual = x
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.Add()([x, residual])
    x = layers.Conv2DTranspose(128, 4, strides=2, padding='same', activation='relu')(x)
    x = layers.Conv2DTranspose(64, 4, strides=2, padding='same', activation='relu')(x)
    x = layers.Conv2DTranspose(3, 4, strides=2, padding='same', activation='tanh')(x)
    return models.Model(inputs, x)

G_A2B = build_generator()
print(f"CycleGAN Generator params: {G_A2B.count_params():,}")

print("\nStyleGAN Architecture:")
print("=" * 50)
print("""
Key innovations over ProGAN:
1. Progressive growing: train at low res, gradually add layers
2. Style-based generator: inject style at each resolution level via AdaIN
3. Mapping network: latent z -> w (disentangled style space)
4. Stochastic variation: add noise for fine details (hair, freckles)

Mapping Network: z (512) -> w (512) [8-layer MLP]
Synthesis Network: constant (4x4x512) -> progressively upsampled
  - Style injected via AdaIN at each block
  - Noise injected after each convolution

StyleGAN2 improvements:
  - Weight demodulation (replace AdaIN)
  - Path length regularization
  - Remove blob/droplet artifacts
""")

print("Key Concepts:")
print("- CycleGAN: unpaired image-to-image translation with cycle consistency")
print("- Residual blocks preserve content while transferring style")
print("- StyleGAN: style injection via AdaIN, disentangled latent space")
