"""
Day 106: Use Cases of GANs
Topic: GAN applications - image generation, data augmentation, art
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

print("GAN Applications:")
print("=" * 60)

applications = """
1. IMAGE GENERATION
   - Face generation (StyleGAN, StyleGAN2, StyleGAN3)
   - Art generation (Artbreeder, AI art)
   - Photo enhancement (super-resolution, GAN-based upscaling)
   - Deepfakes (face swapping, lip sync)

2. DATA AUGMENTATION
   - Medical imaging: generate synthetic training data
   - Imbalanced datasets: generate minority class samples
   - Text-to-image: DALL-E, Stable Diffusion (diffusion models)

3. DOMAIN ADAPTATION
   - Day-to-night conversion (autonomous driving)
   - Sim-to-real (robotics, game development)
   - Satellite imagery enhancement

4. IMAGE-TO-IMAGE TRANSLATION
   - Sketch-to-photo, photo-to-painting
   - Black-white to color (CycleGAN)
   - Medical: MRI to CT scan translation

5. VIDEO & AUDIO
   - Video prediction, frame interpolation
   - Deepfake videos, talking heads
   - Music generation (MuseGAN), voice synthesis
"""
print(applications)

# --- GAN data augmentation demo ---
latent_dim = 100
generator = models.Sequential([
    layers.Dense(128, activation='relu', input_shape=(latent_dim,)),
    layers.Dense(256, activation='relu'),
    layers.Dense(784, activation='tanh'),
    layers.Reshape((28, 28, 1))
])
synthetic = generator.predict(np.random.randn(100, latent_dim), verbose=0)
print(f"Generated 100 synthetic images: {synthetic.shape}")

# --- Evaluation metrics ---
print("\nGAN Evaluation Metrics:")
print("  FID (Frechet Inception Distance): Lower is better")
print("  IS (Inception Score): Higher = better quality + diversity")
print("  Precision/Recall: Quality and coverage of data manifold")

# --- Challenges ---
print("\nGAN Challenges:")
print("  - Mode collapse: generator produces limited variety")
print("  - Training instability: G and D oscillate without converging")
print("  - Solutions: WGAN, WGAN-GP, spectral normalization")

print("\nModern Alternatives:")
print("  - Diffusion Models (DDPM): stable training, high quality")
print("  - VAEs: probabilistic generation, stable but blurry")
print("  - Flow Models: invertible, exact likelihood")
