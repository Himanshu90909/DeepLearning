"""
Day 103: Generative Models & GAN
Topic: GAN architecture, generator, discriminator, adversarial training
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

latent_dim = 100

# --- Generator: noise -> fake data ---
generator = models.Sequential([
    layers.Dense(128, activation='relu', input_shape=(latent_dim,)),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dense(512, activation='relu'),
    layers.BatchNormalization(),
    layers.Dense(784, activation='tanh'),
    layers.Reshape((28, 28, 1))
])

# --- Discriminator: real vs fake ---
discriminator = models.Sequential([
    layers.Flatten(input_shape=(28, 28, 1)),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])
discriminator.compile(optimizer=optimizers.Adam(0.0002), loss='binary_crossentropy')
discriminator.trainable = False

gan_input = layers.Input(shape=(latent_dim,))
gan_output = discriminator(generator(gan_input))
gan = models.Model(gan_input, gan_output)
gan.compile(optimizer=optimizers.Adam(0.0002), loss='binary_crossentropy')

print(f"GAN: Generator={generator.count_params():,} params, Discriminator={discriminator.count_params():,} params")

# --- Training ---
(X_train, _), _ = tf.keras.datasets.mnist.load_data()
X_train = (X_train.astype('float32') - 127.5) / 127.5
batch_size = 64

for epoch in range(3):
    for step in range(len(X_train) // batch_size):
        idx = np.random.randint(0, len(X_train), batch_size)
        real = X_train[idx]
        noise = np.random.randn(batch_size, latent_dim)
        fake = generator.predict(noise, verbose=0)
        d_real = discriminator.train_on_batch(real, np.ones(batch_size))
        d_fake = discriminator.train_on_batch(fake, np.zeros(batch_size))
        noise = np.random.randn(batch_size, latent_dim)
        g_loss = gan.train_on_batch(noise, np.ones(batch_size))
    print(f"  Epoch {epoch+1}: D_loss={0.5*(d_real+d_fake):.4f}, G_loss={g_loss:.4f}")

generated = generator.predict(np.random.randn(10, latent_dim), verbose=0)
print(f"Generated images: {generated.shape}")

print("\nKey Concepts:")
print("- Generator: creates fake data from noise to fool discriminator")
print("- Discriminator: classifies real vs fake")
print("- Adversarial: G tries to fool D, D tries to catch G")
print("- Nash equilibrium: G produces realistic data, D can't distinguish")
print("- Challenges: mode collapse (G produces limited variety)")
