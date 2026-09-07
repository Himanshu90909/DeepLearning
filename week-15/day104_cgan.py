"""
Day 104: Conditional GAN
Topic: Conditional generation, label-conditioned GAN
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

latent_dim = 100
num_classes = 10
img_shape = (28, 28, 1)

# --- Conditional Generator ---
gen_input = layers.Input(shape=(latent_dim,))
label_input = layers.Input(shape=(1,), dtype='int32')
label_emb = layers.Embedding(num_classes, latent_dim)(label_input)
label_emb = layers.Flatten()(label_emb)
combined = layers.Multiply()([gen_input, label_emb])
x = layers.Dense(128, activation='relu')(combined)
x = layers.BatchNormalization()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(512, activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(784, activation='tanh')(x)
x = layers.Reshape(img_shape)(x)
generator = models.Model([gen_input, label_input], x)

# --- Conditional Discriminator ---
img_input = layers.Input(shape=img_shape)
label_input_d = layers.Input(shape=(1,), dtype='int32')
label_emb_d = layers.Embedding(num_classes, np.prod(img_shape))(label_input_d)
label_emb_d = layers.Reshape(img_shape)(label_emb_d)
combined_d = layers.Concatenate()([img_input, label_emb_d])
y = layers.Flatten()(combined_d)
y = layers.Dense(512, activation='relu')(y)
y = layers.Dropout(0.3)(y)
y = layers.Dense(256, activation='relu')(y)
y = layers.Dropout(0.3)(y)
y = layers.Dense(1, activation='sigmoid')(y)
discriminator = models.Model([img_input, label_input_d], y)
discriminator.compile(optimizer=optimizers.Adam(0.0002), loss='binary_crossentropy')

print(f"cGAN: Generator={generator.count_params():,}, Discriminator={discriminator.count_params():,}")

# --- Training ---
(X_train, y_train), _ = tf.keras.datasets.mnist.load_data()
X_train = (X_train.astype('float32') - 127.5) / 127.5
X_train = X_train.reshape(-1, 28, 28, 1)
batch_size = 64

discriminator.trainable = False
gan_noise = layers.Input(shape=(latent_dim,))
gan_label = layers.Input(shape=(1,), dtype='int32')
gan_out = discriminator([generator([gan_noise, gan_label]), gan_label])
cgan = models.Model([gan_noise, gan_label], gan_out)
cgan.compile(optimizer=optimizers.Adam(0.0002), loss='binary_crossentropy')

for epoch in range(3):
    for step in range(len(X_train) // batch_size):
        idx = np.random.randint(0, len(X_train), batch_size)
        real_imgs, real_labels = X_train[idx], y_train[idx]
        noise = np.random.randn(batch_size, latent_dim)
        fake_labels = np.random.randint(0, num_classes, batch_size)
        fake_imgs = generator.predict([noise, fake_labels], verbose=0)
        d_real = discriminator.train_on_batch([real_imgs, real_labels], np.ones(batch_size))
        d_fake = discriminator.train_on_batch([fake_imgs, fake_labels], np.zeros(batch_size))
        noise = np.random.randn(batch_size, latent_dim)
        sampled_labels = np.random.randint(0, num_classes, batch_size)
        g_loss = cgan.train_on_batch([noise, sampled_labels], np.ones(batch_size))
    print(f"  Epoch {epoch+1}: D_loss={0.5*(d_real+d_fake):.4f}, G_loss={g_loss:.4f}")

# Generate specific digits
noise = np.random.randn(5, latent_dim)
labels = np.array([0, 1, 2, 3, 4])
generated = generator.predict([noise, labels], verbose=0)
print(f"Generated digits 0-4: {generated.shape}")

print("\nKey: cGAN allows controlled generation - specify which class to generate")
