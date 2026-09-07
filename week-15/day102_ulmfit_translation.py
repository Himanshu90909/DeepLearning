"""
Day 102: Fine-tuning Language Models with ULMFiT & Machine Translation with Transformer
Topic: ULMFiT approach, transformer-based translation
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

print("ULMFiT (Universal Language Model Fine-tuning):")
print("=" * 55)
print("""
Three stages:
1. General-domain LM pretraining: Train on large text corpus (Wikipedia)
2. Target task LM fine-tuning: Fine-tune on target domain text
   - Discriminative fine-tuning (different LR per layer)
   - Slanted triangular learning rates
3. Target task classification: Fine-tune with classifier head
   - Gradual unfreezing (unfreeze one layer at a time)
""")

# --- Simple Transformer for Translation ---
vocab_size = 1000
max_len = 20
embed_dim = 64
num_heads = 4
ff_dim = 128

encoder_input = layers.Input(shape=(max_len,))
enc_emb = layers.Embedding(vocab_size, embed_dim)(encoder_input)
enc_pos = layers.Embedding(max_len, embed_dim)(tf.range(max_len))
enc_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)(enc_emb + enc_pos, enc_emb + enc_pos)
enc_out = layers.Dense(ff_dim, activation='relu')(enc_out)
enc_out = layers.GlobalAveragePooling1D()(enc_out)

decoder_input = layers.Input(shape=(max_len,))
dec_emb = layers.Embedding(vocab_size, embed_dim)(decoder_input)
dec_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)(dec_emb, dec_emb)
dec_out = layers.Concatenate()([dec_out, tf.expand_dims(enc_out, 1)])
dec_out = layers.Dense(ff_dim, activation='relu')(dec_out)
dec_out = layers.Dense(vocab_size, activation='softmax')(dec_out)

model = models.Model([encoder_input, decoder_input], dec_out)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
print(f"Transformer Translation Model params: {model.count_params():,}")

# Simulate training
X_enc = np.random.randint(0, vocab_size, (100, max_len))
X_dec = np.random.randint(0, vocab_size, (100, max_len))
y = np.random.randint(0, vocab_size, (100, max_len, 1))
model.fit([X_enc, X_dec], y, epochs=3, verbose=1)

print("\nFine-tuning Strategies:")
print("  Gradual unfreezing    : Unfreeze one layer at a time from top to bottom")
print("  Discriminative LR     : Higher LR for top layers, lower for bottom")
print("  STLR (Slanted Triangular): LR rises then decays linearly")

print("\nKey: ULMFiT = 3-stage LM fine-tuning, Transformer = self-attention for seq2seq")
