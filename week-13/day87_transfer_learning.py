"""
Day 87: Transfer Learning and Fine Tuning
Topic: VGG16/ResNet feature extraction vs fine-tuning
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import VGG16, ResNet50

# --- Feature Extraction (frozen base) ---
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(32, 32, 3))
base_model.trainable = False
model_fe = models.Sequential([
    base_model, layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'), layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])
model_fe.compile(optimizer=optimizers.Adam(0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
print(f"Feature Extraction: trainable params={sum(np.prod(w.shape) for w in model_fe.trainable_weights):,}")

# --- Fine-tuning (unfreeze top layers) ---
base_model_ft = VGG16(weights='imagenet', include_top=False, input_shape=(32, 32, 3))
base_model_ft.trainable = True
for layer in base_model_ft.layers[:-4]:
    layer.trainable = False
model_ft = models.Sequential([
    base_model_ft, layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'), layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])
model_ft.compile(optimizer=optimizers.Adam(0.0001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
print(f"Fine-tuning: trainable params={sum(np.prod(w.shape) for w in model_ft.trainable_weights):,}")

# --- ResNet50 ---
resnet = ResNet50(weights='imagenet', include_top=False, input_shape=(32, 32, 3))
print(f"ResNet50: {len(resnet.layers)} layers, {resnet.count_params():,} params")

# --- Strategies comparison ---
print("\nTransfer Learning Strategies:")
print("-" * 60)
print("  Feature Extraction   : Freeze entire base, train only new head (fast)")
print("  Fine-tuning          : Unfreeze top layers, lower LR (10x smaller)")
print("  Full fine-tuning      : Unfreeze all layers (highest overfitting risk)")

print("\nKey Concepts:")
print("- Transfer learning: use pre-trained model features for new task")
print("- Feature extraction: freeze base, train only new top layers")
print("- Fine-tuning: unfreeze top layers with small learning rate")
print("- Benefits: fewer data needed, faster training, better performance")
