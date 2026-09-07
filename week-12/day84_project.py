"""
Day 84: End-to-end ANN Project - MNIST Classification
Topic: Complete ANN pipeline for digit recognition
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from sklearn.metrics import classification_report

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
X_train = X_train.reshape(-1, 784)
X_test = X_test.reshape(-1, 784)
print(f"Training: {X_train.shape}, Test: {X_test.shape}")

model = models.Sequential([
    layers.Dense(512, activation='relu', input_shape=(784,)),
    layers.BatchNormalization(), layers.Dropout(0.3),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(), layers.Dropout(0.3),
    layers.Dense(128, activation='relu'), layers.Dropout(0.2),
    layers.Dense(10, activation='softmax')
])
model.compile(optimizer=optimizers.Adam(0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

early_stop = callbacks.EarlyStopping(patience=5, restore_best_weights=True)
reduce_lr = callbacks.ReduceLROnPlateau(factor=0.5, patience=3)
history = model.fit(X_train, y_train, epochs=30, batch_size=128,
                    validation_split=0.15, callbacks=[early_stop, reduce_lr], verbose=1)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc:.4f}")
y_pred = model.predict(X_test).argmax(axis=1)
print(classification_report(y_test, y_pred))
model.save('mnist_ann.h5')
print("Model saved!")
