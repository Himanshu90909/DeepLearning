"""
Day 85: Introduction to CNN
Topic: Convolution operation, filters, pooling, feature maps
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

# --- Convolution from scratch ---
def conv2d(image, kernel, stride=1, padding=0):
    h, w = image.shape
    kh, kw = kernel.shape
    if padding > 0:
        image = np.pad(image, padding)
        h, w = image.shape
    out_h, out_w = (h - kh) // stride + 1, (w - kw) // stride + 1
    output = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            output[i, j] = np.sum(image[i*stride:i*stride+kh, j*stride:j*stride+kw] * kernel)
    return output

image = np.random.randn(6, 6)
edge_kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
blur_kernel = np.ones((3, 3)) / 9
print(f"Convolution from scratch: input {image.shape} -> edge {conv2d(image, edge_kernel).shape}")

# --- Max Pooling from scratch ---
def max_pool2d(image, pool_size=2, stride=2):
    h, w = image.shape
    out_h, out_w = (h - pool_size) // stride + 1, (w - pool_size) // stride + 1
    output = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            output[i, j] = np.max(image[i*stride:i*stride+pool_size, j*stride:j*stride+pool_size])
    return output

print(f"Max Pooling: {image.shape} -> {max_pool2d(image).shape}")

# --- Keras Conv2D and MaxPooling2D ---
conv_layer = layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1))
pool_layer = layers.MaxPooling2D((2, 2))
dummy = tf.random.normal((1, 28, 28, 1))
out = pool_layer(conv_layer(dummy))
print(f"Keras Conv2D+MaxPool output: {out.shape}")

# --- Common CNN filters ---
print("\nCommon Filters:")
filters = {
    'Edge detection': np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]),
    'Sharpen': np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),
    'Gaussian blur': np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16,
    'Sobel X': np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]),
    'Sobel Y': np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]),
}
for name, f in filters.items():
    print(f"  {name:20s}: {f.flatten()[:3]}...")

print("\nKey Concepts:")
print("- Convolution: element-wise multiply + sum over kernel window")
print("- Filters learn features (edges, textures, patterns) from data")
print("- Pooling reduces spatial dimensions, provides translation invariance")
print("- Stride controls step size, padding controls output size")
