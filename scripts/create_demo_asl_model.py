#!/usr/bin/env python
"""
Creates a tiny demo ASL TFLite model (3 classes: A, B, C) that accepts a 42-float
landmark vector and outputs 3-class softmax probabilities. This is meant for
quick local testing, not for accuracy.

It saves:
 - model/asl_classifier/asl_demo.tflite
 - model/asl_classifier/asl_demo_labels.csv

Run this from the project root with the venv active:
python scripts/create_demo_asl_model.py
"""

import os
import numpy as np

try:
    import tensorflow as tf
except Exception as e:
    print('TensorFlow not available. Please install it in the venv to generate the demo model.')
    raise

ROOT = os.path.dirname(os.path.dirname(__file__))
OUT_DIR = os.path.join(ROOT, 'model', 'asl_classifier')
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(OUT_DIR, 'asl_demo.tflite')
LABELS_PATH = os.path.join(OUT_DIR, 'asl_demo_labels.csv')

# Generate synthetic data
INPUT_DIM = 42
NUM_CLASSES = 26
SAMPLES_PER_CLASS = 120
SAMPLES = NUM_CLASSES * SAMPLES_PER_CLASS

np.random.seed(42)
# Create separable synthetic patterns per class so the demo model can actually learn some structure
X = np.zeros((SAMPLES, INPUT_DIM), dtype=np.float32)
y = np.zeros((SAMPLES,), dtype=np.int32)
for cls in range(NUM_CLASSES):
    base = np.sin((cls + 1) * np.linspace(0, 2 * np.pi, INPUT_DIM))
    for j in range(SAMPLES_PER_CLASS):
        i = cls * SAMPLES_PER_CLASS + j
        noise = np.random.normal(scale=0.15, size=(INPUT_DIM,))
        X[i] = (base + noise).astype(np.float32)
        y[i] = cls

# Basic Keras model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(INPUT_DIM,)) ,
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(NUM_CLASSES, activation='softmax'),
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
print('Training small demo model for 6 epochs (quick)...')
model.fit(X, y, epochs=10, batch_size=32, verbose=1)

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

print('Converting to TFLite...')
tflite_model = converter.convert()
with open(MODEL_PATH, 'wb') as f:
    f.write(tflite_model)
print('Wrote demo model:', MODEL_PATH)

# Create labels file
labels = [chr(ord('A') + i) for i in range(NUM_CLASSES)]
with open(LABELS_PATH, 'w', encoding='utf-8') as f:
    f.write('\n'.join(labels))
print('Wrote demo labels:', LABELS_PATH)

print('Demo model and labels created. Restart app and the ASL wrapper will pick up the demo model if no model exists.')
