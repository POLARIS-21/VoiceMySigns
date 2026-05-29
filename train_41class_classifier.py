#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Easy-to-use training script for 41-class ASL/Phrase classifier.

This script trains a unified model to recognize:
- 26 English alphabets (A-Z)
- 15 common English phrases (hello, goodbye, thank you, etc.)

Requirements:
- Training data in: model/keypoint_classifier/keypoint.csv
- Labels should be in range 0-40 (26 letters + 15 phrases)

Usage:
    python train_41class_classifier.py
    python train_41class_classifier.py --epochs 30 --batch 16
"""

import os
import sys
import csv
import argparse
import numpy as np
from pathlib import Path

try:
    import tensorflow as tf
    HAVE_TF = True
except ImportError:
    print("[ERROR] TensorFlow not installed. Install with: pip install tensorflow")
    HAVE_TF = False
    sys.exit(1)


def load_training_data(csv_path):
    """Load and validate training data from CSV."""
    print(f"[INFO] Loading training data from: {csv_path}")
    
    if not os.path.exists(csv_path):
        print(f"[ERROR] Training data not found: {csv_path}")
        print("[INFO] Please collect training data first:")
        print("  1. Run: python app.py")
        print("  2. Press 'k' to enter keypoint collection mode")
        print("  3. Press 0-40 to select class (0-25: A-Z, 26-40: phrases)")
        print("  4. Make the gesture 50+ times for each class")
        return None, None, None
    
    X = []
    y = []
    labels_set = set()
    
    try:
        with open(csv_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.reader(f)
            header = next(reader)  # Skip header
            
            for row_idx, row in enumerate(reader):
                if len(row) < 2:
                    continue
                
                try:
                    label = int(row[0])
                    features = list(map(float, row[1:]))
                    
                    if len(features) != 42:
                        print(f"[WARNING] Row {row_idx}: Expected 42 features, got {len(features)}")
                        continue
                    
                    X.append(features)
                    y.append(label)
                    labels_set.add(label)
                    
                except (ValueError, IndexError) as e:
                    print(f"[WARNING] Row {row_idx}: Invalid data - {e}")
                    continue
        
        if len(X) == 0:
            print("[ERROR] No valid training data found in CSV")
            return None, None, None
        
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int32)
        
        print(f"[SUCCESS] Loaded {len(X)} samples")
        print(f"[INFO] Classes found: {sorted(labels_set)}")
        print(f"[INFO] Number of unique classes: {len(labels_set)}")
        
        # Validate we have data for target classes
        expected_classes = set(range(41))  # 0-40 (26 letters + 15 phrases)
        missing_classes = expected_classes - labels_set
        if missing_classes:
            print(f"[WARNING] Missing classes: {sorted(missing_classes)}")
            print(f"[INFO] Classes found so far: {len(labels_set)}/41")
            response = input("[PROMPT] Proceed with training? (y/n): ")
            if response.lower() != 'y':
                print("[INFO] Training cancelled")
                return None, None, None
        
        return X, y, labels_set
        
    except Exception as e:
        print(f"[ERROR] Failed to load CSV: {e}")
        return None, None, None


def build_model(input_dim, num_classes):
    """Build a 3-layer neural network for 41-class classification."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(128, activation='relu', name='dense_1'),
        tf.keras.layers.Dropout(0.25, name='dropout_1'),
        tf.keras.layers.Dense(64, activation='relu', name='dense_2'),
        tf.keras.layers.Dropout(0.1, name='dropout_2'),
        tf.keras.layers.Dense(num_classes, activation='softmax', name='output')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def train_model(X, y, epochs=25, batch_size=32, validation_split=0.2):
    """Train the model with the provided data."""
    print("\n" + "="*60)
    print("TRAINING 41-CLASS ASL/PHRASE MODEL")
    print("="*60)
    
    input_dim = X.shape[1]
    num_classes = len(np.unique(y))
    
    print(f"[INFO] Input dimension: {input_dim}")
    print(f"[INFO] Number of classes: {num_classes}")
    print(f"[INFO] Training samples: {len(X)}")
    print(f"[INFO] Epochs: {epochs}")
    print(f"[INFO] Batch size: {batch_size}")
    print(f"[INFO] Validation split: {validation_split}")
    print("="*60 + "\n")
    
    # Build model
    model = build_model(input_dim, num_classes)
    print("[INFO] Model architecture:")
    model.summary()
    
    # Early stopping to prevent overfitting
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )
    
    # Train
    print("\n[INFO] Starting training...")
    history = model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=[early_stop],
        verbose=1
    )
    
    # Summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    final_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    print(f"[RESULT] Final Training Accuracy: {final_acc*100:.2f}%")
    print(f"[RESULT] Final Validation Accuracy: {final_val_acc*100:.2f}%")
    print("="*60 + "\n")
    
    return model


def convert_to_tflite(model, output_path):
    """Convert Keras model to TensorFlow Lite format."""
    print(f"[INFO] Converting model to TFLite format...")
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    try:
        tflite_model = converter.convert()
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        file_size = os.path.getsize(output_path) / 1024  # KB
        print(f"[SUCCESS] Model saved: {output_path}")
        print(f"[INFO] Model size: {file_size:.1f} KB")
        
        return True
    except Exception as e:
        print(f"[ERROR] TFLite conversion failed: {e}")
        return False


def create_labels_file(labels_path, num_classes=41):
    """Create labels CSV file if it doesn't exist with proper defaults."""
    default_labels = (
        ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
         'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z'] +
        ['hello', 'goodbye', 'thank you', 'please', 'yes', 'no', 'i love you',
         'help', 'sorry', 'okay', 'good morning', 'good night', 'nice to meet you', 'how are you']
    )
    
    print(f"[INFO] Creating/verifying labels file: {labels_path}")
    
    if os.path.exists(labels_path):
        # Verify existing file
        with open(labels_path, 'r', encoding='utf-8') as f:
            existing_labels = [line.strip() for line in f.readlines()]
        
        if len(existing_labels) == 41:
            print(f"[SUCCESS] Labels file is complete ({len(existing_labels)} classes)")
            return True
        elif len(existing_labels) > 0:
            print(f"[WARNING] Labels file has {len(existing_labels)} labels, expected 41")
            response = input("[PROMPT] Overwrite with default labels? (y/n): ")
            if response.lower() != 'y':
                return False
    
    # Write default labels
    os.makedirs(os.path.dirname(labels_path), exist_ok=True)
    with open(labels_path, 'w', encoding='utf-8') as f:
        for label in default_labels:
            f.write(label + '\n')
    
    print(f"[SUCCESS] Labels file created with {len(default_labels)} classes")
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Train 41-class ASL/Phrase gesture recognition model'
    )
    parser.add_argument(
        '--epochs', type=int, default=25,
        help='Number of training epochs (default: 25)'
    )
    parser.add_argument(
        '--batch', type=int, default=32,
        help='Batch size for training (default: 32)'
    )
    parser.add_argument(
        '--csv', type=str, default='model/keypoint_classifier/keypoint.csv',
        help='Path to training data CSV (default: model/keypoint_classifier/keypoint.csv)'
    )
    parser.add_argument(
        '--no-convert', action='store_true',
        help='Skip TFLite conversion (save as Keras model only)'
    )
    
    args = parser.parse_args()
    
    # Verify dependencies
    if not HAVE_TF:
        print("[ERROR] TensorFlow is required. Install with: pip install tensorflow")
        sys.exit(1)
    
    print("\n" + "="*60)
    print("41-CLASS ASL/PHRASE CLASSIFIER TRAINING")
    print("="*60 + "\n")
    
    # Load training data
    X, y, labels_set = load_training_data(args.csv)
    if X is None:
        sys.exit(1)
    
    # Create/verify labels file
    labels_path = 'model/asl_classifier/asl_labels.csv'
    if not create_labels_file(labels_path):
        sys.exit(1)
    
    # Train model
    model = train_model(X, y, epochs=args.epochs, batch_size=args.batch)
    
    # Save as Keras model
    keras_path = 'model/asl_classifier/asl_classifier.h5'
    os.makedirs(os.path.dirname(keras_path), exist_ok=True)
    model.save(keras_path)
    print(f"[INFO] Keras model saved: {keras_path}")
    
    # Convert to TFLite
    if not args.no_convert:
        tflite_path = 'model/asl_classifier/asl_classifier.tflite'
        if convert_to_tflite(model, tflite_path):
            print("\n[SUCCESS] All complete! Your model is ready for use.")
            print(f"[INFO] Model file: {tflite_path}")
            print(f"[INFO] Labels file: {labels_path}")
            print(f"[INFO] Test with: python app.py")
        else:
            print("\n[WARNING] Model trained but TFLite conversion failed.")
            print(f"[INFO] Keras model available at: {keras_path}")
    else:
        print(f"\n[INFO] Model saved as: {keras_path}")
        print("[INFO] To convert to TFLite, run without --no-convert flag")


if __name__ == '__main__':
    main()
