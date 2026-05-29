#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Complete Word Model Training Pipeline

This script trains a word recognition model from collected gesture data.
It combines data preparation and model training in one go.

Usage:
    python scripts/train_word_model.py [--epochs 30] [--batch 32] [--output-name asl_word_classifier]

Steps:
    1. Reads collected keypoint data from model/keypoint_classifier/keypoint.csv
    2. Filters for word classes (10-24)
    3. Prepares training data with word labels
    4. Trains a neural network on the data
    5. Converts to TensorFlow Lite format
    6. Saves model and labels

The trained model will be saved to:
    - model/asl_classifier/{output_name}.tflite
    - model/asl_classifier/{output_name}_labels.csv
"""

import argparse
import csv
import os
import sys
import numpy as np
import tensorflow as tf
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model.word_classifier_config import get_word_by_id, WORD_MAPPING


def load_word_data(keypoint_csv_path):
    """Load keypoint data and filter for word classes (10-24)."""
    
    word_ids = set(WORD_MAPPING.keys())
    X = []
    y = []
    labels = []
    
    print(f"\n📂 Loading keypoint data from: {keypoint_csv_path}")
    
    if not os.path.exists(keypoint_csv_path):
        print(f"❌ Error: File not found: {keypoint_csv_path}")
        print(f"\n   Make sure you've collected data using:")
        print(f"   - python scripts/collect_word_data.py (recommended)")
        print(f"   - OR: python app.py (press 'k' for collection mode)")
        return None, None, None
    
    try:
        with open(keypoint_csv_path, 'r', encoding='utf-8-sig') as f:
            rows = list(csv.reader(f))
        
        if not rows:
            print(f"❌ Error: CSV file is empty")
            return None, None, None
        
        # Process rows
        for row in rows:
            if len(row) < 2:
                continue
            
            try:
                class_id = int(row[0])
                if class_id in word_ids:
                    feats = list(map(float, row[1:]))
                    word_label = get_word_by_id(class_id)
                    
                    X.append(feats)
                    y.append(word_label)
                    if word_label not in labels:
                        labels.append(word_label)
                        
            except (ValueError, IndexError):
                continue
        
        if not X:
            print(f"❌ Error: No word data found in CSV")
            print(f"\n   The CSV should contain rows with class IDs 10-24")
            print(f"   Collected class IDs: {set(int(r[0]) for r in rows if len(r) > 0 and r[0].isdigit())}")
            return None, None, None
        
        X = np.array(X, dtype=np.float32)
        labels = sorted(labels)
        y_idx = np.array([labels.index(label) for label in y], dtype=np.int32)
        
        print(f"✓ Loaded {len(X)} samples")
        print(f"✓ Found {len(labels)} word classes")
        print(f"✓ Feature dimension: {X.shape[1]}")
        
        return X, y_idx, labels
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None, None, None


def build_model(input_dim, num_classes):
    """Build neural network model."""
    
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2),
        
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.1),
        
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def train_and_export(X, y, labels, output_tflite, output_labels, epochs=30, batch_size=32):
    """Train model and export to TFLite."""
    
    input_dim = X.shape[1]
    num_classes = len(labels)
    
    print(f"\n🧠 Building model...")
    model = build_model(input_dim, num_classes)
    model.summary()
    
    print(f"\n🏋️  Training model ({epochs} epochs)...")
    history = model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        verbose=1
    )
    
    # Evaluate
    val_accuracy = history.history['val_accuracy'][-1]
    print(f"\n✓ Training complete!")
    print(f"  Final accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"  Final validation accuracy: {val_accuracy:.4f}")
    
    # Convert to TFLite
    print(f"\n📦 Converting to TensorFlow Lite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Note: For older TensorFlow versions, quantization might not be available
    # This is a safe fallback
    try:
        tflite_model = converter.convert()
    except Exception as e:
        print(f"  ⚠️  Quantization warning (continuing): {e}")
        converter.optimizations = []
        tflite_model = converter.convert()
    
    # Save model
    os.makedirs(os.path.dirname(output_tflite), exist_ok=True)
    with open(output_tflite, 'wb') as f:
        f.write(tflite_model)
    print(f"✓ Model saved: {output_tflite}")
    
    # Save labels
    os.makedirs(os.path.dirname(output_labels), exist_ok=True)
    with open(output_labels, 'w', encoding='utf-8') as f:
        for label in labels:
            f.write(label + '\n')
    print(f"✓ Labels saved: {output_labels}")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Train word recognition model from collected gesture data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/train_word_model.py
  python scripts/train_word_model.py --epochs 50
  python scripts/train_word_model.py --output-name asl_word_classifier_v2
        """
    )
    
    parser.add_argument('--keypoint-csv', 
                        default='model/keypoint_classifier/keypoint.csv',
                        help='Path to collected keypoint data CSV')
    parser.add_argument('--output-name',
                        default='asl_word_classifier',
                        help='Name for output model and labels (without extension)')
    parser.add_argument('--epochs', type=int, default=30,
                        help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=32,
                        help='Batch size for training')
    
    args = parser.parse_args()
    
    # Resolve paths
    output_dir = 'model/asl_classifier'
    output_tflite = os.path.join(output_dir, f'{args.output_name}.tflite')
    output_labels = os.path.join(output_dir, f'{args.output_name}_labels.csv')
    
    print(f"\n{'='*70}")
    print(f"WORD MODEL TRAINING PIPELINE")
    print(f"{'='*70}")
    print(f"\nConfiguration:")
    print(f"  Input data: {args.keypoint_csv}")
    print(f"  Output model: {output_tflite}")
    print(f"  Output labels: {output_labels}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch}")
    
    # Load data
    X, y, labels = load_word_data(args.keypoint_csv)
    if X is None:
        print(f"❌ Failed to load data. Aborting.")
        sys.exit(1)
    
    # Add some validation
    if X.shape[0] < 50:
        print(f"\n⚠️  Warning: Only {X.shape[0]} samples found.")
        print(f"  Recommended minimum: 200 samples for good accuracy")
        response = input(f"\n  Continue anyway? (y/n): ").strip().lower()
        if response != 'y':
            sys.exit(1)
    
    if X.shape[0] < 200:
        print(f"\n⚠️  Warning: {X.shape[0]} samples is below the recommended 200.")
        print(f"  Consider collecting more data for better accuracy.")
    
    # Train and export
    success = train_and_export(
        X, y, labels,
        output_tflite, output_labels,
        epochs=args.epochs,
        batch_size=args.batch
    )
    
    if success:
        print(f"\n{'='*70}")
        print(f"✓ TRAINING COMPLETE!")
        print(f"{'='*70}")
        print(f"\nNext steps:")
        print(f"  1. Test the model: python app.py")
        print(f"  2. Press 'a' during app to toggle word recognition overlay")
        print(f"  3. Press 'l' to enable logging of predictions")
        print(f"\nTo use this model as the default:")
        print(f"  cp {output_tflite} model/asl_classifier/asl_classifier.tflite")
        print(f"  cp {output_labels} model/asl_classifier/asl_labels.csv")
        print(f"{'='*70}\n")
    else:
        print(f"\n❌ Training failed")
        sys.exit(1)


if __name__ == '__main__':
    main()
