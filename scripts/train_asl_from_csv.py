#!/usr/bin/env python
"""
Train an ASL classifier from a CSV of landmarks and export TFLite.

CSV format (header): label,x0,x1,...,xN
Labels: A-Z or numeric labels - the script will write a labels CSV and a TFLite model.

Usage example:
  python scripts/train_asl_from_csv.py --csv data/asl_landmarks.csv --out model/asl_classifier/asl_from_csv.tflite --labels model/asl_classifier/asl_from_csv_labels.csv

The script expects landmark arrays of fixed length (e.g., 42 floats for 21 x,y coords)
"""

import argparse
import os
import csv
import numpy as np
import tensorflow as tf


def load_csv(path):
    X = []
    y = []
    labels = []
    with open(path, 'r', encoding='utf-8-sig') as f:
        rdr = csv.reader(f)
        header = next(rdr)
        for row in rdr:
            label = row[0].strip()
            feats = list(map(float, row[1:]))
            X.append(feats)
            y.append(label)
            labels.append(label)
    # map labels to integers
    uniq = sorted(list(set(labels)))
    label_map = {l:i for i,l in enumerate(uniq)}
    y_idx = [label_map[l] for l in y]
    return np.array(X, dtype=np.float32), np.array(y_idx, dtype=np.int32), uniq


def build_model(input_dim, num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='CSV of label + landmarks')
    parser.add_argument('--out', default='model/asl_classifier/asl_from_csv.tflite')
    parser.add_argument('--labels', default='model/asl_classifier/asl_from_csv_labels.csv')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=32)
    args = parser.parse_args()

    X, y, labels = load_csv(args.csv)
    if X.size == 0:
        print('No data loaded')
        return
    input_dim = X.shape[1]
    num_classes = len(labels)
    print(f'Loaded {len(y)} samples, {num_classes} classes, input dim: {input_dim}')

    model = build_model(input_dim, num_classes)
    model.summary()
    model.fit(X, y, epochs=args.epochs, batch_size=args.batch)

    # Convert to TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'wb') as f:
        f.write(tflite_model)
    print('Wrote:', args.out)

    # write labels
    os.makedirs(os.path.dirname(args.labels), exist_ok=True)
    with open(args.labels, 'w', encoding='utf-8') as f:
        for l in labels:
            f.write(l + '\n')
    print('Wrote:', args.labels)


if __name__ == '__main__':
    main()
