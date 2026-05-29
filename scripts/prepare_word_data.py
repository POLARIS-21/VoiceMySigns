#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Prepare word training data from collected keypoints.

This script reads collected keypoint data from model/keypoint_classifier/keypoint.csv
and converts it to a format suitable for training the ASL word classifier.

It maps class IDs (10-24) to word labels and outputs to a CSV file.

Usage:
    python scripts/prepare_word_data.py --csv model/keypoint_classifier/keypoint.csv --out data/word_landmarks.csv
    
Then train with:
    python scripts/train_asl_from_csv.py --csv data/word_landmarks.csv --out model/asl_classifier/asl_word_classifier.tflite --labels model/asl_classifier/asl_word_labels.csv
"""

import argparse
import csv
import os
import sys

# Add model path to imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model.word_classifier_config import get_word_by_id, WORD_MAPPING


def prepare_word_data(keypoint_csv_path, output_csv_path):
    """
    Convert keypoint CSV to word-labeled CSV.
    
    Args:
        keypoint_csv_path: Path to model/keypoint_classifier/keypoint.csv
        output_csv_path: Path to output CSV with word labels
    """
    
    if not os.path.exists(keypoint_csv_path):
        print(f"Error: Input CSV not found: {keypoint_csv_path}")
        return False
    
    word_ids = set(WORD_MAPPING.keys())
    samples_per_word = {}
    total_samples = 0
    
    # Read keypoint CSV and filter for word classes
    try:
        with open(keypoint_csv_path, 'r', encoding='utf-8-sig') as f:
            rows = list(csv.reader(f))
        
        # Create output directory if needed
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        
        # Write word-labeled data
        with open(output_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # Write header
            if len(rows) > 0 and len(rows[0]) > 0:
                num_landmarks = len(rows[0]) - 1
                writer.writerow(['label'] + [f'x{i}' for i in range(num_landmarks)])
            
            # Write data rows
            for row in rows:
                if len(row) < 2:
                    continue
                
                try:
                    class_id = int(row[0])
                    if class_id in word_ids:
                        word_label = get_word_by_id(class_id)
                        landmarks = row[1:]
                        writer.writerow([word_label] + landmarks)
                        
                        # Track samples
                        if word_label not in samples_per_word:
                            samples_per_word[word_label] = 0
                        samples_per_word[word_label] += 1
                        total_samples += 1
                        
                except (ValueError, IndexError):
                    continue
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"Word Data Preparation Complete!")
        print(f"{'='*60}")
        print(f"Output file: {output_csv_path}")
        print(f"Total samples: {total_samples}")
        print(f"\nSamples per word:")
        for word_id in sorted(WORD_MAPPING.keys()):
            word = get_word_by_id(word_id)
            count = samples_per_word.get(word, 0)
            status = "✓" if count > 50 else "✗ LOW DATA" if count > 0 else "⚠ NO DATA"
            print(f"  {word_id:2d}. {word:20s}: {count:3d} samples  {status}")
        
        print(f"\n⚠️  Recommended: Collect at least 50 samples per word for good accuracy.")
        print(f"✓ Ready for training!" if total_samples > 200 else "⚠️  Need more data before training.")
        print(f"{'='*60}\n")
        
        return True
        
    except Exception as e:
        print(f"Error processing CSV: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Prepare word training data from collected keypoints')
    parser.add_argument('--csv', default='model/keypoint_classifier/keypoint.csv',
                        help='Path to collected keypoint CSV file')
    parser.add_argument('--out', default='data/word_landmarks.csv',
                        help='Path to output word-labeled CSV file')
    
    args = parser.parse_args()
    
    success = prepare_word_data(args.csv, args.out)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
