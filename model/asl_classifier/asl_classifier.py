#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ASL classifier wrapper (TFLite).
Place a TFLite model (and labels CSV) under model/asl_classifier/ for this to load.
The model is expected to take a single 1D float32 input of landmark features
(same format as keypoint_classifier's input) and to output logits/probabilities
for each ASL class.

If no model is present, the wrapper provides a Dummy classifier that returns
`('N/A', 0.0)` so the app continues to work.

Usage:
  classifier = ASLClassifier(model_path='model/asl_classifier/my_asl.tflite', label_csv='model/asl_classifier/asl_labels.csv')
  label, score = classifier.predict(landmark_list)

"""

import os
import csv
import numpy as np

try:
    import tensorflow as tf
    HAVE_TF = True
except Exception:
    HAVE_TF = False


class ASLClassifier:
    def __init__(self,
                 model_path='model/asl_classifier/asl_classifier.tflite',
                 label_csv='model/asl_classifier/asl_labels.csv',
                 num_threads=1):
        self.model_path = model_path
        self.label_csv = label_csv
        self.loaded = False

        if not HAVE_TF:
            print('[ASLClassifier] TensorFlow not available (no afi). ASL model disabled.')
            return

        # Search for available model/labels; prefer configured path, then demo model, otherwise any `.tflite` present with labels
        model_dir = os.path.dirname(model_path)
        final_model_path = None
        final_label_csv = None
        
        # Priority order:
        # 1) Trained word model (if exists)
        # 2) Exact paths provided
        # 3) Demo model
        # 4) Any other .tflite in folder
        
        # 1) Check for trained word model first (highest priority)
        word_model_path = os.path.join(model_dir, 'asl_word_classifier.tflite')
        word_label_csv = os.path.join(model_dir, 'asl_word_classifier_labels.csv')
        if os.path.exists(word_model_path) and os.path.exists(word_label_csv):
            final_model_path = word_model_path
            final_label_csv = word_label_csv
        # 2) exact paths provided
        elif os.path.exists(model_path) and os.path.exists(label_csv):
            final_model_path = model_path
            final_label_csv = label_csv
        else:
            # 3) demo model
            demo_model_path = os.path.join(model_dir, 'asl_demo.tflite')
            demo_label_csv = os.path.join(model_dir, 'asl_demo_labels.csv')
            if os.path.exists(demo_model_path) and os.path.exists(demo_label_csv):
                final_model_path = demo_model_path
                final_label_csv = demo_label_csv
            else:
                # 4) scan folder for any other model with a label file
                for fname in os.listdir(model_dir):
                    if fname.endswith('.tflite'):
                        candidate = os.path.join(model_dir, fname)
                        # label csv with same prefix
                        base = os.path.splitext(fname)[0]
                        cand_label = os.path.join(model_dir, base + '.csv')
                        cand_label2 = os.path.join(model_dir, base + '_labels.csv')
                        if os.path.exists(cand_label):
                            final_model_path = candidate
                            final_label_csv = cand_label
                            break
                        if os.path.exists(cand_label2):
                            final_model_path = candidate
                            final_label_csv = cand_label2
                            break
                if final_model_path is None:
                    # fallback to provided label csv if exists
                    if os.path.exists(label_csv) and os.path.exists(model_path):
                        final_model_path = model_path
                        final_label_csv = label_csv
        if final_model_path is None:
            print(f'[ASLClassifier] Model or label file not found under: {model_dir}')
            return
            print(f'[ASLClassifier] Model or label file not found: {model_path} {label_csv}')
            return

        # Load labels
        with open(final_label_csv, encoding='utf-8-sig') as f:
            rdr = csv.reader(f)
            self.labels = [r[0] for r in rdr]

        self.interpreter = tf.lite.Interpreter(model_path=final_model_path,
                                               num_threads=num_threads)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.loaded = True
        print(f'[ASLClassifier] Loaded model: {final_model_path} with {len(self.labels)} labels')

    def predict(self, landmark_list):
        """Return (label, confidence).
        If not loaded, returns ('N/A', 0.0).
        landmark_list: 1D list of floats (same format as keypoint_classifier expects)
        """
        if not self.loaded:
            return 'N/A', 0.0

        in_idx = self.input_details[0]['index']
        # Ensure shape
        self.interpreter.set_tensor(in_idx, np.array([landmark_list], dtype=np.float32))
        self.interpreter.invoke()
        out_idx = self.output_details[0]['index']
        out = self.interpreter.get_tensor(out_idx)

        # Expected shape: (1, num_classes)
        out = np.squeeze(out)
        # If already probabilities, fine; otherwise apply softmax
        if np.max(out) > 1.0 or np.min(out) < 0.0:
            # logits, convert
            exp = np.exp(out - np.max(out))
            probs = exp / exp.sum()
        else:
            probs = out

        idx = int(np.argmax(probs))
        label = self.labels[idx] if idx < len(self.labels) else str(idx)
        conf = float(probs[idx])
        return label, conf, probs


class DummyASLClassifier:
    def __init__(self):
        self.loaded = False

    def __init__(self):
        self.loaded = False
        self.labels = []

    def predict(self, landmark_list):
        return 'N/A', 0.0, None


# Factory

def load_asl_classifier(model_path='model/asl_classifier/asl_classifier.tflite', label_csv='model/asl_classifier/asl_labels.csv'):
    """Load ASL classifier.
    
    Args:
        model_path: Path to TFLite model (absolute or relative to current directory)
        label_csv: Path to label CSV (absolute or relative to current directory)
    
    Returns:
        ASLClassifier if model found, else DummyASLClassifier
    """
    # If paths are relative and don't exist from current directory,
    # try relative to this file's directory
    if not os.path.exists(model_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        alt_model = os.path.join(script_dir, os.path.basename(model_path))
        if os.path.exists(alt_model):
            model_path = alt_model
    
    if not os.path.exists(label_csv):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        alt_labels = os.path.join(script_dir, os.path.basename(label_csv))
        if os.path.exists(alt_labels):
            label_csv = alt_labels
    
    if HAVE_TF and os.path.exists(model_path) and os.path.exists(label_csv):
        print(f'[load_asl_classifier] Loading: {model_path}')
        return ASLClassifier(model_path=model_path, label_csv=label_csv)
    else:
        print(f'[load_asl_classifier] Model files not found. Using DummyASLClassifier.')
        print(f'  - Checked model: {model_path} (exists: {os.path.exists(model_path)})')
        print(f'  - Checked labels: {label_csv} (exists: {os.path.exists(label_csv)})')
        return DummyASLClassifier()
