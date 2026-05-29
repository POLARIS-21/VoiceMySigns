#!/usr/bin/env python
"""Quick test to verify ASL classifier loads correctly."""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from model.asl_classifier.asl_classifier import load_asl_classifier

print("\nTesting ASL Classifier Loading...\n")

asl = load_asl_classifier()
print(f"Classifier loaded: {asl.loaded if hasattr(asl, 'loaded') else 'N/A'}")

if hasattr(asl, 'labels'):
    print(f"Number of labels: {len(asl.labels)}")
    print(f"Labels: {asl.labels}")
else:
    print("No labels attribute")

# Try a dummy prediction
if hasattr(asl, 'loaded') and asl.loaded:
    import numpy as np
    dummy_input = np.zeros(42, dtype=np.float32)  # 21 landmarks x 2
    result = asl.predict(dummy_input)
    print(f"Test prediction result: {result}")

