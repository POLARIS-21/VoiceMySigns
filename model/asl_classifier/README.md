ASL model (TFLite) - usage and expectations

This folder contains a wrapper and CSV to integrate a TFLite ASL alphabet model into the project.

Files:
- asl_classifier.py : a lightweight wrapper that loads a TFLite model and a label CSV and exposes `predict()`.
- asl_classifier.tflite : (not included) you should place your model here.
- asl_labels.csv : sample labels for the alphabet A-Z. This file can be replaced by the labels matching your model.

Model expectations:
- The model should accept a single floating point 1D input (the landmark vector), shape (1, N) where N is the length of the flattened landmark features (same as keypoint_classifier input).
- The model should output logits or probabilities for each class. If logits are returned, the wrapper applies a softmax before extracting probabilities.

How to add a model:
1. Add your compiled TFLite to `model/asl_classifier/asl_classifier.tflite`.
2. Replace `asl_labels.csv` with a CSV file containing one label per line matching model output order (e.g., A-Z).
3. Run the app and press `a` to toggle the ASL UI overlay on/off.

Creating a model:
- You can train a classifier using MediaPipe landmarks as input and converting a Keras model to TFLite. See: https://www.tensorflow.org/lite/convert
- For training data: collect landmark vectors for the alphabet letters (some require motion; see J and Z) and augment/train accordingly.

Notes:
- The app gracefully falls back if TF or the TFLite file is missing; it will display 'N/A' and 0%.
- For production, verify model input/output format and number of classes align with labels CSV.
