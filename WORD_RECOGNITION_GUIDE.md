# Word Recognition Training Guide

This guide explains how to add word recognition to your hand gesture recognition project.

## Overview

Your project can already recognize words using the ASL (American Sign Language) classifier. Currently, it supports 15 words plus 26 letters (A-Z). You'll collect hand gestures for each word and train the model to recognize them.

## Supported Words

The system comes pre-configured with these words:

| Class ID | Word | Priority |
|----------|------|----------|
| 10 | hello | ⭐ High |
| 11 | goodbye | ⭐ High |
| 12 | thank you | Medium |
| 13 | please | Medium |
| 14 | yes | ⭐ High |
| 15 | no | ⭐ High |
| 16 | i love you | Low |
| 17 | help | Medium |
| 18 | sorry | Medium |
| 19 | okay | Medium |
| 20 | good morning | ⭐ High |
| 21 | good night | ⭐ High |
| 22 | nice to meet you | Low |
| 23 | how are you | Low |
| 24 | see you later | Low |

## Step 1: Collect Training Data

### Start the Data Collection Mode

Run the app with data collection enabled:

```bash
cd hand-gesture-recognition-mediapipe
python app.py
```

### Collect Hand Gestures for Words

**Keybindings during collection:**
- **Press `k`** to enter data collection mode for keypoints (hand signs)
- **Press `0-9`** to select which word/class to collect
- **Perform the hand gesture 10-20 times** in front of the camera
- **Press `Esc`** to exit

**For example:**
1. Press `k` to enter keypoint collection mode
2. Press `1` to collect class 10 (hello)
3. Make the "hello" hand gesture (wave your hand) 15-20 times while pointing at the camera
4. The data is automatically saved to `model/keypoint_classifier/keypoint.csv`
5. Press a different number (e.g., `0`) to switch to another class
6. Repeat for each word you want to recognize

### Tips for Better Data Collection

✅ **DO:**
- Collect **50+ samples per word** for reliable recognition
- Vary hand position, angle, and distance from camera
- Use both left and right hands when applicable
- Ensure good lighting on your hand
- Hold gestures steady for ~1 second per sample
- Collect in the same environment where you'll use it

❌ **DON'T:**
- Collect too few samples (less than 20 creates unreliable models)
- Always make the identical gesture (vary it slightly)
- Obscure your hand or fingers
- Use poor lighting conditions
- Rush through collection

### View Collection Progress

The app displays:
- Current FPS
- Data collection mode status
- Current class number and label
- Instruction to "Make gesture 10+ times"

Example screen during collection:
```
FPS: 30
MODE: Logging Key Point
CLASS: 10: HELLO
Make gesture 10+ times
```

## Step 2: Prepare Training Data

Once you've collected enough samples, prepare the data:

```bash
python scripts/prepare_word_data.py --csv model/keypoint_classifier/keypoint.csv --out data/word_landmarks.csv
```

This script:
- Reads your collected keypoint data
- Filters for word classes (IDs 10-24)
- Converts to a format suitable for training
- Shows you a summary of samples per word

**Example output:**
```
============================================================
Word Data Preparation Complete!
============================================================
Output file: data/word_landmarks.csv
Total samples: 1250

Samples per word:
  10. hello               : 150 samples  ✓
  11. goodbye            : 120 samples  ✓
  12. thank you          : 135 samples  ✓
  ...
```

### Expected Data Sizes

- **<20 samples**: ❌ Too low - model may not work
- **20-50 samples**: ⚠️ Okay - may have false positives
- **50-100 samples**: ✓ Good - acceptable accuracy
- **100-200 samples**: ✓✓ Very good - recommended
- **200+ samples**: ✓✓✓ Excellent - use this for production

## Step 3: Train the Model

Train the word classifier using the prepared data:

```bash
python scripts/train_asl_from_csv.py \
    --csv data/word_landmarks.csv \
    --out model/asl_classifier/asl_word_classifier.tflite \
    --labels model/asl_classifier/asl_word_labels.csv \
    --epochs 30
```

**Parameters:**
- `--csv`: Path to prepared training data
- `--out`: Where to save the trained model (TFLite format)
- `--labels`: Where to save the label mappings
- `--epochs`: Number of training iterations (30-50 is typical)

**Training output:**
```
Loaded 1250 samples, 15 classes, input dim: 42
...
Epoch 30/30
12/12 [==============================] - 1s 60ms/step - loss: 0.0234 - accuracy: 0.9956
Wrote: model/asl_classifier/asl_word_classifier.tflite
Wrote: model/asl_classifier/asl_word_labels.csv
```

## Step 4: Test the Model

### Use Your Custom Model

Set the app to use your trained model:

```bash
python app.py
```

The app automatically detects and uses your trained model if it exists.

### Testing Keys

During testing:
- **Press `a`** to toggle the ASL UI overlay (shows recognized words in top-right)
- **Press `l`** to enable logging (saves predictions to `logs/asl_predictions.csv`)
- **Press `Esc`** to exit

### Example UI Display

When recognition is working, you'll see:
```
Top-right corner shows:
[HELLO - 98%]

Recent predictions: HELLOGODBYYTHKUUHELP
```

### Review Logs

Check your predictions:

```bash
cat logs/asl_predictions.csv
```

Example output:
```
timestamp,frame,label,confidence,smoothed_label,avg_conf,hand_sign
1234567890,125,hello,0.95,hello,0.93,Open
1234567891,126,hello,0.94,hello,0.93,Open
1234567892,127,goodbye,0.47,hello,0.83,Open
1234567893,128,hello,0.96,hello,0.90,Open
```

## Advanced: Replace Official Model

If you want to make this your standard model, replace the official one:

```bash
# Backup original
cp model/asl_classifier/asl_classifier.tflite model/asl_classifier/asl_classifier.tflite.backup
cp model/asl_classifier/asl_labels.csv model/asl_classifier/asl_labels.csv.backup

# Copy your trained model
cp model/asl_classifier/asl_word_classifier.tflite model/asl_classifier/asl_classifier.tflite
cp model/asl_classifier/asl_word_labels.csv model/asl_classifier/asl_labels.csv
```

## Troubleshooting

### Model Accuracy Issues

**Problem**: Model predictions are inconsistent or wrong

**Solutions:**
1. Collect more samples (aim for 100+ per word)
2. Ensure consistent lighting during data collection
3. Vary hand position and angle more
4. Re-train with more epochs (`--epochs 50`)
5. Check that you're making distinct gestures for each word

### Data Preparation Fails

**Error**: `Error processing CSV`

**Solutions:**
1. Ensure `keypoint.csv` exists and has data
2. Check file is not corrupted (open in text editor)
3. Run with debug: `python scripts/prepare_word_data.py -v`

### Training Hangs or Crashes

**Problem**: Script doesn't finish or crashes

**Solutions:**
1. Ensure TensorFlow is installed: `pip install tensorflow`
2. Try with fewer epochs: `--epochs 10`
3. Check available memory (close other applications)
4. Try on a different machine if resource-constrained

### Words Not Recognized

**Problem**: Trained model doesn't recognize your words

**Solutions:**
1. Verify data collection worked: Check that `model/keypoint_classifier/keypoint.csv` has data
2. Verify data prep: Check `data/word_landmarks.csv` has word labels
3. Test with example: Make the gesture from the collection phase
4. Re-collect data with more variety in hand position/angle
5. Check that you collected for the right class IDs (10-24)

## File Structure After Training

After completing training, your project will have:

```
project/
├── model/
│   ├── asl_classifier/
│   │   ├── asl_word_classifier.tflite      ← New trained model
│   │   ├── asl_word_labels.csv             ← New labels
│   │   ├── asl_classifier.tflite           ← Original model (backup)
│   │   └── asl_labels.csv
│   └── keypoint_classifier/
│       └── keypoint.csv                    ← Your collected data
│
├── data/
│   └── word_landmarks.csv                  ← Prepared training data
│
├── logs/
│   └── asl_predictions.csv                 ← Prediction logs
│
└── scripts/
    ├── prepare_word_data.py                ← New: Data prep script
    ├── train_asl_from_csv.py               ← Training script
    └── ...
```

## Quick Reference: Complete Workflow

```bash
# 1. Collect data (interactive in app.py)
python app.py
# Press 'k' for keypoint mode
# Press 1-9 for class ID
# Perform gesture 15-20 times
# Repeat for all words

# 2. Prepare training data
python scripts/prepare_word_data.py

# 3. Train model
python scripts/train_asl_from_csv.py \
    --csv data/word_landmarks.csv \
    --out model/asl_classifier/asl_word_classifier.tflite \
    --labels model/asl_classifier/asl_word_labels.csv \
    --epochs 30

# 4. Test trained model
python app.py
# Press 'a' to toggle ASL UI
# Press 'l' to enable logging
```

## Next Steps

- Add more word classes by extending `model/word_classifier_config.py`
- Experiment with different gesture variations for each word
- Collect data from multiple people for better generalization
- Use web interface (`python web_app.py`) for visual feedback
- Integrate with text-to-speech for accessibility

## Support & Resources

- Original project: https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe
- MediaPipe docs: https://developers.google.com/mediapipe
- TensorFlow Lite: https://www.tensorflow.org/lite
