# Hand Gesture Recognition - 26 Alphabets + 15 Phrases Expansion

## Overview

This project has been expanded to recognize **26 English alphabets (A-Z)** and **15 common English phrases**, for a total of **41 classes**. Previously, it only recognized 4 hand signs (Open, Close, Pointer, OK).

## Classes to Recognize

### 26 English Alphabets (Classes 0-25)
A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z

### 15 Common English Phrases (Classes 26-40)
1. **hello** (26) - Wave hand greeting
2. **goodbye** (27) - Wave hand side-to-side
3. **thank you** (28) - Hands together with slight bow
4. **please** (29) - Hand over heart or open palm gesture
5. **yes** (30) - Thumbs up or nodding gesture
6. **no** (31) - Hand shake or cross motion
7. **i love you** (32) - Love gesture (heart or ILY sign)
8. **help** (33) - Both hands up, palms facing outward
9. **sorry** (34) - Hand over chest or apologetic gesture
10. **okay** (35) - OK sign (pinched fingers)
11. **good morning** (36) - Salute or greet with raised hand
12. **good night** (37) - Wave down slowly
13. **nice to meet you** (38) - Handshake gesture
14. **how are you** (39) - Thumbs up with questioning gesture
15. **see you later** (40) - Wave goodbye

---

## Data Collection Workflow

### Step 1: Prepare Your Environment

```bash
# Navigate to the project directory
cd hand-gesture-recognition-mediapipe

# Activate virtual environment (if using one)
# On Windows:
.\venv\Scripts\Activate.ps1
# On macOS/Linux:
source venv/bin/activate

# Ensure all dependencies are installed
pip install -r requirements.txt
```

### Step 2: Run the App in Data Collection Mode

```bash
python app.py
```

When the app starts, you'll see:
- **MODE: Idle** - Press 'k' or 'h' to enter collection mode
- **Press 'k' for keypoint | 'h' for gesture** - Helpful instructions

### Step 3: Collect Keypoint Data for Letters (Classes 0-25) and Phrases (Classes 26-40)

1. Press **\`k\`** to enter **Keypoint Collection Mode**
2. Press a **number 0-9** to select the class:
   - For letters: **0 = A, 1 = B, ... 25 = Z** (note: you'll see classes as 0-9, 0-9, 0-9+)
   - For phrases: **26 = hello, 27 = goodbye, ..., 40 = see you later**

3. Once a class is selected, the screen will show:
   ```
   CLASS: 0: A        (or CLASS: 26: HELLO, etc.)
   Make gesture 10+ times
   ```

4. **Make the gesture 10+ times naturally** - The app will capture landmarks for each frame while the hand is visible

5. **Repeat for all 41 classes**
   - For alphabets (A-Z): Make the finger-spelling hand shape
   - For phrases: Make the corresponding gesture (wave for hello, thumbs up for yes, etc.)

### Step 4: Data Collection Best Practices

**Do:**
- ✅ Collect data in good lighting
- ✅ Use a 0.5m-1m distance from camera
- ✅ Make clear, distinct gestures
- ✅ Collect 50-100 samples per class (press the class number repeatedly)
- ✅ Vary hand position slightly (different parts of frame)
- ✅ Collect over multiple sessions for better robustness

**Don't:**
- ❌ Move too quickly
- ❌ Have cluttered backgrounds
- ❌ Move out of the frame
- ❌ Collect only a few samples per class
- ❌ Make unclear or ambiguous hand shapes

### Step 5: Verify Collected Data

The collected data is saved to:
```
model/keypoint_classifier/keypoint.csv
```

This CSV will contain entries like:
```
label,x0,y0,x1,y1,x2,y2,...,x20,y20
0,-0.52,0.15,-0.48,0.20,...   (Sample A)
0,-0.50,0.18,-0.45,0.22,...   (Sample A)
26,0.10,0.05,0.12,0.08,...    (Sample hello)
...
```

**Check the CSV file size:** You should aim for at least)
- ~5000 total samples (50-100 per class)
- The more diverse samples, the better the model

---

## Model Training

### Option 1: Use the Provided Training Script (Recommended)

```bash
cd hand-gesture-recognition-mediapipe

# Train the 41-class ASL/Phrase classifier
python train_41class_classifier.py
```

This script will:
1. Load all collected data from `model/keypoint_classifier/keypoint.csv`
2. Train a neural network with 41 output classes
3. Export the model as `model/asl_classifier/asl_classifier.tflite`
4. Update the labels in `model/asl_classifier/asl_labels.csv`
5. Display training progress and accuracy metrics

### Option 2: Manual Training with Custom Parameters

```bash
python scripts/train_asl_from_csv.py \
  --csv model/keypoint_classifier/keypoint.csv \
  --out model/asl_classifier/asl_classifier.tflite \
  --labels model/asl_classifier/asl_labels.csv \
  --epochs 25 \
  --batch 32
```

**Training Parameters:**
- `--csv`: Path to collected keypoint data
- `--out`: Output model path (.tflite format)
- `--labels`: Output labels file (already updated)
- `--epochs`: Number of training iterations (default: 20, recommended: 25-30)
- `--batch`: Batch size for training (default: 32, good for most systems)

### Training Time
- Estimated time: 5-30 minutes depending on data size and system
- ~1-5 seconds per epoch for ~5000 samples

---

## Testing the Trained Model

### Test with Desktop App

```bash
python app.py
```

1. Press **\`n\`** to enter **Idle/Inference Mode**
2. Make hand gestures in front of the camera
3. The app will display:
   - Real-time recognized letter/phrase
   - Confidence score (0-100%)
   - History of recent predictions

### Test with Web App (Optional)

```bash
python web_app.py
```

Open browser to `http://localhost:5000` and see real-time predictions in the web UI.

### Confidence Thresholds

By default, the model requires >50% confidence to make a prediction. You can adjust this in `model/asl_classifier/asl_classifier.py`:

```python
CONFIDENCE_THRESHOLD = 0.5  # Change to 0.6 for stricter predictions
```

---

## Troubleshooting

### Issue: Model accuracy is low
**Solution:** Collect more diverse data (100+ samples per class, vary hand position/lighting)

### Issue: Same letters/phrases are confused
**Solution:** Make clearer distinctions between similar gestures (e.g., A vs. E)

### Issue: Training fails or GPU out of memory
**Solution:** Reduce batch size: `--batch 16` or collect fewer total samples

### Issue: Training takes too long
**Solution:** Reduce epochs: `--epochs 15` (at the cost of accuracy)

### Issue: Model file not found after training
**Solution:** Check that `model/asl_classifier/` directory exists and training completed successfully

---

## File Structure

```
hand-gesture-recognition-mediapipe/
├── app.py                                 # Main app (with enhanced data collection UI)
├── web_app.py                             # Web version (updated to support 41 classes)
├── train_41class_classifier.py            # Training script (NEW - see below)
├── scripts/
│   └── train_asl_from_csv.py             # Standard training script
├── model/
│   ├── asl_classifier/
│   │   ├── asl_labels.csv                # Updated: A-Z + 15 phrases (41 lines)
│   │   ├── asl_classifier.tflite         # Trained model (generated)
│   │   └── asl_demo.tflite               # Backup demo model
│   └── keypoint_classifier/
│       ├── keypoint.csv                  # Collected training data (auto-generated)
│       └── keypoint_classifier.tflite    # Hand sign classifier
└── ...
```

---

## Advanced: Fine-tuning Tips

### 1. **Data Imbalance**
If some classes have more samples than others:
- Option A: Collect more samples for underrepresented classes
- Option B: Use data augmentation (rotate, flip, add noise to landmarks)

### 2. **Overfitting**
If the model performs well on training data but poorly on new gestures:
- Increase dropout in training script
- Collect more diverse data
- Reduce model complexity

### 3. **Specific Letter/Phrase Improvements**
For classes that don't work well:
1. Collect 50+ additional samples for that class
2. Train a new model using **incremental learning** (see advanced section)

### 4. **Real-time Performance**
To improve inference speed:
- Use the TFLite quantized model (already applied)
- Enable GPU acceleration (requires TensorFlow GPU)
- Reduce input resolution (not recommended for accuracy)

---

## Model Architecture

The final trained model uses a **3-layer neural network**:

```
Input (42 floats: 21 keypoints × 2 coordinates)
    ↓
Dense Layer 1 (128 units, ReLU activation + 25% Dropout)
    ↓
Dense Layer 2 (64 units, ReLU activation)
    ↓
Output Layer (41 units, Softmax activation)
    ↓
Output: Probability for each of 41 classes
```

---

## Next Steps

1. ✅ Update labels CSV (already done)
2. ✅ Enhance data collection UI (already done)
3. **→ Collect training data: Run `python app.py` and press 'k' for each class**
4. **→ Train model: Run `python train_41class_classifier.py`**
5. **→ Test inference: Run `python app.py` and press 'n' to test**
6. **→ Iterate: Collect more data for poorly recognized classes and retrain**

---

## Support & Questions

For issues or questions:
- Check the troubleshooting section above
- Verify data format in `keypoint.csv`
- Ensure TensorFlow is installed: `pip install tensorflow`
- Check that all model files exist in `model/asl_classifier/`

Good luck with your hand gesture recognition model! 🎉
