# Word Recognition Quick Start

Get word recognition working in 3 simple steps.

## Step 1: Collect Word Gestures (5-10 minutes)

Run the interactive collection tool:

```bash
python scripts/collect_word_data.py
```

**What to do:**
- Follow the on-screen prompts
- For each word, perform the gesture 50-100 times
- Position your hand naturally in front of the camera
- Press SPACE to save each gesture sample
- Press ESC when done with a word

**Supported words:**
```
hello, goodbye, thank you, please, yes, no,
i love you, help, sorry, okay,
good morning, good night, nice to meet you,
how are you, see you later
```

## Step 2: Train the Model (2-5 minutes)

After collecting data, train the model:

```bash
python scripts/train_word_model.py --epochs 30
```

The script will:
- Load your collected gesture data
- Train a neural network on the words
- Convert to efficient TensorFlow Lite format
- Show training progress and accuracy

**Example output:**
```
✓ Loaded 850 samples
✓ Found 15 word classes
Training model (30 epochs)...
Epoch 1/30 - loss: 2.1234, accuracy: 0.1250, val_accuracy: 0.2333
...
Epoch 30/30 - loss: 0.0512, accuracy: 0.9868, val_accuracy: 0.9667
✓ Training complete!
Final validation accuracy: 0.9667
Model saved: model/asl_classifier/asl_word_classifier.tflite
```

## Step 3: Test Recognition (realtime)

Run the app and test your trained model:

```bash
python app.py
```

**How to test:**
1. Your trained model is automatically loaded
2. Perform each word gesture in front of the camera
3. Press **`a`** to toggle the word recognition overlay (top-right corner)
4. You'll see the predicted word and confidence percentage
5. Press **`l`** to enable logging (predictions saved to `logs/asl_predictions.csv`)
6. Press **`Esc`** to exit

**What you'll see:**
```
Top-right overlay shows:
HELLO - 95%

Below that, top-3 predictions:
hello: 95%
goodbye: 3%
thank you: 2%

Recent detections: HELLOHELLOGDBYETHKUUU
```

---

## That's It! 🎉

Your word recognition system is now working!

### Next Steps (Optional)

- **More words?** Edit `model/word_classifier_config.py` to add custom words
- **Better accuracy?** Collect more data (100-200 samples per word)
- **Production ready?** Set the model as default:
  ```bash
  cp model/asl_classifier/asl_word_classifier.tflite model/asl_classifier/asl_classifier.tflite
  cp model/asl_classifier/asl_word_classifier_labels.csv model/asl_classifier/asl_labels.csv
  ```

---

## Troubleshooting

### "Model not found" error
- Make sure you completed training in Step 2

### Predictions are wrong
- Collect more data (especially for words with poor accuracy)
- Make more varied gestures during collection
- Train with more epochs: `python scripts/train_word_model.py --epochs 50`

### Training takes too long
- Use fewer epochs: `python scripts/train_word_model.py --epochs 10`
- Data collection is slow: Check internet connection for dependencies

### Camera not working
- Try: `python app.py --device 1` (if using device 1 instead of 0)

---

## File Organization

After completing all steps:

```
project/
├── data/
│   └── word_landmarks.csv          ← Training data
├── model/
│   └── asl_classifier/
│       ├── asl_word_classifier.tflite    ← Your trained model
│       ├── asl_word_classifier_labels.csv ← Your labels
│       └── keypoint.csv            ← Raw collected data
├── logs/
│   └── asl_predictions.csv         ← Prediction logs
└── scripts/
    ├── collect_word_data.py        ← Data collection tool
    └── train_word_model.py         ← Training tool
```

---

For more details, see [WORD_RECOGNITION_GUIDE.md](WORD_RECOGNITION_GUIDE.md)
