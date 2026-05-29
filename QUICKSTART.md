# Quick Start Guide - 26 Alphabets + 15 Phrases

## TL;DR: 3-Step Workflow

### Step 1: Collect Training Data (10-15 minutes)
```bash
python app.py
```
- Press **`k`** to enter keypoint collection mode
- Press **`0`** for letter A, **`1`** for B, ... **`25`** for Z
- Press **`26`** for "hello", **`27`** for "goodbye", ... **`40`** for "see you later"
- Make the gesture 50-100 times (keep pressing the key while gesturing)
- Collect data for all 41 classes (A-Z + 15 phrases)

### Step 2: Train the Model (5-30 minutes depending on data size)
```bash
python train_41class_classifier.py
```
You can optionally customize:
```bash
python train_41class_classifier.py --epochs 30 --batch 32
```

### Step 3: Test Your Model!
```bash
python app.py
```
- Press **`n`** to enter idle/inference mode
- Make hand gestures to see live predictions
- The app will show: **Letter/Phrase → Confidence**

---

## Classes Quick Reference

| Class # | Label | Gesture |
|---------|-------|---------|
| 0-25 | A-Z | Letter finger-spelling shapes |
| 26 | hello | Wave hand greeting |
| 27 | goodbye | Wave side-to-side |
| 28 | thank you | Hands together, slight bow |
| 29 | please | Open palm gesture |
| 30 | yes | Thumbs up |
| 31 | no | Hand shake/cross motion |
| 32 | i love you | Heart/ILY sign |
| 33 | help | Both hands up |
| 34 | sorry | Hand over chest |
| 35 | okay | OK sign (pinched) |
| 36 | good morning | Salute greeting |
| 37 | good night | Wave down |
| 38 | nice to meet you | Handshake |
| 39 | how are you | Thumbs up inquiry |
| 40 | see you later | Wave goodbye |

---

## What Was Added?

✅ **Updated `asl_labels.csv`**: Now includes 26 letters A-Z + 15 common phrases (41 total classes)

✅ **Enhanced `app.py`**: Shows class names during data collection for better UX
- Clear display of which letter/phrase you're recording
- On-screen instructions: "Make gesture 10+ times"
- Class mapping automatically shows (e.g., "0: A", "26: HELLO")

✅ **Updated `web_app.py`**: Supports all 41 classes

✅ **New Training Script**: `train_41class_classifier.py`
- User-friendly interface
- Automatic data validation
- Progress display
- Exports to TFLite format

✅ **Comprehensive Guide**: `DATA_COLLECTION_AND_TRAINING_GUIDE.md`
- Detailed step-by-step instructions
- Best practices for data collection
- Troubleshooting tips
- Advanced fine-tuning examples

---

## Troubleshooting

**Problem**: "No valid training data found"
- **Solution**: Make sure you ran `python app.py`, pressed `k`, selected a class with `0-40`, and made gestures

**Problem**: Model accuracy is low
- **Solution**: Collect more samples per class (100+ is better than 50)

**Problem**: Training takes forever
- **Solution**: Reduce epochs with `--epochs 15` or reduce batch size with `--batch 16`

**Problem**: TensorFlow not found
- **Solution**: Install with `pip install tensorflow`

---

## Files Modified/Created

```
✅ model/asl_classifier/asl_labels.csv          (UPDATED: 26 letters + 15 phrases)
✅ app.py                                        (ENHANCED: Better data collection UI)
✅ web_app.py                                    (UPDATED: Supports 41 classes)
✅ train_41class_classifier.py                   (NEW: Easy training script)
✅ DATA_COLLECTION_AND_TRAINING_GUIDE.md         (NEW: Detailed documentation)
✅ QUICKSTART.md                                 (NEW: This file!)
```

---

## Pro Tips

1. **Collection Quality > Quantity**: 100 good samples beats 1000 bad samples
2. **Vary Your Data**: Move around, use different lighting, different hand positions
3. **Test After Each Class**: Run the app in inference mode to check if a letter is recognizable
4. **Backup Your Data**: Save `model/keypoint_classifier/keypoint.csv` before retraining
5. **Incremental Training**: Once you have a good baseline, you can add more data and retrain

---

## Next Steps

1. **For immediate testing**: Use the demo model already included (4 hand signs + optional ASL)
2. **For custom training**: Follow the 3-step workflow above
3. **For more detail**: Read `DATA_COLLECTION_AND_TRAINING_GUIDE.md`

---

## Need Help?

- Check the comprehensive guide: `DATA_COLLECTION_AND_TRAINING_GUIDE.md`
- Verify TensorFlow is installed: `pip list | grep tensorflow`
- Check model files exist: `ls model/asl_classifier/`
- Review app logs for errors

Good luck! 🎉
