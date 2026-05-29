# Hand Gesture Recognition Web Interface

**Real-time hand gesture and American Sign Language (ASL) recognition system with a modern Flask web interface.**

A full-stack web application that detects and classifies hand gestures using MediaPipe, with 41 recognizable classes (26 alphabets A-Z + 15 common ASL phrases). The responsive web UI provides live camera streaming, real-time predictions, customizable overlays, and prediction logging capabilities.
## 🎯 Features

- **41 Gesture Classes** – Complete alphabet recognition (A-Z) plus 15 common ASL phrases
- **Real-Time Streaming** – Live camera feed with sub-100ms inference latency
- **Responsive Web UI** – Full-screen, mobile-friendly interface built with Flask and vanilla JavaScript
- **Prediction Overlay** – Toggle ASL prediction panel with live confidence scores
- **CSV Logging** – Export predictions with timestamps and confidence metrics for analysis
- **TensorFlow Lite Models** – Optimized .tflite models for fast inference on CPU
- **MediaPipe Integration** – Industry-standard hand detection and keypoint extraction
- **Multi-Model Support** – Keypoint classifier + Point history classifier + ASL classifier

## 📋 What You Get

- **Flask Web Application** – `web_app.py` serving the UI and camera stream
- **Pre-trained Models** – 4 production-ready TensorFlow Lite classifiers
- **Responsive Frontend** – HTML5/CSS3/JavaScript UI with real-time updates
- **Training Infrastructure** – Jupyter notebooks for custom model training
- **Demo & Utilities** – Data collection scripts and visualization tools

## ⚙️ Requirements

- **Python** 3.8 or later
- **MediaPipe** 0.8.1+
- **OpenCV** 3.4.2+
- **TensorFlow** 2.3.0+ (for inference and training)
- **Flask** 2.0+ with Flask-CORS
- **NumPy** 1.21+
- **scikit-learn** 0.23.2+ (optional, for training utilities)
- **matplotlib** 3.3.2+ (optional, for confusion matrices)

### System Requirements
- Webcam/camera device (optional for testing without live feed)
- 2GB+ RAM recommended
- CPU-only inference supported (GPU optional)

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repo-url>
cd hand-gesture-recognition-mediapipe

# Create virtual environment (recommended)
python -m venv .venv

# Activate virtual environment
# On Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Web Application

```bash
python web_app.py
```

Then open your browser to **http://127.0.0.1:5000** and you should see:
- Live camera feed filling the entire screen
- Real-time hand gesture predictions
- Confidence scores for each prediction
- ASL overlay panel (top-right)

### 3. Usage Controls

| Key | Action |
|-----|--------|
| **`A`** | Toggle ASL prediction overlay panel |
| **`L`** | Toggle prediction logging to CSV |
| **`Esc`** | Exit application |

## 📊 Gesture Classes Reference

### Alphabets (Classes 0-25)
```
A B C D E F G H I J K L M N O P Q R S T U V W X Y Z
```

### Phrases (Classes 26-40)

| ID | Phrase | Description |
|----|--------|-------------|
| 26 | hello | Wave hand greeting |
| 27 | goodbye | Wave hand side-to-side |
| 28 | thank you | Hands together, slight bow motion |
| 29 | please | Open palm upward gesture |
| 30 | yes | Thumbs up sign |
| 31 | no | Hand shake/cross motion |
| 32 | i love you | ILY/heart sign |
| 33 | help | Both hands raised up |
| 34 | sorry | Hand over chest |
| 35 | okay | OK sign (thumb + index pinched) |
| 36 | good morning | Salute greeting pose |
| 37 | good night | Wave downward motion |
| 38 | (reserved) | - |
| 39 | (reserved) | - |
| 40 | (reserved) | - |

## 📁 Project Structure

```
hand-gesture-recognition-mediapipe/
│
├── web_app.py                    # Flask web server (main entry point for web UI)
├── app.py                        # Desktop demo application
├── requirements.txt              # Python dependencies
│
├── web/                          # Web UI frontend
│   ├── templates/
│   │   └── index.html            # Main web interface (responsive)
│   └── static/
│       ├── main.js               # Frontend logic and real-time updates
│       └── main.css              # Responsive styling
│
├── model/                        # ML models and classifiers
│   ├── keypoint_classifier/
│   │   ├── keypoint_classifier.tflite     # Hand sign classifier model
│   │   ├── keypoint_classifier_label.csv  # A-Z and phrase labels
│   │   └── keypoint_classifier.py         # Inference wrapper
│   │
│   ├── point_history_classifier/
│   │   ├── point_history_classifier.tflite
│   │   ├── point_history_classifier_label.csv
│   │   └── point_history_classifier.py
│   │
│   ├── asl_classifier/
│   │   ├── asl_classifier.tflite          # Optional ASL classifier
│   │   ├── asl_labels.csv
│   │   └── asl_classifier.py
│   │
│   └── word_classifier_config.py          # Configuration for word models
│
├── utils/
│   ├── cvfpscalc.py              # FPS calculation utility
│   └── __init__.py
│
├── scripts/                      # Training and utility scripts
│   ├── collect_word_data.py      # Collect gesture training data
│   ├── prepare_word_data.py      # Prepare data for training
│   ├── train_word_model.py       # Train custom classifiers
│   └── create_demo_asl_model.py  # Generate demo ASL model
│
├── keypoint_classification.ipynb # Jupyter notebook for training hand signs
├── point_history_classification.ipynb # Notebook for gesture training
│
├── QUICKSTART.md                 # Quick start guide (41 classes)
├── README.md                     # This file
└── .gitignore                    # Git ignore rules
```

## 🏗️ Web Application Architecture

### Backend: Flask Server (`web_app.py`)

The Flask application handles:
- **Camera streaming** – Captures frames from webcam and processes them with MediaPipe
- **Real-time inference** – Runs gesture predictions on each frame
- **REST API** – Endpoints for toggling overlay and logging
- **Frame serving** – Streams processed frames to the web UI via HTTP multipart response

**Key endpoints:**
- `GET /` – Serves the main web UI
- `GET /video_feed` – Streams camera frames with predictions
- `POST /toggle_asl` – Toggle ASL overlay visibility
- `POST /toggle_logging` – Enable/disable CSV logging
- `GET /api/status` – Get current application status

### Frontend: Responsive Web UI

**Technologies:**
- HTML5 canvas for video rendering
- Vanilla JavaScript for real-time updates
- CSS3 for responsive, full-screen layout
- WebSocket-ready (future enhancement)

**Features:**
- Full-screen video display
- Real-time confidence scores
- Clickable overlay toggle
- Keyboard shortcuts for quick access
- Mobile-responsive design

## 🎓 How It Works

### 1. Hand Detection (MediaPipe)
MediaPipe Hand Detector identifies hand presence and extracts 21 landmark points per hand:
- Wrist, palm center
- Finger joints (MCP, PIP, DIP, TIP)
- Returns normalized coordinates and confidence

### 2. Feature Preprocessing
Landmarks are preprocessed:
- Normalize to bounding box
- Create relative coordinates
- Generate augmented features for robustness
- Prepare for model inference

### 3. Gesture Classification
Two-stage classification approach:
- **Keypoint Classifier** – Classifies static hand poses (A-Z + phrases)
- **Point History Classifier** – Tracks hand motion over time for dynamic gestures
- Confidence-based thresholding to reduce false positives

### 4. Result Rendering
- Predictions displayed in the web UI with confidence scores
- Optional ASL overlay shows prediction details
- Results logged to CSV when logging enabled

## 📊 CSV Logging Format

When logging is enabled (press `L`), predictions are saved to `logs/asl_predictions.csv`:

```csv
timestamp,frame,label,confidence,smoothed_label,avg_conf,hand_sign
2024-01-15 10:30:45.123,1542,A,0.95,A,0.94,right
2024-01-15 10:30:45.234,1543,A,0.93,A,0.94,right
2024-01-15 10:30:45.345,1544,B,0.88,B,0.89,right
```

**Column Descriptions:**
- `timestamp` – UTC timestamp of prediction
- `frame` – Video frame number
- `label` – Predicted gesture class (A-Z or phrase)
- `confidence` – Model confidence score (0.0-1.0)
- `smoothed_label` – Smoothed prediction after temporal filtering
- `avg_conf` – Average confidence across smoothing window
- `hand_sign` – Which hand detected (left/right)

## 🎓 Training Custom Models

### Collect Your Own Data

```bash
python app.py
```

**In desktop mode, press:**
- **`K`** – Enter keypoint collection mode
- **`0-25`** – Record class 0 (A) through class 25 (Z)
- **`26-40`** – Record phrase classes
- Make 50-100 samples of each gesture
- Data saved to `model/keypoint_classifier/keypoint.csv`

### Train a New Model

1. Open `keypoint_classification.ipynb` in Jupyter
2. Update `NUM_CLASSES` if adding new classes
3. Run all cells to train and convert to TFLite
4. Model saved to `model/keypoint_classifier/keypoint_classifier.tflite`

```bash
jupyter notebook keypoint_classification.ipynb
```

See [QUICKSTART.md](QUICKSTART.md) for detailed training instructions.

## 🔧 Advanced Configuration

### Camera Settings

Edit `web_app.py` to adjust camera parameters:

```python
FLAGS = {
    'show_asl_ui': True,
    'logging_enabled': False,
    'render_text_in_frame': False,  # Draw text overlays on stream
}

# Camera device and resolution
cap = cv.VideoCapture(0)  # 0 = default camera
cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv.CAP_PROP_FPS, 30)
```

### Model Inference Thresholds

Modify confidence thresholds in `web_app.py`:

```python
MIN_DETECTION_CONFIDENCE = 0.5  # MediaPipe hand detection
MIN_TRACKING_CONFIDENCE = 0.5   # Reduce jitter in predictions
CLASSIFICATION_THRESHOLD = 0.7  # Minimum confidence to show prediction
```

### Enable GPU Acceleration

For NVIDIA GPU support:

```bash
pip install tensorflow[and-cuda]
```

Then update TensorFlow interpreter options in code:

```python
interpreter = tf.lite.Interpreter(
    model_path='model.tflite',
    num_threads=4,
    experimental_enable_xnnpack=True
)
```

## 🌐 API Reference

### REST Endpoints

**Get Status:**
```bash
curl http://127.0.0.1:5000/api/status
```

Response:
```json
{
  "status": "running",
  "camera": "active",
  "asl_overlay": true,
  "logging_enabled": false,
  "fps": 28.5
}
```

**Toggle ASL Overlay:**
```bash
curl -X POST http://127.0.0.1:5000/toggle_asl
```

**Toggle Logging:**
```bash
curl -X POST http://127.0.0.1:5000/toggle_logging
```

## 🐛 Troubleshooting

### Problem: No camera feed displays
- **Solution:** Check webcam connection. Try different camera index:
```python
cap = cv.VideoCapture(0)  # Try 1, 2, etc.
```

### Problem: Predictions are inaccurate
- **Solution:** 
  - Ensure good lighting
  - Make gestures clearly and at chest height
  - Retrain model with more diverse data
  - Adjust `MIN_DETECTION_CONFIDENCE` threshold

### Problem: Web UI loads but no video
- **Solution:** Check Flask server output for errors. Ensure camera permissions are granted.

### Problem: High CPU usage
- **Solution:**
  - Reduce camera resolution
  - Lower frame rate
  - Disable text rendering with `render_text_in_frame = False`
  - Use GPU acceleration if available

### Problem: "No module named 'mediapipe'"
- **Solution:**
```bash
pip install --upgrade mediapipe
```

## 📚 Documentation

- **[QUICKSTART.md](QUICKSTART.md)** – Get started with 41 gesture classes in 3 steps
- **[IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)** – Technical details of models
- **[DATA_COLLECTION_AND_TRAINING_GUIDE.md](DATA_COLLECTION_AND_TRAINING_GUIDE.md)** – Comprehensive training guide

## 🏆 Credits

**Original Project:**
- [Kazuhito Takahashi](https://twitter.com/KzhtTkhs) – Hand Gesture Recognition using MediaPipe

**English Translation & Improvements:**
- [Nikita Kiselov](https://github.com/kinivi)

**Web Interface & Modernization:**
- Our team enhancements for production-ready Flask web UI

**Libraries & Technologies:**
- [MediaPipe](https://mediapipe.dev/) – Hand detection framework
- [TensorFlow Lite](https://www.tensorflow.org/lite) – Model optimization
- [Flask](https://flask.palletsprojects.com/) – Web framework
- [OpenCV](https://opencv.org/) – Computer vision utilities

## 📄 License

This project is under the [Apache License 2.0](LICENSE). See LICENSE file for details.

---

**Made with ❤️ for gesture recognition and ASL accessibility.**
