#!/usr/bin/env python
# Lightweight Flask server that streams the camera and shows the hand overlays
# Uses the same drawing functions from app.py; offers UI toggle endpoints

import os
import csv
import time
import threading
from io import BytesIO

from flask import Flask, Response, render_template, jsonify
from flask import request
from flask_cors import CORS

import cv2 as cv
import numpy as np
from collections import Counter, deque
import random

# Import drawing / helper functions from app.py
from app import (
    calc_bounding_rect,
    calc_landmark_list,
    pre_process_landmark,
    pre_process_point_history,
    draw_landmarks,
    draw_bounding_rect,
    draw_info_text,
    draw_point_history,
    draw_info,
    draw_asl_ui,
    KeyPointClassifier,
    PointHistoryClassifier,
)

try:
    from model.asl_classifier.asl_classifier import load_asl_classifier
except Exception:
    load_asl_classifier = None

app = Flask(__name__, template_folder='web/templates', static_folder='web/static')
CORS(app)

# Global flags toggled via API or keys
FLAGS = {
    'show_asl_ui': True,
    'logging_enabled': False,
    # When true, draw overlay text (labels, confidences) directly on the camera frames.
    # For the web UI we set this False so the camera preview is clean and text is shown only in the right-side panel.
    'render_text_in_frame': False,
}

# Camera & inference objects
cap = None
frame_lock = threading.Lock()
latest_frame = None
frame_ready = threading.Event()
stop_event = threading.Event()
state_lock = threading.Lock()

# Setup models
mp_hands = None
hands = None
keypoint_classifier = None
point_history_classifier = None
asl_classifier = None

# UI smoothing/history
point_history = None
finger_gesture_history = None
asl_history = None
asl_conf_history = None

# Read labels
keypoint_classifier_labels = []
point_history_classifier_labels = []
asl_label_list = None

# Recognized text / UI state
recognized_text = ''
last_letter = None
top_k_probs = []
last_conf = 0.0
last_added_label = None
consecutive_frame_count = 0
frame_threshold = 5  # Require 5 consecutive frames before adding label


def init_models(device=0, width=960, height=540):
    global cap, mp_hands, hands, keypoint_classifier, point_history_classifier, asl_classifier
    global point_history, finger_gesture_history, asl_history, asl_conf_history
    global keypoint_classifier_labels, point_history_classifier_labels, asl_label_list
    global recognized_text, last_letter, top_k_probs, last_conf, last_added_label, consecutive_frame_count, frame_threshold

    cap = cv.VideoCapture(device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)

    from mediapipe import solutions as mp_solutions
    mp_hands = mp_solutions.hands
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                            min_detection_confidence=0.7, min_tracking_confidence=0.5)

    keypoint_classifier = KeyPointClassifier()
    point_history_classifier = PointHistoryClassifier()

    if load_asl_classifier:
        try:
            asl_classifier = load_asl_classifier()
        except Exception:
            asl_classifier = None
    else:
        asl_classifier = None

    point_history = deque(maxlen=16)
    finger_gesture_history = deque(maxlen=16)
    asl_history = deque(maxlen=8)
    asl_conf_history = deque(maxlen=8)
    last_conf = 0.0
    last_added_label = None
    consecutive_frame_count = 0

    # Load labels - fallback gracefully
    try:
        with open('model/keypoint_classifier/keypoint_classifier_label.csv', encoding='utf-8-sig') as f:
            keypoint_classifier_labels = [r[0] for r in csv.reader(f)]
    except Exception:
        keypoint_classifier_labels = []
    try:
        with open('model/point_history_classifier/point_history_classifier_label.csv', encoding='utf-8-sig') as f:
            point_history_classifier_labels = [r[0] for r in csv.reader(f)]
    except Exception:
        point_history_classifier_labels = []

    # Try label list for ASL (26 letters + 15 common phrases)
    asl_labels_csv_path = 'model/asl_classifier/asl_labels.csv'
    if not os.path.exists(asl_labels_csv_path):
        asl_labels_csv_path = 'model/asl_classifier/asl_demo_labels.csv'
    if os.path.exists(asl_labels_csv_path):
        with open(asl_labels_csv_path, encoding='utf-8-sig') as f:
            asl_label_list = [r[0] for r in csv.reader(f)]
    else:
        asl_label_list = [chr(ord('A') + i) for i in range(26)] + ['hello', 'goodbye', 'thank you', 'please', 'yes', 'no', 'i love you', 'help', 'sorry', 'okay', 'good morning', 'good night', 'nice to meet you', 'how are you']


def release_resources():
    global cap, hands
    if cap is not None:
        cap.release()
    if hands is not None:
        hands.close()


def inference_thread():
    """Read camera frames, run inference and store latest overlay frame for streaming."""
    global cap, latest_frame
    global recognized_text, last_letter, top_k_probs, last_conf
    frame_index = 0
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue
        frame = cv.flip(frame, 1)
        debug_image = frame.copy()

        image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = hands.process(image)
        image.flags.writeable = True

        if results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                brect = calc_bounding_rect(debug_image, hand_landmarks)
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)

                pre_processed_landmark_list = pre_process_landmark(landmark_list)
                pre_processed_point_history_list = pre_process_point_history(debug_image, point_history)

                # Keypoint classification (existing behavior)
                hand_sign_id = keypoint_classifier(pre_processed_landmark_list)
                # Point history
                if hand_sign_id == 2:
                    point_history.append(landmark_list[8])
                else:
                    point_history.append([0, 0])

                # Finger gesture classification
                finger_gesture_id = 0
                if len(pre_processed_point_history_list) == (16 * 2):
                    finger_gesture_id = point_history_classifier(pre_processed_point_history_list)
                finger_gesture_history.append(finger_gesture_id)
                most_common_fg_id = Counter(finger_gesture_history).most_common()

                debug_image = draw_bounding_rect(True, debug_image, brect)
                debug_image = draw_landmarks(debug_image, landmark_list)
                # Draw landmarks and bbox, but avoid writing text into the frame when web UI prefers a clean preview.
                if FLAGS.get('render_text_in_frame', False):
                    debug_image = draw_info_text(debug_image, brect, handedness, keypoint_classifier_labels[hand_sign_id], point_history_classifier_labels[most_common_fg_id[0][0]] if most_common_fg_id else '')

                # ASL classifier
                if asl_classifier and asl_classifier.loaded:
                    label, conf, probs = asl_classifier.predict(pre_processed_landmark_list)
                else:
                    # demo mapping for basic tests
                    demo_map = {'Open': 'A', 'Close': 'E', 'Pointer': 'D', 'OK': 'O'}
                    kp_label = keypoint_classifier_labels[hand_sign_id] if hand_sign_id < len(keypoint_classifier_labels) else ''
                    label = demo_map.get(kp_label, 'N/A')
                    # Add small jitter so confidence is not fixed (useful for UI demo)
                    if label != 'N/A':
                        # give a broader jitter range so the UI updates visibly during demo
                        conf = random.uniform(0.35, 0.95)
                        conf = max(0.0, min(1.0, conf))
                    else:
                        conf = 0.0
                    probs = None

                asl_history.append(label)
                asl_conf_history.append(conf)
                smoothed_label = Counter(asl_history).most_common(1)[0][0] if asl_history else 'N/A'
                avg_conf = sum(asl_conf_history) / len(asl_conf_history) if asl_conf_history else 0.0

                # Update global recognized_text, last_conf and top_k_probs (thread-safe)
                with state_lock:
                    global last_added_label, consecutive_frame_count
                    # Require multiple consecutive frames to reduce spam
                    threshold = 0.6
                    if label != 'N/A' and conf >= threshold:
                        if label == last_letter:
                            # Same label, increment frame counter
                            consecutive_frame_count += 1
                        else:
                            # Different label, reset counter
                            consecutive_frame_count = 1
                            last_letter = label
                        
                        # Only add to recognized_text after seeing the label for enough frames
                        # and if it's different from the last added label
                        if consecutive_frame_count >= frame_threshold and label != last_added_label:
                            # Add space before new word (if text not empty)
                            if recognized_text:
                                recognized_text += ' '
                            recognized_text += label
                            last_added_label = label
                            consecutive_frame_count = 0  # Reset for next label
                    elif label == 'N/A':
                        # Reset counter when no valid gesture
                        consecutive_frame_count = 0
                    
                    # update last_conf every frame
                    last_conf = float(conf if conf is not None else 0.0)
                    # set top_k_probs
                    if probs is not None and asl_label_list is not None:
                        # convert to list of labels with their probabilities
                        topk = np.argsort(probs)[-3:][::-1]
                        top_k_probs = [(asl_label_list[i], float(probs[i])) for i in topk]
                    else:
                        # If we don't have per-class probs, still set a fallback top_k with current label/conf so the UI can show a bar
                        if label != 'N/A' and conf > 0:
                            top_k_probs = [(label, float(conf))]
                        else:
                            top_k_probs = []
                            # ensure last_conf is set to 0 when we have no probabilities
                            last_conf = 0.0

                # Only draw the ASL overlay (large text + bars) inside the frame if explicitly enabled. Keep it off for the web UI.
                if FLAGS['show_asl_ui'] and FLAGS.get('render_text_in_frame', False):
                    debug_image = draw_asl_ui(debug_image, smoothed_label, avg_conf, probs, asl_history, asl_label_list)

        else:
            point_history.append([0,0])
            # clear per-frame confidence when no hand is detected
            with state_lock:
                top_k_probs = []
                last_conf = 0.0

        debug_image = draw_point_history(debug_image, point_history)
        # Avoid writing text info (FPS, status) directly into the frame for web UI. Only show text in right sidebar.
        if FLAGS.get('render_text_in_frame', False):
            debug_image = draw_info(debug_image, 0, 0, -1, asl_label_list)

        # Save JPEG to latest_frame
        ret2, encoded = cv.imencode('.jpg', debug_image, [int(cv.IMWRITE_JPEG_QUALITY), 85])
        if not ret2:
            continue
        with frame_lock:
            latest_frame = encoded.tobytes()
        frame_ready.set()
        frame_index += 1


@app.route('/')
def index():
    return render_template('index.html')


def stream_frames():
    while not stop_event.is_set():
        frame_ready.wait()
        with frame_lock:
            f = latest_frame
        if f is None:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + f + b'\r\n')
        time.sleep(0.02)


@app.route('/video_feed')
def video_feed():
    return Response(stream_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/toggle_asl')
def toggle_asl():
    FLAGS['show_asl_ui'] = not FLAGS['show_asl_ui']
    return jsonify({'show_asl_ui': FLAGS['show_asl_ui']})


@app.route('/toggle_logging')
def toggle_logging():
    FLAGS['logging_enabled'] = not FLAGS['logging_enabled']
    return jsonify({'logging_enabled': FLAGS['logging_enabled']})


@app.route('/toggle_render_text')
def toggle_render_text():
    FLAGS['render_text_in_frame'] = not FLAGS['render_text_in_frame']
    return jsonify({'render_text_in_frame': FLAGS['render_text_in_frame']})


@app.route('/status')
def status():
    return jsonify({'show_asl_ui': FLAGS['show_asl_ui'], 'logging_enabled': FLAGS['logging_enabled'], 'render_text_in_frame': FLAGS.get('render_text_in_frame', False)})


@app.route('/api/asl_status')
def api_asl_status():
    with state_lock:
        label = recognized_text[-1] if recognized_text else 'N/A'
        conf = float(asl_conf_history[-1]) if (asl_conf_history is not None and len(asl_conf_history) > 0) else 0.0
        recent = recognized_text
        topk = [{'label': l, 'prob': p} for l, p in top_k_probs] if top_k_probs is not None else []
        # prefer the best available confidence for the currently shown label
        # if topk exists, prefer topk[0].prob, otherwise fall back to conf
        best_conf = topk[0]['prob'] if len(topk) > 0 and 'prob' in topk[0] else None
        avg_conf = float(sum(asl_conf_history) / len(asl_conf_history)) if (asl_conf_history is not None and len(asl_conf_history) > 0) else 0.0
    # Expose a consistent `conf` value to clients: prefer the best topk probability when available
    # final_conf preference: topk[0].prob > last_conf > avg_conf
    final_conf = float(best_conf if best_conf is not None else (last_conf if last_conf is not None else avg_conf))
    return jsonify({'label': label, 'conf': final_conf, 'avg_conf': avg_conf, 'recent': recent, 'topk': topk})


@app.route('/api/clear_asl', methods=['POST'])
def api_clear_asl():
    global recognized_text, last_letter, last_added_label, consecutive_frame_count
    with state_lock:
        recognized_text = ''
        last_letter = None
        last_added_label = None
        consecutive_frame_count = 0
        last_letter = None
    return jsonify({'cleared': True})


def run_server(host='0.0.0.0', port=5000):
    # init models & camera
    init_models()
    thread = threading.Thread(target=inference_thread, daemon=True)
    thread.start()
    try:
        app.run(host=host, port=port, threaded=True)
    finally:
        stop_event.set()
        release_resources()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=540)
    parser.add_argument('--port', type=int, default=5000)
    args = parser.parse_args()

    init_models(device=args.device, width=args.width, height=args.height)
    run_server(host='0.0.0.0', port=args.port)
