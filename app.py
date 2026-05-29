#!/usr/bin/env python
# -*- coding: utf-8 -*-
import csv
import os
import time
import copy
import argparse
import itertools
from collections import Counter
from collections import deque

import cv2 as cv
import numpy as np
import mediapipe as mp

from utils import CvFpsCalc
from model import KeyPointClassifier
from model import PointHistoryClassifier
try:
    from model.asl_classifier.asl_classifier import load_asl_classifier
except Exception:
    # Import will fail if TF not available or files missing; handled later
    load_asl_classifier = None
try:
    from model.word_classifier_config import get_word_by_id, WORD_MAPPING
except Exception:
    # Fallback if word config not available
    get_word_by_id = lambda x: f"Class_{x}"
    WORD_MAPPING = {}


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", help='cap width', type=int, default=960)
    parser.add_argument("--height", help='cap height', type=int, default=540)

    parser.add_argument('--use_static_image_mode', action='store_true')
    parser.add_argument("--min_detection_confidence",
                        help='min_detection_confidence',
                        type=float,
                        default=0.7)
    parser.add_argument("--min_tracking_confidence",
                        help='min_tracking_confidence',
                        type=int,
                        default=0.5)
    parser.add_argument('--log_asl', action='store_true', help='Enable logging of ASL predictions to logs/asl_predictions.csv')

    args = parser.parse_args()

    return args


def main():
    # Argument parsing #################################################################
    args = get_args()

    cap_device = args.device
    cap_width = args.width
    cap_height = args.height

    use_static_image_mode = args.use_static_image_mode
    min_detection_confidence = args.min_detection_confidence
    min_tracking_confidence = args.min_tracking_confidence

    use_brect = True
    logging_enabled = args.log_asl
    log_path = os.path.join('logs', 'asl_predictions.csv')
    log_header = ['timestamp', 'frame', 'label', 'confidence', 'smoothed_label', 'avg_conf', 'hand_sign']
    if logging_enabled:
        os.makedirs('logs', exist_ok=True)
        if not os.path.exists(log_path):
            with open(log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(log_header)

    # Camera preparation ###############################################################
    cap = cv.VideoCapture(cap_device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, cap_width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, cap_height)

    # Model load #############################################################
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=use_static_image_mode,
        max_num_hands=1,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    keypoint_classifier = KeyPointClassifier()

    point_history_classifier = PointHistoryClassifier()

    # ASL classifier (optional): loads tflite if available
    asl_classifier = None
    if load_asl_classifier:
        try:
            asl_classifier = load_asl_classifier()
            if asl_classifier and getattr(asl_classifier, 'loaded', False):
                print(f'[App] ✓ ASL classifier loaded with {len(asl_classifier.labels)} labels')
            else:
                print(f'[App] ⚠️  ASL classifier failed to load')
        except Exception as e:
            print(f'[App] ⚠️  Error loading ASL classifier: {e}')
            asl_classifier = None
    if asl_classifier is None:
        # Provide a dummy object with same API (but also provide labels if present)
        class _Dummy:
            def __init__(self):
                self.loaded = False
                self.labels = []

            def predict(self, _):
                return 'N/A', 0.0, None

        asl_classifier = _Dummy()

    # Read labels ###########################################################
    with open('model/keypoint_classifier/keypoint_classifier_label.csv',
              encoding='utf-8-sig') as f:
        keypoint_classifier_labels = csv.reader(f)
        keypoint_classifier_labels = [
            row[0] for row in keypoint_classifier_labels
        ]
    with open(
            'model/point_history_classifier/point_history_classifier_label.csv',
            encoding='utf-8-sig') as f:
        point_history_classifier_labels = csv.reader(f)
        point_history_classifier_labels = [
            row[0] for row in point_history_classifier_labels
        ]
    # Load ASL label list (if available) for top-k display
    asl_label_list = None
    asl_labels_csv = 'model/asl_classifier/asl_labels.csv'
    if os.path.exists(asl_labels_csv):
        with open(asl_labels_csv, encoding='utf-8-sig') as f:
            r = csv.reader(f)
            asl_label_list = [row[0] for row in r]
    if asl_label_list is None and hasattr(asl_classifier, 'labels') and asl_classifier.labels:
        asl_label_list = asl_classifier.labels
    # fallback to A-Z
    if asl_label_list is None or len(asl_label_list) == 0:
        asl_label_list = [chr(ord('A') + i) for i in range(26)]

    # FPS Measurement ########################################################
    cvFpsCalc = CvFpsCalc(buffer_len=10)

    # Coordinate history #################################################################
    history_length = 16
    point_history = deque(maxlen=history_length)

    # Finger gesture history ################################################
    finger_gesture_history = deque(maxlen=history_length)
    # ASL detection history (for smoothing)
    asl_history = deque(maxlen=8)
    asl_conf_history = deque(maxlen=8)

    #  ########################################################################
    mode = 0
    show_asl_ui = True

    frame_count = 0
    while True:
        fps = cvFpsCalc.get()
        frame_count += 1

        # Process Key (ESC: end) #################################################
        key = cv.waitKey(10)
        if key == 27:  # ESC
            break
        number, mode = select_mode(key, mode)
        # Toggle ASL UI with 'a'
        if key == ord('a'):
            show_asl_ui = not show_asl_ui
        # Toggle logging with 'l'
        if key == ord('l'):
            logging_enabled = not logging_enabled
            if logging_enabled:
                os.makedirs('logs', exist_ok=True)
                if not os.path.exists(log_path):
                    with open(log_path, 'w', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow(log_header)

        # Camera capture #####################################################
        ret, image = cap.read()
        if not ret:
            break
        image = cv.flip(image, 1)  # Mirror display
        debug_image = copy.deepcopy(image)

        # Detection implementation #############################################################
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)

        image.flags.writeable = False
        results = hands.process(image)
        image.flags.writeable = True

        #  ####################################################################
        if results.multi_hand_landmarks is not None:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                                  results.multi_handedness):
                # Bounding box calculation
                brect = calc_bounding_rect(debug_image, hand_landmarks)
                # Landmark calculation
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)

                # Conversion to relative coordinates / normalized coordinates
                pre_processed_landmark_list = pre_process_landmark(
                    landmark_list)
                pre_processed_point_history_list = pre_process_point_history(
                    debug_image, point_history)
                # Write to the dataset file
                logging_csv(number, mode, pre_processed_landmark_list,
                            pre_processed_point_history_list)

                # Hand sign classification
                hand_sign_id = keypoint_classifier(pre_processed_landmark_list)
                if hand_sign_id == 2:  # Point gesture
                    point_history.append(landmark_list[8])
                else:
                    point_history.append([0, 0])

                # Finger gesture classification
                finger_gesture_id = 0
                point_history_len = len(pre_processed_point_history_list)
                if point_history_len == (history_length * 2):
                    finger_gesture_id = point_history_classifier(
                        pre_processed_point_history_list)

                # Calculates the gesture IDs in the latest detection
                finger_gesture_history.append(finger_gesture_id)
                most_common_fg_id = Counter(
                    finger_gesture_history).most_common()

                # Drawing part
                debug_image = draw_bounding_rect(use_brect, debug_image, brect)
                debug_image = draw_landmarks(debug_image, landmark_list)
                debug_image = draw_info_text(
                    debug_image,
                    brect,
                    handedness,
                    keypoint_classifier_labels[hand_sign_id],
                    point_history_classifier_labels[most_common_fg_id[0][0]],
                )
                # ASL classification (if available)
                asl_res = asl_classifier.predict(pre_processed_landmark_list)
                if isinstance(asl_res, tuple) and len(asl_res) == 3:
                    asl_label, asl_conf, probs = asl_res
                else:
                    # fallback handling (older versions / dummy)
                    try:
                        asl_label, asl_conf = asl_res
                        probs = None
                    except Exception as e:
                        print(f'[DEBUG] ASL predict error: {e}, result: {asl_res}')
                        asl_label, asl_conf, probs = 'N/A', 0.0, None
                # Use the model prediction directly (no fallback demo mapping)
                asl_history.append(asl_label)
                asl_conf_history.append(asl_conf)
                # if classifier returned probs, use them otherwise produce a fallback
                if probs is None:
                    # Create a fallback probs vector with low confidence except for predicted label (if found)
                    probs = np.zeros(len(asl_label_list), dtype=float)
                    if asl_label in asl_label_list:
                        idx = asl_label_list.index(asl_label)
                        probs[idx] = 1.0
                    else:
                        # no prediction -> all zeros
                        pass
                # Smoothed label and average confidence
                most_common_asl = Counter(asl_history).most_common()
                if len(most_common_asl) > 0:
                    smoothed_label = most_common_asl[0][0]
                else:
                    smoothed_label = 'N/A'
                avg_conf = float(sum(asl_conf_history) / len(asl_conf_history)) if len(asl_conf_history) > 0 else 0.0
                if show_asl_ui:
                    debug_image = draw_asl_ui(debug_image, smoothed_label, avg_conf, probs, asl_history, asl_label_list)
                # Always display word in bottom-left corner
                debug_image = draw_word_display_bottom_left(debug_image, smoothed_label, avg_conf)
                if show_asl_ui and logging_enabled:
                    # append to logs with frame count/time
                    ts = int(time.time() * 1000)
                    with open(log_path, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([ts, frame_count, asl_label, asl_conf, smoothed_label, avg_conf, keypoint_classifier_labels[hand_sign_id]])
        else:
            point_history.append([0, 0])

        debug_image = draw_point_history(debug_image, point_history)
        debug_image = draw_info(debug_image, fps, mode, number, asl_label_list)

        # Screen reflection #############################################################
        cv.imshow('Hand Gesture Recognition', debug_image)

    cap.release()
    cv.destroyAllWindows()


def select_mode(key, mode):
    number = -1
    if 48 <= key <= 57:  # 0 ~ 9
        number = key - 48
    # Extended input for word classes (10-24)
    # Press Shift+1 for class 10, Shift+2 for class 11, etc.
    # Or allow sequence: press '1' then '0' for 10, '1' then '1' for 11, etc.
    if key == 110:  # n
        mode = 0
    if key == 107:  # k
        mode = 1
    if key == 104:  # h
        mode = 2
    return number, mode


def calc_bounding_rect(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]

    landmark_array = np.empty((0, 2), int)

    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)

        landmark_point = [np.array((landmark_x, landmark_y))]

        landmark_array = np.append(landmark_array, landmark_point, axis=0)

    x, y, w, h = cv.boundingRect(landmark_array)

    return [x, y, x + w, y + h]


def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]

    landmark_point = []

    # Keypoint
    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        # landmark_z = landmark.z

        landmark_point.append([landmark_x, landmark_y])

    return landmark_point


def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)

    # Convert to relative coordinates
    base_x, base_y = 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y = landmark_point[0], landmark_point[1]

        temp_landmark_list[index][0] = temp_landmark_list[index][0] - base_x
        temp_landmark_list[index][1] = temp_landmark_list[index][1] - base_y

    # Convert to a one-dimensional list
    temp_landmark_list = list(
        itertools.chain.from_iterable(temp_landmark_list))

    # Normalization
    max_value = max(list(map(abs, temp_landmark_list)))

    def normalize_(n):
        return n / max_value

    temp_landmark_list = list(map(normalize_, temp_landmark_list))

    return temp_landmark_list


def pre_process_point_history(image, point_history):
    image_width, image_height = image.shape[1], image.shape[0]

    temp_point_history = copy.deepcopy(point_history)

    # Convert to relative coordinates
    base_x, base_y = 0, 0
    for index, point in enumerate(temp_point_history):
        if index == 0:
            base_x, base_y = point[0], point[1]

        temp_point_history[index][0] = (temp_point_history[index][0] -
                                        base_x) / image_width
        temp_point_history[index][1] = (temp_point_history[index][1] -
                                        base_y) / image_height

    # Convert to a one-dimensional list
    temp_point_history = list(
        itertools.chain.from_iterable(temp_point_history))

    return temp_point_history


def logging_csv(number, mode, landmark_list, point_history_list):
    if mode == 0:
        pass
    if mode == 1 and (0 <= number <= 9):
        csv_path = 'model/keypoint_classifier/keypoint.csv'
        with open(csv_path, 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow([number, *landmark_list])
    if mode == 2 and (0 <= number <= 9):
        csv_path = 'model/point_history_classifier/point_history.csv'
        with open(csv_path, 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow([number, *point_history_list])
    return


def draw_landmarks(image, landmark_point):
    # Modernized landmark styling: colored lines and smaller, cleaner keypoints
    if len(landmark_point) > 0:
        line_color = (0, 150, 255)  # cyan-ish
        accent_color = (255, 255, 255)
        # Draw finger connections with a single pass using a list of edges
        edges = [
            (2, 3), (3, 4),
            (5, 6), (6, 7), (7, 8),
            (9, 10), (10, 11), (11, 12),
            (13, 14), (14, 15), (15, 16),
            (17, 18), (18, 19), (19, 20),
            (0, 1), (1, 2), (2, 5), (5, 9), (9, 13), (13, 17), (17, 0)
        ]
        for (a, b) in edges:
            cv.line(image, tuple(landmark_point[a]), tuple(landmark_point[b]), line_color, 3)
            cv.line(image, tuple(landmark_point[a]), tuple(landmark_point[b]), accent_color, 1)

    # Key Points (clean, flat circles)
    for index, landmark in enumerate(landmark_point):
        # Use a slightly larger circle for fingertips
        radius = 6 if index in (4, 8, 12, 16, 20) else 4
        cv.circle(image, (landmark[0], landmark[1]), radius, accent_color, -1)
        cv.circle(image, (landmark[0], landmark[1]), radius, (30, 30, 30), 1)

    return image


def draw_bounding_rect(use_brect, image, brect):
    if use_brect:
        # Drop shadow (subtle)
        cv.rectangle(image, (brect[0] + 3, brect[1] + 3), (brect[2] + 3, brect[3] + 3), (10, 10, 10), -1)
        # Colored bounding box
        cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[3]), (60, 200, 100), 3)

    return image


def draw_info_text(image, brect, handedness, hand_sign_text,
                   finger_gesture_text):
    # Draw label text above bounding box without opaque background so hand remains visible
    info_text = handedness.classification[0].label[0:]
    if hand_sign_text != "":
        info_text = info_text + ':' + hand_sign_text
    # Compute a safe y position a few pixels above the bbox top
    y_text = brect[1] - 8
    if y_text < 18:
        y_text = brect[1] + 18
    # Draw outlined text (black thicker then white) to keep readability without occlusion
    cv.putText(image, info_text, (brect[0] + 5, y_text), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv.LINE_AA)
    cv.putText(image, info_text, (brect[0] + 5, y_text), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)

    if finger_gesture_text != "":
        # Finger gesture display (kept at top-left)
        cv.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                   cv.LINE_AA)

    return image


def draw_point_history(image, point_history):
    # Draw a colored trail: older points -> blue, newer -> magenta, tip highlighted
    n = len(point_history)
    if n == 0:
        return image

    # Compute gradient colors and sizes
    for index, point in enumerate(point_history):
        x, y = point[0], point[1]
        if x == 0 and y == 0:
            continue

        # ratio: 0 (old) -> 1 (new)
        ratio = index / (n - 1) if n > 1 else 1.0

        # Gradient from blue (255,0,0) to magenta (255,0,255) in BGR
        blue = 255
        green = int(60 * (1.0 - ratio))
        red = int(255 * ratio)
        color = (blue, green, red)

        # Size grows toward the tip
        radius = 1 + int(index / 2)
        thickness = 2
        # Highlight the most recent point (tip)
        if index == n - 1:
            radius = max(radius, 7)
            # draw a glowing ring: outer white, then colored inner
            cv.circle(image, (x, y), radius + 4, (255, 255, 255), 2)
            cv.circle(image, (x, y), radius + 2, (0, 0, 0), 1)
            cv.circle(image, (x, y), radius, color, -1)
        else:
            cv.circle(image, (x, y), radius, color, -1)

    return image


def draw_info(image, fps, mode, number, label_list=None):
    # Minimal, non-obtrusive info: draw small status text in the top-left
    cv.putText(image, f"FPS: {int(fps)}", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2, cv.LINE_AA)
    mode_string = ['Logging Key Point', 'Logging Point History']
    if 1 <= mode <= 2:
        cv.putText(image, f"MODE: {mode_string[mode - 1]}", (10, 60), cv.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv.LINE_AA)
        if 0 <= number <= 9:
            # Display class label (letter or phrase) instead of just number
            label_text = str(number)
            
            # For word classes (10-24 mapped to numbers 0-9 when collecting)
            # Show the corresponding word
            if mode == 1 and 10 <= (number + 10) <= 24:
                word_label = get_word_by_id(number + 10)
                label_text = f"{number}: {word_label.upper()}"
            elif label_list and number < len(label_list):
                label_text = f"{number}: {label_list[number].upper()}"
            
            cv.putText(image, f"CLASS: {label_text}", (10, 90), cv.FONT_HERSHEY_SIMPLEX, 0.7, (100, 200, 255), 1, cv.LINE_AA)
            # Show data collection instruction
            cv.putText(image, "Make gesture 10+ times", (10, 120), cv.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv.LINE_AA)
    else:
        cv.putText(image, "MODE: Idle", (10, 60), cv.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv.LINE_AA)
        cv.putText(image, "Press 'k' for keypoint | 'h' for gesture", (10, 90), cv.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv.LINE_AA)

    return image


def draw_asl_ui(image, label, confidence, probs=None, history=None, label_list=None):
    """Display the predicted ASL label and confidence in a compact top-right overlay.
    Also draws top-3 confidence bars and a history of recent letters."""
    h, w = image.shape[:2]
    pad = 12
    box_w = 180
    box_h = 90
    base_x = w - box_w - pad
    base_y = pad

    # Light translucent background (avoid over hand area)
    overlay = image.copy()
    cv.rectangle(overlay, (base_x, base_y), (w - pad, base_y + box_h), (40, 40, 40), -1)
    cv.addWeighted(overlay, 0.25, image, 0.75, 0, image)

    # Draw label and confidence (big letter)
    letter = str(label)
    conf_pct = int(confidence * 100)
    # Big letter
    cv.putText(image, letter, (base_x + 18, base_y + 56), cv.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 3, cv.LINE_AA)
    # Confidence text
    cv.putText(image, f"{conf_pct}%", (base_x + box_w - 68, base_y + 28), cv.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv.LINE_AA)

    # Top-3 confidence bars
    if probs is not None and label_list is not None and len(probs) == len(label_list):
        top_k = min(3, len(probs))
        top_idxs = np.argsort(probs)[-top_k:][::-1]
        bar_x = base_x + 8
        bar_y = base_y + box_h - 10
        bar_w = box_w - 16
        bar_h = 10
        for i, idx in enumerate(top_idxs):
            lab = label_list[idx]
            val = float(probs[idx])
            pct = int(val * 100)
            # Draw small label and bar
            text_y = bar_y - i * (bar_h + 6)
            cv.putText(image, f"{lab}:{pct}%", (bar_x, text_y - 6), cv.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv.LINE_AA)
            # background
            cv.rectangle(image, (bar_x, text_y), (bar_x + bar_w, text_y + bar_h), (100, 100, 100), -1)
            # filled part
            fill_w = int(bar_w * val)
            cv.rectangle(image, (bar_x, text_y), (bar_x + fill_w, text_y + bar_h), (180, 80, 200), -1)

    # Recent letters history
    if history is not None and len(history) > 0:
        recent = ''.join(list(history)[-8:])
        cv.putText(image, recent, (base_x + 12, base_y + box_h + 26), cv.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2, cv.LINE_AA)

    return image


def draw_word_display_bottom_left(image, word, confidence):
    """Display detected word prominently in bottom-left corner."""
    h, w = image.shape[:2]
    
    # Large dark background box
    box_height = 100
    box_width = 300
    pad = 20
    
    # Bottom-left position
    x1, y1 = pad, h - box_height - pad
    x2, y2 = pad + box_width, h - pad
    
    # Draw semi-transparent background
    overlay = image.copy()
    cv.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv.addWeighted(overlay, 0.6, image, 0.4, 0, image)
    
    # Draw border
    cv.rectangle(image, (x1, y1), (x2, y2), (0, 200, 100), 3)
    
    # Draw word label text (large)
    word_text = str(word).upper()
    
    cv.putText(image, "Detected:", (x1 + 15, y1 + 30), cv.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv.LINE_AA)
    cv.putText(image, word_text, (x1 + 15, y1 + 75), cv.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 100), 3, cv.LINE_AA)
    
    return image


if __name__ == '__main__':
    main()
