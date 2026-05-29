#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Interactive Word Data Collection Tool

This tool helps you collect hand gesture samples for each word in a systematic way.
It displays word names and guides you through collecting data for each one.

Usage:
    python scripts/collect_word_data.py

You'll be guided through collecting gestures for each word class.
"""

import cv2 as cv
import numpy as np
import csv
import os
import sys
import time
import mediapipe as mp
from collections import deque, Counter
import itertools
import copy

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from utils import CvFpsCalc
from model import KeyPointClassifier
from model.word_classifier_config import get_word_by_id, WORD_MAPPING, get_all_word_ids


def collect_word_data():
    """Interactive word data collection."""
    
    # Get target words
    word_ids = get_all_word_ids()
    
    print("\n" + "="*70)
    print("WORD GESTURE DATA COLLECTION TOOL")
    print("="*70)
    print("\nSupported words:")
    for word_id in word_ids:
        word = get_word_by_id(word_id)
        print(f"  {word_id}: {word.upper()}")
    
    print("\n⚠️  IMPORTANT INSTRUCTIONS:")
    print("  1. Position your hand in front of the camera")
    print("  2. When prompted, make the word gesture")
    print("  3. Hold the gesture for 1-2 seconds")
    print("  4. Collect 50-100 samples per word for best results")
    print("  5. Press SPACE to start collecting, ESC to skip word")
    print("  6. Data is saved to: model/keypoint_classifier/keypoint.csv")
    print("\n" + "="*70 + "\n")
    
    # Camera setup
    cap = cv.VideoCapture(0)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 540)
    
    # MediaPipe setup
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    )
    
    cvFpsCalc = CvFpsCalc(buffer_len=10)
    
    # CSV path
    csv_path = 'model/keypoint_classifier/keypoint.csv'
    
    # Collection status
    total_samples = 0
    word_sample_counts = {wid: 0 for wid in word_ids}
    
    # Collect data for each word
    for word_id in word_ids:
        word = get_word_by_id(word_id)
        samples_collected = 0
        
        print(f"\n📷 Preparing to collect: {word.upper()} (Class {word_id})")
        print(f"   Press SPACE to start, ESC to skip")
        
        # Wait for user to press SPACE or ESC
        wait = True
        while wait:
            ret, image = cap.read()
            if not ret:
                break
            
            image = cv.flip(image, 1)
            fps = cvFpsCalc.get()
            
            # Draw info
            cv.putText(image, f"FPS: {int(fps)}", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2)
            cv.putText(image, f"Word: {word.upper()}", (10, 80), cv.FONT_HERSHEY_SIMPLEX, 1.2, (100, 200, 255), 2)
            cv.putText(image, f"Class: {word_id}", (10, 120), cv.FONT_HERSHEY_SIMPLEX, 0.8, (100, 200, 255), 2)
            cv.putText(image, "Press SPACE to start collecting | ESC to skip", (10, 180), cv.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
            
            cv.imshow('Word Data Collection', image)
            key = cv.waitKey(10)
            
            if key == 32:  # SPACE
                wait = False
            elif key == 27:  # ESC
                wait = False
                break
        
        if key == 27:  # Skip this word
            print(f"   ⏭️  Skipping {word.upper()}")
            continue
        
        # Collect samples
        print(f"   🔴 Collecting data for {word.upper()}...")
        print(f"   Position your hand and perform the gesture repeatedly.")
        
        collecting = True
        while collecting and samples_collected < 100:
            ret, image = cap.read()
            if not ret:
                break
            
            image = cv.flip(image, 1)
            fps = cvFpsCalc.get()
            
            # Detection
            image_rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            results = hands.process(image_rgb)
            image_rgb.flags.writeable = True
            
            # Draw info
            cv.putText(image, f"FPS: {int(fps)}", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2)
            cv.putText(image, f"Word: {word.upper()}", (10, 80), cv.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
            cv.putText(image, f"Class: {word_id}", (10, 120), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv.putText(image, f"Samples: {samples_collected}/100", (10, 160), cv.FONT_HERSHEY_SIMPLEX, 0.8, (100, 200, 255), 2)
            cv.putText(image, "Press ESC when done | SPACE to confirm detection", (10, 200), cv.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
            
            # If hand detected, offer to save
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Extract landmarks
                    landmark_list = []
                    image_width, image_height = image.shape[1], image.shape[0]
                    
                    for landmark in hand_landmarks.landmark:
                        x = int(landmark.x * image_width)
                        y = int(landmark.y * image_height)
                        landmark_list.append([x, y])
                    
                    # Preprocess to relative coordinates
                    temp_landmark_list = copy.deepcopy(landmark_list)
                    base_x, base_y = temp_landmark_list[0][0], temp_landmark_list[0][1]
                    for i, point in enumerate(temp_landmark_list):
                        temp_landmark_list[i][0] = point[0] - base_x
                        temp_landmark_list[i][1] = point[1] - base_y
                    
                    # Normalize
                    temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list))
                    max_value = max(list(map(abs, temp_landmark_list)))
                    if max_value > 0:
                        temp_landmark_list = [n / max_value for n in temp_landmark_list]
                    
                    # Draw landmarks
                    for landmark in landmark_list:
                        cv.circle(image, tuple(landmark), 5, (255, 255, 255), -1)
                    
                    # Offer to save
                    cv.putText(image, "Press SPACE to save", (10, 240), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            cv.imshow('Word Data Collection', image)
            key = cv.waitKey(10)
            
            if key == 27:  # ESC
                collecting = False
            elif key == 32 and results.multi_hand_landmarks:  # SPACE and hand detected
                # Save the data
                for hand_landmarks in results.multi_hand_landmarks:
                    landmark_list = []
                    image_width, image_height = image.shape[1], image.shape[0]
                    
                    for landmark in hand_landmarks.landmark:
                        x = int(landmark.x * image_width)
                        y = int(landmark.y * image_height)
                        landmark_list.append([x, y])
                    
                    # Preprocess
                    temp_landmark_list = copy.deepcopy(landmark_list)
                    base_x, base_y = temp_landmark_list[0][0], temp_landmark_list[0][1]
                    for i, point in enumerate(temp_landmark_list):
                        temp_landmark_list[i][0] = point[0] - base_x
                        temp_landmark_list[i][1] = point[1] - base_y
                    
                    temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list))
                    max_value = max(list(map(abs, temp_landmark_list)))
                    if max_value > 0:
                        temp_landmark_list = [n / max_value for n in temp_landmark_list]
                    
                    # Save to CSV
                    with open(csv_path, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([word_id, *temp_landmark_list])
                    
                    samples_collected += 1
                    total_samples += 1
                    word_sample_counts[word_id] += 1
                    print(f"   ✓ Sample {samples_collected}/100 saved", end='\r')
        
        print(f"\n   ✓ Completed {word.upper()}: {samples_collected} samples")
    
    # Summary
    cap.release()
    cv.destroyAllWindows()
    
    print("\n" + "="*70)
    print("COLLECTION COMPLETE!")
    print("="*70)
    print(f"\nTotal samples collected: {total_samples}")
    print("\nSamples per word:")
    for word_id in sorted(word_ids):
        word = get_word_by_id(word_id)
        count = word_sample_counts[word_id]
        status = "✓" if count > 50 else "⚠" if count > 0 else "✗"
        print(f"  {status} {word_id}: {word:25s} {count:3d} samples")
    
    print(f"\nNext steps:")
    print(f"  1. Prepare training data: python scripts/prepare_word_data.py")
    print(f"  2. Train model: python scripts/train_asl_from_csv.py \\")
    print(f"       --csv data/word_landmarks.csv \\")
    print(f"       --out model/asl_classifier/asl_word_classifier.tflite \\")
    print(f"       --labels model/asl_classifier/asl_word_labels.csv")
    print(f"  3. Test: python app.py (press 'a' to toggle word overlay)")
    print("="*70 + "\n")


if __name__ == '__main__':
    collect_word_data()
