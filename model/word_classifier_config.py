#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Word classifier configuration and mapping.
Maps word names to class IDs for data collection and training.
"""

# Define all words to recognize
# Format: class_id: word_name
WORD_MAPPING = {
    10: "hello",
    11: "goodbye",
    12: "thank you",
    13: "please",
    14: "yes",
    15: "no",
    16: "sorry",
    17: "help",
    18: "good morning",
    19: "okay",
    20: "love",
    21: "beautiful",
    22: "happy",
    23: "sad",
    24: "understand",
}

# Reverse mapping for label lookup
WORD_NAME_TO_ID = {v: k for k, v in WORD_MAPPING.items()}

# List of priority words (for quick reference)
PRIORITY_WORDS = [
    "hello",
    "goodbye", 
    "good morning",
    "good night",
    "thank you",
    "yes",
    "no",
]

def get_word_by_id(class_id):
    """Get word name by class ID."""
    return WORD_MAPPING.get(class_id, f"Unknown({class_id})")


def get_id_by_word(word_name):
    """Get class ID by word name."""
    return WORD_NAME_TO_ID.get(word_name.lower(), None)


def get_all_words():
    """Return list of all words."""
    return list(WORD_MAPPING.values())


def get_all_word_ids():
    """Return list of all word class IDs."""
    return sorted(list(WORD_MAPPING.keys()))
