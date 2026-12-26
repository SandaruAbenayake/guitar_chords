"""Shared functions used by all project scripts."""
import csv
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import config

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")


def create_landmarker(video=True):
    """Load the MediaPipe model that detects 21 hand points."""
    if not config.LANDMARKER_PATH.exists():  # Download only once
        config.LANDMARKER_PATH.parent.mkdir(exist_ok=True)
        print("Downloading hand_landmarker.task...")
        tmp = config.LANDMARKER_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(config.LANDMARKER_PATH)  # Rename after a complete download
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(config.LANDMARKER_PATH)),
        # Use VIDEO mode for webcam frames and IMAGE mode for photos
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_hands=2,
    )
    return vision.HandLandmarker.create_from_options(options)


def to_mp_image(frame_bgr):
    """Convert an OpenCV BGR frame to a MediaPipe RGB image."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def pick_fret_hand(hands, live=True):
    """Choose the fret hand from two detected hands.

    In an unmirrored image, the fret hand of a right-handed player is on the right.
    """
    if not hands:
        return None
    center_x = lambda h: sum(p.x for p in h) / len(h)
    hand = (min if config.LEFT_HANDED else max)(hands, key=center_x)
    if live:  # Ignore frames where only the strumming hand is visible
        x = 1 - center_x(hand) if config.LEFT_HANDED else center_x(hand)
        if x < 0.45:
            return None
    return hand


def landmarks_to_features(hand, width, height):
    """Points 21 -> numbers 63.

    Center point 0 at the origin and normalize by hand size. This reduces
    differences caused by camera distance and position in the frame.
    """
    pts = np.array([[p.x * width, p.y * height, p.z * width] for p in hand], dtype=np.float32)
    pts -= pts[0]
    scale = np.linalg.norm(pts, axis=1).max()
    if scale == 0:
        return None
    pts /= scale
    if config.LEFT_HANDED:
        pts[:, 0] *= -1  # Match public right-handed data
    return pts.flatten()


def append_rows(path, rows):
    """Append rows in the form [label, group, f0..f62] to the CSV file."""
    path.parent.mkdir(exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["label", "group"] + [f"f{i}" for i in range(63)])
        writer.writerows(rows)


def load_csv(path):
    """Read a CSV file as features, labels, and recording groups."""
    if not path.exists():
        return np.empty((0, 63)), np.array([]), np.array([])
    with open(path, newline="") as f:
        rows = [r for r in list(csv.reader(f))[1:] if r and r[0] in config.CHORDS]
    X = np.array([r[2:] for r in rows], dtype=np.float32).reshape(-1, 63)
    return X, np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
