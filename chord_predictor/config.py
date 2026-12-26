"""All project settings are kept in this file."""
from pathlib import Path

# Chords to recognize. Start with a few chords, then add more as needed.
CHORDS = ["Am", "C", "G", "Em", "D"]

CAMERA_INDEX = 0        # Use 1 or 2 if an iPhone camera opens instead
LEFT_HANDED = False     # Set True for a left-handed player

SAMPLES_PER_ROUND = 100  # Number of samples in one recording round
CAPTURE_EVERY = 3        # Capture one sample every three frames
MIN_CONFIDENCE = 0.70    # Show "?" below this confidence
SMOOTHING = 8            # Average this many recent predictions

ROOT = Path(__file__).resolve().parent
LANDMARKER_PATH = ROOT / "models" / "hand_landmarker.task"  # MediaPipe hand model
MODEL_PATH = ROOT / "models" / "chord_model.joblib"         # Trained chord model
OWN_CSV = ROOT / "data" / "own.csv"                         # Recorded webcam data
PUBLIC_CSV = ROOT / "data" / "public.csv"                   # Optional public dataset
