"""Step 2 (optional): Extract hand landmarks from public chord photos.

  python 2_import_dataset.py --hf               # Hugging Face: j-asra-j/guitar-chords
  python 2_import_dataset.py --folder PATH      # Folder downloaded from Kaggle or another source
                                                # (PATH/Am/x.jpg, PATH/C/y.jpg ...)
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import config
import common

HF_NAME = "j-asra-j/guitar-chords"


def from_folder(root):
    """Use the parent folder name as the chord label."""
    for path in sorted(Path(root).rglob("*")):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            image = cv2.imread(str(path))
            if image is not None:
                yield path.parent.name, image


def from_hugging_face():
    from datasets import load_dataset

    for split in load_dataset(HF_NAME).values():
        image_col = next((n for n, f in split.features.items() if type(f).__name__ == "Image"), None)
        label_col = next((n for n in ("label", "labels", "chord", "class") if n in split.features), None)
        if not image_col or not label_col:
            raise SystemExit(f"Could not identify dataset columns: {list(split.features)}")
        names = getattr(split.features[label_col], "names", None)
        for row in split:
            label = row[label_col]
            label = names[label] if names else str(label)
            rgb = np.array(row[image_col].convert("RGB"))
            yield label, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hf", action="store_true")
    source.add_argument("--folder")
    args = parser.parse_args()

    landmarker = common.create_landmarker(video=False)
    rows, seen, skipped = [], Counter(), Counter()
    for label, image in (from_hugging_face() if args.hf else from_folder(args.folder)):
        seen[label] += 1
        if label not in config.CHORDS:
            continue
        result = landmarker.detect(common.to_mp_image(image))
        hand = common.pick_fret_hand(result.hand_landmarks, live=False)
        h, w = image.shape[:2]
        feats = common.landmarks_to_features(hand, w, h) if hand else None
        if feats is None:
            skipped[label] += 1  # Photos where no hand was detected
            continue
        rows.append([label, "public"] + feats.tolist())

    print("Labels found in dataset:", dict(seen))
    if not rows:
        raise SystemExit("No usable images found. Check that labels and folder names match CHORDS.")
    config.PUBLIC_CSV.unlink(missing_ok=True)  # Avoid duplicates on a new run
    common.append_rows(config.PUBLIC_CSV, rows)
    print(f"Saved: {len(rows)} | Hands not detected: {dict(skipped)}")


if __name__ == "__main__":
    main()
