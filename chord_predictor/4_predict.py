"""Step 4: Live chord prediction. Press ESC or q to exit."""
import time
from collections import deque

import cv2
import joblib
import numpy as np

import config
import common

WINDOW = "Chord Predictor"
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 255, 0)
BLUE = (255, 180, 70)
WHITE = (245, 245, 245)
DARK = (24, 24, 24)
PANEL = (38, 38, 38)
GRAY = (150, 150, 150)
RED = (70, 70, 240)
CAMERA_WIDTH = 960
CAMERA_HEIGHT = 720
PANEL_WIDTH = 320


def draw_filled_card(canvas, box, color=PANEL):
    x1, y1, x2, y2 = box
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)


def draw_hand_square(frame, hand):
    h, w = frame.shape[:2]
    xs = [int((1 - p.x) * w) for p in hand]
    ys = [int(p.y * h) for p in hand]
    x1, y1 = max(0, min(xs) - 18), max(0, min(ys) - 18)
    x2, y2 = min(w - 1, max(xs) + 18), min(h - 1, max(ys) + 18)
    cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
    for p in hand:
        cv2.circle(frame, (int((1 - p.x) * w), int(p.y * h)), 4, GREEN, -1)


def build_interface(frame, hand, chord, confidence, crop, fps):
    camera = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))
    camera = cv2.flip(camera, 1)
    if hand:
        draw_hand_square(camera, hand)

    canvas = cv2.copyMakeBorder(
        camera, 0, 0, 0, PANEL_WIDTH,
        cv2.BORDER_CONSTANT, value=DARK,
    )

    panel_x = CAMERA_WIDTH
    draw_filled_card(canvas, (panel_x, 0, CAMERA_WIDTH + PANEL_WIDTH, CAMERA_HEIGHT), DARK)

    cv2.putText(canvas, "GUITAR CHORD", (panel_x + 24, 42),
                FONT, 0.72, GRAY, 1, cv2.LINE_AA)

    card_box = (panel_x + 20, 58, CAMERA_WIDTH + PANEL_WIDTH - 20, 180)
    draw_filled_card(canvas, card_box, PANEL)
    chord_color = GREEN if chord != "?" else GRAY
    chord_size = 2.5 if len(chord) <= 2 else 1.7
    cv2.putText(canvas, chord, (panel_x + 50, 144),
                FONT, chord_size, chord_color, 5, cv2.LINE_AA)

    cv2.putText(canvas, "CONFIDENCE", (panel_x + 24, 230),
                FONT, 0.58, GRAY, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{confidence:.0%}", (panel_x + 200, 230),
                FONT, 0.58, WHITE, 1, cv2.LINE_AA)

    bar_x1, bar_y1, bar_x2, bar_y2 = panel_x + 24, 250, CAMERA_WIDTH + PANEL_WIDTH - 24, 270
    cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (70, 70, 70), -1)
    fill_x = bar_x1 + int((bar_x2 - bar_x1) * confidence)
    cv2.rectangle(canvas, (bar_x1, bar_y1), (fill_x, bar_y2),
                  GREEN if confidence >= config.MIN_CONFIDENCE else RED, -1)

    cv2.putText(canvas, "HAND PREVIEW", (panel_x + 24, 318),
                FONT, 0.58, GRAY, 1, cv2.LINE_AA)
    preview_box = (panel_x + 20, 334, CAMERA_WIDTH + PANEL_WIDTH - 20, 334 + 280)
    draw_filled_card(canvas, preview_box, PANEL)
    if crop is not None:
        small = cv2.flip(crop, 1)
        small = cv2.resize(small, (280, 280))
        canvas[334:614, panel_x + 20:panel_x + 300] = small
    else:
        cv2.putText(canvas, "No hand", (panel_x + 102, 490),
                    FONT, 0.8, GRAY, 2, cv2.LINE_AA)

    status = "HAND DETECTED" if hand else "NO HAND"
    status_color = GREEN if hand else RED
    cv2.circle(canvas, (panel_x + 32, 654), 7, status_color, -1)
    cv2.putText(canvas, status, (panel_x + 48, 661),
                FONT, 0.55, WHITE, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"FPS {fps:.1f}", (panel_x + 210, 661),
                FONT, 0.55, WHITE, 1, cv2.LINE_AA)
    cv2.putText(canvas, "Press Q or ESC to exit", (panel_x + 24, 695),
                FONT, 0.48, GRAY, 1, cv2.LINE_AA)
    return canvas


def crop_hand(frame, hand, size=220):
    """Crop the detected hand area into a small preview."""
    h, w = frame.shape[:2]
    xs, ys = [p.x * w for p in hand], [p.y * h for p in hand]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    half = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.75
    crop = frame[max(0, int(cy - half)):min(h, int(cy + half)),
                 max(0, int(cx - half)):min(w, int(cx + half))]
    return cv2.resize(crop, (size, size)) if crop.size else None


def main():
    if not config.MODEL_PATH.exists():
        raise SystemExit("Model not found. Run python 3_train.py first.")
    saved = joblib.load(config.MODEL_PATH)  # Load the locally trained model
    model = saved["model"]
    landmarker = common.create_landmarker()
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit("Cannot open the camera. Check the README troubleshooting section.")

    history = deque(maxlen=config.SMOOTHING)  # Recent prediction probabilities
    last_ts, last_time, fps, printed = -1, time.monotonic(), 0.0, None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, CAMERA_WIDTH + PANEL_WIDTH, CAMERA_HEIGHT)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        now = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6)
        last_time = now

        last_ts = max(last_ts + 1, int(now * 1000))
        result = landmarker.detect_for_video(common.to_mp_image(frame), last_ts)
        hand = common.pick_fret_hand(result.hand_landmarks)
        feats = common.landmarks_to_features(hand, w, h) if hand else None

        chord, confidence, crop = "?", 0.0, None
        if feats is None:
            history.clear()  # Clear old predictions when no hand is detected
        else:
            history.append(model.predict_proba([feats])[0])
            mean = np.mean(history, axis=0)
            best = int(mean.argmax())
            confidence = float(mean[best])
            if confidence >= config.MIN_CONFIDENCE:
                chord = str(model.classes_[best])
            crop = crop_hand(frame, hand)  # Crop before drawing landmarks

        view = build_interface(frame, hand, chord, confidence, crop, fps)

        if chord != printed:  # Print when the chord changes
            if chord != "?":
                print(f"-> {chord:6s} confidence: {confidence:.0%}")
            printed = chord

        cv2.imshow(WINDOW, view)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
