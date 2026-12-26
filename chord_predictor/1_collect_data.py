"""Step 1: Record chord data using the webcam.

Keys: 1-9 select a chord after a three-second delay. Press q to quit.
"""
import time

import cv2

import config
import common

WINDOW = "Collect Data"


def main():
    landmarker = common.create_landmarker()
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit("Cannot open the camera. Check the README troubleshooting section.")

    label, rows, start_at, frame_no, last_ts = None, [], 0, 0, -1
    group = ""
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        h, w = frame.shape[:2]
        # VIDEO mode requires every frame to have an increasing timestamp
        last_ts = max(last_ts + 1, int(time.monotonic() * 1000))
        result = landmarker.detect_for_video(common.to_mp_image(frame), last_ts)
        hand = common.pick_fret_hand(result.hand_landmarks)

        view = frame.copy()
        if hand:  # Draw detected points in green
            for p in hand:
                cv2.circle(view, (int(p.x * w), int(p.y * h)), 4, (0, 255, 0), -1)
        view = cv2.flip(view, 1)  # Mirror the display only

        wait = start_at - time.monotonic()
        if label and wait > 0:
            msg = f"{label}: get ready {int(wait) + 1}"
        elif label:
            if hand and frame_no % config.CAPTURE_EVERY == 0:
                feats = common.landmarks_to_features(hand, w, h)
                if feats is not None:
                    rows.append([label, group] + feats.tolist())
            msg = f"REC {label}: {len(rows)}/{config.SAMPLES_PER_ROUND}" + ("" if hand else "  (no hand)")
            if len(rows) >= config.SAMPLES_PER_ROUND:
                common.append_rows(config.OWN_CSV, rows)
                print(f"{label}: saved {len(rows)} samples")
                label, rows = None, []
        else:
            msg = "  ".join(f"{i + 1}={c}" for i, c in enumerate(config.CHORDS)) + "  q=quit"

        cv2.putText(view, msg, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        index = key - ord("1")
        if label is None and 0 <= index < len(config.CHORDS):
            label, rows = config.CHORDS[index], []
            group = f"{label}-{int(time.time())}"  # Unique ID for this round
            start_at = time.monotonic() + 3

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
