# Guitar Chord Predictor

This project uses the webcam to detect a guitar fret hand and predict the chord.

## How It Works

1. MediaPipe detects 21 hand landmark points.
2. The points become 63 normalized feature values.
3. Scikit-learn predicts the chord from those values.
4. Recent predictions are averaged to reduce screen flicker.

## Setup

Python 3.11 or 3.12 is recommended.

```bash
brew install python@3.12
cd /Users/sandaruabenayake/Developer/code
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r chord_predictor/requirements.txt
```

Allow camera access in **System Settings > Privacy & Security > Camera** if macOS asks.

## 1. Collect Data

```bash
cd chord_predictor
../.venv/bin/python 1_collect_data.py
```

- `1` = Am
- `2` = C
- `3` = G
- `4` = Em
- `5` = D
- `q` = Quit

Record at least three rounds per chord. Five rounds is better. Hold the chord for three seconds after selecting it, then move the hand slightly while 100 samples are collected.

Recorded data is saved to `chord_predictor/data/own.csv`.

## 2. Train the Model

```bash
../.venv/bin/python 3_train.py
```

The script compares three models and saves the best model.

## 3. Run the Predictor

```bash
../.venv/bin/python 4_predict.py
```

Press `Q` or `Escape` to exit.

## Troubleshooting

| Problem | Solution |
|---|---|
| Camera cannot open | Allow Terminal camera access or change `CAMERA_INDEX` in `config.py` |
| No hand detected | Improve lighting and keep the entire fret hand in frame |
| Prediction always shows `?` | Record more data or lower `MIN_CONFIDENCE` in `config.py` |
| Model download fails | Run the Python installer certificate command |
| Left-handed player | Set `LEFT_HANDED = True`, collect data again, and retrain |
