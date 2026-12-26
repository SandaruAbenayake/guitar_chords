# Guitar Chord Predictor

This project uses a webcam to detect a guitar fret hand and predict the chord.

## How It Works

1. MediaPipe detects 21 hand landmark points.
2. The points become 63 normalized feature values.
3. Scikit-learn predicts the chord from these values.
4. Recent predictions are averaged to reduce screen flicker.

No markers or stickers are required.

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

The hand model downloads automatically on the first run.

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

Record at least three rounds per chord. Five rounds is better.

For each round:

1. Press the number for a chord.
2. Wait three seconds.
3. Hold the chord steady.
4. Move the hand slightly until 100 samples are collected.
5. Release the chord before starting another round.

Record several rounds with slightly different lighting and positions.

## 2. Optional Public Dataset

```bash
python 2_import_dataset.py --hf
python 2_import_dataset.py --folder ~/Downloads/my_dataset
```

Use public data only as additional training data. Personal webcam data should remain the primary source.

## 3. Train the Model

```bash
../.venv/bin/python 3_train.py
```

To include public data:

```bash
../.venv/bin/python 3_train.py --use-public
```

The script compares three models and saves the best model to `models/chord_model.joblib`.

## 4. Run the Predictor

```bash
../.venv/bin/python 4_predict.py
```

Press `Q` or `Escape` to exit.

## Troubleshooting

| Problem | Solution |
|---|---|
| Camera cannot open | Allow Terminal camera access or change `CAMERA_INDEX` in `config.py` |
| No hand detected | Improve lighting and keep the whole fret hand in frame |
| Prediction always shows `?` | Record more data or lower `MIN_CONFIDENCE` |
| Model download SSL error | Run `/Applications/Python 3.x/Install Certificates.command` |
| Left-handed player | Set `LEFT_HANDED = True`, collect data again, and retrain |

## Accuracy Limits

A 100 percent guarantee is not possible. Accuracy depends on the camera, lighting, guitar, hand position, and recording consistency.
