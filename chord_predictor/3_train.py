"""Step 3: Train the model and measure real accuracy.

  python 3_train.py               # Use your own data only
  python 3_train.py --use-public  # Add public data for training
"""
import argparse

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
import common

# Compare three models and select the best one
MODELS = {
    "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=300, random_state=42),
    "KNN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(7, weights="distance")),
    "NeuralNet": lambda: make_pipeline(
        StandardScaler(), MLPClassifier((128, 64), max_iter=1000, random_state=42)),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-public", action="store_true")
    args = parser.parse_args()

    X, y, groups = common.load_csv(config.OWN_CSV)
    extra_X, extra_y, _ = common.load_csv(config.PUBLIC_CSV) if args.use_public else (X[:0], y[:0], None)

    # Require at least three separate rounds for every chord
    rounds = {c: len(set(groups[y == c])) for c in config.CHORDS}
    if min(rounds.values()) < 3:
        raise SystemExit(f"Record at least three rounds for every chord. Current rounds: {rounds}")

    # Keep complete rounds separate between training and testing.
    # Otherwise, accuracy may be misleadingly high.
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(X, y, groups))

    best_name, best_score, best_pred = None, -1, None
    for name, make in MODELS.items():
        pred = np.empty_like(y)
        for train, test in folds:
            model = make()
            # Public data is used for training only; test with your webcam data
            model.fit(np.vstack([X[train], extra_X]), np.concatenate([y[train], extra_y]))
            pred[test] = model.predict(X[test])
        score = accuracy_score(y, pred)
        print(f"{name:12s} accuracy: {score:.1%}")
        if score > best_score:
            best_name, best_score, best_pred = name, score, pred

    print(f"\nBest model: {best_name} ({best_score:.1%})")
    print(classification_report(y, best_pred, labels=config.CHORDS, zero_division=0))
    print("Confusion matrix (rows = actual, columns = predicted):", config.CHORDS)
    print(confusion_matrix(y, best_pred, labels=config.CHORDS))

    final = MODELS[best_name]()  # Train the final model using all data
    final.fit(np.vstack([X, extra_X]), np.concatenate([y, extra_y]))
    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": final, "left_handed": config.LEFT_HANDED}, config.MODEL_PATH)
    print("\nSaved:", config.MODEL_PATH)


if __name__ == "__main__":
    main()
