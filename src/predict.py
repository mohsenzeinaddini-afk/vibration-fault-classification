"""Predict the fault class of a new CSV (8 columns, no header, 50 kHz).

Usage:
    python src/predict.py file.csv --model vib_model.joblib [--rot 25.6]
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from features import add_ratios, file_features


def predict_file(path, model_path="vib_model.joblib", f_rot=None):
    b = joblib.load(model_path)
    model, columns, wn = b["model"], b["columns"], b["class_weights"]
    rows = file_features(path, f_rot)
    X = add_ratios(pd.DataFrame(rows))[columns]
    P = model.predict_proba(X)
    w = np.array([wn[c] for c in model.classes_])
    pm = (P * w).mean(0)
    pm = pm / pm.sum()
    return model.classes_[pm.argmax()], dict(zip(model.classes_, pm.round(3)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--model", default="vib_model.joblib")
    ap.add_argument("--rot", type=float, default=None,
                    help="rotation frequency in Hz (default: estimated from tachometer)")
    a = ap.parse_args()
    label, probs = predict_file(a.csv, a.model, a.rot)
    print(label, probs)
