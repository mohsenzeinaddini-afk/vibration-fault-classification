"""Build features, evaluate with grouped CV, train and save the final model.

Usage:
    python src/train.py --data /path/to/MAFAULDA --out model.joblib
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GroupKFold

from features import META, absolute_amplitude_columns, add_ratios, build_dataset

CLASS_WEIGHTS = {"horizontal": 1.0, "normal": 1.5, "vertical": 1.0}


def make_rf(n=300):
    return RandomForestClassifier(n, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=0)


def cv_proba(X, y, groups, n_splits=5):
    P = np.zeros((len(y), 3))
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        m = make_rf().fit(X.iloc[tr], y[tr])
        classes = m.classes_
        P[te] = m.predict_proba(X.iloc[te])
    return P, classes


def report(name, P, classes, y, files):
    w = np.array([CLASS_WEIGHTS[c] for c in classes])
    pred = classes[(P * w).argmax(1)]
    print(f"\n=== {name} | window level ===")
    print(classification_report(y, pred, digits=3))
    Q = pd.DataFrame(P * w, columns=classes)
    Q["file"] = files
    Qf = Q.groupby("file").mean()
    yf = pd.Series(y, index=files).groupby(level=0).first().loc[Qf.index]
    pf = pd.Series(classes[Qf.values.argmax(1)], index=Qf.index)
    print(f"file-level accuracy: {(pf == yf).mean():.3f} | "
          f"macro-F1: {f1_score(yf, pf, average='macro'):.3f}")
    print(pd.crosstab(yf.rename("true"), pf.rename("pred")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with normal/ horizontal/ vertical/")
    ap.add_argument("--cache", default="features.parquet")
    ap.add_argument("--out", default="vib_model.joblib")
    args = ap.parse_args()

    if os.path.exists(args.cache):
        d = pd.read_parquet(args.cache)
    else:
        d = build_dataset(args.data)
        d.to_parquet(args.cache)
    print(d.label.value_counts().to_dict(), "| files:", d.file.nunique())

    D = add_ratios(d)
    X = D.drop(columns=META + absolute_amplitude_columns())
    y = d.label.values

    # 1) severity x speed-band groups (honest evaluation)
    band = pd.qcut(d.f_rot, 3, labels=False)
    g_sev = (d.label + "_" + d.group.str.split("_").str[-1] + "_r" + band.astype(str)).values
    P, cl = cv_proba(X, y, g_sev)
    report("GroupKFold: severity x speed band", P, cl, y, d.file.values)

    # 2) group = file (optimistic: neighbouring speeds/severities leak)
    P2, cl = cv_proba(X, y, d.file.values)
    report("GroupKFold: by file (optimistic)", P2, cl, y, d.file.values)

    # final model on all data
    final = RandomForestClassifier(500, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=0).fit(X, y)
    joblib.dump({"model": final, "columns": list(X.columns),
                 "class_weights": CLASS_WEIGHTS,
                 "note": "horizontal 0.5-1.5 mm only; 1 s windows, 50 kHz"}, args.out)
    imp = pd.Series(final.feature_importances_, X.columns).sort_values(ascending=False)
    print("\nTop features:\n", imp.head(10))
    print("saved", args.out)


if __name__ == "__main__":
    main()
