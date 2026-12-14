"""Windowing, filtering and feature extraction for MAFAULDA vibration data."""
import glob
import os

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis, skew

FS = 50_000                 # sampling rate (Hz)
WIN, STEP = 50_000, 25_000  # 1 s windows, 50% overlap
N_SAMPLES = 250_000         # samples per healthy MAFAULDA file
COLS = ["tach", "ug_ax", "ug_rad", "ug_tan", "og_ax", "og_rad", "og_tan", "mic"]
SIG = COLS[1:7]             # 6 accelerometer channels
META = ["label", "group", "file", "f_rot", "win"]

SOS = butter(4, [10, 10_000], btype="band", fs=FS, output="sos")
HW = np.hanning(WIN)
FREQS = np.fft.rfftfreq(WIN, 1 / FS)


def band_peak(F, f0, tol=2.0):
    """Index of the largest FFT bin within f0 +/- tol Hz."""
    m = np.flatnonzero((FREQS >= f0 - tol) & (FREQS <= f0 + tol))
    return m[np.argmax(np.abs(F[m]))] if len(m) else None


def estimate_rot_freq(tach):
    """Rotation frequency (Hz) from tachometer pulses (threshold crossings)."""
    thr = (tach.max() + tach.min()) / 2
    up = np.flatnonzero((tach[:-1] < thr) & (tach[1:] >= thr))
    return FS / np.diff(up).mean() if len(up) > 2 else np.nan


def window_feats(w, tach, f_rot):
    """Features of one window: shape (WIN, 6), tach (WIN,), f_rot in Hz."""
    out = {}
    T = np.fft.rfft((tach - tach.mean()) * HW)
    it = band_peak(T, f_rot, tol=2.5)
    f1 = FREQS[it] if it is not None else f_rot
    ph_t = np.angle(T[it]) if it is not None else 0.0

    for j, c in enumerate(SIG):
        x = w[:, j] - w[:, j].mean()
        F = np.fft.rfft(x * HW)
        A = np.abs(F) / len(x)
        for h in (1, 2, 3, 4, 5):
            i = band_peak(F, h * f1, tol=2.0)
            out[f"{c}_{h}X"] = A[i] if i is not None else 0.0
            if h <= 2:
                ph = (np.angle(F[i]) - h * ph_t) if i is not None else 0.0
                out[f"{c}_{h}X_cos"] = np.cos(ph)
                out[f"{c}_{h}X_sin"] = np.sin(ph)
        rms = np.sqrt((x ** 2).mean())
        out[f"{c}_rms"] = rms
        out[f"{c}_crest"] = np.abs(x).max() / rms
        out[f"{c}_kurt"] = kurtosis(x)
        out[f"{c}_skew"] = skew(x)
        out[f"{c}_hf"] = A[(FREQS > 2000) & (FREQS < 10_000)].sum()
        out[f"{c}_pk2pk"] = x.max() - x.min()

    # phase differences between channels of the same bearing
    for pos in ("ug", "og"):
        for h in (1, 2):
            for a, b in (("rad", "tan"), ("ax", "rad")):
                d = (np.arctan2(out[f"{pos}_{a}_{h}X_sin"], out[f"{pos}_{a}_{h}X_cos"])
                     - np.arctan2(out[f"{pos}_{b}_{h}X_sin"], out[f"{pos}_{b}_{h}X_cos"]))
                out[f"{pos}_{a}{b}_{h}X_dcos"] = np.cos(d)
                out[f"{pos}_{a}{b}_{h}X_dsin"] = np.sin(d)
    return out


def add_ratios(d):
    """Add scale-free features (harmonic ratios, axis shares, bearing ratios)."""
    new = {}
    for c in SIG:
        for h in (2, 3, 4, 5):
            new[f"{c}_r{h}1"] = d[f"{c}_{h}X"] / (d[f"{c}_1X"] + 1e-9)
        new[f"{c}_hfn"] = d[f"{c}_hf"] / (d[f"{c}_rms"] + 1e-9)
        new[f"{c}_pkn"] = d[f"{c}_pk2pk"] / (d[f"{c}_rms"] + 1e-9)
    for pos in ("ug", "og"):
        for h in (1, 2, 3):
            a, r, t = [d[f"{pos}_{k}_{h}X"] for k in ("ax", "rad", "tan")]
            tot = a + r + t + 1e-9
            new[f"{pos}_{h}_fax"] = a / tot
            new[f"{pos}_{h}_frad"] = r / tot
            new[f"{pos}_{h}_ftan"] = t / tot
    for h in (1, 2):
        for k in ("ax", "rad", "tan"):
            new[f"ugog_{h}X_{k}"] = d[f"ug_{k}_{h}X"] / (d[f"og_{k}_{h}X"] + 1e-9)
    return pd.concat([d, pd.DataFrame(new)], axis=1)


def absolute_amplitude_columns():
    """Speed/scale dependent columns removed before modelling."""
    return [f"{c}_{s}" for c in SIG
            for s in ("rms", "pk2pk", "hf", "1X", "2X", "3X", "4X", "5X")]


def file_features(path, f_rot=None):
    """List of per-window feature dicts for one CSV (8 columns, no header)."""
    x = pd.read_csv(path, header=None, names=COLS, dtype=np.float32)
    if len(x) < WIN:
        raise ValueError("file shorter than one window")
    t = x["tach"].to_numpy(np.float64)
    if f_rot is None:
        f_rot = estimate_rot_freq(t)
    s = sosfiltfilt(SOS, x[SIG].to_numpy(np.float64), axis=0)
    n = (len(s) - WIN) // STEP + 1
    return [window_feats(s[i * STEP:i * STEP + WIN], t[i * STEP:i * STEP + WIN], f_rot)
            for i in range(n)]


def is_complete(path):
    """True if the CSV has exactly N_SAMPLES rows (detects truncated files)."""
    with open(path) as f:
        return sum(1 for _ in f) == N_SAMPLES


def list_files(root, exclude=("horizontal_2.0mm",)):
    """Expected layout: root/normal/*.csv, root/horizontal/<sev>/*.csv,
    root/vertical/<sev>/*.csv. File names are rotation frequency in Hz."""
    items = []
    for cls in ("normal", "horizontal", "vertical"):
        for f in glob.glob(os.path.join(root, cls, "**", "*.csv"), recursive=True):
            sub = "rpm" if cls == "normal" else os.path.basename(os.path.dirname(f))
            if f"{cls}_{sub}" in exclude:
                continue
            items.append((f, cls, sub))
    return sorted(items)


def build_dataset(root, exclude=("horizontal_2.0mm",), verbose=True):
    """Extract features for all valid files. Returns a DataFrame."""
    items = list_files(root, exclude)
    nf = sorted(float(os.path.basename(f)[:-4]) for f, c, _ in items if c == "normal")
    edges = np.quantile(nf, [0.2, 0.4, 0.6, 0.8])  # speed bins for normal class
    rows = []
    for k, (f, cls, sub) in enumerate(items):
        try:
            if not is_complete(f):
                print("skipped (incomplete):", f)
                continue
            f_rot = float(os.path.basename(f)[:-4])
            if cls == "normal":
                sub = f"rpmbin{np.searchsorted(edges, f_rot)}"
            for i, r in enumerate(file_features(f, f_rot)):
                r.update(label=cls, group=f"{cls}_{sub}",
                         file=f"{cls}/{sub}/{os.path.basename(f)}", f_rot=f_rot, win=i)
                rows.append(r)
        except Exception as e:  # corrupted file
            print("skipped:", f, e)
        if verbose and k % 50 == 0:
            print(f"{k}/{len(items)} files")
    return pd.DataFrame(rows)
