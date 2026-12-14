# Vibration Fault Classification (MAFAULDA)

Machine-learning pipeline that classifies **normal**, **horizontal misalignment** and
**vertical misalignment** from vibration data (50 kHz, 6 accelerometer channels) of the
public [MAFAULDA](https://www02.smt.ufrj.br/~offshore/mfs/) machinery fault database.

## Pipeline
1. Band-pass filter (10 Hz - 10 kHz, zero-phase Butterworth)
2. 1 s windows, 50% overlap
3. Time features (kurtosis, skewness, crest factor) and frequency features
   (1X-5X harmonics, high-frequency energy, inter-channel phase)
4. Scale-free ratios (harmonic ratios, axis energy shares, bearing ratios);
   absolute amplitudes are dropped to reduce speed dependence
5. Random Forest, evaluated with **grouped cross-validation**

## Results
| Evaluation | Accuracy | Note |
|---|---|---|
| Group = file | ~99% | optimistic: neighbouring speeds/severities leak |
| Group = severity x speed band, file level | ~91% | honest estimate |
| Same, window level | ~90.6% (macro-F1 0.83) | |

Weakest part: the *normal* class (47 files), recall about 0.5 with precision near 1.0.
The key lesson: the evaluation split matters more than the model. Random Forest,
ExtraTrees and HistGradientBoosting performed within 1% of each other.

## Limitations
- Only normal, horizontal and vertical misalignment were used (no bearing / imbalance classes).
- Horizontal 2.0 mm was excluded because part of the files were missing in my copy.
  This was decided after seeing results, so the numbers are slightly optimistic.
- Class weights were tuned on the same data as the evaluation.
- Trained on a lab simulator; a different machine or sensor placement needs retraining.

## Usage
```bash
pip install -r requirements.txt

# expected layout: data/normal/*.csv, data/horizontal/<0.5mm|1.0mm|...>/*.csv,
#                  data/vertical/<0.51mm|...>/*.csv   (file name = rotation frequency in Hz)
python src/train.py --data data --out vib_model.joblib

python src/predict.py some_file.csv --model vib_model.joblib
```
Download the dataset from the MAFAULDA website (not included in this repository).
Truncated or corrupted CSVs (not exactly 250,000 rows) are skipped automatically.

## Repository structure
```
src/features.py   filtering, windowing, feature extraction
src/train.py      dataset build, grouped CV, final model
src/predict.py    prediction on a new CSV
```
