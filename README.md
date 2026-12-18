# Respiratory Sound Classification: lung sounds (ICBHI 2017)

Deep-learning models that listen to a single breathing cycle recorded with a stethoscope and classify it as **normal**, **crackle**, **wheeze** or **both**. Crackles and wheezes are the two sounds doctors listen for when they check for asthma, COPD and pneumonia.

All models are trained **from scratch**, with no pretrained weights, on the public [ICBHI 2017 Respiratory Sound Database](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge).

> Part of a **DigiBiomics** research project on classifying respiratory sounds: **lung sounds and coughs**. This repository holds the lung-sound work. Not a medical device.

## Highlights

- **No patient leakage.** Train, validation and test sets are split **by patient** (subject ID from the file name, `GroupShuffleSplit`), so no person's recordings appear in more than one set. Random splits by cycle are a common mistake on ICBHI and inflate scores.
- **CRNN model.** A log-mel spectrogram goes through a CNN feature extractor, then a 2-layer bidirectional LSTM over time, then a classifier.
- **Class imbalance handled four ways and compared:** oversampling, class-weighted cross-entropy, softer oversampling, and focal loss.
- **Full evaluation for every run:** accuracy, micro and macro F1, per-class precision and recall, confusion matrices, ROC curves and AUC per class, and learning curves, all saved as CSV and PNG files.

## How it works

```
 .wav recording + .txt annotations
        │  cut into breathing cycles (start/end times, crackle & wheeze flags)
        ▼
 resample to 16 kHz · pad/crop to 2.5 s
        ▼
 log-mel spectrogram (40 mel bands)
        ▼
 CNN: 3 conv blocks (32 → 64 → 128 channels) + max-pooling + dropout
        ▼
 2-layer BiLSTM (128 units each way), mean-pooled over time
        ▼
 dropout + linear layer → 4 classes: normal · crackle · wheeze · both
```

Training uses Adam (learning rate 1e-3, weight decay 1e-4) for 100 epochs, batch size 16. The earlier versions in `experiments/` add early stopping on validation macro-F1.

## Repository layout

| File | What it is |
| --- | --- |
| [`train_crnn.py`](train_crnn.py) | **Main model.** Deeper CRNN (3 conv blocks + 2-layer BiLSTM) with a 70 / 15 / 15 patient-wise split |
| [`train_crnn_simple.py`](train_crnn_simple.py) | Smaller CRNN baseline, for comparison |
| [`experiments/`](experiments/) | Earlier versions, kept to show how the approach developed (see below) |
| [`requirements.txt`](requirements.txt) | Python packages |

### How the approach developed

| Version | File | What changed |
| --- | --- | --- |
| v1 | `experiments/v1_cnn_oversampling.py` | First CNN trained from scratch, oversampling to balance the classes, light augmentation (gain, noise, time shift), mixed precision |
| v2 | `experiments/v2_full_metrics.py` | Full metrics: precision, recall and F1 (micro and macro) per class every epoch, plus plots |
| v3 | `experiments/v3_roc_auc.py` | ROC curves and AUC per class, confusion matrices as CSV and PNG |
| v4 | `experiments/v4_patient_wise_split.py` | **Patient-wise splits**, so no patient appears in both train and test |
| v5 | `experiments/v5_class_weighted_loss.py` | Class-weighted loss instead of oversampling, to reduce overfitting (`…_quick_test.py` is the same with 10 epochs) |
| v6a | `experiments/v6a_soft_oversampling.py` | Softer oversampling: each class grows to at most 2× its size |
| v6b | `experiments/v6b_focal_loss_no_balancing.py` | No resampling. Class-weighted focal loss on the original distribution |
| v7 | `train_crnn.py`, `train_crnn_simple.py` | Switched from a pure CNN to a **CNN + BiLSTM (CRNN)** that models how the sound changes over time |

## Run it

1. Download the [ICBHI 2017 database](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge) and unzip it. The folder holds matching `.wav` and `.txt` files.
2. Install the packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Point the script at the data and choose where results go, then train:
   ```bash
   export ICBHI_PATH=/path/to/ICBHI_final_database
   export RESULTS_PATH=./results
   python train_crnn.py
   ```

On **Google Colab**, put the database in Google Drive under `Colab Notebooks/Datasets/ICBHI 2017 Challenge/` and the default paths work without setting anything. A GPU runtime is much faster.

## Results

Each run saves, in `RESULTS_PATH/Resultfornewmodel/`:

- `metrics_per_epoch.csv`: loss, accuracy and micro-F1 for train, validation and test, per epoch
- `accuracy_curves.png`, `micro_f1_curves.png`: learning curves
- `confusion_matrix_test.png` / `.csv`: where the test set gets confused
- `roc_test.png`, `roc_test_auc.csv`: ROC curves and AUC per class
- `model_info.txt`: parameter count and settings
- `train_stats.csv`, `val_stats.csv`, `test_stats.csv`: samples, patients and class counts in each split

<!-- Add your best test scores here, e.g. a small table of test accuracy / macro-F1 / AUC for each version, and the confusion-matrix image. -->

## Tech stack

Python · PyTorch · torchaudio · librosa · scikit-learn · pandas · matplotlib
