# Audio Deepfake Detection

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abhirajq/Audio-deepfake-detection/blob/main/Audio_deepfake_detection.ipynb)

A prototype that classifies speech clips as **real** or **synthetic** from handcrafted audio features.

**Stack:** Python · librosa · scikit-learn · TensorFlow / Keras · NumPy · Matplotlib · seaborn

## How it works

1. **Features.** For each WAV clip, librosa extracts 40 MFCC means plus spectral centroid, bandwidth, contrast and roll-off, chroma, tonnetz and zero-crossing rate: a 47-value vector. Optional augmentation (noise, time stretch, pitch shift) is available in `extract_features`.
2. **Balancing.** The same number of clips is used from each class.
3. **Model 1, Random Forest.** 100 trees on an 80/20 stratified split, with accuracy, a classification report and feature importances. The trained model is saved with joblib, and `predict_fake_or_real()` labels a new clip.
4. **Model 2, Conv1D → BiLSTM → attention.** A small Keras network over the same 47 features, treated as a sequence. It is an experiment on the feature vector, not a model over raw audio or spectrograms.

## Dataset

No dataset is included. Put WAV files in two folders under one directory:

```
dataset/
├── real data/   genuine speech
└── fake data/   synthetic or cloned speech
```

Any labelled set of real and synthetic speech works, for example ASVspoof 2019 (logical access) or the Fake-or-Real (FoR) dataset, converted to WAV.

## Run it

**In Colab:** open the notebook with the badge above and upload your data to `/content/dataset/`, then run all cells.

**Locally:**

```bash
git clone https://github.com/Abhirajq/Audio-deepfake-detection.git
cd Audio-deepfake-detection
pip install -r requirements.txt notebook
# Point the notebook at your data (Windows: set AUDIO_DATA_DIR=C:\path\to\dataset)
export AUDIO_DATA_DIR=/path/to/dataset
jupyter notebook Audio_deepfake_detection.ipynb
```

## Status

The notebook runs end to end. It was checked on a small synthetic test set, which only shows the code works. It has not yet been benchmarked on a real deepfake dataset, so no accuracy figure is reported here.

`Audio deepfake detection.docx` contains notes on the detection approaches considered for this project.
