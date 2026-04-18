# IMDB Sentiment Analysis — Bidirectional LSTM

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A **Bidirectional LSTM (Long Short-Term Memory)** model for binary sentiment classification on the [IMDB Movie Reviews](https://ai.stanford.edu/~amaas/data/sentiment/) dataset, achieving **~89% test accuracy** with full evaluation pipeline, ROC/PR curves, and a custom review predictor.

---

## Features

- **Bidirectional LSTM architecture** (2 stacked BiLSTM layers)
- Learnable **word embeddings** (128-dim) with SpatialDropout
- **Sequence padding/truncation** to fixed length (300 tokens)
- Tracks: Accuracy, AUC-ROC, Precision, Recall, F1
- ROC curve and Precision-Recall curve visualizations
- Prediction confidence distribution plot
- **Custom review inference** from command line
- Metrics saved to JSON
- **8 unit tests** with pytest

---

## Project Structure

```
rnn_sentiment_analysis/
├── src/
│   ├── model.py       # BiLSTM architecture & callbacks
│   ├── preprocess.py  # IMDB loading, tokenization, padding
│   ├── train.py       # Training pipeline
│   ├── evaluate.py    # Evaluation, visualization, inference
│   └── utils.py       # Plotting and metrics helpers
├── tests/
│   └── test_model.py  # Unit tests (pytest)
├── notebooks/
│   └── exploration.ipynb
├── outputs/           # Plots, metrics.json
├── checkpoints/       # Best model .h5
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup

```bash
# 1. Clone
git clone https://github.com/<your-username>/rnn_sentiment_analysis.git
cd rnn_sentiment_analysis

# 2. Create environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Training

```bash
cd src
python train.py
```

Training runs for up to 30 epochs with early stopping on AUC-ROC. Best model saved to `checkpoints/best_rnn_model.h5`.

---

## Evaluation

```bash
# Full evaluation on test set
cd src
python evaluate.py --model ../checkpoints/best_rnn_model.h5
```

Outputs:
- Per-class classification report
- `outputs/roc_curve.png`
- `outputs/precision_recall_curve.png`
- `outputs/prediction_distribution.png`

---

## Predict a Custom Review

```bash
cd src
python evaluate.py \
  --model ../checkpoints/best_rnn_model.h5 \
  --review "This film was absolutely brilliant. One of the best I have seen."
```

Example output:
```
=== Sentiment Prediction ===
  Review   : This film was absolutely brilliant. One of the best...
  Label    : POSITIVE 😊
  Confidence: 96.3%
```

---

## Run Tests

```bash
pytest tests/ -v
```

---

## Model Architecture

| Layer               | Details                               |
|---------------------|---------------------------------------|
| Embedding           | vocab=20000, dim=128, len=300         |
| SpatialDropout1D    | rate=0.2                              |
| Bidirectional LSTM  | units=128, return_sequences=True      |
| Dropout             | rate=0.4                              |
| Bidirectional LSTM  | units=64, return_sequences=False      |
| Dropout             | rate=0.4                              |
| Dense               | 64 units, ReLU + BatchNorm            |
| Output              | 1 unit, Sigmoid                       |

---

## Results

| Metric    | Value  |
|-----------|--------|
| Accuracy  | ~89%   |
| AUC-ROC   | ~0.96  |
| F1 Score  | ~0.89  |

---

## Requirements

See `requirements.txt`. Key dependencies:
- `tensorflow >= 2.10`
- `scikit-learn`
- `matplotlib`
- `numpy`

---

## Author

**Syed Aoun Haider** — Aspiring ML/AI Engineer  
[GitHub](https://github.com/) • [LinkedIn](https://linkedin.com/)

---

## License

MIT License. See [LICENSE](LICENSE).
