"""
RNN Sentiment Analysis - Training Pipeline
Author: Syed Aoun Haider
"""

import os
import json
import tensorflow as tf

from model import build_rnn_model, compile_model, get_callbacks
from preprocess import load_and_preprocess
from utils import plot_training_history, save_metrics

# ─────────────────────────── Config ──────────────────────────────
VOCAB_SIZE    = 20000
MAX_LEN       = 300
EMBED_DIM     = 128
LSTM_UNITS    = 128
BATCH_SIZE    = 64
EPOCHS        = 30
LEARNING_RATE = 1e-3
CHECKPOINT    = 'checkpoints/best_rnn_model.h5'
METRICS_FILE  = 'outputs/metrics.json'

os.makedirs('checkpoints', exist_ok=True)
os.makedirs('outputs',     exist_ok=True)


def train():
    # ── Load & preprocess data
    X_train, y_train, X_test, y_test, _ = load_and_preprocess(
        vocab_size=VOCAB_SIZE, max_len=MAX_LEN
    )

    # ── Build model
    model = build_rnn_model(
        vocab_size=VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        lstm_units=LSTM_UNITS,
        max_len=MAX_LEN,
        dropout_rate=0.4
    )
    model = compile_model(model, learning_rate=LEARNING_RATE)
    model.summary()

    # ── Train
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.1,
        callbacks=get_callbacks(CHECKPOINT),
        verbose=1
    )

    # ── Evaluate on test set
    results = model.evaluate(X_test, y_test, verbose=0)
    loss, acc, auc, prec, rec = results
    f1 = 2 * prec * rec / (prec + rec + 1e-8)

    print(f"\n=== Test Results ===")
    print(f"  Loss      : {loss:.4f}")
    print(f"  Accuracy  : {acc  * 100:.2f}%")
    print(f"  AUC-ROC   : {auc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")

    # ── Save metrics
    metrics = {
        'test_loss':      round(float(loss), 4),
        'test_accuracy':  round(float(acc),  4),
        'test_auc':       round(float(auc),  4),
        'test_precision': round(float(prec), 4),
        'test_recall':    round(float(rec),  4),
        'test_f1':        round(float(f1),   4),
        'epochs_trained': len(history.history['loss'])
    }
    save_metrics(metrics, METRICS_FILE)

    # ── Plot curves
    plot_training_history(history, output_dir='outputs')

    print(f"\nModel saved  : {CHECKPOINT}")
    print(f"Metrics saved: {METRICS_FILE}")
    return model, history


if __name__ == '__main__':
    train()
