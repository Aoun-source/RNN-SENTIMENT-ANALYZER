"""
RNN Sentiment Analysis - Evaluation & Inference Script
Author: Syed Aoun Haider

Usage:
    # Full evaluation on test set
    python evaluate.py --model checkpoints/best_rnn_model.h5

    # Predict a custom review
    python evaluate.py --model checkpoints/best_rnn_model.h5 \
        --review "This movie was absolutely fantastic! Loved every scene."
"""

import argparse
import numpy as np
import tensorflow as tf

from preprocess import load_and_preprocess, encode_custom_review
from utils import (
    plot_roc_curve, plot_precision_recall_curve,
    plot_prediction_distribution, print_report
)


def evaluate(model_path: str):
    """Run full evaluation on IMDB test set."""
    X_train, y_train, X_test, y_test, _ = load_and_preprocess()

    print(f"\nLoading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)

    # Inference
    y_pred_probs = model.predict(X_test, verbose=1).flatten()
    y_pred_bin   = (y_pred_probs >= 0.5).astype(int)

    # Evaluation metrics
    results = model.evaluate(X_test, y_test, verbose=0)
    loss, acc, auc_val, prec, rec = results
    f1 = 2 * prec * rec / (prec + rec + 1e-8)

    print(f"\n=== Test Results ===")
    print(f"  Loss      : {loss:.4f}")
    print(f"  Accuracy  : {acc  * 100:.2f}%")
    print(f"  AUC-ROC   : {auc_val:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")

    print_report(y_test.astype(int), y_pred_bin)
    plot_roc_curve(y_test, y_pred_probs)
    plot_precision_recall_curve(y_test, y_pred_probs)
    plot_prediction_distribution(y_pred_probs)


def predict_review(model_path: str, review_text: str):
    """Predict sentiment for a single review."""
    from tensorflow.keras.datasets import imdb
    word_index = imdb.get_word_index()

    model  = tf.keras.models.load_model(model_path)
    tokens = encode_custom_review(review_text, word_index)
    prob   = model.predict(tokens, verbose=0)[0][0]
    label  = "POSITIVE 😊" if prob >= 0.5 else "NEGATIVE 😞"

    print(f"\n=== Sentiment Prediction ===")
    print(f"  Review   : {review_text[:80]}...")
    print(f"  Label    : {label}")
    print(f"  Confidence: {max(prob, 1-prob)*100:.1f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate RNN sentiment model')
    parser.add_argument('--model',  type=str, default='checkpoints/best_rnn_model.h5')
    parser.add_argument('--review', type=str, default=None,
                        help='Custom review string for single prediction')
    args = parser.parse_args()

    if args.review:
        predict_review(args.model, args.review)
    else:
        evaluate(args.model)
