"""
RNN Sentiment Analysis - Utility Functions
Author: Syed Aoun Haider
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve
)


def plot_training_history(history, output_dir='outputs'):
    """Plot loss, accuracy, and AUC curves over training epochs."""
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    metrics = [
        ('loss',     'val_loss',     'Loss'),
        ('accuracy', 'val_accuracy', 'Accuracy'),
        ('auc',      'val_auc',      'AUC-ROC'),
    ]
    for ax, (tr, val, title) in zip(axes, metrics):
        ax.plot(history.history[tr],  label='Train', linewidth=2)
        ax.plot(history.history[val], label='Val',   linewidth=2)
        ax.set_title(f'{title} over Epochs', fontsize=13)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to {path}")


def plot_roc_curve(y_true, y_pred_probs, output_dir='outputs'):
    """Plot ROC curve and save to file."""
    os.makedirs(output_dir, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)

    path = os.path.join(output_dir, 'roc_curve.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"ROC curve saved to {path}")
    return roc_auc


def plot_precision_recall_curve(y_true, y_pred_probs, output_dir='outputs'):
    """Plot Precision-Recall curve and save to file."""
    os.makedirs(output_dir, exist_ok=True)
    prec, rec, _ = precision_recall_curve(y_true, y_pred_probs)

    plt.figure(figsize=(8, 6))
    plt.plot(rec, prec, color='blue', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.grid(True, alpha=0.3)

    path = os.path.join(output_dir, 'precision_recall_curve.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Precision-Recall curve saved to {path}")


def plot_prediction_distribution(y_pred_probs, output_dir='outputs'):
    """Visualize model confidence distribution for positive/negative reviews."""
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.hist(y_pred_probs, bins=50, color='steelblue', edgecolor='black', alpha=0.8)
    plt.axvline(0.5, color='red', linestyle='--', label='Decision Threshold (0.5)')
    plt.xlabel('Predicted Probability (Positive Sentiment)')
    plt.ylabel('Count')
    plt.title('Prediction Confidence Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)

    path = os.path.join(output_dir, 'prediction_distribution.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Prediction distribution saved to {path}")


def save_metrics(metrics: dict, filepath: str):
    """Save a metrics dictionary to JSON."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {filepath}")


def print_report(y_true, y_pred_binary):
    """Print full classification report."""
    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred_binary,
                                  target_names=['Negative', 'Positive']))
