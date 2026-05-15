"""
Evaluation metrics — uses scikit-learn ONLY for metric computation.
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from .logistic_regression import predict


def evaluate_model(X_test, y_test, w, b):
    """Return a dict of standard classification metrics + confusion matrix."""
    y_pred = predict(X_test, w, b)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def convergence_epoch(losses, tol: float = 1e-4):
    """
    Approximate convergence epoch: first epoch where the loss change
    between consecutive epochs falls below `tol`.
    """
    losses = np.asarray(losses)
    if len(losses) < 2:
        return len(losses)
    diffs = np.abs(np.diff(losses))
    below = np.where(diffs < tol)[0]
    return int(below[0] + 1) if len(below) else len(losses)
