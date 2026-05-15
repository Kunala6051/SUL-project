"""
Logistic Regression — implemented from scratch using NumPy only.

Includes:
    - sigmoid activation
    - binary cross-entropy loss
    - forward propagation
    - gradient computation
    - prediction helpers
"""
import numpy as np

EPS = 1e-12


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    # clip to avoid overflow in exp
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def forward(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """Forward pass: returns predicted probabilities."""
    return sigmoid(X @ w + b)


def bce_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Binary cross-entropy loss (mean over samples)."""
    y_pred = np.clip(y_pred, EPS, 1 - EPS)
    return float(-np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)))


def compute_gradients(X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray):
    """
    Compute gradients of BCE loss w.r.t. w and b.

    dL/dw = X^T (y_pred - y_true) / N
    dL/db = mean(y_pred - y_true)
    """
    n = X.shape[0]
    error = y_pred - y_true
    dw = (X.T @ error) / n
    db = float(np.mean(error))
    return dw, db


def predict_proba(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return forward(X, w, b)


def predict(X: np.ndarray, w: np.ndarray, b: float, threshold: float = 0.5) -> np.ndarray:
    return (predict_proba(X, w, b) >= threshold).astype(int)
