"""
Optimizers implemented manually using NumPy.

Implementations:
    - Batch Gradient Descent (GD)
    - Stochastic Gradient Descent (SGD, mini-batch)
    - RMSProp

All optimizers train the same from-scratch logistic regression model
defined in logistic_regression.py.
"""
import numpy as np
from .logistic_regression import forward, bce_loss, compute_gradients


def _init_params(n_features: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.01, size=n_features)
    b = 0.0
    return w, b


def train_batch_gd(X, y, lr=0.1, epochs=200, seed=42):
    """Full-batch gradient descent."""
    w, b = _init_params(X.shape[1], seed=seed)
    losses = []
    for _ in range(epochs):
        y_pred = forward(X, w, b)
        loss = bce_loss(y, y_pred)
        losses.append(loss)
        dw, db = compute_gradients(X, y, y_pred)
        w -= lr * dw
        b -= lr * db
    return w, b, losses


def train_sgd(X, y, lr=0.05, epochs=200, batch_size=32, seed=42):
    """Mini-batch stochastic gradient descent."""
    w, b = _init_params(X.shape[1], seed=seed)
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    losses = []
    for _ in range(epochs):
        idx = rng.permutation(n)
        X_shuf, y_shuf = X[idx], y[idx]
        for start in range(0, n, batch_size):
            end = start + batch_size
            xb, yb = X_shuf[start:end], y_shuf[start:end]
            y_pred = forward(xb, w, b)
            dw, db = compute_gradients(xb, yb, y_pred)
            w -= lr * dw
            b -= lr * db
        # epoch-level loss on full set for fair comparison
        losses.append(bce_loss(y, forward(X, w, b)))
    return w, b, losses


def train_rmsprop(X, y, lr=0.01, epochs=200, batch_size=32, beta=0.9, eps=1e-8, seed=42):
    """
    RMSProp optimizer.

    Maintains an exponentially weighted moving average of squared gradients,
    and scales the learning rate per-parameter by 1/sqrt(avg + eps).

        s_t = beta * s_{t-1} + (1 - beta) * g_t^2
        theta_t = theta_{t-1} - lr * g_t / (sqrt(s_t) + eps)
    """
    w, b = _init_params(X.shape[1], seed=seed)
    s_w = np.zeros_like(w)
    s_b = 0.0
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    losses = []
    for _ in range(epochs):
        idx = rng.permutation(n)
        X_shuf, y_shuf = X[idx], y[idx]
        for start in range(0, n, batch_size):
            end = start + batch_size
            xb, yb = X_shuf[start:end], y_shuf[start:end]
            y_pred = forward(xb, w, b)
            dw, db = compute_gradients(xb, yb, y_pred)

            s_w = beta * s_w + (1 - beta) * (dw ** 2)
            s_b = beta * s_b + (1 - beta) * (db ** 2)

            w -= lr * dw / (np.sqrt(s_w) + eps)
            b -= lr * db / (np.sqrt(s_b) + eps)
        losses.append(bce_loss(y, forward(X, w, b)))
    return w, b, losses


OPTIMIZERS = {
    "Batch GD": train_batch_gd,
    "SGD": train_sgd,
    "RMSProp": train_rmsprop,
}
