# Abstract

Optimization algorithms are central to training machine learning models, directly
influencing convergence speed, stability, and final accuracy. This project implements
**Logistic Regression from scratch** using NumPy and conducts a **comparative analysis
of three optimization algorithms** — **Batch Gradient Descent (GD)**, **Stochastic
Gradient Descent (SGD)**, and **Root Mean Square Propagation (RMSProp)** — on the
**Heart Disease tabular dataset** from Kaggle.

Each optimizer is implemented manually, sharing the same forward pass, binary
cross-entropy loss, and gradient computation, so that any difference in performance is
attributable solely to the optimization strategy. The dataset is preprocessed
(missing-value imputation, one-hot encoding, standardization) and evaluated using
accuracy, precision, recall, F1-score, and confusion matrices.

A lightweight **Streamlit** interface allows interactive dataset upload, target-column
selection, and side-by-side training of all three optimizers. Results are visualized
through Plotly loss curves, metric comparison bars, convergence-speed charts, and
confusion-matrix heatmaps.

The study highlights how **RMSProp's adaptive per-parameter learning rate** typically
yields **faster and more stable convergence** than vanilla GD or SGD, making it well
suited for noisy, non-stationary loss surfaces commonly seen in real-world tabular data.
