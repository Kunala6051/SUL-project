# Project Report

## 1. Title
**Implementation and Comparative Analysis of RMSProp Optimization on a Kaggle Tabular Dataset.**

## 2. Objective
- Implement Logistic Regression entirely from scratch using NumPy.
- Implement three optimizers manually: Batch Gradient Descent, Stochastic Gradient Descent, and RMSProp.
- Train all three on the same preprocessed dataset and compare their performance.
- Visualize loss curves, accuracy, F1-score, convergence speed, and confusion matrices.
- Wrap everything in a clean Streamlit interface.

## 3. Dataset
- **Heart Disease Dataset (Kaggle / UCI)** — bundled at `data/heart.csv`.
- Binary classification: target = 1 (disease present) vs 0 (absent).
- Features: age, sex, chest pain type, resting BP, cholesterol, fasting blood sugar, ECG, max heart rate, exercise-induced angina, oldpeak, slope, number of vessels, thal.

## 4. Preprocessing
1. Drop rows with missing target values.
2. Numeric NaNs → median; categorical NaNs → mode.
3. One-hot encode categorical columns (`drop_first=True`).
4. Standardize features with `StandardScaler` (zero mean, unit variance).
5. Stratified 80/20 train/test split.

## 5. Logistic Regression (from scratch)
- **Forward**: `ŷ = σ(Xw + b)` where `σ(z) = 1 / (1 + e^-z)`.
- **Loss (BCE)**: `L = -mean(y·log(ŷ) + (1-y)·log(1-ŷ))`.
- **Gradients**: `dw = Xᵀ(ŷ - y) / N`, `db = mean(ŷ - y)`.

## 6. Optimizers

### 6.1 Batch Gradient Descent
- Uses the entire training set per update.
- Stable but slow per epoch; sensitive to learning rate.
- Update: `θ ← θ - lr · ∇θ L`.

### 6.2 Stochastic Gradient Descent (mini-batch)
- Uses a small random batch per update.
- Faster, noisier; can escape shallow local minima.
- Same update rule as batch GD, computed per mini-batch.

### 6.3 RMSProp
- Maintains an EMA of squared gradients per parameter.
  - `s_t = β·s_{t-1} + (1-β)·g_t²`
  - `θ_t = θ_{t-1} - lr · g_t / (√s_t + ε)`
- Effectively adapts the learning rate per parameter, damping oscillations on steep dimensions and accelerating shallow ones.
- Defaults: `β = 0.9`, `ε = 1e-8`.

## 7. Evaluation
Computed with scikit-learn:
- Accuracy, Precision, Recall, F1-score
- Confusion matrix
- Approximate convergence epoch (first epoch where |Δloss| < 1e-4)
- Wall-clock training time

## 8. Observations (typical run, defaults)
- **Batch GD** — smooth monotonic loss; needs higher LR or many epochs to converge fully.
- **SGD** — noisier loss curve, faster epoch-wise progress.
- **RMSProp** — fastest, most stable convergence; reaches comparable or better accuracy in fewer epochs.

> Exact numbers vary by random seed and hyperparameters; see the Streamlit app's summary table after each run.

## 9. Streamlit App
- Sidebar: dataset selection, hyperparameters.
- Dataset section: preview, schema, missing-value summary.
- Train & Compare section: metric cards, loss curves, comparison bar charts, confusion-matrix heatmaps, summary table.

## 10. Conclusion
RMSProp's adaptive per-parameter step sizes provide a practical improvement over plain
GD and SGD on this tabular task — converging faster and more stably while matching or
exceeding accuracy. The from-scratch implementation reinforces the underlying calculus
and clarifies *why* adaptive optimizers behave the way they do.

## 11. How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 12. References
- Tieleman & Hinton, *Lecture 6.5: RMSProp* (Coursera, 2012).
- Goodfellow, Bengio, Courville — *Deep Learning*, Ch. 8.
- UCI / Kaggle Heart Disease dataset.
