"""
Streamlit app: RMSProp Optimization — Comparative Analysis
on a Kaggle Tabular Dataset (Heart Disease by default).

Run:
    streamlit run app.py
"""
import os
import time
import numpy as np
import pandas as pd
import streamlit as st

from src.preprocessing import load_csv, preprocess_dataframe
from src.optimizers import OPTIMIZERS
from src.evaluation import evaluate_model, convergence_epoch
from src.visualization import (
    plot_loss_curves,
    plot_metric_bars,
    plot_confusion_matrix,
    plot_convergence_bars,
)

# ----------------- Page config -----------------
st.set_page_config(
    page_title="RMSProp — Optimizer Comparison",
    page_icon="📈",
    layout="wide",
)

# ----------------- Sidebar ---------------------
st.sidebar.title("⚙️ Controls")
section = st.sidebar.radio(
    "Navigate",
    ["📊 Dataset", "🧪 Train & Compare", "📚 About"],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Dataset")
default_path = os.path.join("data", "heart.csv")
use_sample = st.sidebar.checkbox("Use bundled Heart Disease dataset", value=True)
uploaded = None
if not use_sample:
    uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.subheader("Hyperparameters")
epochs = st.sidebar.slider("Epochs", 50, 500, 200, step=50)
lr_gd = st.sidebar.number_input("LR — Batch GD", 0.001, 1.0, 0.1, step=0.01, format="%.3f")
lr_sgd = st.sidebar.number_input("LR — SGD", 0.001, 1.0, 0.05, step=0.01, format="%.3f")
lr_rms = st.sidebar.number_input("LR — RMSProp", 0.001, 1.0, 0.01, step=0.005, format="%.3f")
batch_size = st.sidebar.slider("Batch size (SGD / RMSProp)", 8, 128, 32, step=8)

# ----------------- Load data -------------------
@st.cache_data(show_spinner=False)
def _load(path):
    return pd.read_csv(path)


df = None
if use_sample:
    if os.path.exists(default_path):
        df = _load(default_path)
    else:
        st.sidebar.error(f"Sample dataset not found at {default_path}")
elif uploaded is not None:
    df = load_csv(uploaded)


# ============================================================
# Section: Dataset
# ============================================================
if section == "📊 Dataset":
    st.title("📊 Dataset Overview")
    st.caption("Preview the dataset, inspect schema, and verify the target column.")

    if df is None:
        st.info("Upload a CSV from the sidebar or enable the bundled dataset.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{df.shape[0]:,}")
        c2.metric("Columns", f"{df.shape[1]:,}")
        c3.metric("Missing values", f"{int(df.isna().sum().sum()):,}")

        st.subheader("Preview")
        st.dataframe(df.head(20), use_container_width=True)

        st.subheader("Column types")
        st.dataframe(
            pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum()}),
            use_container_width=True,
        )

# ============================================================
# Section: Train & Compare
# ============================================================
elif section == "🧪 Train & Compare":
    st.title("🧪 Train & Compare Optimizers")
    st.caption("Logistic Regression from scratch · Batch GD vs SGD vs RMSProp")

    if df is None:
        st.info("Load a dataset from the sidebar to begin.")
        st.stop()

    target_col = st.selectbox(
        "🎯 Target column (binary)",
        options=df.columns.tolist(),
        index=df.columns.get_loc("target") if "target" in df.columns else 0,
    )

    if st.button("🚀 Train & Compare", type="primary", use_container_width=True):
        try:
            X_train, X_test, y_train, y_test, _feat = preprocess_dataframe(df, target_col)
        except ValueError as e:
            st.error(str(e))
            st.stop()

        st.success(
            f"Preprocessed — Train: {X_train.shape}, Test: {X_test.shape}"
        )

        progress = st.progress(0.0, text="Training...")
        status = st.empty()

        loss_dict = {}
        metric_dict = {}
        time_dict = {}
        conv_dict = {}

        configs = {
            "Batch GD": dict(lr=lr_gd, epochs=epochs),
            "SGD": dict(lr=lr_sgd, epochs=epochs, batch_size=batch_size),
            "RMSProp": dict(lr=lr_rms, epochs=epochs, batch_size=batch_size),
        }

        for i, (name, cfg) in enumerate(configs.items(), start=1):
            status.info(f"Training {name}...")
            t0 = time.time()
            w, b, losses = OPTIMIZERS[name](X_train, y_train, **cfg)
            t1 = time.time()
            loss_dict[name] = losses
            metric_dict[name] = evaluate_model(X_test, y_test, w, b)
            time_dict[name] = t1 - t0
            conv_dict[name] = convergence_epoch(losses)
            progress.progress(i / len(configs), text=f"Done: {name}")

        status.success("✅ Training complete")

        # --- Metric cards per optimizer ---
        st.subheader("📈 Test Metrics")
        cols = st.columns(len(metric_dict))
        for col, (name, m) in zip(cols, metric_dict.items()):
            with col:
                st.markdown(f"#### {name}")
                st.metric("Accuracy", f"{m['accuracy']:.3f}")
                st.metric("Precision", f"{m['precision']:.3f}")
                st.metric("Recall", f"{m['recall']:.3f}")
                st.metric("F1-score", f"{m['f1']:.3f}")
                st.caption(f"⏱ {time_dict[name]:.2f}s · conv≈{conv_dict[name]} ep")

        # --- Loss curves ---
        st.subheader("📉 Loss vs Epochs")
        st.plotly_chart(plot_loss_curves(loss_dict), use_container_width=True)

        # --- Comparison bars ---
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_metric_bars(metric_dict, "accuracy"), use_container_width=True)
            st.plotly_chart(plot_metric_bars(metric_dict, "precision"), use_container_width=True)
        with c2:
            st.plotly_chart(plot_metric_bars(metric_dict, "f1"), use_container_width=True)
            st.plotly_chart(plot_convergence_bars(conv_dict), use_container_width=True)

        # --- Confusion matrices ---
        st.subheader("🧩 Confusion Matrices")
        cm_cols = st.columns(len(metric_dict))
        for col, (name, m) in zip(cm_cols, metric_dict.items()):
            with col:
                st.plotly_chart(
                    plot_confusion_matrix(np.array(m["confusion_matrix"]), name),
                    use_container_width=True,
                )

        # --- Summary table ---
        st.subheader("📋 Summary")
        summary = pd.DataFrame(
            {
                "Optimizer": list(metric_dict.keys()),
                "Accuracy": [metric_dict[n]["accuracy"] for n in metric_dict],
                "Precision": [metric_dict[n]["precision"] for n in metric_dict],
                "Recall": [metric_dict[n]["recall"] for n in metric_dict],
                "F1": [metric_dict[n]["f1"] for n in metric_dict],
                "Train Time (s)": [round(time_dict[n], 3) for n in metric_dict],
                "Convergence Epoch": [conv_dict[n] for n in metric_dict],
            }
        )
        st.dataframe(summary, use_container_width=True)

# ============================================================
# Section: About
# ============================================================
else:
    st.title("📚 About this Project")
    st.markdown(
        """
This is an academic ML mini project demonstrating **RMSProp** alongside **Batch Gradient Descent**
and **SGD**, applied to a from-scratch **Logistic Regression** classifier on a tabular Kaggle dataset.

**What's implemented from scratch (NumPy only):**
- Sigmoid activation
- Binary cross-entropy loss
- Forward propagation
- Gradient computation
- Weight updates
- Three optimizers: Batch GD, SGD, RMSProp

**Stack:** Python · NumPy · Pandas · scikit-learn (preprocessing + metrics only) · Plotly · Streamlit

See `docs/REPORT.md` and `docs/ABSTRACT.md` for the academic write-up.
        """
    )
