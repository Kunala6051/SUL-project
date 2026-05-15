"""
Plotly-based visualizations for the Streamlit app.
"""
import plotly.graph_objects as go
import plotly.express as px


def plot_loss_curves(loss_dict: dict):
    """Line chart of loss vs epoch for each optimizer."""
    fig = go.Figure()
    for name, losses in loss_dict.items():
        fig.add_trace(go.Scatter(y=losses, mode="lines", name=name, line=dict(width=2)))
    fig.update_layout(
        title="Loss vs Epochs",
        xaxis_title="Epoch",
        yaxis_title="Binary Cross-Entropy Loss",
        template="plotly_white",
        height=420,
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


def plot_metric_bars(metrics_dict: dict, metric: str = "accuracy"):
    """Bar chart comparing a metric across optimizers."""
    names = list(metrics_dict.keys())
    values = [metrics_dict[n][metric] for n in names]
    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=values,
                text=[f"{v:.3f}" for v in values],
                textposition="outside",
                marker_color=["#4C78A8", "#F58518", "#54A24B"],
            )
        ]
    )
    fig.update_layout(
        title=f"Optimizer Comparison — {metric.title()}",
        yaxis_title=metric.title(),
        yaxis=dict(range=[0, 1.05]),
        template="plotly_white",
        height=380,
    )
    return fig


def plot_confusion_matrix(cm, optimizer_name: str):
    """Heatmap for a single confusion matrix."""
    fig = px.imshow(
        cm,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual"),
        x=["0", "1"],
        y=["0", "1"],
    )
    fig.update_layout(
        title=f"Confusion Matrix — {optimizer_name}",
        template="plotly_white",
        height=350,
    )
    return fig


def plot_convergence_bars(convergence_dict: dict):
    """Bar chart comparing approximate convergence epoch."""
    names = list(convergence_dict.keys())
    values = [convergence_dict[n] for n in names]
    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=values,
                text=values,
                textposition="outside",
                marker_color=["#4C78A8", "#F58518", "#54A24B"],
            )
        ]
    )
    fig.update_layout(
        title="Convergence Speed (lower = faster)",
        yaxis_title="Epochs to Converge",
        template="plotly_white",
        height=380,
    )
    return fig
