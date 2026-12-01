import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import precision_score, recall_score


def calculate_threshold_metrics(
    oof_predictions,
    thresholds=None,
):
    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, 101)

    fold_results = []

    for fold in sorted(oof_predictions["fold"].unique()):
        fold_data = oof_predictions[
            oof_predictions["fold"] == fold
        ]

        y_true = fold_data["y_true"].to_numpy()
        y_proba = fold_data["y_pred_proba"].to_numpy()

        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)

            fold_results.append({
                "fold": fold,
                "threshold": threshold,
                "precision": precision_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                ),
                "recall": recall_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                ),
            })

    return pd.DataFrame(fold_results)

def summarize_threshold_metrics(fold_results):
    summary = (
        fold_results
        .groupby("threshold")
        .agg(
            precision_mean=("precision", "mean"),
            precision_std=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
        )
        .reset_index()
    )

    return summary

def plot_threshold_metrics(
    summary,
    output_path,
):
    fig, ax = plt.subplots(figsize=(25, 10))

    # Precision
    ax.plot(
        summary["threshold"],
        summary["precision_mean"],
        label="Precision",
        linewidth=2,
    )

    ax.fill_between(
        summary["threshold"],
        summary["precision_mean"] - summary["precision_std"],
        summary["precision_mean"] + summary["precision_std"],
        alpha=0.2,
    )

    # Recall
    ax.plot(
        summary["threshold"],
        summary["recall_mean"],
        label="Recall",
        linewidth=2,
    )

    ax.fill_between(
        summary["threshold"],
        summary["recall_mean"] - summary["recall_std"],
        summary["recall_mean"] + summary["recall_std"],
        alpha=0.2,
    )

    ax.set(
        title="Precision and Recall vs Classification Threshold",
        xlabel="Classification Threshold",
        ylabel="Score",
        xlim=(0, 1),
        ylim=(0, 1),
    )

    ax.grid(alpha=0.3)

    # Place legend outside the plotting area
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))

    fig.tight_layout(rect=[0, 0, 0.82, 1])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def calculate_fixed_risk_bins(oof_predictions, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)

    data = oof_predictions.copy()

    data["probability_bin"] = pd.cut(
        data["y_pred_proba"],
        bins=bins,
        include_lowest=True,
    )

    summary = (
        data
        .groupby("probability_bin", observed=False)
        .agg(
            n_transactions=("y_true", "size"),
            n_fraud=("y_true", "sum"),
            fraud_rate=("y_true", "mean"),
            mean_predicted_probability=("y_pred_proba", "mean"),
        )
        .reset_index()
    )

    summary["relative_volume"] = (
        summary["n_transactions"] / summary["n_transactions"].max()
    )

    return summary

def plot_fixed_risk_bins(
    summary,
    output_path,
):
    fig, ax = plt.subplots(figsize=(25, 10))

    positions = np.arange(len(summary))

    labels = summary["probability_bin"].astype(str).tolist()

    # Observed fraud rate
    ax.bar(
        positions,
        summary["fraud_rate"],
        width=0.7,
        alpha=0.65,
        color="indianred",
        label="Observed Fraud Rate",
    )

    # Relative transaction volume
    ax.bar(
        positions,
        summary["relative_volume"],
        width=0.7,
        alpha=0.35,
        color="steelblue",
        label="Relative Transaction Volume",
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)

    ax.set(
        title="Observed Fraud Rate by Predicted Probability (Fixed Bins)",
        xlabel="Predicted Probability Interval",
        ylabel="Rate / Normalized Volume",
        ylim=(0, 1.15),
    )

    # Display transaction and fraud counts
    for i, row in summary.iterrows():
        ax.text(
            i,
            1.02,
            f"N={int(row['n_transactions']):,}\n"
            f"Fraud={int(row['n_fraud']):,}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.grid(axis="y", alpha=0.3)

    # Place legend outside the plotting area
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))

    fig.tight_layout(rect=[0, 0, 0.82, 1])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def calculate_quantile_risk_bins(
    oof_predictions,
    n_bins=10,
):
    data = oof_predictions.copy()

    data["risk_decile"] = pd.qcut(
        data["y_pred_proba"],
        q=n_bins,
        labels=False,
        duplicates="drop",
    ) + 1

    summary = (
        data
        .groupby("risk_decile")
        .agg(
            n_transactions=("y_true", "size"),
            n_fraud=("y_true", "sum"),
            fraud_rate=("y_true", "mean"),
            mean_predicted_probability=("y_pred_proba", "mean"),
            min_predicted_probability=("y_pred_proba", "min"),
            max_predicted_probability=("y_pred_proba", "max"),
        )
        .reset_index()
    )

    summary["relative_volume"] = (
        summary["n_transactions"] / summary["n_transactions"].max()
    )

    return summary

def plot_quantile_risk_bins(
    summary,
    output_path,
):
    fig, ax = plt.subplots(figsize=(25, 10))

    positions = np.arange(len(summary))

    # Observed fraud rate
    ax.bar(
        positions,
        summary["fraud_rate"],
        width=0.7,
        alpha=0.65,
        color="indianred",
        label="Observed Fraud Rate",
    )

    # Relative transaction volume
    ax.bar(
        positions,
        summary["relative_volume"],
        width=0.7,
        alpha=0.35,
        color="steelblue",
        label="Relative Transaction Volume",
    )

    ax.set_xticks(positions)

    labels = [
        (
            f"D{int(row['risk_decile'])}\n"
            f"[{row['min_predicted_probability']:.4f}, "
            f"{row['max_predicted_probability']:.4f}]"
        )
        for _, row in summary.iterrows()
    ]

    ax.set_xticklabels(labels, fontsize=9)

    ax.set(
        title="Observed Fraud Rate by Risk Decile",
        xlabel="Risk Decile (Increasing Predicted Risk)",
        ylabel="Rate / Normalized Volume",
        ylim=(0, 1.15),
    )

    # Display transaction and fraud counts
    for i, row in summary.iterrows():
        ax.text(
            i,
            1.02,
            f"N={int(row['n_transactions']):,}\n"
            f"Fraud={int(row['n_fraud']):,}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.grid(axis="y", alpha=0.3)

    # Place legend outside the plotting area
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))

    fig.tight_layout(rect=[0, 0, 0.82, 1])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)