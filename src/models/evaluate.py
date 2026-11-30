import numpy as np
import pandas as pd


def build_fold_results(cv_results):
    """
    Organiza las métricas individuales de cada fold.

    Parameters
    ----------
    cv_results : dict
        Resultados devueltos por sklearn.model_selection.cross_validate.

    Returns
    -------
    pandas.DataFrame
        Métricas de entrenamiento y validación por fold.
    """

    n_folds = len(cv_results["test_roc_auc"])

    return pd.DataFrame({
        "fold": np.arange(1, n_folds + 1),
        "train_roc_auc": cv_results["train_roc_auc"],
        "validation_roc_auc": cv_results["test_roc_auc"],
        "train_average_precision": cv_results["train_average_precision"],
        "validation_average_precision": cv_results["test_average_precision"],
    })


def build_metric_summary(fold_results):
    """
    Calcula estadísticas agregadas de las métricas.

    Parameters
    ----------
    fold_results : pandas.DataFrame
        Resultados individuales de cada fold.

    Returns
    -------
    pandas.DataFrame
        Media y desviación estándar de entrenamiento y validación.
    """

    metrics = {
        "ROC-AUC": (
            "train_roc_auc",
            "validation_roc_auc",
        ),
        "Average Precision": (
            "train_average_precision",
            "validation_average_precision",
        ),
    }

    summary = []

    for metric_name, (train_col, validation_col) in metrics.items():

        summary.append({
            "metric": metric_name,
            "train_mean": fold_results[train_col].mean(),
            "train_std": fold_results[train_col].std(ddof=1),
            "validation_mean": fold_results[validation_col].mean(),
            "validation_std": fold_results[validation_col].std(ddof=1),
        })

    return pd.DataFrame(summary).set_index("metric")