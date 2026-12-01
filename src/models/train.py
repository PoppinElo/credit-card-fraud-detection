from sklearn.model_selection import cross_validate
import numpy as np
import pandas as pd

from src.models.evaluate import (
    build_fold_results,
    build_metric_summary,
)


def run_cross_validation(
    model,
    X,
    y,
    ids,
    cv,
    scoring,
    n_jobs=-1,
):
    """
    Ejecuta validación cruzada, organiza los resultados
    y genera predicciones out-of-fold.

    Parameters
    ----------
    model : sklearn estimator
        Pipeline completo del modelo.

    X : pandas.DataFrame
        Variables predictoras.

    y : pandas.Series
        Variable objetivo.

    ids : pandas.Series
        Identificadores de las observaciones.

    cv : list
        Lista de pares de índices (train, validation).

    scoring : dict
        Métricas de evaluación.

    n_jobs : int, default=-1
        Número de procesos paralelos.

    Returns
    -------
    dict
        Resultados originales, métricas por fold,
        resumen y predicciones out-of-fold.
    """

    cv_results = cross_validate(
        estimator=model,
        X=X,
        y=y,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        return_estimator=True,
        n_jobs=n_jobs,
        error_score="raise",
    )

    fold_results = build_fold_results(cv_results)

    metric_summary = build_metric_summary(fold_results)

    # Generate out-of-fold predictions
    oof_predictions = np.full(len(X), np.nan)
    oof_folds = np.full(len(X), np.nan)

    for fold, ((_, validation_indices), estimator) in enumerate(
        zip(cv, cv_results["estimator"]),
        start=1,
    ):
        X_validation = X.iloc[validation_indices]

        probabilities = estimator.predict_proba(X_validation)[:, 1]

        oof_predictions[validation_indices] = probabilities
        oof_folds[validation_indices] = fold

    # Validate complete OOF coverage
    if np.isnan(oof_predictions).any():
        raise ValueError("Existen observaciones sin predicciones OOF.")

    oof_results = pd.DataFrame({
        "id": ids.to_numpy(),
        "y_true": y.to_numpy(),
        "y_pred_proba": oof_predictions,
        "fold": oof_folds.astype(int),
    })

    return {
        "cv_results": cv_results,
        "fold_results": fold_results,
        "metric_summary": metric_summary,
        "oof_predictions": oof_results,
    }