from sklearn.model_selection import cross_validate

from src.models.evaluate import (
    build_fold_results,
    build_metric_summary,
)


def run_cross_validation(
    model,
    X,
    y,
    cv,
    scoring,
    n_jobs=-1,
):
    """
    Ejecuta validación cruzada y organiza los resultados.

    Parameters
    ----------
    model : sklearn estimator
        Pipeline completo del modelo.

    X : pandas.DataFrame
        Variables predictoras.

    y : pandas.Series
        Variable objetivo.

    cv : sklearn cross-validation splitter
        Estrategia de validación cruzada.

    scoring : dict
        Métricas de evaluación.

    n_jobs : int, default=-1
        Número de procesos paralelos.

    Returns
    -------
    dict
        Resultados originales, métricas por fold y resumen.
    """

    cv_results = cross_validate(
        estimator=model,
        X=X,
        y=y,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=n_jobs,
        error_score="raise",
    )

    fold_results = build_fold_results(cv_results)

    metric_summary = build_metric_summary(fold_results)

    return {
        "cv_results": cv_results,
        "fold_results": fold_results,
        "metric_summary": metric_summary,
    }