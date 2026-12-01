import numpy as np
import pandas as pd

from sklearn.model_selection import cross_validate

from src.models.evaluate import (
    build_fold_results,
    build_metric_summary,
)


def evaluate_feature_subset(
    model,
    X,
    y,
    features,
    cv,
    n_jobs=-1,
):
    """
    Evalúa un subconjunto de variables mediante cross-validation.

    Devuelve métricas por fold y estadísticas agregadas.
    """

    if not features:
        raise ValueError("El conjunto de variables no puede estar vacío.")

    missing = set(features) - set(X.columns)

    if missing:
        raise ValueError(
            f"Variables inexistentes: {sorted(missing)}"
        )

    X_subset = X[features]

    cv_results = cross_validate(
        estimator=model,
        X=X_subset,
        y=y,
        cv=cv,
        scoring={
            "roc_auc": "roc_auc",
            "average_precision": "average_precision",
        },
        return_train_score=True,
        return_estimator=False,
        n_jobs=n_jobs,
        error_score="raise",
    )

    fold_results = build_fold_results(cv_results)

    metric_summary = build_metric_summary(fold_results)

    return {
        "fold_results": fold_results,
        "metric_summary": metric_summary,
    }


def greedy_backward_selection(
    model,
    X,
    y,
    initial_features,
    cv,
    tolerance=0.0005,
    n_jobs=-1,
):
    """
    Ejecuta greedy backward elimination.

    En cada iteración:
    1. Evalúa la eliminación individual de cada variable restante.
    2. Selecciona la eliminación con mayor ROC-AUC medio.
    3. La acepta si conserva el rendimiento dentro de la tolerancia
       respecto al mejor ROC-AUC encontrado.

    El proceso termina cuando ninguna eliminación es aceptable.
    """

    current_features = list(initial_features)

    if not current_features:
        raise ValueError("Se necesita al menos una variable inicial.")

    if len(set(current_features)) != len(current_features):
        raise ValueError("Hay variables duplicadas.")

    missing = set(current_features) - set(X.columns)

    if missing:
        raise ValueError(
            f"Variables inexistentes: {sorted(missing)}"
        )

    if tolerance < 0:
        raise ValueError("La tolerancia no puede ser negativa.")

    history = []

    # Baseline: evaluate the complete feature set
    print("\nEvaluating initial feature set...")

    baseline_results = evaluate_feature_subset(
        model=model,
        X=X,
        y=y,
        features=current_features,
        cv=cv,
        n_jobs=n_jobs,
    )

    baseline_summary = baseline_results["metric_summary"]

    best_roc_auc = baseline_summary.loc[
        "ROC-AUC", "validation_mean"
    ]

    baseline_ap = baseline_summary.loc[
        "Average Precision", "validation_mean"
    ]

    history.append({
        "iteration": 0,
        "removed_feature": None,
        "n_features": len(current_features),
        "roc_auc_mean": best_roc_auc,
        "roc_auc_std": baseline_summary.loc[
            "ROC-AUC", "validation_std"
        ],
        "average_precision_mean": baseline_ap,
        "average_precision_std": baseline_summary.loc[
            "Average Precision", "validation_std"
        ],
        "accepted": True,
    })

    iteration = 1

    while len(current_features) > 1:

        print(
            f"\nIteration {iteration}: "
            f"evaluating {len(current_features)} possible eliminations..."
        )

        candidates = []

        # Evaluate removing each remaining feature
        for feature in current_features:

            candidate_features = [
                column
                for column in current_features
                if column != feature
            ]

            results = evaluate_feature_subset(
                model=model,
                X=X,
                y=y,
                features=candidate_features,
                cv=cv,
                n_jobs=n_jobs,
            )

            summary = results["metric_summary"]

            roc_auc_mean = summary.loc[
                "ROC-AUC", "validation_mean"
            ]

            roc_auc_std = summary.loc[
                "ROC-AUC", "validation_std"
            ]

            ap_mean = summary.loc[
                "Average Precision", "validation_mean"
            ]

            ap_std = summary.loc[
                "Average Precision", "validation_std"
            ]

            candidates.append({
                "removed_feature": feature,
                "features": candidate_features,
                "roc_auc_mean": roc_auc_mean,
                "roc_auc_std": roc_auc_std,
                "average_precision_mean": ap_mean,
                "average_precision_std": ap_std,
            })

        # Select the candidate with the highest ROC-AUC
        best_candidate = max(
            candidates,
            key=lambda candidate: candidate["roc_auc_mean"],
        )

        # Check acceptance criterion against best result so far
        accepted = (
            best_candidate["roc_auc_mean"]
            >= best_roc_auc - tolerance
        )

        for candidate in candidates:

            is_selected = (
                candidate["removed_feature"]
                == best_candidate["removed_feature"]
            )

            history.append({
                "iteration": iteration,
                "removed_feature": candidate["removed_feature"],
                "n_features": len(current_features) - 1,
                "roc_auc_mean": candidate["roc_auc_mean"],
                "roc_auc_std": candidate["roc_auc_std"],
                "average_precision_mean": candidate[
                    "average_precision_mean"
                ],
                "average_precision_std": candidate[
                    "average_precision_std"
                ],
                "accepted": bool(accepted and is_selected),
            })

        if not accepted:

            print(
                "\nStopping: no elimination satisfies "
                "the ROC-AUC tolerance."
            )

            break

        # Accept the best candidate
        removed_feature = best_candidate["removed_feature"]

        current_features = best_candidate["features"]

        best_roc_auc = max(
            best_roc_auc,
            best_candidate["roc_auc_mean"],
        )

        print(
            f"Removed: {removed_feature} | "
            f"ROC-AUC: {best_candidate['roc_auc_mean']:.6f} | "
            f"Remaining features: {len(current_features)}"
        )

        iteration += 1

    return {
        "selected_features": current_features,
        "history": pd.DataFrame(history),
        "best_roc_auc": best_roc_auc,
    }