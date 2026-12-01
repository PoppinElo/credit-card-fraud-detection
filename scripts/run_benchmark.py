import argparse
import json
import sys

from pathlib import Path

import mlflow
import pandas as pd
import yaml

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

# Project modules
from src.features.engineering import CreditCardFeatureEngineer
from src.features.preprocessing import DynamicPreprocessor

from src.models.registry import build_model
from src.models.train import run_cross_validation
from src.models.validation import (
    get_scoring_metrics,
    load_development_holdout_split,
    load_cv_splits,
)


def load_configuration(config_path):
    """Load YAML configuration."""

    with open(config_path, "r") as file:
        return yaml.safe_load(file)


def prepare_feature_sets(
    X_development,
    selected_features_path,
):
    """
    Prepare the original, engineered and selected feature sets.

    Feature engineering is applied before selecting the 16 variables.
    """

    with open(selected_features_path, "r") as file:
        selection_data = json.load(file)

    expected_initial_features = selection_data["initial_features"]
    selected_features = selection_data["selected_features"]

    # Original features
    X_original = X_development.copy()

    # Engineered features
    feature_engineer = CreditCardFeatureEngineer()

    X_engineered = feature_engineer.fit_transform(
        X_development.copy()
    )

    # Validate engineered feature set against feature selection output
    if set(X_engineered.columns) != set(expected_initial_features):
        missing = sorted(
            set(expected_initial_features) - set(X_engineered.columns)
        )
        unexpected = sorted(
            set(X_engineered.columns) - set(expected_initial_features)
        )

        raise ValueError(
            "Las features generadas no coinciden con las del proceso "
            f"de selección.\nFaltantes: {missing}\n"
            f"Inesperadas: {unexpected}"
        )

    # Selected features
    missing_selected = sorted(
        set(selected_features) - set(X_engineered.columns)
    )

    if missing_selected:
        raise ValueError(
            f"Features seleccionadas inexistentes: {missing_selected}"
        )

    X_selected = X_engineered[selected_features].copy()

    return {
        "original": X_original,
        "engineered": X_engineered,
        "selected": X_selected,
    }


def log_cv_results(results):
    """Log CV metrics to the active MLflow run."""

    fold_results = results["fold_results"]
    metric_summary = results["metric_summary"]

    # Aggregate metrics
    roc_auc = metric_summary.loc["ROC-AUC"]
    average_precision = metric_summary.loc["Average Precision"]

    mlflow.log_metrics({
        "train_roc_auc_mean": float(roc_auc["train_mean"]),
        "train_roc_auc_std": float(roc_auc["train_std"]),
        "validation_roc_auc_mean": float(roc_auc["validation_mean"]),
        "validation_roc_auc_std": float(roc_auc["validation_std"]),
        "train_average_precision_mean": float(
            average_precision["train_mean"]
        ),
        "train_average_precision_std": float(
            average_precision["train_std"]
        ),
        "validation_average_precision_mean": float(
            average_precision["validation_mean"]
        ),
        "validation_average_precision_std": float(
            average_precision["validation_std"]
        ),
    })

    # Individual fold metrics
    for _, row in fold_results.iterrows():

        fold = int(row["fold"])

        mlflow.log_metrics({
            f"fold_{fold}_train_roc_auc": float(row["train_roc_auc"]),
            f"fold_{fold}_validation_roc_auc": float(
                row["validation_roc_auc"]
            ),
            f"fold_{fold}_train_average_precision": float(
                row["train_average_precision"]
            ),
            f"fold_{fold}_validation_average_precision": float(
                row["validation_average_precision"]
            ),
        })


def run_single_experiment(
    model_name,
    feature_set_name,
    X,
    y,
    ids,
    cv_splits,
    model_config,
    validation_config,
    output_dir,
):
    """Run one model-feature-set combination."""

    run_name = f"{model_name}_{feature_set_name}"

    print(f"\n{'=' * 70}")
    print(f"Experiment: {run_name}")
    print(f"Observations: {len(X):,}")
    print(f"Features: {X.shape[1]}")
    print(f"{'=' * 70}")

    preprocessor = DynamicPreprocessor(
        scale_numeric=model_config["scale_numeric"]
    )

    model = build_model(
        model_name=model_name,
        preprocessor=preprocessor,
        params=model_config["params"],
    )

    with mlflow.start_run(
        run_name=run_name,
        nested=True,
    ):

        # Log experiment parameters
        mlflow.log_params({
            "model_name": model_name,
            "feature_set": feature_set_name,
            "n_features": X.shape[1],
            "n_samples": len(X),
            "n_folds": len(cv_splits),
            "scale_numeric": model_config["scale_numeric"],
            "validation_n_jobs": validation_config["n_jobs"],
        })

        mlflow.log_params({
            f"model_{key}": value
            for key, value in model_config["params"].items()
        })

        # Cross-validation
        results = run_cross_validation(
            model=model,
            X=X,
            y=y,
            ids=ids,
            cv=cv_splits,
            scoring=get_scoring_metrics(),
            n_jobs=validation_config["n_jobs"],
        )

        log_cv_results(results)

        # Save experiment artifacts
        experiment_dir = output_dir / run_name
        experiment_dir.mkdir(parents=True, exist_ok=True)

        fold_results_path = experiment_dir / "fold_results.csv"
        oof_path = experiment_dir / "oof_predictions.csv"
        summary_path = experiment_dir / "metric_summary.csv"

        results["fold_results"].to_csv(
            fold_results_path,
            index=False,
        )

        results["oof_predictions"].to_csv(
            oof_path,
            index=False,
        )

        results["metric_summary"].to_csv(
            summary_path,
        )

        mlflow.log_artifact(str(fold_results_path))
        mlflow.log_artifact(str(oof_path))
        mlflow.log_artifact(str(summary_path))

        # Build a compact result for the global comparison
        metric_summary = results["metric_summary"]

        roc_auc = metric_summary.loc["ROC-AUC"]
        average_precision = metric_summary.loc["Average Precision"]

        comparison_result = {
            "model": model_name,
            "feature_set": feature_set_name,
            "n_features": X.shape[1],
            "roc_auc_mean": roc_auc["validation_mean"],
            "roc_auc_std": roc_auc["validation_std"],
            "average_precision_mean": average_precision[
                "validation_mean"
            ],
            "average_precision_std": average_precision[
                "validation_std"
            ],
            "train_roc_auc_mean": roc_auc["train_mean"],
            "train_average_precision_mean": average_precision[
                "train_mean"
            ],
        }

        print(
            f"\nValidation ROC-AUC: "
            f"{roc_auc['validation_mean']:.6f} "
            f"+/- {roc_auc['validation_std']:.6f}"
        )

        print(
            f"Validation AP: "
            f"{average_precision['validation_mean']:.6f} "
            f"+/- {average_precision['validation_std']:.6f}"
        )

    return comparison_result


def main(config_path):

    config_path = Path(config_path).resolve()
    config = load_configuration(config_path)

    experiment_config = config["experiment"]

    # Configure MLflow
    mlflow.set_tracking_uri(
        f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    )

    mlflow.set_experiment(experiment_config["name"])

    # Load data
    print("Loading training data...")

    train_path = PROJECT_ROOT / config["data"]["train_path"]
    train_df = pd.read_csv(train_path)

    target = config["data"]["target"]
    id_column = config["data"]["id_column"]

    ids = train_df[id_column]
    y = train_df[target]

    X = train_df.drop(columns=[target, id_column])

    # Load Development / Holdout split
    print("\nLoading Development / Holdout split...")

    development_indices, holdout_indices = (
        load_development_holdout_split(
            path=PROJECT_ROOT / config["split"]["path"],
            ids=ids,
        )
    )

    X_development = X.iloc[development_indices].copy()
    y_development = y.iloc[development_indices].copy()
    development_ids = ids.iloc[development_indices].copy()

    print(f"Development observations: {len(X_development):,}")
    print(f"Holdout observations: {len(holdout_indices):,}")
    print(f"Development fraud prevalence: {y_development.mean():.4%}")

    # Load Development CV splits
    print("\nLoading Development CV splits...")

    cv_splits = load_cv_splits(
        path=PROJECT_ROOT / config["split"]["cv_path"],
        ids=development_ids,
    )

    print(f"CV folds: {len(cv_splits)}")

    # Prepare feature sets
    print("\nPreparing feature sets...")

    feature_sets = prepare_feature_sets(
        X_development=X_development,
        selected_features_path=(
            PROJECT_ROOT
            / config["features"]["selected_features_path"]
        ),
    )

    for name, feature_data in feature_sets.items():
        print(f"{name}: {feature_data.shape[1]} features")

    # Prepare output directory
    output_dir = (
        PROJECT_ROOT
        / "reports"
        / "modeling"
        / "benchmark"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_results = []

    # Parent run
    with mlflow.start_run(
        run_name=experiment_config["run_name"]
    ):

        mlflow.log_params({
            "n_development_samples": len(X_development),
            "n_holdout_samples": len(holdout_indices),
            "n_folds": len(cv_splits),
            "n_models": len(config["models"]),
            "n_feature_sets": len(feature_sets),
            "random_state": 42,
        })

        mlflow.log_artifact(str(config_path))

        # Run all combinations
        for model_name, model_config in config["models"].items():

            for feature_set_name, X_features in feature_sets.items():

                result = run_single_experiment(
                    model_name=model_name,
                    feature_set_name=feature_set_name,
                    X=X_features,
                    y=y_development,
                    ids=development_ids,
                    cv_splits=cv_splits,
                    model_config=model_config,
                    validation_config=config["validation"],
                    output_dir=output_dir,
                )

                comparison_results.append(result)

        # Save global comparison
        comparison_df = pd.DataFrame(comparison_results)

        comparison_df = comparison_df.sort_values(
            by="roc_auc_mean",
            ascending=False,
        ).reset_index(drop=True)

        comparison_path = output_dir / "benchmark_comparison.csv"

        comparison_df.to_csv(
            comparison_path,
            index=False,
        )

        mlflow.log_artifact(str(comparison_path))

        print("\n" + "=" * 80)
        print("BENCHMARK RESULTS")
        print("=" * 80)

        print(
            comparison_df.to_string(
                index=False,
                float_format=lambda value: f"{value:.6f}",
            )
        )

        print(f"\nComparison saved to: {comparison_path}")

    print("\nBenchmark completed successfully.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Benchmark classification models and feature sets."
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to the benchmark YAML configuration.",
    )

    args = parser.parse_args()

    main(args.config)