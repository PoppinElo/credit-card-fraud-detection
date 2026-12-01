import argparse
import sys
from pathlib import Path
import json

import pandas as pd
import yaml
import mlflow


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


# Project modules
from src.features.preprocessing import DynamicPreprocessor
from src.features.selection import select_features
from src.models.registry import build_model
from src.models.validation import (
    build_cross_validation,
    build_cv_splits,
    save_cv_splits,
    load_cv_splits,
    get_scoring_metrics,
)
from src.models.train import run_cross_validation
from src.visualization.evaluation_plots import (
    calculate_threshold_metrics,
    summarize_threshold_metrics,
    plot_threshold_metrics,
    calculate_fixed_risk_bins,
    plot_fixed_risk_bins,
    calculate_quantile_risk_bins,
    plot_quantile_risk_bins,
)


def main(config_path):

    # 1. Load experiment configuration
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    print(f"Experiment: {config['experiment']['name']}")

    # 2. Configure MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(config["experiment"]["name"])

    # 3. Start MLflow run
    with mlflow.start_run(
        run_name=config["experiment"]["run_name"]
    ):

        # Log experiment parameters
        mlflow.log_param("model_name", config["model"]["name"])

        mlflow.log_params({
            f"model_{key}": value
            for key, value in config["model"]["params"].items()
        })

        mlflow.log_params({
            f"validation_{key}": value
            for key, value in config["validation"].items()
        })

        # 4. Load training data
        train_path = PROJECT_ROOT / config["data"]["train_path"]
        train_df = pd.read_csv(train_path)

        target = config["data"]["target"]
        id_column = config["data"]["id_column"]

        ids = train_df[id_column]

        X = train_df.drop(columns=[target, id_column])
        y = train_df[target]

        # Feature selection
        features_config = config.get("features", {})

        feature_names = features_config.get("columns")
        feature_set_name = features_config.get("name", "all_features")

        raw_feature_names = X.columns.tolist()

        X = select_features(X, feature_names)

        print(f"Feature set: {feature_set_name}")
        print(f"Selected features: {X.shape[1]}")

        print(f"Dataset shape: {X.shape}")
        print(f"Fraud prevalence: {y.mean():.4%}")

        # Log dataset information
        mlflow.log_params({
            "n_samples": X.shape[0],
            "n_features": X.shape[1],
            "fraud_prevalence": round(y.mean(), 6),
        })

        # 5. Build preprocessing pipeline
        preprocessor = DynamicPreprocessor()

        # 6. Build model
        model_name = config["model"]["name"]

        model = build_model(
            model_name=model_name,
            preprocessor=preprocessor,
            params=config["model"]["params"],
        )

        # 7. Configure cross-validation
        validation_config = config["validation"]

        splits_path = PROJECT_ROOT / "data" / "splits" / (
            f"stratified_{validation_config['n_splits']}"
            f"fold_seed{validation_config['random_state']}.npz"
        )

        if splits_path.exists():

            print("\nLoading existing cross-validation splits...")

            cv_splits = load_cv_splits(
                path=splits_path,
                ids=ids,
            )

        else:

            print("\nGenerating cross-validation splits...")

            cv = build_cross_validation(
                n_splits=validation_config["n_splits"],
                shuffle=validation_config["shuffle"],
                random_state=validation_config["random_state"],
            )

            cv_splits = build_cv_splits(
                X=X,
                y=y,
                cv=cv,
                ids=ids,
            )

            save_cv_splits(
                splits=cv_splits,
                path=splits_path,
                n_samples=len(X),
            )

            print(f"Splits saved in: {splits_path}")

        scoring = get_scoring_metrics()

        # 8. Train and evaluate model
        print("\nRunning cross-validation...")

        results = run_cross_validation(
            model=model,
            X=X,
            y=y,
            ids=ids,
            cv=cv_splits,
            scoring=scoring,
            n_jobs=validation_config["n_jobs"],
        )

        # Extract transformed feature names from a fitted model
        fitted_model = results["cv_results"]["estimator"][0]

        fitted_preprocessor = fitted_model.named_steps["preprocessor"]

        transformed_feature_names = (
            fitted_preprocessor.get_feature_names_out().tolist()
        )

        print(f"Transformed features: {len(transformed_feature_names)}")

        # Log metrics by fold
        for _, row in results["fold_results"].iterrows():

            mlflow.log_metrics({
                "train_roc_auc": row["train_roc_auc"],
                "validation_roc_auc": row["validation_roc_auc"],
                "train_average_precision": row["train_average_precision"],
                "validation_average_precision": row["validation_average_precision"],
            }, step=int(row["fold"]))

        # Log aggregated metrics
        summary = results["metric_summary"]

        for metric_name, row in summary.iterrows():

            # metric_prefix = metric_name.lower().replace(" ", "_")
            metric_prefix = metric_name.lower().replace("-", "_").replace(" ", "_")

            mlflow.log_metrics({
                f"train_{metric_prefix}_mean": row["train_mean"],
                f"train_{metric_prefix}_std": row["train_std"],
                f"validation_{metric_prefix}_mean": row["validation_mean"],
                f"validation_{metric_prefix}_std": row["validation_std"],
            })

        # 9. Display results
        print("\nResults by fold:")
        print(results["fold_results"].to_string(index=False))

        print("\nMetric summary:")
        print(results["metric_summary"].to_string())

        # 10. Save results
        run_name = config["experiment"]["run_name"]

        output_dir = PROJECT_ROOT / "reports" / "modeling" / run_name
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save feature information
        feature_information = {
            "raw_inputs": raw_feature_names,
            "selected_features": X.columns.tolist(),
            "transformed_features": transformed_feature_names,
        }

        features_path = output_dir / f"{run_name}_features.json"

        with open(features_path, "w") as file:
            json.dump(feature_information, file, indent=4)

        # 11. Save out-of-fold predictions
        oof_path = output_dir / f"{run_name}_oof_predictions.csv"

        results["oof_predictions"].to_csv(
            oof_path,
            index=False,
        )

        # 12. Generate evaluation visualizations
        print("\nGenerating evaluation visualizations...")

        plots_dir = output_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        oof_predictions = results["oof_predictions"]

        # 12.1 Precision and Recall vs Threshold
        threshold_results = calculate_threshold_metrics(
            oof_predictions
        )

        threshold_summary = summarize_threshold_metrics(
            threshold_results
        )

        threshold_summary.to_csv(
            plots_dir / "threshold_metrics_summary.csv",
            index=False,
        )

        threshold_results.to_csv(
            plots_dir / "threshold_metrics_by_fold.csv",
            index=False,
        )

        plot_threshold_metrics(
            threshold_summary,
            plots_dir / "threshold_metrics.png",
        )

        # 12.2 Fixed probability bins
        fixed_bins = calculate_fixed_risk_bins(
            oof_predictions,
            n_bins=10,
        )

        fixed_bins.to_csv(
            plots_dir / "fixed_risk_bins.csv",
            index=False,
        )

        plot_fixed_risk_bins(
            fixed_bins,
            plots_dir / "fixed_risk_bins.png",
        )

        # 12.3 Quantile risk bins
        quantile_bins = calculate_quantile_risk_bins(
            oof_predictions,
            n_bins=10,
        )

        quantile_bins.to_csv(
            plots_dir / "quantile_risk_bins.csv",
            index=False,
        )

        plot_quantile_risk_bins(
            quantile_bins,
            plots_dir / "quantile_risk_bins.png",
        )

        print("\nEvaluation visualizations generated successfully.")

        # 13. Save results
        print("\nSaving results...")

        results["fold_results"].to_csv(
            output_dir / f"{run_name}_folds.csv",
            index=False,
        )

        results["metric_summary"].to_csv(
            output_dir / f"{run_name}_summary.csv",
        )

        print(f"\nResults saved in: {output_dir}")
        print("Experiment completed successfully.")

        # 14. Log experiment artifacts
        print("\nLogging experiment artifacts...")

        mlflow.log_artifact(str(config_path))
        mlflow.log_artifact(
            str(output_dir / f"{run_name}_folds.csv")
        )
        mlflow.log_artifact(
            str(output_dir / f"{run_name}_summary.csv")
        )
        mlflow.log_artifact(str(oof_path))

        mlflow.log_param("feature_set", feature_set_name)
        mlflow.log_param(
            "selected_feature_names",
            ",".join(X.columns.tolist()),
        )
        mlflow.log_artifact(str(features_path))

        # 14.1 Log visualization artifacts
        mlflow.log_artifacts(
            str(plots_dir),
            artifact_path="evaluation",
        )

        print("\nExperiment artifacts logged successfully.")
        print("Experiment completed successfully.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train a credit card fraud detection model."
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to the experiment YAML configuration.",
    )

    args = parser.parse_args()

    main(args.config)