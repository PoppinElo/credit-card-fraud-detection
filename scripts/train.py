import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml
import mlflow


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


# Project modules
from src.features.preprocessing import (
    identify_feature_types,
    build_preprocessor,
)
from src.models.baseline import build_logistic_regression
from src.models.validation import (
    build_cross_validation,
    build_cv_splits,
    save_cv_splits,
    load_cv_splits,
    get_scoring_metrics,
)
from src.models.train import run_cross_validation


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

        print(f"Dataset shape: {X.shape}")
        print(f"Fraud prevalence: {y.mean():.4%}")

        # Log dataset information
        mlflow.log_params({
            "n_samples": X.shape[0],
            "n_features": X.shape[1],
            "fraud_prevalence": round(y.mean(), 6),
        })

        # 5. Build preprocessing pipeline
        feature_types = identify_feature_types(X)
        preprocessor = build_preprocessor(feature_types)

        # 6. Build model
        model = build_logistic_regression(
            preprocessor=preprocessor,
            **config["model"]["params"],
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
            cv=cv_splits,
            scoring=scoring,
            n_jobs=validation_config["n_jobs"],
        )
        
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
        output_dir = PROJECT_ROOT / "reports" / "modeling"
        output_dir.mkdir(parents=True, exist_ok=True)

        run_name = config["experiment"]["run_name"]

        results["fold_results"].to_csv(
            output_dir / f"{run_name}_folds.csv",
            index=False,
        )

        results["metric_summary"].to_csv(
            output_dir / f"{run_name}_summary.csv",
        )

        print(f"\nResults saved in: {output_dir}")
        print("Experiment completed successfully.")
        
        # Log experiment artifacts
        mlflow.log_artifact(str(config_path))
        mlflow.log_artifact(
            str(output_dir / f"{run_name}_folds.csv")
        )
        mlflow.log_artifact(
            str(output_dir / f"{run_name}_summary.csv")
        )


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