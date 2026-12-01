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
from src.features.sequential_selection import greedy_backward_selection

from src.models.registry import build_model
from src.models.validation import (
    load_development_holdout_split,
    load_cv_splits,
)


def main(config_path):

    # 1. Load configuration
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    experiment_config = config["experiment"]

    print(f"Experiment: {experiment_config['name']}")

    # 2. Configure MLflow
    mlflow.set_tracking_uri(
        f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    )

    mlflow.set_experiment(experiment_config["name"])

    # 3. Load training data
    train_path = PROJECT_ROOT / config["data"]["train_path"]
    train_df = pd.read_csv(train_path)

    target = config["data"]["target"]
    id_column = config["data"]["id_column"]

    ids = train_df[id_column]
    y = train_df[target]

    X = train_df.drop(columns=[target, id_column])

    # 4. Load Development / Holdout split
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

    print(
        f"Development fraud prevalence: "
        f"{y_development.mean():.4%}"
    )

    # 5. Load Development CV splits
    print("\nLoading Development CV splits...")

    cv_splits = load_cv_splits(
        path=PROJECT_ROOT / config["split"]["cv_path"],
        ids=development_ids,
    )

    print(f"CV folds: {len(cv_splits)}")

    # 6. Apply feature engineering
    if config["features"]["feature_engineering"]:

        print("\nApplying feature engineering...")

        feature_engineer = CreditCardFeatureEngineer()

        X_development = feature_engineer.fit_transform(
            X_development
        )

    print(f"Available features: {X_development.shape[1]}")

    initial_features = X_development.columns.tolist()

    # 7. Build model
    model = build_model(
        model_name=config["model"]["name"],
        preprocessor=DynamicPreprocessor(),
        params=config["model"]["params"],
    )

    # 8. Run backward selection
    print("\nStarting backward feature selection...")

    with mlflow.start_run(
        run_name=experiment_config["run_name"]
    ):

        # Log configuration
        mlflow.log_params({
            "model_name": config["model"]["name"],
            "initial_features": len(initial_features),
            "feature_engineering": config["features"][
                "feature_engineering"
            ],
            "tolerance": config["selection"]["tolerance"],
            "n_splits": len(cv_splits),
            "n_development_samples": len(X_development),
            "n_holdout_samples": len(holdout_indices),
            "random_state": 42,
        })

        mlflow.log_params({
            f"model_{key}": value
            for key, value in config["model"]["params"].items()
        })

        results = greedy_backward_selection(
            model=model,
            X=X_development,
            y=y_development,
            initial_features=initial_features,
            cv=cv_splits,
            tolerance=config["selection"]["tolerance"],
            n_jobs=config["validation"]["n_jobs"],
        )

        # 9. Extract results
        selected_features = results["selected_features"]
        history = results["history"]

        accepted_history = history[
            history["accepted"]
        ]

        final_result = accepted_history.iloc[-1]

        print("\nSelection completed.")

        print(f"Initial features: {len(initial_features)}")
        print(f"Selected features: {len(selected_features)}")

        print("\nSelected feature names:")
        for feature in selected_features:
            print(f"- {feature}")

        print("\nFinal CV metrics:")
        print(
            f"ROC-AUC: "
            f"{final_result['roc_auc_mean']:.6f} "
            f"+/- {final_result['roc_auc_std']:.6f}"
        )

        print(
            f"Average Precision: "
            f"{final_result['average_precision_mean']:.6f} "
            f"+/- {final_result['average_precision_std']:.6f}"
        )

        # 10. Save results
        run_name = experiment_config["run_name"]

        output_dir = (
            PROJECT_ROOT
            / "reports"
            / "modeling"
            / run_name
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        history_path = output_dir / f"{run_name}_history.csv"

        history.to_csv(history_path, index=False)

        features_path = output_dir / f"{run_name}_selected_features.json"

        with open(features_path, "w") as file:
            json.dump(
                {
                    "initial_features": initial_features,
                    "selected_features": selected_features,
                },
                file,
                indent=4,
            )

        summary = {
            "initial_feature_count": len(initial_features),
            "selected_feature_count": len(selected_features),
            "selected_features": selected_features,
            "best_roc_auc": float(results["best_roc_auc"]),
            "final_roc_auc_mean": float(
                final_result["roc_auc_mean"]
            ),
            "final_roc_auc_std": float(
                final_result["roc_auc_std"]
            ),
            "final_average_precision_mean": float(
                final_result["average_precision_mean"]
            ),
            "final_average_precision_std": float(
                final_result["average_precision_std"]
            ),
            "tolerance": config["selection"]["tolerance"],
        }

        summary_path = output_dir / f"{run_name}_summary.json"

        with open(summary_path, "w") as file:
            json.dump(summary, file, indent=4)

        # 11. Log MLflow metrics and artifacts
        mlflow.log_metrics({
            "best_roc_auc": float(results["best_roc_auc"]),
            "final_roc_auc_mean": float(
                final_result["roc_auc_mean"]
            ),
            "final_roc_auc_std": float(
                final_result["roc_auc_std"]
            ),
            "final_average_precision_mean": float(
                final_result["average_precision_mean"]
            ),
            "final_average_precision_std": float(
                final_result["average_precision_std"]
            ),
            "selected_feature_count": len(selected_features),
            "evaluated_candidates": len(history) - 1,
        })

        mlflow.log_artifact(str(config_path))
        mlflow.log_artifact(str(history_path))
        mlflow.log_artifact(str(features_path))
        mlflow.log_artifact(str(summary_path))

        print(f"\nResults saved in: {output_dir}")
        print("MLflow artifacts logged successfully.")

    print("\nFeature selection completed successfully.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run greedy backward feature selection."
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to the experiment YAML configuration.",
    )

    args = parser.parse_args()

    main(args.config)