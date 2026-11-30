import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml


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

    # 2. Load training data
    train_path = PROJECT_ROOT / config["data"]["train_path"]
    train_df = pd.read_csv(train_path)

    target = config["data"]["target"]
    id_column = config["data"]["id_column"]

    ids = train_df[id_column]

    X = train_df.drop(columns=[target, id_column])
    y = train_df[target]

    print(f"Dataset shape: {X.shape}")
    print(f"Fraud prevalence: {y.mean():.4%}")

    # 3. Build preprocessing pipeline
    feature_types = identify_feature_types(X)
    preprocessor = build_preprocessor(feature_types)

    # 4. Build model
    model = build_logistic_regression(
        preprocessor=preprocessor,
        **config["model"]["params"],
    )

    # 5. Configure cross-validation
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

    # 6. Train and evaluate model
    print("\nRunning cross-validation...")

    results = run_cross_validation(
        model=model,
        X=X,
        y=y,
        cv=cv_splits,
        scoring=scoring,
        n_jobs=validation_config["n_jobs"],
    )

    # 7. Display results
    print("\nResults by fold:")
    print(results["fold_results"].to_string(index=False))

    print("\nMetric summary:")
    print(results["metric_summary"].to_string())

    # 8. Save results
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