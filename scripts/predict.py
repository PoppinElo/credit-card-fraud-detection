import argparse
from pathlib import Path
import sys

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.preprocessing import (
    identify_feature_types,
    build_preprocessor,
)
from src.features.selection import select_features
from src.models.registry import build_model


def predict(config_path, output_path, model_name=None):
    # Load configuration
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    # Load data
    train = pd.read_csv(PROJECT_ROOT / config["data"]["train_path"])
    test = pd.read_csv(PROJECT_ROOT / config["data"]["test_path"])

    target = config["data"]["target"]
    id_column = config["data"]["id_column"]

    # Separate features and target
    X_train = train.drop(columns=[target, id_column])
    y_train = train[target]

    # Select features
    features_config = config.get("features", {})
    feature_names = features_config.get("columns")

    X_train = select_features(X_train, feature_names)
    X_test = test[X_train.columns]

    # Build model
    feature_types = identify_feature_types(X_train)
    preprocessor = build_preprocessor(feature_types)

    model_name = model_name or config["model"]["name"]

    model = build_model(
        model_name=model_name,
        preprocessor=preprocessor,
        params=config["model"]["params"],
    )

    # Train and predict
    print(f"Training {model_name}...")
    model.fit(X_train, y_train)

    predictions = model.predict_proba(X_test)[:, 1]

    # Create submission
    submission = pd.DataFrame({
        id_column: test[id_column],
        target: predictions,
    })

    # Validate and save
    assert submission[target].notna().all()
    assert submission[target].between(0, 1).all()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)

    print(f"\nSubmission saved: {output_path}")
    print(f"Rows: {len(submission)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a model and generate predictions."
    )

    parser.add_argument(
        "--model",
        default=None,
        help="Model to use. Overrides the model defined in the config.",
    )

    parser.add_argument(
        "--config",
        default="configs/experiments/logistic_regression.yaml",
        help="Path to experiment configuration.",
    )

    parser.add_argument(
        "--output",
        default="submissions/submission.csv",
        help="Path to save predictions.",
    )

    args = parser.parse_args()

    predict(
        config_path=PROJECT_ROOT / args.config,
        output_path=PROJECT_ROOT / args.output,
        model_name=args.model,
    )