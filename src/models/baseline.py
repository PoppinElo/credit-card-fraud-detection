from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.engineering import CreditCardFeatureEngineer


def build_logistic_regression(
    preprocessor,
    C=1.0,
    max_iter=2000,
    solver="lbfgs",
    random_state=42,
    feature_engineering=False,
):
    """
    Construye un pipeline de preprocesamiento y regresión logística.

    Parameters
    ----------
    preprocessor : sklearn transformer
        Transformador de variables.

    feature_engineering : bool, default=False
        Indica si se deben generar variables adicionales.
    """

    classifier = LogisticRegression(
        C=C,
        max_iter=max_iter,
        solver=solver,
        random_state=random_state,
    )

    steps = []

    if feature_engineering:
        steps.append(
            ("feature_engineering", CreditCardFeatureEngineer())
        )

    steps.extend([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])

    return Pipeline(steps=steps)