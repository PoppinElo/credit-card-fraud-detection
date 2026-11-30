from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_logistic_regression(
    preprocessor,
    C=1.0,
    max_iter=2000,
    solver="lbfgs",
    random_state=42,
):
    """
    Construye un pipeline de preprocesamiento
    y regresión logística.

    Parameters
    ----------
    preprocessor : ColumnTransformer
        Transformador de variables.

    C : float, default=1.0
        Parámetro inverso de regularización.

    max_iter : int, default=2000
        Número máximo de iteraciones.

    solver : str, default="lbfgs"
        Algoritmo de optimización.

    random_state : int, default=42
        Semilla aleatoria.

    Returns
    -------
    Pipeline
        Pipeline completo de scikit-learn.
    """

    classifier = LogisticRegression(
        C=C,
        max_iter=max_iter,
        solver=solver,
        random_state=random_state,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    return model