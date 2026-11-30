from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def identify_feature_types(X):
    """
    Identifica las variables numéricas, categóricas y booleanas.

    Parameters
    ----------
    X : pandas.DataFrame
        Variables predictoras.

    Returns
    -------
    dict
        Diccionario con las columnas agrupadas por tipo.
    """

    bool_cols = X.select_dtypes(include=["bool"]).columns.tolist()

    numeric_cols = (
        X.select_dtypes(include=["number"])
        .columns
        .difference(bool_cols)
        .tolist()
    )

    categorical_cols = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    assigned_cols = set(
        numeric_cols + categorical_cols + bool_cols
    )

    unassigned = sorted(set(X.columns) - assigned_cols)

    if unassigned:
        raise ValueError(
            f"Hay columnas sin asignar: {unassigned}"
        )

    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "boolean": bool_cols,
    }


def build_preprocessor(feature_types):
    """
    Construye un ColumnTransformer según los tipos de variables.

    Parameters
    ----------
    feature_types : dict
        Diccionario generado por identify_feature_types().

    Returns
    -------
    ColumnTransformer
        Transformador de variables.
    """

    transformers = []

    numeric_cols = feature_types["numeric"]
    categorical_cols = feature_types["categorical"]
    bool_cols = feature_types["boolean"]

    if numeric_cols:
        transformers.append(
            ("numeric", StandardScaler(), numeric_cols)
        )

    if categorical_cols:
        transformers.append(
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_cols,
            )
        )

    if bool_cols:
        transformers.append(
            ("boolean", "passthrough", bool_cols)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )