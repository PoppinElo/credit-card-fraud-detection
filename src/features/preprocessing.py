from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def identify_feature_types(X):
    """
    Identifica las variables numéricas, categóricas y booleanas.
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


class DynamicPreprocessor(BaseEstimator, TransformerMixin):
    """
    Identifica tipos de variables y ajusta el preprocesador
    durante el fit de cada fold.

    Parameters
    ----------
    scale_numeric : bool, default=True
        Indica si se deben escalar las variables numéricas.
    """

    def __init__(self, scale_numeric=True):
        self.scale_numeric = scale_numeric

    def fit(self, X, y=None):

        feature_types = identify_feature_types(X)

        transformers = []

        numeric_cols = feature_types["numeric"]
        categorical_cols = feature_types["categorical"]
        bool_cols = feature_types["boolean"]

        if numeric_cols:

            numeric_transformer = (
                StandardScaler()
                if self.scale_numeric
                else "passthrough"
            )

            transformers.append(
                ("numeric", numeric_transformer, numeric_cols)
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

        self.preprocessor_ = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )

        self.preprocessor_.fit(X, y)

        self.feature_names_in_ = X.columns.to_numpy(dtype=object)

        return self

    def transform(self, X):

        return self.preprocessor_.transform(X)

    def get_feature_names_out(self, input_features=None):

        return self.preprocessor_.get_feature_names_out(
            input_features
        )