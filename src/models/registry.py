from src.models.baseline import build_logistic_regression
from src.models.boosting import build_xgboost, build_lightgbm


MODEL_REGISTRY = {
    "logistic_regression": build_logistic_regression,
    "xgboost": build_xgboost,
    "lightgbm": build_lightgbm,
}


def build_model(model_name, preprocessor, params):
    """
    Builds a model using the registered model factory.
    """

    if model_name not in MODEL_REGISTRY:
        available_models = list(MODEL_REGISTRY.keys())

        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: {available_models}"
        )

    model_builder = MODEL_REGISTRY[model_name]

    return model_builder(
        preprocessor=preprocessor,
        **params,
    )
