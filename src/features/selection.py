def select_features(X, feature_names=None):
    """
    Selects the input features used by an experiment.

    Parameters
    ----------
    X : pandas.DataFrame
        Dataset containing the available input features.

    feature_names : list of str or None, default=None
        Names of the features to select.
        If None, all available features are returned.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing only the selected features.
    """
    if feature_names is None:
        return X.copy()

    missing = set(feature_names) - set(X.columns)

    if missing:
        raise ValueError(
            f"The following features are not present in the dataset: "
            f"{sorted(missing)}"
        )

    return X[feature_names].copy()