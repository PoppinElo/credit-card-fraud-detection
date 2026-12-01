from sklearn.model_selection import StratifiedKFold, train_test_split
from pathlib import Path
import numpy as np
import pandas as pd


def build_cross_validation(
    n_splits=5,
    shuffle=True,
    random_state=42,
):
    """
    Construye una estrategia de validación cruzada estratificada.

    Parameters
    ----------
    n_splits : int, default=5
        Número de folds.

    shuffle : bool, default=True
        Si se deben barajar las observaciones antes de dividirlas.

    random_state : int, default=42
        Semilla aleatoria.

    Returns
    -------
    StratifiedKFold
        Estrategia de validación cruzada.
    """

    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state,
    )

def build_development_holdout_split(
    y,
    ids,
    test_size=0.20,
    random_state=42,
):
    """
    Divide los datos en Development y Holdout,
    preservando la proporción de clases.
    """

    if len(y) != len(ids):
        raise ValueError("y e ids deben tener la misma longitud.")

    if pd.Series(ids).duplicated().any():
        raise ValueError("Los IDs contienen duplicados.")

    development_ids, holdout_ids = train_test_split(
        np.asarray(ids),
        test_size=test_size,
        random_state=random_state,
        stratify=np.asarray(y),
    )

    return development_ids, holdout_ids


def save_development_holdout_split(
    development_ids,
    holdout_ids,
    path,
):
    """
    Guarda los IDs de Development y Holdout.
    """

    development_ids = np.asarray(development_ids)
    holdout_ids = np.asarray(holdout_ids)

    if len(np.unique(development_ids)) != len(development_ids):
        raise ValueError("Development contiene IDs duplicados.")

    if len(np.unique(holdout_ids)) != len(holdout_ids):
        raise ValueError("Holdout contiene IDs duplicados.")

    if set(development_ids) & set(holdout_ids):
        raise ValueError("Development y Holdout tienen IDs compartidos.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        path,
        development_ids=development_ids,
        holdout_ids=holdout_ids,
    )


def load_development_holdout_split(path, ids):
    """
    Carga y valida los IDs de Development y Holdout.

    Devuelve los índices correspondientes al orden actual de ids.
    """

    ids = np.asarray(ids)

    if len(np.unique(ids)) != len(ids):
        raise ValueError("El dataset contiene IDs duplicados.")

    with np.load(path) as data:
        development_ids = data["development_ids"]
        holdout_ids = data["holdout_ids"]

    development_set = set(development_ids)
    holdout_set = set(holdout_ids)
    current_set = set(ids)

    if len(development_set) != len(development_ids):
        raise ValueError("Development contiene IDs duplicados.")

    if len(holdout_set) != len(holdout_ids):
        raise ValueError("Holdout contiene IDs duplicados.")

    if development_set & holdout_set:
        raise ValueError("Development y Holdout tienen solapamientos.")

    if development_set | holdout_set != current_set:
        raise ValueError(
            "Los IDs guardados no corresponden al dataset actual."
        )

    id_to_position = {
        transaction_id: position
        for position, transaction_id in enumerate(ids)
    }

    development_indices = np.array([
        id_to_position[transaction_id]
        for transaction_id in development_ids
    ])

    holdout_indices = np.array([
        id_to_position[transaction_id]
        for transaction_id in holdout_ids
    ])

    return development_indices, holdout_indices


def build_cv_splits(X, y, cv, ids):
    splits = []

    for train_indices, validation_indices in cv.split(X, y):
        train_ids = ids.iloc[train_indices].to_numpy()
        validation_ids = ids.iloc[validation_indices].to_numpy()

        splits.append((train_ids, validation_ids))

    return splits


def save_cv_splits(splits, path, n_samples):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    arrays = {
        "n_samples": np.array(n_samples),
        "n_splits": np.array(len(splits)),
    }

    for i, (train_ids, validation_ids) in enumerate(splits):
        arrays[f"train_ids_{i}"] = train_ids
        arrays[f"validation_ids_{i}"] = validation_ids

    np.savez_compressed(path, **arrays)


def load_cv_splits(path, ids):
    with np.load(path) as data:

        saved_n_samples = int(data["n_samples"])
        n_splits = int(data["n_splits"])

        if saved_n_samples != len(ids):
            raise ValueError(
                f"El número de observaciones no coincide. "
                f"Guardado: {saved_n_samples}, actual: {len(ids)}"
            )

        id_to_position = {
            transaction_id: position
            for position, transaction_id in enumerate(ids)
        }

        current_ids = set(id_to_position)

        if len(current_ids) != len(ids):
            raise ValueError("El dataset contiene IDs duplicados.")

        splits = []
        validation_counts = {}

        for i in range(n_splits):

            train_ids = data[f"train_ids_{i}"]
            validation_ids = data[f"validation_ids_{i}"]

            train_set = set(train_ids)
            validation_set = set(validation_ids)

            # Check for unknown IDs
            if not train_set.issubset(current_ids):
                raise ValueError(f"IDs de entrenamiento desconocidos en fold {i + 1}.")

            if not validation_set.issubset(current_ids):
                raise ValueError(f"IDs de validación desconocidos en fold {i + 1}.")

            # Check for overlap
            if train_set & validation_set:
                raise ValueError(f"Hay solapamiento en fold {i + 1}.")

            # Check complete coverage within each fold
            if train_set | validation_set != current_ids:
                raise ValueError(f"Hay observaciones faltantes en fold {i + 1}.")

            # Count validation appearances
            for transaction_id in validation_ids:
                validation_counts[transaction_id] = (
                    validation_counts.get(transaction_id, 0) + 1
                )

            # Convert IDs to current row positions
            train_indices = np.array([
                id_to_position[transaction_id]
                for transaction_id in train_ids
            ])

            validation_indices = np.array([
                id_to_position[transaction_id]
                for transaction_id in validation_ids
            ])

            splits.append((train_indices, validation_indices))

        # Every observation must appear exactly once in validation
        if (
            len(validation_counts) != len(current_ids)
            or any(count != 1 for count in validation_counts.values())
        ):
            raise ValueError(
                "Cada observación debe aparecer exactamente una vez "
                "en los conjuntos de validación."
            )

    return splits

def get_scoring_metrics():
    """
    Define las métricas utilizadas para evaluar los modelos.

    Returns
    -------
    dict
        Diccionario de métricas compatible con cross_validate.
    """

    return {
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }