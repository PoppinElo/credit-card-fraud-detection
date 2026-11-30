from sklearn.model_selection import StratifiedKFold
from pathlib import Path
import numpy as np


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