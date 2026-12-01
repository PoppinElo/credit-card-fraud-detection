import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


class CreditCardFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Genera variables adicionales para la predicción de fraude.

    Conserva todas las variables originales.
    """

    def fit(self, X, y=None):

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X debe ser un pandas DataFrame.")

        required_columns = [
            "amount_usd",
            "velocity_score",
            "txn_count_last_24h",
            "hours_since_last_txn",
            "cvv_retry_count",
            "is_foreign_transaction",
            "ip_country_mismatch",
            "used_vpn",
        ]

        missing = sorted(set(required_columns) - set(X.columns))

        if missing:
            raise ValueError(
                f"Faltan columnas necesarias: {missing}"
            )

        self.feature_names_in_ = X.columns.to_numpy(dtype=object)

        return self

    def transform(self, X):

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X debe ser un pandas DataFrame.")

        X_transformed = X.copy()

        # 1. Amount transformation
        X_transformed["amount_usd_log1p"] = np.log1p(
            X_transformed["amount_usd"]
        )

        # 2. Velocity indicator
        X_transformed["velocity_is_zero"] = (
            X_transformed["velocity_score"] == 0
        )

        # 3. Transaction count categories
        X_transformed["txn_count_category"] = (
            X_transformed["txn_count_last_24h"]
            .clip(upper=7)
            .astype(str)
        )

        # 4. Time since last transaction categories
        X_transformed["hours_since_last_txn_category"] = pd.cut(
            X_transformed["hours_since_last_txn"],
            bins=[-np.inf, 0.85, 1.5, 2.5, 4.75, np.inf],
            labels=[
                "0_0.85",
                "0.85_1.5",
                "1.5_2.5",
                "2.5_4.75",
                "above_4.75",
            ],
            right=True,
        ).astype(str)

        # 5. CVV retry categories
        X_transformed["cvv_retry_category"] = (
            X_transformed["cvv_retry_count"]
            .clip(upper=2)
            .astype(str)
        )

        # 6. Foreign transaction and IP mismatch
        X_transformed["foreign_and_ip_mismatch"] = (
            X_transformed["is_foreign_transaction"].astype(bool)
            & X_transformed["ip_country_mismatch"].astype(bool)
        )

        # 7. VPN and IP mismatch
        X_transformed["vpn_and_ip_mismatch"] = (
            X_transformed["used_vpn"].astype(bool)
            & X_transformed["ip_country_mismatch"].astype(bool)
        )

        return X_transformed