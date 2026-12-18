
from pathlib import Path

import numpy as np
import pandas as pd


class WalmartForecaster:
    """Weekly Walmart sales forecasting using NumPy and Pandas."""

    TARGETS = ("units", "revenue")

    def __init__(self, data):
        self.data = data.copy()
        self._validate_data()

    def _validate_data(self):
        required = {
            "week_start", "week_end", "units", "revenue", "price"
        }

        missing = required - set(self.data.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        self.data["week_start"] = pd.to_datetime(
            self.data["week_start"], errors="coerce"
        )
        self.data["week_end"] = pd.to_datetime(
            self.data["week_end"], errors="coerce"
        )

        for column in self.TARGETS + ("price",):
            self.data[column] = pd.to_numeric(
                self.data[column], errors="coerce"
            )

        if self.data[list(required)].isna().any().any():
            raise ValueError("Missing or invalid values detected.")

        numeric = self.data[["units", "revenue", "price"]].to_numpy()

        if not np.isfinite(numeric).all() or (numeric <= 0).any():
            raise ValueError("Numeric values must be finite and positive.")

        self.data = self.data[
            (self.data["week_end"] - self.data["week_start"]).dt.days == 6
        ].copy()

        self.data = self.data.sort_values("week_start").reset_index(drop=True)

        if len(self.data) < 110:
            raise ValueError("At least 110 complete weeks are required.")

        if self.data["week_start"].duplicated().any():
            raise ValueError("Duplicate weekly dates detected.")

        differences = self.data["week_start"].diff().dropna().dt.days

        if not differences.eq(7).all():
            raise ValueError("Weekly dates must be continuous.")

    @staticmethod
    def _metrics(actual, predicted):
        actual = np.asarray(actual, dtype=float)
        predicted = np.asarray(predicted, dtype=float)

        error = actual - predicted

        return {
            "MAE": float(np.mean(np.abs(error))),
            "RMSE": float(np.sqrt(np.mean(error ** 2))),
            "MAPE": float(
                np.mean(np.abs(error / actual)) * 100
            ),
        }

    @staticmethod
    def _seasonal_naive(history):
        return float(history.iloc[-52])

    @staticmethod
    def _trend_seasonal(history, horizon):
        """Forecast using a damped trend and recent seasonal pattern."""

        values = history.to_numpy(dtype=float)

        recent = values[-52:]
        previous = values[-104:-52]

        seasonal_change = recent - previous

        trend = np.mean(seasonal_change)

        # Dampen the annual trend to avoid unlimited growth.
        forecasts = []

        for step in range(1, horizon + 1):
            seasonal_value = recent[(step - 1) % 52]
            damped_trend = trend * min(step / 52, 1.0) * 0.5

            prediction = max(
                0.0,
                seasonal_value + damped_trend
            )

            forecasts.append(prediction)

        return forecasts

    def evaluate(self, test_size=26):
        if not isinstance(test_size, int) or test_size < 1:
            raise ValueError("test_size must be a positive integer.")

        if test_size > len(self.data) - 104:
            raise ValueError("Not enough history for evaluation.")

        results = {}

        for target in self.TARGETS:
            series = self.data.set_index("week_start")[target]

            split = len(series) - test_size
            history = series.iloc[:split].copy()

            actual = []
            seasonal_predictions = []
            trend_predictions = []

            for position in range(split, len(series)):
                seasonal_predictions.append(
                    self._seasonal_naive(history)
                )

                trend_predictions.append(
                    self._trend_seasonal(history, 1)[0]
                )

                actual.append(float(series.iloc[position]))

                history.loc[series.index[position]] = series.iloc[position]

            results[target] = {
                "actual": actual,
                "seasonal_naive": seasonal_predictions,
                "trend_seasonal": trend_predictions,
            }

        return results

    def forecast(self, horizon=12):
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer.")

        forecasts = {}

        for target in self.TARGETS:
            history = self.data.set_index("week_start")[target].copy()

            predictions = self._trend_seasonal(history, horizon)

            dates = [
                history.index[-1] + pd.Timedelta(days=7 * step)
                for step in range(1, horizon + 1)
            ]

            forecasts[target] = pd.DataFrame({
                "week_start": dates,
                "prediction": predictions,
            })

        return forecasts

    @classmethod
    def from_csv(cls, path):
        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path}")

        return cls(pd.read_csv(path))

    def metrics(self, actual, predicted):
        return self._metrics(actual, predicted)
