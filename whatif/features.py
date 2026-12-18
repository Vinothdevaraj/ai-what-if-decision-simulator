"""Shared feature construction for the demand model."""
from __future__ import annotations

import numpy as np

WEEKS_PER_YEAR = 52.1775

# Order of coefficients in the demand model. The first N_CTRL are "controls"
# (intercept, trend, two seasonal harmonics); then the two business levers.
PARAM_NAMES = [
    "const", "trend", "sin1", "cos1", "sin2", "cos2",
    "log_price", "log_marketing",
]
N_CTRL = 6
IDX_PRICE = N_CTRL
IDX_MKT = N_CTRL + 1


def control_matrix(t) -> np.ndarray:
    """Intercept, linear trend (in years) and annual seasonality (2 harmonics)."""
    t = np.asarray(t, dtype=float)
    w = 2 * np.pi * t / WEEKS_PER_YEAR
    return np.column_stack(
        [np.ones_like(t), t / WEEKS_PER_YEAR, np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)]
    )
