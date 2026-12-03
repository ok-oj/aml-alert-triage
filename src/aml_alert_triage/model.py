"""Model: gradient boosting over log-scaled account aggregates.

Amounts and counts are heavy-tailed (a corporate account moves millions, a
personal account moves hundreds), so every feature is log1p-transformed.
Without it, tree splits waste depth separating the top 1% of amounts and the
bulk of the book is never discriminated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


def _log1p(frame: pd.DataFrame) -> pd.DataFrame:
    return np.log1p(np.clip(np.asarray(frame, dtype=float), 0.0, None))


def build_model(seed: int = 0, max_iter: int = 300) -> Pipeline:
    return Pipeline(
        [
            ("log", FunctionTransformer(_log1p, validate=False)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=max_iter,
                    learning_rate=0.06,
                    max_leaf_nodes=31,
                    min_samples_leaf=40,
                    l2_regularization=1.0,
                    random_state=seed,
                ),
            ),
        ]
    )


def score_accounts(model: Pipeline, X: pd.DataFrame) -> NDArray[np.float64]:
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
