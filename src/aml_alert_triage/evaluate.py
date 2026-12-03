"""Ranking metrics for alert triage.

A fraud/AML model is not judged on accuracy. At a 0.1% base rate, calling
everyone clean is 99.9% accurate and worthless. What the unit needs to know is:
*if we work the top N alerts this week, how many are real?*
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, roc_auc_score

DEFAULT_CAPACITIES: tuple[int, ...] = (100, 500, 1_000, 2_000, 5_000)


def rank_scores(y: NDArray[np.int8], scores: NDArray[np.float64]) -> NDArray[np.int64]:
    """Indices ordered by descending score, ties broken by index for stability."""
    return np.argsort(-np.asarray(scores, dtype=float), kind="stable")


def precision_at_k(y: NDArray[np.int8], scores: NDArray[np.float64], k: int) -> float:
    """Share of the top-k ranked accounts that are genuinely flagged."""
    if k <= 0:
        raise ValueError("k must be positive")
    k = min(k, len(y))
    top = rank_scores(y, scores)[:k]
    return float(np.mean(y[top]))


def recall_at_k(y: NDArray[np.int8], scores: NDArray[np.float64], k: int) -> float:
    """Share of all positives captured in the top-k."""
    total = int(np.sum(y))
    if total == 0:
        return 0.0
    k = min(k, len(y))
    top = rank_scores(y, scores)[:k]
    return float(np.sum(y[top]) / total)


def alerts_for_recall(
    y: NDArray[np.int8], scores: NDArray[np.float64], target: float = 0.5
) -> int | None:
    """How many alerts must be worked to catch ``target`` share of positives.

    This is the number that decides headcount, so it belongs in the report
    next to AUC.
    """
    if not 0.0 < target <= 1.0:
        raise ValueError("target must be in (0, 1]")
    total = int(np.sum(y))
    if total == 0:
        return None
    order = rank_scores(y, scores)
    cumulative = np.cumsum(np.asarray(y)[order])
    hit = np.flatnonzero(cumulative >= target * total)
    return int(hit[0] + 1) if len(hit) else None


@dataclass(frozen=True)
class RankingMetrics:
    auc: float
    pr_auc: float
    base_rate: float
    precision: dict[int, float]
    recall: dict[int, float]
    lift: dict[int, float]
    alerts_for_half_recall: int | None

    def as_dict(self) -> dict[str, object]:
        return {
            "auc": self.auc,
            "pr_auc": self.pr_auc,
            "base_rate": self.base_rate,
            "precision_at": self.precision,
            "recall_at": self.recall,
            "lift_at": self.lift,
            "alerts_for_half_recall": self.alerts_for_half_recall,
        }


def evaluate_ranking(
    y: NDArray[np.int8],
    scores: NDArray[np.float64],
    capacities: tuple[int, ...] = DEFAULT_CAPACITIES,
) -> RankingMetrics:
    base_rate = float(np.mean(y))
    return RankingMetrics(
        auc=float(roc_auc_score(y, scores)) if len(np.unique(y)) > 1 else float("nan"),
        pr_auc=float(average_precision_score(y, scores)) if np.any(y) else float("nan"),
        base_rate=base_rate,
        precision={k: precision_at_k(y, scores, k) for k in capacities},
        recall={k: recall_at_k(y, scores, k) for k in capacities},
        # Lift = how much better than picking alerts at random.
        lift={
            k: (precision_at_k(y, scores, k) / base_rate) if base_rate else float("nan")
            for k in capacities
        },
        alerts_for_half_recall=alerts_for_recall(y, scores, 0.5),
    )


def capacity_table(metrics: RankingMetrics) -> pd.DataFrame:
    rows = [
        {
            "alerts_worked": k,
            "precision": metrics.precision[k],
            "recall": metrics.recall[k],
            "lift": metrics.lift[k],
        }
        for k in metrics.precision
    ]
    return pd.DataFrame(rows)
