"""Tests for precision@k, recall@k and the capacity framing."""

from __future__ import annotations

import numpy as np
import pytest

from aml_alert_triage.evaluate import (
    alerts_for_recall,
    capacity_table,
    evaluate_ranking,
    precision_at_k,
    rank_scores,
    recall_at_k,
)


def test_rank_scores_orders_descending():
    scores = np.array([0.1, 0.9, 0.5])
    assert list(rank_scores(np.zeros(3, dtype=np.int8), scores)) == [1, 2, 0]


def test_precision_at_k_counts_only_the_top_k():
    y = np.array([0, 0, 1, 0, 1], dtype=np.int8)
    scores = np.array([0.1, 0.2, 0.9, 0.3, 0.8])
    # Top 3 by score: indices 2, 4, 3 -> labels 1, 1, 0.
    assert precision_at_k(y, scores, 1) == pytest.approx(1.0)
    assert precision_at_k(y, scores, 3) == pytest.approx(2 / 3)
    assert precision_at_k(y, scores, 5) == pytest.approx(2 / 5)


def test_recall_at_k_is_share_of_positives():
    y = np.array([1, 0, 1, 0], dtype=np.int8)
    scores = np.array([0.9, 0.1, 0.8, 0.2])
    assert recall_at_k(y, scores, 2) == pytest.approx(1.0)
    assert recall_at_k(y, scores, 1) == pytest.approx(0.5)


def test_k_larger_than_population_is_clamped():
    y = np.array([1, 0], dtype=np.int8)
    scores = np.array([0.9, 0.1])
    assert precision_at_k(y, scores, 99) == pytest.approx(0.5)


def test_alerts_for_half_recall():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int8)
    # Positives in rank order, so two alerts reach 50% recall.
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    assert alerts_for_recall(y, scores, 0.5) == 2


def test_alerts_for_recall_returns_none_without_positives():
    y = np.zeros(5, dtype=np.int8)
    assert alerts_for_recall(y, np.linspace(0, 1, 5), 0.5) is None


def test_invalid_inputs_are_rejected():
    y = np.zeros(3, dtype=np.int8)
    scores = np.zeros(3)
    with pytest.raises(ValueError, match="positive"):
        precision_at_k(y, scores, 0)
    with pytest.raises(ValueError, match="target"):
        alerts_for_recall(y, scores, 0.0)


def test_evaluate_ranking_reports_lift_over_base_rate(noise_labels):
    y, scores = noise_labels
    metrics = evaluate_ranking(y, scores, capacities=(100, 200))
    # 10 positives in 1,000 rows means a 1% base rate; the top 100 hold 10 of them.
    assert metrics.base_rate == pytest.approx(0.01)
    assert metrics.precision[100] == pytest.approx(0.10)
    assert metrics.lift[100] == pytest.approx(10.0)


def test_capacity_table_has_one_row_per_capacity(noise_labels):
    y, scores = noise_labels
    metrics = evaluate_ranking(y, scores, capacities=(100, 500))
    table = capacity_table(metrics)
    assert list(table["alerts_worked"]) == [100, 500]
    assert set(table.columns) == {"alerts_worked", "precision", "recall", "lift"}


def test_metrics_serialise_to_json_safe_dict(noise_labels):
    y, scores = noise_labels
    payload = evaluate_ranking(y, scores, capacities=(100,)).as_dict()
    assert set(payload) == {
        "auc",
        "pr_auc",
        "base_rate",
        "precision_at",
        "recall_at",
        "lift_at",
        "alerts_for_half_recall",
    }
    assert isinstance(payload["precision_at"], dict)
