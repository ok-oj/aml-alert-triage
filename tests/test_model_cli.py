"""Tests for the model pipeline and the CLI."""

from __future__ import annotations

import json

import numpy as np
import pytest

from aml_alert_triage import __version__, main
from aml_alert_triage.data import FEATURES, Period, build_dataset
from aml_alert_triage.model import build_model, score_accounts


@pytest.fixture(scope="module")
def dataset(loaded):
    return build_dataset(
        loaded, Period(1, 4), Period(5, 9), Period(5, 9), Period(10, 18)
    )


def test_model_scores_are_probabilities(dataset):
    model = build_model(seed=0, max_iter=30).fit(dataset.X_train, dataset.y_train)
    scores = score_accounts(model, dataset.X_test)
    assert scores.shape == (len(dataset.X_test),)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_log_transform_handles_huge_amounts(dataset):
    model = build_model(max_iter=30).fit(dataset.X_train, dataset.y_train)
    extreme = dataset.X_test.copy()
    extreme["total_flow"] = 1e12
    assert np.isfinite(score_accounts(model, extreme)).all()


def test_training_is_deterministic(dataset):
    a = build_model(seed=5, max_iter=30).fit(dataset.X_train, dataset.y_train)
    b = build_model(seed=5, max_iter=30).fit(dataset.X_train, dataset.y_train)
    assert np.allclose(
        score_accounts(a, dataset.X_test), score_accounts(b, dataset.X_test)
    )


def test_feature_set_is_used_verbatim(dataset):
    assert list(dataset.X_train.columns) == list(FEATURES)


def test_cli_json_output(transactions_csv, capsys):
    assert (
        main(
            [
                "--data",
                transactions_csv,
                "--json",
                "--iterations",
                "30",
                "--capacities",
                "2,5",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["dataset"]["train_accounts"] > 0
    assert payload["dataset"]["test_accounts"] > 0
    assert payload["dataset"]["train_features"] == "day 1-4"
    assert payload["dataset"]["test_labels"] == "day 10-18"
    assert set(payload["ranking"]["precision_at"]) == {"2", "5"}


def test_cli_table_output(transactions_csv, capsys):
    assert (
        main(["--data", transactions_csv, "--iterations", "30", "--capacities", "2"])
        == 0
    )
    out = capsys.readouterr().out
    assert "ROC AUC" in out and "alerts worked" in out


def test_cli_rejects_bad_capacities(transactions_csv):
    with pytest.raises(SystemExit):
        main(["--data", transactions_csv, "--capacities", "0,5"])


def test_cli_rejects_nonsense_capacities(transactions_csv):
    with pytest.raises(SystemExit):
        main(["--data", transactions_csv, "--capacities", "ten"])


def test_version_is_exposed():
    assert __version__ == "0.1.0"
