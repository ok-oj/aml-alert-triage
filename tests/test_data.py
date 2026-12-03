"""Tests for aggregation, hashing and the temporal split."""

from __future__ import annotations

import numpy as np
import pytest

from aml_alert_triage.data import (
    FEATURES,
    DataError,
    Period,
    account_features,
    account_key,
    account_labels,
    build_dataset,
    load_transactions,
)


def test_account_key_is_stable_and_distinct():
    assert account_key("8000ABC") == account_key("8000ABC")
    assert account_key("8000ABC") != account_key("8000ABD")
    assert isinstance(account_key("8000ABC"), int)


def test_duplicate_column_headers_are_parsed_positionally(loaded):
    # The file has two "Account" columns; both must survive as separate fields.
    assert "from_account" in loaded.columns
    assert "to_account" in loaded.columns
    assert loaded["from_account"].iloc[0] != loaded["to_account"].iloc[0]


def test_day_is_derived_from_the_timestamp(loaded):
    assert loaded["day"].between(1, 18).all()
    assert loaded["day"].dtype.name == "int8"


def test_sender_features_are_exact(loaded):
    features = account_features(loaded, Period(1, 9))
    mule = features.loc[account_key("MULE1")]

    # In days 1-9 MULE1 sends three payments: 9,500 to C000, 9,999 to C001 and
    # 5,000 to itself. The 25,000 from C002 makes MULE1 a receiver, not a sender.
    assert mule["out_count"] == 3
    assert mule["out_total"] == pytest.approx(24_499.0)
    assert mule["out_max"] == pytest.approx(9_999.0)
    assert mule["under_threshold"] == 2  # 9,500 and 9,999 sit just under 10k
    assert mule["self_transfer"] == 1
    # Inbound: 25,000 from C002 plus the 5,000 it paid itself, which lands on
    # both sides of the ledger.
    assert mule["in_total"] == pytest.approx(30_000.0)


def test_cross_currency_is_counted(loaded):
    features = account_features(loaded, Period(1, 9))
    assert features.loc[account_key("C002"), "cross_currency"] == 1


def test_pure_receiver_gets_a_row(loaded):
    features = account_features(loaded, Period(10, 18))
    receiver = features.loc[account_key("RECV")]
    assert receiver["in_count"] == 3
    assert receiver["in_total"] == pytest.approx(6_000.0)
    assert receiver["out_count"] == 0.0
    assert receiver["self_transfer"] == 0.0


def test_all_features_present_and_numeric(loaded):
    features = account_features(loaded, Period(1, 9))
    assert list(features.columns) == list(FEATURES)
    assert features.notna().all().all()
    assert features.dtypes.eq("float64").all()


def test_labels_include_senders_and_receivers(loaded):
    labels = account_labels(loaded, Period(10, 18))
    assert account_key("MULE1") in labels.index
    assert account_key("C003") in labels.index  # received a laundering payment
    assert account_key("C006") not in labels.index


def test_dataset_aligns_features_and_labels(loaded):
    data = build_dataset(
        loaded,
        train_features=Period(1, 4),
        train_labels=Period(5, 9),
        test_features=Period(5, 9),
        test_labels=Period(10, 18),
    )
    assert len(data.X_train) == len(data.y_train)
    assert len(data.X_test) == len(data.y_test)
    assert data.y_test.sum() >= 2  # MULE1 and MULE2 in the label window
    assert data.base_rate_test > 0


def test_labels_are_never_inside_the_feature_window(loaded):
    """The whole point of the split: an alert is raised before the activity."""
    data = build_dataset(
        loaded, Period(1, 4), Period(5, 9), Period(5, 9), Period(10, 18)
    )
    assert data.train_features.end < data.train_labels.start
    assert data.test_features.end < data.test_labels.start


def test_account_that_only_appears_late_has_no_training_row(loaded):
    data = build_dataset(
        loaded, Period(1, 4), Period(5, 9), Period(5, 9), Period(10, 18)
    )
    # MULE2 first transacts on day 12, so it cannot be scored from history.
    assert account_key("MULE2") not in data.X_train.index


def test_labels_must_start_after_the_feature_window(loaded):
    with pytest.raises(DataError, match="after the"):
        build_dataset(
            loaded,
            train_features=Period(1, 9),
            train_labels=Period(1, 9),
            test_features=Period(5, 9),
            test_labels=Period(10, 18),
        )


def test_empty_window_is_rejected(loaded):
    with pytest.raises(DataError, match="no transactions"):
        account_features(loaded, Period(20, 25))


def test_missing_file_raises_actionable_error(tmp_path):
    with pytest.raises(DataError, match="fetch_data"):
        load_transactions(tmp_path / "absent.csv")


def test_file_without_laundering_labels_is_rejected(tmp_path):
    path = tmp_path / "clean.csv"
    path.write_text(
        "Time,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
        "Amount Paid,Payment Currency,Payment Format,Is Laundering\n"
        "2022/09/01 10:00,1,A,2,B,100,US Dollar,100,US Dollar,Wire,0\n"
    )
    with pytest.raises(DataError, match="no laundering"):
        load_transactions(path)


def test_feature_frame_is_float_typed(loaded):
    features = account_features(loaded, Period(1, 9))
    assert np.isfinite(features.to_numpy()).all()
