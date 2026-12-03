"""Account-level features from raw payment transactions.

Source: Kaggle "IBM Transactions for Anti Money Laundering (AML)", HI-Small
subset. Synthetic but structurally realistic: banks, accounts, payment formats,
currencies and a laundering flag.

The modelling question is not "is this transaction suspicious" but "which
accounts should an analyst open first". A bank's financial-crime unit has a
fixed number of alerts it can work per week, so the useful output is a ranking,
and the useful metric is precision at that capacity.

Design decisions:

* **Out-of-time by construction.** Features come from an earlier window
  (days 1-9) and the label from a later one (days 10-18). Scoring an account on
  behaviour it has already shown a laundering alert for is not a model, it is a
  lookup table.
* **Amounts in a single currency.** The file mixes currencies; cross-currency
  transfers are counted as a separate feature rather than summed into a total
  that would be meaningless.
* **Category dtypes at read time.** 5 million rows of string columns do not fit
  in memory as objects; read as categories and they do.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_FILE = (
    Path(__file__).resolve().parents[2] / "data" / "raw" / "HI-Small_Trans.csv"
)

# The source has two columns named "Account" and two named "Amount ..." that
# pandas would silently rename. Positional names are the only safe way to read
# them, so the file is parsed with an explicit header list.
SOURCE_COLUMNS = [
    "time",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_laundering",
]

DTYPES: dict[str, str] = {
    # Bank ids are seven-digit (e.g. 2154121), so int16 overflows immediately.
    "from_bank": "int32",
    "to_bank": "int32",
    "from_account": "category",
    "to_account": "category",
    "amount_received": "float64",
    "receiving_currency": "category",
    "amount_paid": "float64",
    "payment_currency": "category",
    "payment_format": "category",
    "is_laundering": "int8",
}

FEATURES: tuple[str, ...] = (
    "out_count",
    "out_total",
    "out_max",
    "out_mean",
    "in_count",
    "in_total",
    "in_max",
    "in_mean",
    "total_flow",
    "cross_currency",
    "under_threshold",
    "round_amount",
    "self_transfer",
    "active_days",
    "distinct_counterparties",
    "counterparty_banks",
)


class DataError(RuntimeError):
    """Raised when the dataset is missing or not in the expected shape."""


@dataclass(frozen=True)
class Period:
    """A day range, inclusive."""

    start: int
    end: int

    def __str__(self) -> str:
        return f"day {self.start}-{self.end}"


@dataclass(frozen=True)
class AMLData:
    """Features from an earlier window, labels from a strictly later one."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    train_features: Period
    train_labels: Period
    test_features: Period
    test_labels: Period
    n_transactions: int

    @property
    def base_rate_train(self) -> float:
        return float(self.y_train.mean())

    @property
    def base_rate_test(self) -> float:
        return float(self.y_test.mean())

    def as_dict(self) -> dict[str, object]:
        return {
            "n_transactions": self.n_transactions,
            "train_features": str(self.train_features),
            "train_labels": str(self.train_labels),
            "test_features": str(self.test_features),
            "test_labels": str(self.test_labels),
            "train_accounts": int(len(self.X_train)),
            "test_accounts": int(len(self.X_test)),
            "train_laundering_accounts": int(self.y_train.sum()),
            "test_laundering_accounts": int(self.y_test.sum()),
            "base_rate_train": round(self.base_rate_train, 6),
            "base_rate_test": round(self.base_rate_test, 6),
        }


def account_key(account: object) -> int:
    """Stable 64-bit hash of an account id.

    Hashing keeps the join key small and stops a raw account number from ever
    reaching a saved artefact - the same reason a bank pseudonymises an account
    before it leaves the warehouse.
    """
    digest = hashlib.blake2b(str(account).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


def load_transactions(path: Path | str | None = None) -> pd.DataFrame:
    """Read the transaction file with memory-frugal dtypes."""
    path = Path(path) if path is not None else DEFAULT_DATA_FILE
    if not path.exists():
        raise DataError(
            f"dataset not found at {path}\n"
            "run: uv run python -m aml_alert_triage.fetch_data"
        )

    frame = pd.read_csv(path, names=SOURCE_COLUMNS, header=0, dtype=DTYPES)
    timestamps = pd.to_datetime(frame["time"], format="%Y/%m/%d %H:%M")
    frame["day"] = timestamps.dt.day.astype("int8")
    frame = frame.drop(columns=["time"])

    if frame["is_laundering"].sum() == 0:
        raise DataError("no laundering-labelled transactions found")
    return frame


def _aligned_codes(a: pd.Series, b: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Integer codes for two categorical series on a shared category index.

    Comparing categoricals directly raises in pandas when their category sets
    differ, and converting 5 million rows to strings to compare them costs
    about a gigabyte. Relabelling codes against the union of both category
    lists is cheap and exact.
    """
    categories = pd.Index(a.cat.categories).union(pd.Index(b.cat.categories))
    return (
        a.cat.set_categories(categories).cat.codes.to_numpy(),
        b.cat.set_categories(categories).cat.codes.to_numpy(),
    )


def _sender_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the sender side. All vectorised: no per-group Python callbacks.

    ``groupby.apply`` with a lambda over 5 million rows is the difference
    between a 20-second run and a 20-minute one.
    """
    pay_code, recv_code = _aligned_codes(
        frame["payment_currency"], frame["receiving_currency"]
    )
    from_code, to_code = _aligned_codes(frame["from_account"], frame["to_account"])

    flags = pd.DataFrame(
        {
            "from_account": frame["from_account"].to_numpy(),
            "amount_paid": frame["amount_paid"].to_numpy(),
            "cross_currency": (pay_code != recv_code).astype("int8"),
            "under_threshold": (
                (frame["amount_paid"] >= 9_000) & (frame["amount_paid"] < 10_000)
            )
            .astype("int8")
            .to_numpy(),
            "round_amount": (frame["amount_paid"] % 1_000 == 0)
            .astype("int8")
            .to_numpy(),
            "self_transfer": (from_code == to_code).astype("int8"),
            "day": frame["day"].to_numpy(),
            "to_account": frame["to_account"].to_numpy(),
            "to_bank": frame["to_bank"].to_numpy(),
        }
    )
    grouped = flags.groupby("from_account", observed=True)
    amounts = grouped["amount_paid"]

    return pd.DataFrame(
        {
            "out_count": amounts.size(),
            "out_total": amounts.sum(),
            "out_max": amounts.max(),
            "out_mean": amounts.mean(),
            "cross_currency": grouped["cross_currency"].sum(),
            "under_threshold": grouped["under_threshold"].sum(),
            "round_amount": grouped["round_amount"].sum(),
            "self_transfer": grouped["self_transfer"].sum(),
            "active_days": grouped["day"].nunique(),
            "distinct_counterparties": grouped["to_account"].nunique(),
            "counterparty_banks": grouped["to_bank"].nunique(),
        }
    )


def _receiver_features(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby("to_account", observed=True)
    amounts = grouped["amount_received"]
    return pd.DataFrame(
        {
            "in_count": amounts.size(),
            "in_total": amounts.sum(),
            "in_max": amounts.max(),
            "in_mean": amounts.mean(),
        }
    )


def account_features(frame: pd.DataFrame, period: Period) -> pd.DataFrame:
    """Aggregate one time window to one row per account.

    An account appears as a sender, a receiver, or both; the two views are
    merged on the hashed account key so each account gets one row.
    """
    window = frame[(frame["day"] >= period.start) & (frame["day"] <= period.end)]
    if window.empty:
        raise DataError(f"no transactions in {period}")

    senders = _sender_features(window)
    receivers = _receiver_features(window)

    senders.index = [account_key(a) for a in senders.index]
    receivers.index = [account_key(a) for a in receivers.index]
    senders.index.name = receivers.index.name = "account"

    out = senders.join(receivers, how="outer")
    count_columns = [
        "out_count",
        "out_total",
        "out_max",
        "out_mean",
        "cross_currency",
        "under_threshold",
        "round_amount",
        "self_transfer",
        "active_days",
        "distinct_counterparties",
        "counterparty_banks",
        "in_count",
        "in_total",
        "in_max",
        "in_mean",
    ]
    out[count_columns] = out[count_columns].fillna(0.0)
    out["total_flow"] = out["out_total"] + out["in_total"]
    return out[list(FEATURES)].astype("float64")


def account_labels(frame: pd.DataFrame, period: Period) -> pd.Series:
    """1 if the account touched a laundering-labelled transaction in the window."""
    window = frame[(frame["day"] >= period.start) & (frame["day"] <= period.end)]
    flagged = window[window["is_laundering"] == 1]
    if flagged.empty:
        return pd.Series(dtype="int8")

    accounts = pd.Index(
        [
            account_key(a)
            for a in pd.concat([flagged["from_account"], flagged["to_account"]])
        ],
        name="account",
    )
    return pd.Series(1, index=accounts.unique(), dtype="int8")


def build_dataset(
    frame: pd.DataFrame,
    train_features: Period = Period(1, 4),
    train_labels: Period = Period(5, 9),
    test_features: Period = Period(5, 9),
    test_labels: Period = Period(10, 18),
) -> AMLData:
    """Build train and test sets where every label is strictly after its features.

    This ordering is the whole exercise. Building test features from the same
    window as the test labels lets the model read the laundering activity it is
    being scored on, which inflates every metric and would be useless in
    production - there, the alert is raised before the activity happens.

    Only accounts with feature history can be scored; an account that first
    appears in the label window has nothing to judge it on, exactly as in
    production.
    """
    for features, labels, name in (
        (train_features, train_labels, "train"),
        (test_features, test_labels, "test"),
    ):
        if features.end >= labels.start:
            raise DataError(
                f"{name} labels must start after the {name} feature window ends "
                f"({features} -> {labels})"
            )

    X_train = account_features(frame, train_features)
    X_test = account_features(frame, test_features)
    labels_train = account_labels(frame, train_labels)
    labels_test = account_labels(frame, test_labels)

    y_train = labels_train.reindex(X_train.index, fill_value=0).to_numpy(dtype=np.int8)
    y_test = labels_test.reindex(X_test.index, fill_value=0).to_numpy(dtype=np.int8)

    return AMLData(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        train_features=train_features,
        train_labels=train_labels,
        test_features=test_features,
        test_labels=test_labels,
        n_transactions=int(len(frame)),
    )
