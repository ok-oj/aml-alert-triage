"""Synthetic transaction book with the schema of the IBM AML file.

Deliberately small and structured so the feature aggregations can be checked
by hand: two laundering accounts move money in round numbers just under the
reporting threshold, everything else is noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

SOURCE_HEADER = (
    "Time,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)


def build_transactions() -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add(
        day: int,
        frm: str,
        to: str,
        amount: float,
        currency: str = "US Dollar",
        paid_currency: str | None = None,
        laundering: int = 0,
    ) -> None:
        rows.append(
            {
                "time": f"2022/09/{day:02d} 10:30",
                "from_bank": 1,
                "from_account": frm,
                "to_bank": 2,
                "to_account": to,
                "amount_received": amount,
                "receiving_currency": currency,
                "amount_paid": amount,
                "payment_currency": paid_currency or currency,
                "payment_format": "Wire",
                "is_laundering": laundering,
            }
        )

    # Training window (days 1-9): normal traffic, plus the mule's early activity.
    for i in range(20):
        add(
            day=1 + i % 9,
            frm=f"C{i:03d}",
            to=f"C{(i + 1) % 20:03d}",
            amount=1_500.0 + i,
        )
    add(day=2, frm="MULE1", to="C000", amount=9_500.0)
    add(day=3, frm="MULE1", to="C001", amount=9_999.0)
    add(
        day=4,
        frm="C002",
        to="MULE1",
        amount=25_000.0,
        currency="Euro",
        paid_currency="US Dollar",
    )
    add(day=5, frm="MULE1", to="MULE1", amount=5_000.0)

    # Test window (days 10-18): MULE1 keeps going, MULE2 appears for the first time,
    # and a clean account keeps trading.
    add(day=10, frm="MULE1", to="C003", amount=9_700.0, laundering=1)
    add(day=11, frm="MULE1", to="C004", amount=9_200.0, laundering=1)
    add(day=12, frm="MULE2", to="C005", amount=80_000.0, laundering=1)
    # A pure receiver: three inbound payments, never sends.
    for i in range(3):
        add(day=13, frm=f"C{i:03d}", to="RECV", amount=1_000.0 * (i + 1))
    for i in range(10):
        add(day=10 + i % 9, frm=f"C{i:03d}", to="C007", amount=2_000.0 + i)

    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def transactions() -> pd.DataFrame:
    return build_transactions()


@pytest.fixture(scope="session")
def transactions_csv(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Write the frame in the exact CSV layout Kaggle ships (duplicate headers)."""
    path = tmp_path_factory.mktemp("data") / "HI-Small_Trans.csv"
    frame = build_transactions()
    with path.open("w", encoding="utf-8") as handle:
        handle.write(SOURCE_HEADER + "\n")
        for row in frame.itertuples(index=False):
            handle.write(
                f"{row.time},{row.from_bank},{row.from_account},{row.to_bank},"
                f"{row.to_account},{row.amount_received},{row.receiving_currency},"
                f"{row.amount_paid},{row.payment_currency},{row.payment_format},"
                f"{row.is_laundering}\n"
            )
    return str(path)


@pytest.fixture(scope="session")
def loaded(transactions_csv: str):
    from aml_alert_triage.data import load_transactions

    return load_transactions(transactions_csv)


@pytest.fixture(scope="session")
def noise_labels():
    """Scores/labels for metric tests: 10 positives in the top 100 of 1,000."""
    rng = np.random.default_rng(0)
    scores = rng.uniform(size=1_000)
    y = np.zeros(1_000, dtype=np.int8)
    y[np.argsort(-scores)[:100][:10]] = 1
    return y, scores
