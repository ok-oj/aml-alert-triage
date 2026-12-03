"""Command-line entry point.

uv run aml-alert-triage                       # train, rank, report at capacity
uv run aml-alert-triage --json
uv run aml-alert-triage --capacities 50,200,1000
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from aml_alert_triage.data import Period, build_dataset, load_transactions
from aml_alert_triage.evaluate import DEFAULT_CAPACITIES, evaluate_ranking
from aml_alert_triage.model import build_model, score_accounts


def _capacities(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(v) for v in value.split(",") if v.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a list of integers: {value!r}") from exc
    if not parsed or any(v <= 0 for v in parsed):
        raise argparse.ArgumentTypeError("capacities must be positive integers")
    return parsed


def _period(value: str) -> Period:
    """Parse 'START-END' into a Period, e.g. '1-4'."""
    try:
        start, end = (int(part) for part in value.split("-"))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(f"expected START-END, got {value!r}") from exc
    if start > end:
        raise argparse.ArgumentTypeError(f"start must not exceed end: {value!r}")
    return Period(start, end)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aml-alert-triage",
        description="Rank accounts for financial-crime review at a fixed alert budget.",
    )
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--train-features", type=_period, default=Period(1, 4))
    p.add_argument("--train-labels", type=_period, default=Period(5, 9))
    p.add_argument("--test-features", type=_period, default=Period(5, 9))
    p.add_argument("--test-labels", type=_period, default=Period(10, 18))
    p.add_argument("--capacities", type=_capacities, default=DEFAULT_CAPACITIES)
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--json", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    console = Console()

    frame = load_transactions(args.data)
    data = build_dataset(
        frame,
        train_features=args.train_features,
        train_labels=args.train_labels,
        test_features=args.test_features,
        test_labels=args.test_labels,
    )

    model = build_model(seed=args.seed, max_iter=args.iterations)
    model.fit(data.X_train, data.y_train)
    scores = score_accounts(model, data.X_test)
    metrics = evaluate_ranking(data.y_test, scores, args.capacities)

    payload: dict[str, Any] = {
        "dataset": data.as_dict(),
        "ranking": metrics.as_dict(),
        "model": {"type": "HistGradientBoosting", "iterations": args.iterations},
    }

    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return 0

    console.print(
        f"[bold]{data.n_transactions:,} transactions[/]  |  "
        f"train {data.train_features} -> labels {data.train_labels}  |  "
        f"test {data.test_features} -> labels {data.test_labels}"
    )
    console.print(
        f"accounts: {len(data.X_train):,} train / {len(data.X_test):,} test  |  "
        f"laundering accounts: {int(data.y_train.sum())} / "
        f"{int(data.y_test.sum())}  |  base rate {data.base_rate_test:.4%}"
    )
    console.print(
        f"ROC AUC [bold]{metrics.auc:.3f}[/]  |  PR AUC [bold]{metrics.pr_auc:.3f}[/]"
    )

    table = Table(title="Alert capacity: what the unit gets for its headcount")
    table.add_column("alerts worked", justify="right")
    table.add_column("precision", justify="right")
    table.add_column("recall", justify="right")
    table.add_column("lift vs random", justify="right")
    for k in args.capacities:
        table.add_row(
            f"{k:,}",
            f"{metrics.precision[k]:.2%}",
            f"{metrics.recall[k]:.1%}",
            f"{metrics.lift[k]:.1f}x",
        )
    console.print(table)

    if metrics.alerts_for_half_recall is not None:
        console.print(
            f"Alerts needed to catch half of all laundering accounts: "
            f"[bold]{metrics.alerts_for_half_recall:,}[/]"
        )
    return 0
