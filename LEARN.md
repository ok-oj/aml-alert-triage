# How to read this repo

This is the second-hardest of the three projects. Do `ml-foundations` first, and
`sa-credit-scorecard` second: this one assumes you are comfortable with train/
test splitting and AUC.

Total first pass: about two hours.

## 0. Run it (10 min)

```bash
uv sync
uv run python -m aml_alert_triage.fetch_data    # 475 MB, one file
uv run aml-alert-triage
```

The output tells a story you should understand before reading code: 12% of the
top 100 alerts are real, and that decays fast. Read the README's "bug that
mattered more than the model" section too.

## 1. `data.py` — the file to study (50 min)

Read in this order:

1. `SOURCE_COLUMNS` and the comment above it — the file has two columns literally
   named "Account", which is why it is read positionally.
2. `load_transactions` — dtypes, and why `int16` overflows on bank ids.
3. `account_features` — the pipeline's real content: 16 aggregates per account.
4. `_sender_features` — note there is no `apply(lambda ...)`. Read why in the
   docstring: 5M rows.
5. `_aligned_codes` — comparing categoricals in pandas 3.
6. `build_dataset` — the most important twenty lines in the repo. Features end
   before labels start, and it raises if they do not.

Check yourself: explain why building test features from the label window turned
precision@100 from 12% into 84%.

## 2. `evaluate.py` — the metric that matters (30 min)

`precision_at_k`, `recall_at_k`, `alerts_for_recall`. Note that these take
labels and scores, not predictions: the threshold is a business decision applied
later, not part of the model.

Check yourself: with 1,000 accounts and 10 positives, if all 10 are in the top
100, what are precision@100 and recall@100?

## 3. `model.py` — deliberately boring (15 min)

A log1p transform and `HistGradientBoostingClassifier`. The comment explains the
transform: amounts are heavy-tailed, so without it the trees separate the top 1%
and ignore the rest.

## 4. `cli.py` — how the windows are wired (20 min)

`_period` parses `"1-4"`, and `main` passes four windows to `build_dataset`.
This is where you can experiment: try `--test-labels 13-18`.

## 5. Tests (20 min)

`tests/test_data.py` is the most useful file in the repo for learning how to
test a pipeline: exact counts, exact totals, a pure receiver, a cross-currency
payment, a self-transfer counted on both sides.

## Then what

- Add one feature (e.g. mean amount per counterparty) and see whether
  precision@100 moves.
- Change the capacity list to `--capacities 20,50,200` and watch precision.
- Read `sa-credit-scorecard` afterwards and notice the same habits: a temporal
  split, an honest metric, a test for the leak.

## What to ignore on a first pass

- The categorical dtype machinery in `load_transactions`; just know it saves
  memory.
- The `Period` dataclass and `__str__`; it is for readable output.
