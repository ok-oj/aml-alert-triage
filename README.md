# aml-alert-triage

A financial-crime model that answers the question an AML unit actually asks:
**of the alerts our analysts can work this week, how many are real?**

Ranking accounts for review, trained and evaluated out-of-time on 5.08 million
payment transactions with 0.28% of accounts touching a laundering-labelled
transaction.

[![ci](https://github.com/ok-oj/aml-alert-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/ok-oj/aml-alert-triage/actions/workflows/ci.yml)

## Results

Trained on day 1-4 behaviour to predict day 5-9 alerts; evaluated on day 5-9
behaviour to predict day 10-18 alerts. Labels are always strictly after the
features.

| alerts worked | precision | recall | lift vs random |
|---|---|---|---|
| 100 | **12.0%** | 1.1% | **42.5×** |
| 500 | 4.0% | 1.9% | 14.2× |
| 1,000 | 2.3% | 2.2% | 8.1× |
| 2,000 | 1.9% | 3.5% | 6.6× |
| 5,000 | 1.5% | 7.1% | 5.3× |

ROC AUC 0.657 · PR AUC 0.011 (4× base rate) · base rate 0.28% ·
372,367 test accounts, 1,052 with a laundering label.

**Read that table honestly.** The model is useful at the very top of the
ranking — 12% precision in the top 100 is 42× better than picking at random —
and it decays fast. At this quality, catching half of all laundering accounts
would need ~120,000 alerts, which no unit can staff. The commercial use is
narrow: triage the first few hundred, not the book.

## The bug that mattered more than the model

The first version scored **AUC 0.834 and 84% precision in the top 100**. It was
wrong: test features were aggregated from the same window as the test labels, so
the model was reading the laundering activity it was being scored on.

Fixed, the same model scores **AUC 0.657 and 12% precision@100**. The leak was
worth a 7× inflation in the headline metric. Correcting it is the most useful
thing in this repo — `build_dataset` now rejects any split where labels do not
start after the feature window, and a test asserts it:

```python
def test_labels_are_never_inside_the_feature_window(loaded):
    assert data.train_features.end < data.train_labels.start
    assert data.test_features.end < data.test_labels.start
```

## Why account-level, not transaction-level

A transaction-level model flags one payment; an analyst investigates an
*account*. Aggregating to the account also removes the need to handle the 99.99%
of individual transactions that are uninteresting.

Sixteen features per account, all computed from transactions only:

| group | features |
|---|---|
| volume | out_count, out_total, out_max, out_mean |
| inbound | in_count, in_total, in_max, in_mean |
| scale | total_flow |
| behaviour | cross_currency, under_threshold (9k-10k), round_amount, self_transfer |
| network | active_days, distinct_counterparties, counterparty_banks |

`under_threshold` is the structuring signal: payments parked just below a
reporting threshold. It is a domain feature, not a generic aggregate, and it is
the kind of thing a financial-crime team would add first.

## Engineering notes

- **Category dtypes at read time.** 5 million rows of account strings do not fit
  in memory as objects; read as categories, the whole file peaks at 1.4 GB and
  trains in ~40 seconds.
- **Vectorised aggregation.** Per-group `apply` with a lambda over 5M rows is the
  difference between 20 seconds and 20 minutes. All sixteen features are built
  with groupby-sum over pre-computed masks.
- **Aligned category codes.** Comparing two categorical columns with different
  category sets raises in pandas 3; converting 5M rows to strings to compare them
  costs about a gigabyte. `_aligned_codes` relabels codes against the union of
  both category lists instead.
- **Hashed account ids.** Account numbers are pseudonymised on load, so no raw
  account number ever reaches an artefact — the same reason a bank tokenises an
  account before it leaves the warehouse.

## Quick start

```bash
uv sync
uv run python -m aml_alert_triage.fetch_data   # 475 MB, single file
uv run aml-alert-triage                        # train, rank, report at capacity
uv run aml-alert-triage --capacities 50,200,1000
uv run aml-alert-triage --test-labels 11-18    # any window
```

`fetch_data` pulls only `HI-Small_Trans.csv`; the dataset also contains
17 GB of HI-Large files this project does not need.

## Layout

```
src/aml_alert_triage/
  data.py      load with dtypes, account aggregates, hashed ids, temporal split
  model.py     log1p transform + HistGradientBoosting
  evaluate.py  precision@k, recall@k, lift, alerts-for-recall
  cli.py       train, score, report; --json, --capacities, window flags
tests/         35 tests; synthetic transaction book, no dataset required
```

## Limitations

1. **Synthetic data.** IBM's generator produces realistic *structure* — banks,
   currencies, formats, illicit patterns — but the labels are planted, so the
   absolute numbers mean nothing about a real book.
2. **No rule-engine baseline.** A real unit runs scenario rules (velocity,
   threshold, geography) alongside a model. Without that comparison, the model's
   incremental value is unproven.
3. **Account features only.** No graph structure: fan-in/fan-out communities,
   round-tripping between accounts, or shared-device links are where real AML
   signal lives. That is the obvious next step.
4. **18 days.** No seasonality, no month-end behaviour, no drift study.
5. **One jurisdiction's threshold.** The 9k-10k structuring band is an assumption;
   real thresholds differ by country and reporting regime.

## Development

```bash
uv run pytest                              # 35 tests, ~2 seconds, no dataset
uv run ruff check . && uv run mypy src
```

The suite builds a small transaction book with two known laundering accounts and
checks every aggregation by hand: exact counts, exact totals, a pure receiver, a
cross-currency payment, and a self-transfer that lands on both sides of the
ledger.
