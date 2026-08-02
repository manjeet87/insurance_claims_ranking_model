# Claim Ranking & Prioritization

Ranks disputed insurance claims within each analyst's daily worklist so the highest-value,
most recoverable claims surface first. Built for Ensemble Health Partners' take-home
assessment (Classical ML, Ranking & Prioritization).

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
pip install -r requirements.txt
```

macOS note: xgboost needs the OpenMP runtime. If you hit `Library not loaded:
@rpath/libomp.dylib`, install it with `brew install libomp` (requires Homebrew).

```bash
# 1. Train all three approaches with leave-one-worklist-out CV, save the selected model
python src/train.py --data_path . --model all --seed 42

# 2. Rank the 16 current worklists (WL-025..040) with the trained model
python src/predict.py --model_path outputs/model.pkl --data_path .

# 3. Generate the EDA figures used in the write-up
python src/visualize.py --data_path . --output_path outputs/figures/
```

`--model` on `train.py` also takes `pointwise`, `value_density`, or `pairwise` if you want to
run a single approach instead of all three.

## Project structure

```
├── README.md
├── writeup.md                    source of the submitted PDF write-up
├── requirements.txt
├── worklist_claims.csv           provided data (837 claims)
├── worklists.csv                 provided data (40 worklists)
├── src/
│   ├── config.py                 paths, constants, feature lists
│   ├── data_preprocessing.py     load CSVs, split historical/current, build targets
│   ├── feature_engineering.py    27 engineered features
│   ├── models.py                 PointwiseRanker, ValueDensityRanker, PairwiseRanker, NaiveBaselineRanker
│   ├── evaluation.py             NDCG@K, Recovery@K, leave-one-worklist-out CV
│   ├── train.py                  CLI: run CV for all approaches, save final model
│   ├── predict.py                CLI: rank current worklists with the saved model
│   └── visualize.py              CLI: EDA figures
└── outputs/
    ├── model.pkl                 trained ValueDensityRanker (git-ignored, regenerate with train.py)
    ├── cv_summary.csv            LOWO-CV metrics per approach
    ├── ranked_worklists.csv      per-claim ranking for WL-025..040
    ├── worklist_summary.csv      per-worklist top-5 recovery capture
    └── figures/                  4 PNGs referenced in the write-up
```

## Step 1 — What the ranking optimizes

An analyst has a fixed 8-hour budget, and every worklist in this dataset needs 2-4x that just
to touch every claim (`outputs/figures/time_pressure.png`). That makes this a knapsack
problem rather than a plain sort: the goal is total dollars recovered within an 8-hour budget,
not just "highest value first." A $2,000 claim that takes 30 minutes is worth more per hour of
analyst time than a $2,500 claim that takes 3 hours. Approach B (`ValueDensityRanker`) scores
`predicted_recovery / handle_time_hrs`, the standard greedy heuristic for the fractional
knapsack problem. It's optimal when items can be worked in any order and partially-worked
items still bank pro-rated value, which is a reasonable approximation here since an analyst
who runs out of time mid-claim just picks it back up at the top of tomorrow's queue.

The cost of a mis-ranking isn't symmetric. Put a high-value claim last and it may miss the
dispute deadline entirely, a real dollar loss. Put a low-value claim first and the cost is only
the missed opportunity of a better use of that slot, since there's usually another claim right
behind it. That asymmetry is why we care about getting high-value claims into the top-K more
than about perfect ordering within it, and it's why NDCG (which discounts by position) fits
this problem.

As for `relevance_label`: cross-tabulating it against the historical data shows it's a
deterministic bucketing of `recovered_amount` — `$0` gets label 0, `$80-998` gets 1,
`$1,017-2,978` gets 2, `$3,391-10,078` gets 3 (the bin edges are visible as hard cutoffs in
`recovery_distribution.png`). We left it as-is since NDCG is scored against it directly, but we
don't think it's the ideal label for this problem — it says nothing about handle time. A $995
recovery on a 20-minute claim and a $995 recovery on a 6-hour claim get the same label, even
though they're not equally good uses of an analyst's morning. Rather than redefine the label
itself, we kept it as the evaluation target and built the ranking score around dollars per
hour instead: the label tells you whether a claim was worth pursuing at all, the score tells
you whether it was worth pursuing first.

## Step 2 — Key EDA findings

**Time pressure is the norm, not the exception.** Every one of the 40 worklists needs more
hours than an analyst has, usually 2-4x over (`time_pressure.png`). There's no worklist small
enough that ranking doesn't matter.

**Payer type predicts win rate and payout size in opposite directions.** BCBS and Commercial
claims win roughly 44-48% of the time but recover only $1.5-1.9K on average; Medicaid MCO and
Medicare Advantage win less often (27-33%) but recover more when they do ($2.2-2.7K,
`recovery_by_payer.png`). Neither number alone ranks these payers correctly. You need expected
value, rate times size, which is what a model trained on realized `recovered_amount` (zero
for denials) picks up implicitly.

**Recovery rate falls off with claim age.** Claims disputed within 30 days of payment recover
about 54% of the time; past 90 days that drops to 29-37% (`recovery_by_days.png`). That
argues for deprioritizing old, low-value claims, but not old high-value ones, since a lower
win probability on a large claim can still beat a near-certain small one on expected value.
That's why `days_since_payment` is a feature in the model rather than a hard filter.

## Step 3 — Modeling approaches

All three approaches use the same 27-feature matrix (`feature_engineering.py`): the 9 raw
numeric columns, financial ratios (`underpayment_amount`, `underpayment_ratio`,
`billed_to_expected_ratio`), complexity (`total_codes`, `num_adjustment_codes`), temporal
signals (`days_remaining_pct`, `is_urgent`), one interaction term
(`underpayment_per_hour`), and one-hot/ordinal encodings of `payer_type`, `visit_type`,
`contract_version`.

- **A, Pointwise (`PointwiseRanker`):** `XGBRegressor` trained directly on `recovered_amount`,
  ranked by predicted value. Treated as the baseline model.
- **B, Value Density (`ValueDensityRanker`, selected):** wraps the same regressor and scores
  `max(predicted_recovery, 0) / max(handle_time_hrs, 0.1)`. This is what's saved to
  `outputs/model.pkl` and used to rank the current worklists, since it's the only approach
  whose objective matches the actual constraint the analysts work under.
- **C, Pairwise (`PairwiseRanker`):** `XGBRanker` with `objective='rank:pairwise'`, trained on
  `relevance_label` with `qid` set per worklist so pairs are only compared within the same
  worklist, matching how NDCG is scored.
- **Baseline:** `NaiveBaselineRanker` sorts by raw `-payment_variance` (largest underpayment
  first); a density variant divides that by handle time for a fair comparison against B.

## Step 4 — Evaluation (leave-one-worklist-out CV)

Each historical worklist is held out in turn: the model trains on the other 23 and is scored
only on the one it never saw. That's meant to mirror deployment, where the model always has
to rank a worklist it hasn't trained on. Averaged over the 24 folds:

| Model                         | NDCG@5 | NDCG@10 | Recovery@5 | Recovery@10 |
|--------------------------------|-------:|--------:|-----------:|------------:|
| Baseline (underpayment)        | 0.642  | 0.716   | 0.717      | 0.920       |
| Baseline (underpayment / hr)   | 0.595  | 0.683   | 0.658      | 0.904       |
| A: Pointwise                   | 0.630  | 0.712   | 0.642      | 0.892       |
| B: Value Density (selected)    | 0.603  | 0.670   | 0.638      | 0.859       |
| C: Pairwise                    | 0.546  | 0.652   | 0.538      | 0.813       |

The plain baseline actually edges out every trained model on these metrics, and we'd rather
say so plainly than bury it. The full explanation is in `writeup.md`, but briefly:
`recovered_amount` correlates with underpayment size (r ≈ 0.62), mostly because denials are
forced to 0, but win versus loss barely correlates with underpayment size at all (denied and
recovered claims have almost identical mean `payment_variance`, -$2,276 vs -$2,224). Sorting
by underpayment rides that correlation without needing to model win probability at all. The
trained models pick up the same size signal but also lean on it for win probability, which
the data doesn't support, and that shows up directly in the worst held-out fold below. This is
real signal about the dataset and the model, not something to paper over.

## Step 5 — Current worklist rankings

`predict.py` scores WL-025 through WL-040 with the saved `ValueDensityRanker` and writes:

- `outputs/ranked_worklists.csv`: `worklist_id, rank, claim_id, predicted_recovery,
  handle_time_hrs, score, cumulative_time, fits_in_day`
- `outputs/worklist_summary.csv`: per-worklist totals, including `top5_recovery_fraction`,
  the share of a worklist's predicted recovery captured by working only the top 5 claims.
  That ranges from about 60% to 92% across the 16 current worklists.

## Step 6 — Reflection

WL-006 is the worst held-out fold (NDCG@5 = 0.10, Recovery@5 = 0.10). The model ranks the
four largest-underpayment claims first, with `payment_variance` from -$6,257 down to -$1,801,
and every one of them was actually denied. The claims that were genuinely recovered land in
ranks 5 through 8 instead. It's the size/win-rate conflation from above made concrete:
`underpayment_amount` is the model's single most important feature (14% of total importance),
and on this worklist it's a false signal.

Who should define relevance labels in real life? Probably an analyst team lead or a QA
function reviewing closed disputes, not a formula applied blindly to `recovered_amount`. That
field can't tell "correctly triaged and lost" apart from "should never have been worked" in
the first place. If different sites use different dollar cutoffs, or if the label only exists
for claims that were worked at all (claims that were never touched have no label, which is a
form of survivorship bias), the model inherits whatever inconsistency is baked into the label
without any way to notice.

If this shipped to the analyst team tomorrow, the one thing they should know is that it
predicts expected value per hour, not certainty. It will sometimes rank a large claim ahead of
a smaller one that turns out to have been the safer bet, as WL-006 shows. Treat it as a
prioritization aid for a full queue, not a guarantee on any single claim, and expect it to need
retraining as payer behavior shifts over time.

## Reproducibility

All models are seeded (`--seed 42` by default); `train.py` also calls `np.random.seed(seed)`.
Leave-one-worklist-out CV is deterministic given the seed, since it doesn't depend on any
random train/test split.
