# Claim Ranking & Prioritization — Write-Up

## 1. What I optimized, and why

An analyst has a fixed 8-hour budget per day, and every one of the 40 worklists in this
dataset needs 2-4x that just to touch every claim (`outputs/figures/time_pressure.png`). So
this isn't really a "sort by value" problem, it's a knapsack problem: maximize total dollars
recovered subject to an 8-hour time constraint. A $2,000 claim that takes 30 minutes is worth
more per hour of analyst time than a $2,500 claim that takes 3 hours.

I built that directly into the selected model's scoring function:

```
score = max(predicted_recovery, 0) / max(handle_time_hrs, 0.1)
```

That's the standard greedy heuristic for the fractional knapsack problem, provably optimal
when items can be partially consumed and value scales linearly with the fraction worked. It's
an approximation here, since claims aren't literally divisible, but a reasonable one: an
analyst who runs out of time mid-claim leaves it at the top of tomorrow's queue rather than
losing the progress made on it.

The cost of a mis-ranking isn't symmetric. Rank a high-value claim last and you risk losing it
entirely if the dispute deadline passes, a hard, often total loss. Rank a low-value claim
first and the cost is just the missed opportunity of a better use of that slot, since there's
usually a next claim in the queue. That's why we care about getting high-value claims into the
top-K specifically, which is what NDCG and the Recovery@K metric both capture.

I didn't redefine `relevance_label` — NDCG is scored against it as given — but I did dig into
how it was built. It turns out to be a deterministic bucketing of `recovered_amount`: `$0`
maps to 0, `$80-998` to 1, `$1,017-2,978` to 2, `$3,391-10,078` to 3, visible as hard edges in
`recovery_distribution.png`. I don't think it's the ideal label for this problem, because it
ignores handle time entirely. A $995 recovery on a 20-minute claim and a $995 recovery on a
6-hour claim get the same label, but they're not equally good uses of an analyst's morning.
Instead of touching the label, I kept it as the evaluation target and built the ranking score
around dollars per hour: the label answers whether a claim was worth pursuing at all, the
score answers whether it was worth pursuing first.

## 2. What I found in the data

Time pressure isn't occasional here, it's universal — every worklist requires 2-4x the
8-hour budget, so ranking is really the only lever the team has.

Payer type is interesting because it predicts win rate and payout size in opposite
directions. BCBS and Commercial win 44-48% of disputes but recover only $1.5-1.9K per win;
Medicaid MCO and Medicare Advantage win just 27-33% of the time but recover $2.2-2.7K when
they do (`recovery_by_payer.png`). Neither "win rate" nor "average size" alone ranks these
payers correctly, you need expected value, which is exactly what a model trained on realized
`recovered_amount` (zero for denials) picks up without being told to.

And recovery rate decays with claim age: about 54% at 0-30 days since payment, down to
29-37% past 90 days (`recovery_by_days.png`). That argues for deprioritizing old, low-value
claims, but not old high-value ones, since a lower win probability on a large claim can still
carry more expected value than a near-certain small one. `days_since_payment` is a feature for
this reason, not a hard filter.

## 3. How the model works

**Features (27 total, `src/feature_engineering.py`):** the 9 raw numeric columns; financial
ratios (`underpayment_amount`, `underpayment_ratio`, `billed_to_expected_ratio`,
`is_underpaid`); complexity (`total_codes`, `num_adjustment_codes`); temporal
(`days_remaining_pct`, `is_urgent`); one interaction term (`underpayment_per_hour`); one-hot
`payer_type` (4) and `visit_type` (4); ordinal `contract_version_num`.

Three approaches, all `XGBRegressor`/`XGBRanker` with matched hyperparameters
(`n_estimators=200, max_depth=5, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8`):

- A, Pointwise: regress on `recovered_amount`, rank by predicted value.
- B, Value Density (selected for deployment): same regressor, score is
  `predicted_recovery / handle_time_hrs`.
- C, Pairwise: `XGBRanker(objective='rank:pairwise')` trained on `relevance_label` with `qid`
  set per worklist so pairs are only compared within a worklist.

Evaluation uses leave-one-worklist-out CV: train on 23 historical worklists, evaluate on the
held-out one, repeat 24 times. No worklist ever shows up in its own training fold, which
matches how this would actually run on a new day's queue.

| Model                         | NDCG@5 | NDCG@10 | Recovery@5 | Recovery@10 |
|--------------------------------|-------:|--------:|-----------:|------------:|
| Baseline (underpayment)        | 0.642  | 0.716   | 0.717      | 0.920       |
| Baseline (underpayment / hr)   | 0.595  | 0.683   | 0.658      | 0.904       |
| A: Pointwise                   | 0.630  | 0.712   | 0.642      | 0.892       |
| B: Value Density (selected)    | 0.603  | 0.670   | 0.638      | 0.859       |
| C: Pairwise                    | 0.546  | 0.652   | 0.538      | 0.813       |

The naive baseline, sorting by raw underpayment, beats every trained model on these metrics. I
want to be upfront about that rather than dress it up, in the spirit of the assignment's own
"a well-reasoned simple approach beats a complex one with no explanation."

Why: `recovered_amount` correlates with underpayment size at r ≈ 0.62, largely because a
denial forces `recovered_amount` to exactly 0, and denied vs. recovered claims have nearly
identical mean underpayment (-$2,224 recovered vs. -$2,276 denied). So underpayment size is a
decent proxy for the *size* of a win, but tells you almost nothing about *whether* a claim
wins at all. A pure underpayment sort benefits from that correlation without ever having to
touch the harder win/loss question. The trained models pick up the same size signal but also
lean on it for win probability, which the data just doesn't support, and that's visible
directly in the worst held-out fold I dug into below.

I'm still shipping Approach B over the baseline for deployment, though. The baseline has no
concept of handle time; it would happily rank a 4-hour claim above a 20-minute one worth
almost the same. That's not penalized by NDCG@K or Recovery@K as defined here, but it's the
exact failure mode the business cares about (see Section 1). With more historical data I'd
expect B's time-awareness to pay for itself in realized, hours-constrained recovery even where
it trails on these top-K numbers — but 501 claims across 24 worklists isn't enough to prove
that out yet. That's the clearest thing I'd want to fix first; see below.

## 4. What I would improve with more time or data

The biggest issue is that a single regressor on `recovered_amount` conflates "will this be
won" with "how much will it recover." A **two-stage model**, `P(win | features) × E[amount |
win, features]`, would let payer/contract/age features do the work they're actually good at
(predicting win probability) without underpayment size dominating and dragging the ranking in
the wrong direction, which is exactly what happened on WL-006 (see README, Step 6).

I'd also want **more historical data**. 501 claims across 24 worklists is enough to prove out
the approach but not enough to reliably beat a one-feature baseline with tree models — LOWO-CV
folds average only about 21 claims each. I'd want 5-10x this before trusting the trained
model's ranking over the underpayment baseline in production.

It would be worth **calibrating the value-density score against realized 8-hour outcomes**
rather than just top-K metrics. Recovery@K measures "if you stopped after K claims," which
isn't quite the same as "if you worked until you ran out of hours." A direct backtest, greedily
consuming the ranked queue until the 8-hour budget runs out and summing recovered value, would
be the truest test of Approach B's premise and might reveal a gap the top-K metrics here don't
show.

And I'd add **per-claim explanations** (SHAP or similar) to whatever tool analysts actually
use, so a claim's ranking comes with a reason attached, something like "ranked low: Medicaid
MCO, 140 days aged" versus "ranked high: BCBS, low handle time, high underpayment." That would
also surface cases like WL-006 to the team in real time instead of only in a retrospective
audit.
