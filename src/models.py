"""
Ranking models for claim prioritization.

Approach A — PointwiseRanker: regression on recovered_amount.
Approach B — ValueDensityRanker: recovery predicted by A, divided by handle
             time (fractional-knapsack greedy heuristic). Selected model.
Approach C — PairwiseRanker: XGBRanker trained on relevance_label with
             worklist-grouped qids.
Baseline   — NaiveBaselineRanker: sort by raw underpayment.
"""
import numpy as np
from xgboost import XGBRegressor, XGBRanker

DEFAULT_XGB_PARAMS = dict(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
)


class PointwiseRanker:
    """Approach A — regression on recovered_amount; rank by predicted value."""

    def __init__(self, **kwargs):
        params = {**DEFAULT_XGB_PARAMS, **kwargs}
        self.model = XGBRegressor(objective='reg:squarederror', **params)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def rank(self, X, handle_times=None):
        return self.predict(X)

    def feature_importances(self):
        return self.model.feature_importances_


class ValueDensityRanker:
    """Approach B (selected model) — predicted recovery per hour of handle
    time. This is the fractional-knapsack greedy heuristic: under a fixed
    time budget, sorting by value/time maximizes total recovered value.
    """

    def __init__(self, **kwargs):
        self.pointwise = PointwiseRanker(**kwargs)

    def fit(self, X, y):
        self.pointwise.fit(X, y)
        return self

    def predict(self, X):
        return self.pointwise.predict(X)

    def rank(self, X, handle_times):
        predicted_recovery = np.clip(self.predict(X), a_min=0, a_max=None)
        safe_handle_times = np.clip(np.asarray(handle_times, dtype=float), a_min=0.1, a_max=None)
        return predicted_recovery / safe_handle_times

    def feature_importances(self):
        return self.pointwise.feature_importances()


class PairwiseRanker:
    """Approach C — pairwise learning-to-rank via XGBRanker with
    objective='rank:pairwise', trained on relevance_label grouped by
    worklist (qid).
    """

    def __init__(self, **kwargs):
        params = {**DEFAULT_XGB_PARAMS, **kwargs}
        self.model = XGBRanker(objective='rank:pairwise', **params)

    def fit(self, X, y, groups):
        qid = np.repeat(np.arange(len(groups)), groups)
        self.model.fit(X, y, qid=qid)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def rank(self, X, handle_times=None):
        return self.predict(X)


class NaiveBaselineRanker:
    """No training — sorts by raw underpayment (largest first)."""

    def rank(self, df):
        return -df['payment_variance'].to_numpy(dtype=float)

    def rank_with_density(self, df):
        underpayment = (-df['payment_variance']).clip(lower=0).to_numpy(dtype=float)
        handle_times = df['handle_time_hrs'].clip(lower=0.1).to_numpy(dtype=float)
        return underpayment / handle_times
