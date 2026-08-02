"""
Ranking evaluation: NDCG, recovery-captured business metric, and
leave-one-worklist-out cross-validation.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score

from feature_engineering import engineer_features, get_feature_matrix


def ndcg_at_k(y_true, y_scores, k):
    """NDCG@k for a single ranked list (one worklist)."""
    y_true = np.asarray(y_true, dtype=float).reshape(1, -1)
    y_scores = np.asarray(y_scores, dtype=float).reshape(1, -1)
    if y_true.shape[1] < 2:
        # ndcg_score is undefined for fewer than 2 items; a single item is
        # trivially "perfectly ranked".
        return 1.0
    k = min(k, y_true.shape[1])
    return ndcg_score(y_true, y_scores, k=k)


def recovery_captured_at_k(recovered_amounts, scores, k):
    """Fraction of total recovery captured by working the top-K claims
    (by score) in this worklist.
    """
    recovered_amounts = np.asarray(recovered_amounts, dtype=float)
    scores = np.asarray(scores, dtype=float)
    total = recovered_amounts.sum()
    if total <= 0:
        return 0.0
    order = np.argsort(-scores)
    top_k_idx = order[:k]
    return recovered_amounts[top_k_idx].sum() / total


def recovery_captured_curve(recovered_amounts, scores, max_k=10):
    """Returns {k: fraction_captured} for k = 1..max_k."""
    return {k: recovery_captured_at_k(recovered_amounts, scores, k) for k in range(1, max_k + 1)}


def evaluate_worklist(worklist_claims, scores, k_values=(5, 10)):
    """Compute NDCG@K and Recovery@K for a single worklist's claims."""
    result = {}
    relevance = worklist_claims['relevance_label'].to_numpy(dtype=float)
    recovered = worklist_claims['recovered_amount'].to_numpy(dtype=float)
    for k in k_values:
        result[f'ndcg@{k}'] = ndcg_at_k(relevance, scores, k)
        result[f'recovery@{k}'] = recovery_captured_at_k(recovered, scores, k)
    return result


def leave_one_worklist_out_cv(claims_df, feature_cols, model_class, model_kwargs=None, use_density=False):
    """Leave-one-worklist-out CV: for each historical worklist, train on all
    others and evaluate on the held-out worklist. Mimics deployment, where
    the model never sees the worklist it's about to rank.

    Returns:
        DataFrame with one row per worklist and its evaluation metrics.
    """
    model_kwargs = model_kwargs or {}
    worklist_ids = claims_df['worklist_id'].unique()
    rows = []

    for held_out_id in worklist_ids:
        train_df = claims_df[claims_df['worklist_id'] != held_out_id]
        test_df = claims_df[claims_df['worklist_id'] == held_out_id]

        X_train = get_feature_matrix(train_df, feature_cols)
        X_test = get_feature_matrix(test_df, feature_cols)
        y_train = train_df['recovered_amount'].to_numpy(dtype=float)

        model = model_class(**model_kwargs)
        model.fit(X_train, y_train)

        if use_density:
            scores = model.rank(X_test, test_df['handle_time_hrs'].to_numpy(dtype=float))
        else:
            scores = model.rank(X_test)

        metrics = evaluate_worklist(test_df, scores)
        metrics['worklist_id'] = held_out_id
        metrics['num_claims'] = len(test_df)
        rows.append(metrics)

    return pd.DataFrame(rows)
