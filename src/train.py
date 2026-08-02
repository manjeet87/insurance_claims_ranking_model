"""
Main training script: loads data, engineers features, evaluates the naive
baseline and all three ranking approaches via leave-one-worklist-out CV,
trains the final selected model (ValueDensityRanker) on all historical
data, and saves it to disk.

Usage:
    python src/train.py --data_path . --model all --seed 42
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import RANDOM_SEED, OUTPUT_DIR
from data_preprocessing import load_data, split_historical_current, get_trainable_claims
from feature_engineering import engineer_features, get_feature_matrix
from models import PointwiseRanker, ValueDensityRanker, PairwiseRanker, NaiveBaselineRanker
from evaluation import leave_one_worklist_out_cv, evaluate_worklist


def evaluate_naive_baseline(hist_claims, use_density=False):
    """Evaluate the naive baseline worklist by worklist — no training
    needed. Plain baseline sorts by raw underpayment; the density variant
    divides underpayment by handle time for a fairer, time-aware comparison
    against Approach B.
    """
    baseline = NaiveBaselineRanker()
    rows = []
    for worklist_id, group in hist_claims.groupby('worklist_id'):
        scores = baseline.rank_with_density(group) if use_density else baseline.rank(group)
        metrics = evaluate_worklist(group, scores)
        metrics['worklist_id'] = worklist_id
        metrics['num_claims'] = len(group)
        rows.append(metrics)
    return pd.DataFrame(rows)


def evaluate_pairwise_lowo_cv(claims_df, feature_cols, model_kwargs=None):
    """LOWO-CV for the pairwise approach. Trained separately from the other
    two because XGBRanker.fit needs `qid` (derived from per-worklist group
    sizes) rather than a flat feature matrix + target.
    """
    model_kwargs = model_kwargs or {}
    worklist_ids = claims_df['worklist_id'].unique()
    rows = []

    for held_out_id in worklist_ids:
        train_df = claims_df[claims_df['worklist_id'] != held_out_id]
        test_df = claims_df[claims_df['worklist_id'] == held_out_id]

        X_train = get_feature_matrix(train_df, feature_cols)
        X_test = get_feature_matrix(test_df, feature_cols)
        y_train = train_df['relevance_label'].to_numpy(dtype=float)
        groups = train_df.groupby('worklist_id').size().to_numpy()

        model = PairwiseRanker(**model_kwargs)
        model.fit(X_train, y_train, groups)
        scores = model.rank(X_test)

        metrics = evaluate_worklist(test_df, scores)
        metrics['worklist_id'] = held_out_id
        metrics['num_claims'] = len(test_df)
        rows.append(metrics)

    return pd.DataFrame(rows)


def summarize(df, label):
    return {
        'model': label,
        'ndcg@5': df['ndcg@5'].mean(),
        'ndcg@10': df['ndcg@10'].mean(),
        'recovery@5': df['recovery@5'].mean(),
        'recovery@10': df['recovery@10'].mean(),
    }


def main():
    parser = argparse.ArgumentParser(description='Train claim ranking models with leave-one-worklist-out CV.')
    parser.add_argument('--data_path', default='.', help='Directory containing worklist_claims.csv and worklists.csv')
    parser.add_argument('--model', choices=['pointwise', 'value_density', 'pairwise', 'all'], default='all')
    parser.add_argument('--seed', type=int, default=RANDOM_SEED)
    parser.add_argument('--output_path', default=str(OUTPUT_DIR))
    args = parser.parse_args()

    np.random.seed(args.seed)
    os.makedirs(args.output_path, exist_ok=True)

    claims_path = os.path.join(args.data_path, 'worklist_claims.csv')
    worklists_path = os.path.join(args.data_path, 'worklists.csv')

    print(f"Loading data from {args.data_path} ...")
    claims, worklists = load_data(claims_path, worklists_path)
    hist_claims, curr_claims = split_historical_current(claims, worklists)
    hist_claims = get_trainable_claims(hist_claims)
    print(f"Historical claims: {len(hist_claims)} across {hist_claims['worklist_id'].nunique()} worklists")
    print(f"Current claims:    {len(curr_claims)} across {curr_claims['worklist_id'].nunique()} worklists")

    hist_features, feature_cols = engineer_features(hist_claims)
    print(f"Engineered {len(feature_cols)} features.")

    xgb_kwargs = dict(random_state=args.seed)

    summaries = []

    print("\nEvaluating naive baseline (sort by underpayment) ...")
    baseline_results = evaluate_naive_baseline(hist_features, use_density=False)
    summaries.append(summarize(baseline_results, 'Baseline (underpayment)'))

    print("Evaluating time-aware naive baseline (underpayment / handle time) ...")
    baseline_density_results = evaluate_naive_baseline(hist_features, use_density=True)
    summaries.append(summarize(baseline_density_results, 'Baseline (underpayment / hr)'))

    if args.model in ('pointwise', 'all'):
        print("Running leave-one-worklist-out CV: Approach A (Pointwise) ...")
        pointwise_results = leave_one_worklist_out_cv(
            hist_features, feature_cols, PointwiseRanker, model_kwargs=xgb_kwargs, use_density=False,
        )
        summaries.append(summarize(pointwise_results, 'A: Pointwise'))

    if args.model in ('value_density', 'all'):
        print("Running leave-one-worklist-out CV: Approach B (Value Density) ...")
        density_results = leave_one_worklist_out_cv(
            hist_features, feature_cols, ValueDensityRanker, model_kwargs=xgb_kwargs, use_density=True,
        )
        summaries.append(summarize(density_results, 'B: Value Density (selected)'))

    if args.model in ('pairwise', 'all'):
        print("Running leave-one-worklist-out CV: Approach C (Pairwise) ...")
        pairwise_results = evaluate_pairwise_lowo_cv(hist_features, feature_cols, model_kwargs=xgb_kwargs)
        summaries.append(summarize(pairwise_results, 'C: Pairwise'))

    summary_df = pd.DataFrame(summaries)
    print("\n=== Comparison: Baseline vs Approach A vs B vs C ===")
    print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\nTraining final ValueDensityRanker on ALL historical data ...")
    final_model = ValueDensityRanker(**xgb_kwargs)
    X_all = get_feature_matrix(hist_features, feature_cols)
    y_all = hist_features['recovered_amount'].to_numpy(dtype=float)
    final_model.fit(X_all, y_all)

    model_path = os.path.join(args.output_path, 'model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump({'model': final_model, 'feature_cols': feature_cols, 'model_type': 'value_density'}, f)
    print(f"Saved final model to {model_path}")

    importances = final_model.feature_importances()
    top_idx = np.argsort(importances)[::-1][:10]
    print("\nTop 10 feature importances:")
    for i in top_idx:
        print(f"  {feature_cols[i]:<30s} {importances[i]:.4f}")

    summary_path = os.path.join(args.output_path, 'cv_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved CV summary to {summary_path}")


if __name__ == '__main__':
    main()
