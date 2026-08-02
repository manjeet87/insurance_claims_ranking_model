"""
Apply the trained model to rank the current worklists (WL-025 to WL-040).

Usage:
    python src/predict.py --model_path outputs/model.pkl --data_path .
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import OUTPUT_DIR, ANALYST_DAILY_HOURS
from data_preprocessing import load_data, split_historical_current
from feature_engineering import engineer_features, get_feature_matrix


def rank_worklist(group, model, feature_cols):
    """Score and rank one worklist's claims, returning a DataFrame sorted
    by score descending with rank / cumulative time / fits_in_day columns.
    """
    X = get_feature_matrix(group, feature_cols)
    predicted_recovery = np.clip(model.predict(X), a_min=0, a_max=None)
    handle_times = group['handle_time_hrs'].to_numpy(dtype=float)
    scores = model.rank(X, handle_times)

    out = group[['worklist_id', 'claim_id', 'handle_time_hrs']].copy()
    out['predicted_recovery'] = predicted_recovery
    out['score'] = scores
    out = out.sort_values('score', ascending=False).reset_index(drop=True)
    out['rank'] = np.arange(1, len(out) + 1)
    out['cumulative_time'] = out['handle_time_hrs'].cumsum()
    out['fits_in_day'] = out['cumulative_time'] <= ANALYST_DAILY_HOURS
    return out


def summarize_worklist(ranked):
    top5 = ranked[ranked['rank'] <= 5]
    total_predicted_recovery = ranked['predicted_recovery'].sum()
    top5_predicted_recovery = top5['predicted_recovery'].sum()
    top5_fraction = (top5_predicted_recovery / total_predicted_recovery) if total_predicted_recovery > 0 else 0.0
    return {
        'worklist_id': ranked['worklist_id'].iloc[0],
        'num_claims': len(ranked),
        'total_predicted_recovery': total_predicted_recovery,
        'top5_predicted_recovery': top5_predicted_recovery,
        'top5_recovery_fraction': top5_fraction,
        'top5_total_hours': top5['handle_time_hrs'].sum(),
        'claims_fit_in_day': int(ranked['fits_in_day'].sum()),
    }


def main():
    parser = argparse.ArgumentParser(description='Rank current worklists using a trained model.')
    parser.add_argument('--model_path', default=str(OUTPUT_DIR / 'model.pkl'))
    parser.add_argument('--data_path', default='.')
    parser.add_argument('--output_path', default=str(OUTPUT_DIR))
    args = parser.parse_args()

    os.makedirs(args.output_path, exist_ok=True)

    with open(args.model_path, 'rb') as f:
        artifact = pickle.load(f)
    model = artifact['model']
    feature_cols = artifact['feature_cols']
    print(f"Loaded {artifact['model_type']} model from {args.model_path}")

    claims_path = os.path.join(args.data_path, 'worklist_claims.csv')
    worklists_path = os.path.join(args.data_path, 'worklists.csv')
    claims, worklists = load_data(claims_path, worklists_path)
    _, curr_claims = split_historical_current(claims, worklists)
    print(f"Ranking {len(curr_claims)} claims across {curr_claims['worklist_id'].nunique()} current worklists ...")

    curr_features, _ = engineer_features(curr_claims)

    ranked_frames = []
    summary_rows = []
    for worklist_id, group in curr_features.groupby('worklist_id'):
        ranked = rank_worklist(group, model, feature_cols)
        ranked_frames.append(ranked)
        summary_rows.append(summarize_worklist(ranked))

    ranked_all = pd.concat(ranked_frames, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows).sort_values('worklist_id').reset_index(drop=True)

    ranked_path = os.path.join(args.output_path, 'ranked_worklists.csv')
    summary_path = os.path.join(args.output_path, 'worklist_summary.csv')
    ranked_all.to_csv(ranked_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved ranked worklists to {ranked_path}")
    print(f"Saved worklist summary to {summary_path}")

    print("\nTop 5 claims per worklist (first 3 worklists shown):")
    for worklist_id in sorted(curr_features['worklist_id'].unique())[:3]:
        top5 = ranked_all[(ranked_all['worklist_id'] == worklist_id) & (ranked_all['rank'] <= 5)]
        print(f"\n{worklist_id}:")
        print(top5[['rank', 'claim_id', 'predicted_recovery', 'handle_time_hrs', 'score']].to_string(index=False))

    print("\nTop-5 recovery capture fraction by worklist:")
    print(summary_df[['worklist_id', 'top5_recovery_fraction']].to_string(index=False))


if __name__ == '__main__':
    main()
