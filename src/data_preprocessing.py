"""
Data loading and preprocessing for the claim ranking project.

Handles: loading raw CSVs, splitting into historical (labeled) vs. current
(unlabeled) claims, and preparing training targets.
"""
import numpy as np
import pandas as pd


def load_data(claims_path, worklists_path):
    """Load the raw claims and worklists CSVs.

    Args:
        claims_path: path to worklist_claims.csv
        worklists_path: path to worklists.csv

    Returns:
        (claims_df, worklists_df)
    """
    claims = pd.read_csv(claims_path)
    worklists = pd.read_csv(worklists_path)
    return claims, worklists


def split_historical_current(claims, worklists):
    """Split claims into historical (labeled, is_historical=1) and current
    (unlabeled, is_historical=0) subsets, using worklists.csv as the source
    of truth for which worklist_ids are historical vs. current.

    Returns:
        (hist_claims, curr_claims)
    """
    hist_ids = set(worklists.loc[worklists['is_historical'] == 1, 'worklist_id'])
    curr_ids = set(worklists.loc[worklists['is_historical'] == 0, 'worklist_id'])

    hist_claims = claims[claims['worklist_id'].isin(hist_ids)].copy()
    curr_claims = claims[claims['worklist_id'].isin(curr_ids)].copy()
    return hist_claims, curr_claims


def get_trainable_claims(hist_claims):
    """Fill NaNs in outcome columns for historical claims so they're ready
    for training. (Historical claims should already be fully labeled; this
    guards against stray missing values.)
    """
    df = hist_claims.copy()
    df['recovered_amount'] = df['recovered_amount'].fillna(0)
    df['relevance_label'] = df['relevance_label'].fillna(0)
    df['dispute_outcome'] = df['dispute_outcome'].fillna('denied')
    return df


def prepare_target(df, target_type):
    """Return a numpy array of target values for training.

    Args:
        df: DataFrame with 'recovered_amount' and/or 'relevance_label' columns
        target_type: 'recovery' or 'relevance'
    """
    if target_type == 'recovery':
        return df['recovered_amount'].to_numpy(dtype=float)
    elif target_type == 'relevance':
        return df['relevance_label'].to_numpy(dtype=float)
    else:
        raise ValueError(f"Unknown target_type: {target_type!r} (expected 'recovery' or 'relevance')")
