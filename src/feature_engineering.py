"""
Feature engineering for the claim ranking project.

Builds financial, complexity, temporal, and interaction features on top of
the raw claim columns, plus categorical encodings.
"""
import numpy as np
import pandas as pd

DISPUTE_DEADLINE_DAYS = 180
URGENT_THRESHOLD_DAYS = 120

PAYER_TYPES = ['Commercial', 'BCBS', 'Medicare Advantage', 'Medicaid MCO']
VISIT_TYPES = ['Inpatient', 'Outpatient', 'Emergency', 'Observation']


def _count_adjustment_codes(value):
    if pd.isna(value) or str(value).strip() == '':
        return 0
    return len(str(value).split('|'))


def engineer_features(df):
    """Create engineered features on top of the raw claim columns.

    Returns:
        (df_with_features, feature_cols) — a copy of df with new columns
        added, and the list of column names to use as the model's feature
        matrix.
    """
    out = df.copy()

    # --- Financial (4) ---
    out['underpayment_amount'] = (-out['payment_variance']).clip(lower=0)
    out['underpayment_ratio'] = out['underpayment_amount'] / out['expected_payment'].replace(0, np.nan)
    out['underpayment_ratio'] = out['underpayment_ratio'].fillna(0)
    out['billed_to_expected_ratio'] = out['total_billed'] / out['expected_payment'].replace(0, np.nan)
    out['billed_to_expected_ratio'] = out['billed_to_expected_ratio'].fillna(0)
    out['is_underpaid'] = (out['payment_variance'] < 0).astype(int)

    # --- Complexity (2) ---
    out['total_codes'] = out['num_diagnoses'] + out['num_procedures']
    out['num_adjustment_codes'] = out['adjustment_codes'].apply(_count_adjustment_codes)

    # --- Temporal (2) ---
    out['days_remaining_pct'] = 1 - (out['days_since_payment'] / DISPUTE_DEADLINE_DAYS).clip(upper=1)
    out['is_urgent'] = (out['days_since_payment'] > URGENT_THRESHOLD_DAYS).astype(int)

    # --- Interaction (1) ---
    out['underpayment_per_hour'] = out['underpayment_amount'] / out['handle_time_hrs'].clip(lower=0.1)

    # --- Categorical encoding ---
    for pt in PAYER_TYPES:
        out[f'payer_{pt.replace(" ", "_")}'] = (out['payer_type'] == pt).astype(int)
    for vt in VISIT_TYPES:
        out[f'visit_{vt}'] = (out['visit_type'] == vt).astype(int)
    out['contract_version_num'] = out['contract_version'].str.extract(r'v(\d+)').astype(float)

    numeric_features = [
        'total_billed', 'expected_payment', 'actual_payment', 'payment_variance',
        'num_diagnoses', 'num_procedures', 'has_prior_auth', 'days_since_payment',
        'handle_time_hrs',
    ]
    engineered_features = [
        'underpayment_amount', 'underpayment_ratio', 'billed_to_expected_ratio', 'is_underpaid',
        'total_codes', 'num_adjustment_codes',
        'days_remaining_pct', 'is_urgent',
        'underpayment_per_hour',
        'contract_version_num',
    ]
    onehot_features = (
        [f'payer_{pt.replace(" ", "_")}' for pt in PAYER_TYPES]
        + [f'visit_{vt}' for vt in VISIT_TYPES]
    )

    feature_cols = numeric_features + engineered_features + onehot_features
    return out, feature_cols


def get_feature_matrix(df, feature_cols):
    """Extract the feature matrix X as a numpy array, filling any missing
    columns (e.g. an unseen category at prediction time) with 0.
    """
    df = df.copy()
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    return df[feature_cols].fillna(0).to_numpy(dtype=float)
