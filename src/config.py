"""
Configuration and constants for the claim ranking project.
"""
import os
from pathlib import Path

# Paths — data files are at project root (not in a data/ subfolder)
PROJECT_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Model parameters
RANDOM_SEED = 42
ANALYST_DAILY_HOURS = 8.0

# Historical worklists (for training): WL-001 to WL-024
HISTORICAL_WORKLISTS = [f"WL-{i:03d}" for i in range(1, 25)]
# Current worklists (for prediction): WL-025 to WL-040
CURRENT_WORKLISTS = [f"WL-{i:03d}" for i in range(25, 41)]

# Feature columns (raw numeric)
NUMERIC_FEATURES = [
    'total_billed', 'expected_payment', 'actual_payment', 'payment_variance',
    'num_diagnoses', 'num_procedures', 'has_prior_auth', 'days_since_payment',
    'handle_time_hrs'
]

CATEGORICAL_FEATURES = ['payer_type', 'visit_type', 'contract_version']
