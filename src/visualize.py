"""
Generate EDA plots supporting the Step 2 findings.

Usage:
    python src/visualize.py --data_path . --output_path outputs/figures/
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import ANALYST_DAILY_HOURS
from data_preprocessing import load_data, split_historical_current

sns.set_style('whitegrid')


def plot_recovery_distribution(hist_claims, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    recovered = hist_claims.loc[hist_claims['dispute_outcome'] == 'recovered', 'recovered_amount']
    axes[0].hist(recovered, bins=30, color='steelblue', edgecolor='white')
    axes[0].axvline(recovered.median(), color='crimson', linestyle='--', label=f'Median = ${recovered.median():,.0f}')
    axes[0].set_title('Distribution of Recovered Amount\n(recovered claims only)')
    axes[0].set_xlabel('Recovered Amount ($)')
    axes[0].set_ylabel('Count')
    axes[0].legend()

    for label, color in zip([1, 2, 3], ['gold', 'darkorange', 'firebrick']):
        subset = hist_claims.loc[hist_claims['relevance_label'] == label, 'recovered_amount']
        axes[1].hist(subset, bins=20, alpha=0.5, label=f'relevance={label}', color=color)
    axes[1].set_title('Recovered Amount by Relevance Label')
    axes[1].set_xlabel('Recovered Amount ($)')
    axes[1].set_ylabel('Count')
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_recovery_by_payer(hist_claims, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    is_recovered = (hist_claims['dispute_outcome'] == 'recovered').astype(int)
    grouped = is_recovered.groupby(hist_claims['payer_type'])
    rate = grouped.mean()
    counts = grouped.size()
    rate = rate.sort_values(ascending=False)

    bars = axes[0].bar(rate.index, rate.values, color='seagreen')
    for bar, payer in zip(bars, rate.index):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'n={counts[payer]}', ha='center', fontsize=9)
    axes[0].set_title('Recovery Rate by Payer Type')
    axes[0].set_ylabel('Recovery Rate')
    axes[0].tick_params(axis='x', rotation=30)

    avg_recovered = hist_claims.loc[hist_claims['dispute_outcome'] == 'recovered'].groupby('payer_type')['recovered_amount'].mean()
    avg_recovered = avg_recovered.reindex(rate.index)
    axes[1].bar(avg_recovered.index, avg_recovered.values, color='slateblue')
    axes[1].set_title('Avg Recovered Amount by Payer Type\n(successful disputes only)')
    axes[1].set_ylabel('Avg Recovered Amount ($)')
    axes[1].tick_params(axis='x', rotation=30)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_recovery_by_days(hist_claims, output_path):
    fig, ax = plt.subplots(figsize=(9, 5))

    bins = list(range(0, 181, 30))
    labels = [f'{bins[i]}-{bins[i+1]}' for i in range(len(bins) - 1)]
    df = hist_claims.copy()
    df['days_bin'] = pd.cut(df['days_since_payment'], bins=bins, labels=labels, include_lowest=True)
    is_recovered = (df['dispute_outcome'] == 'recovered').astype(int)
    rate = is_recovered.groupby(df['days_bin'], observed=True).mean()

    norm = plt.Normalize(rate.min(), rate.max())
    colors = plt.cm.RdYlGn(norm(rate.values))
    ax.bar(rate.index.astype(str), rate.values, color=colors, edgecolor='white')
    ax.set_title('Recovery Rate by Days Since Payment')
    ax.set_xlabel('Days Since Payment')
    ax.set_ylabel('Recovery Rate')
    ax.tick_params(axis='x', rotation=30)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_time_pressure(claims, worklists, output_path):
    fig, ax = plt.subplots(figsize=(12, 5))

    wl = worklists.sort_values('total_handle_time_hrs', ascending=False)
    colors = ['firebrick' if v > ANALYST_DAILY_HOURS else 'seagreen' for v in wl['total_handle_time_hrs']]
    ax.bar(wl['worklist_id'], wl['total_handle_time_hrs'], color=colors)
    ax.axhline(ANALYST_DAILY_HOURS, color='black', linestyle='--', linewidth=1.5,
               label=f'Analyst capacity ({ANALYST_DAILY_HOURS}h)')
    ax.set_title('Total Handle Time per Worklist vs. Analyst Capacity')
    ax.set_xlabel('Worklist')
    ax.set_ylabel('Total Handle Time (hrs)')
    ax.tick_params(axis='x', rotation=90, labelsize=7)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Generate EDA visualizations.')
    parser.add_argument('--data_path', default='.')
    parser.add_argument('--output_path', default='outputs/figures/')
    args = parser.parse_args()

    os.makedirs(args.output_path, exist_ok=True)

    claims_path = os.path.join(args.data_path, 'worklist_claims.csv')
    worklists_path = os.path.join(args.data_path, 'worklists.csv')
    claims, worklists = load_data(claims_path, worklists_path)
    hist_claims, _ = split_historical_current(claims, worklists)

    plot_recovery_distribution(hist_claims, os.path.join(args.output_path, 'recovery_distribution.png'))
    plot_recovery_by_payer(hist_claims, os.path.join(args.output_path, 'recovery_by_payer.png'))
    plot_recovery_by_days(hist_claims, os.path.join(args.output_path, 'recovery_by_days.png'))
    plot_time_pressure(claims, worklists, os.path.join(args.output_path, 'time_pressure.png'))

    print(f"Saved 4 figures to {args.output_path}")


if __name__ == '__main__':
    main()
