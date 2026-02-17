"""
Regime transition probability analysis.
"""

import numpy as np
import pandas as pd


def compute_transition_matrix(regimes: pd.Series) -> pd.DataFrame:
    """Compute regime transition probability matrix."""
    labels = sorted(regimes.unique())
    n = len(labels)
    label_to_idx = {label: i for i, label in enumerate(labels)}

    counts = np.zeros((n, n))
    for i in range(len(regimes) - 1):
        current = label_to_idx[regimes.iloc[i]]
        next_regime = label_to_idx[regimes.iloc[i + 1]]
        counts[current][next_regime] += 1

    # Normalize rows to probabilities
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    probs = counts / row_sums

    return pd.DataFrame(probs, index=labels, columns=labels).round(3)


def regime_durations(regimes: pd.Series) -> pd.DataFrame:
    """Compute duration statistics for each regime."""
    results = []

    for label in sorted(regimes.unique()):
        durations = []
        run = 0
        for val in regimes:
            if val == label:
                run += 1
            elif run > 0:
                durations.append(run)
                run = 0
        if run > 0:
            durations.append(run)

        if durations:
            results.append({
                "regime": label,
                "avg_duration": round(np.mean(durations), 1),
                "median_duration": round(np.median(durations), 1),
                "min_duration": min(durations),
                "max_duration": max(durations),
                "n_episodes": len(durations),
            })

    return pd.DataFrame(results).set_index("regime")


def print_transition_analysis(regimes: pd.Series) -> None:
    """Print transition matrix and duration stats."""
    matrix = compute_transition_matrix(regimes)
    durations = regime_durations(regimes)

    print(f"\n{'═' * 50}")
    print(f"  Transition Probability Matrix")
    print(f"{'═' * 50}")
    print(matrix.to_string())

    print(f"\n{'═' * 50}")
    print(f"  Regime Duration Statistics (trading days)")
    print(f"{'═' * 50}")
    print(durations.to_string())
