"""
Analyze correlation between detected regimes and VIX.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def fetch_vix(period: str = "5y") -> pd.Series:
    """Download VIX data."""
    import yfinance as yf
    vix = yf.download("^VIX", period=period, progress=False)["Close"]
    vix.name = "VIX"
    return vix


def regime_vix_analysis(regimes: pd.Series, vix: pd.Series) -> pd.DataFrame:
    """Compute VIX statistics per regime."""
    aligned = pd.DataFrame({"regime": regimes, "vix": vix}).dropna()

    results = []
    for regime in aligned["regime"].unique():
        mask = aligned["regime"] == regime
        vix_vals = aligned.loc[mask, "vix"]

        results.append({
            "regime": regime,
            "mean_vix": round(vix_vals.mean(), 2),
            "median_vix": round(vix_vals.median(), 2),
            "std_vix": round(vix_vals.std(), 2),
            "min_vix": round(vix_vals.min(), 2),
            "max_vix": round(vix_vals.max(), 2),
            "pct_above_25": round((vix_vals > 25).mean() * 100, 1),
            "n_days": mask.sum(),
        })

    return pd.DataFrame(results).set_index("regime")


def compute_regime_vix_correlation(regimes: pd.Series, vix: pd.Series) -> dict:
    """Compute correlation between regime indicators and VIX."""
    aligned = pd.DataFrame({"regime": regimes, "vix": vix}).dropna()

    correlations = {}

    for regime in aligned["regime"].unique():
        binary = (aligned["regime"] == regime).astype(int)
        corr = binary.corr(aligned["vix"])
        correlations[regime] = round(corr, 3)

    return correlations


def print_analysis(regimes: pd.Series, period: str = "5y") -> None:
    """Print full VIX correlation analysis."""
    vix = fetch_vix(period)

    stats = regime_vix_analysis(regimes, vix)
    correlations = compute_regime_vix_correlation(regimes, vix)

    print(f"\n{'═' * 60}")
    print(f"  VIX vs Detected Regimes")
    print(f"{'═' * 60}")
    print(stats.to_string())
    print(f"\n  Regime-VIX Correlations:")
    for regime, corr in correlations.items():
        print(f"    {regime}: {corr:+.3f}")
    print(f"{'═' * 60}")
