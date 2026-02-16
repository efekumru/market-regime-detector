"""
Market Regime Detector — HMM-based regime classification.
Identifies bull, bear, and sideways market regimes from price data.
"""

import argparse
import logging
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Regime Feature Extraction
# ──────────────────────────────────────────────


class RegimeFeatures:
    """Extract features used for regime classification."""

    @staticmethod
    def compute(df: pd.DataFrame, lookback: int = 21) -> pd.DataFrame:
        """Compute regime features from OHLCV data.

        Features:
            - Rolling returns (mean signal)
            - Rolling volatility (risk signal)
            - Volume change ratio (participation signal)
        """
        close = df["Close"]
        volume = df["Volume"]

        features = pd.DataFrame(index=df.index)

        # Log returns
        log_returns = np.log(close / close.shift(1))
        features["return_mean"] = log_returns.rolling(lookback).mean()
        features["return_vol"] = log_returns.rolling(lookback).std()

        # Volume dynamics
        vol_ma = volume.rolling(lookback).mean()
        features["volume_ratio"] = volume / vol_ma.replace(0, np.nan)

        # Price position relative to range
        rolling_high = close.rolling(lookback).max()
        rolling_low = close.rolling(lookback).min()
        price_range = rolling_high - rolling_low
        features["price_position"] = (close - rolling_low) / price_range.replace(
            0, np.nan
        )

        return features.dropna()


# ──────────────────────────────────────────────
# HMM Regime Classifier
# ──────────────────────────────────────────────


@dataclass
class RegimeInfo:
    """Description of a detected regime."""

    id: int
    label: str
    mean_return: float
    mean_volatility: float
    avg_duration_days: float
    frequency_pct: float


class RegimeDetector:
    """Gaussian HMM-based market regime detector."""

    def __init__(self, n_regimes: int = 3, random_state: int = 42):
        self.n_regimes = n_regimes
        self.random_state = random_state
        self.model = None
        self.regime_labels: dict[int, str] = {}

    def fit(self, features: pd.DataFrame) -> "RegimeDetector":
        """Fit the HMM on regime features."""
        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError:
            raise ImportError("Install hmmlearn: pip install hmmlearn")

        X = features.values

        self.model = GaussianHMM(
            n_components=self.n_regimes,
            covariance_type="full",
            n_iter=200,
            random_state=self.random_state,
        )
        self.model.fit(X)

        # Predict regimes
        hidden_states = self.model.predict(X)

        # Label regimes by mean return
        regime_returns = {}
        for state in range(self.n_regimes):
            mask = hidden_states == state
            regime_returns[state] = features["return_mean"][
                features.index[mask]
            ].mean()

        sorted_regimes = sorted(regime_returns.items(), key=lambda x: x[1])

        if self.n_regimes == 3:
            labels = ["Bear", "Sideways", "Bull"]
        elif self.n_regimes == 4:
            labels = ["Bear", "Volatile", "Sideways", "Bull"]
        else:
            labels = [f"Regime {i}" for i in range(self.n_regimes)]

        self.regime_labels = {
            state: label for (state, _), label in zip(sorted_regimes, labels)
        }

        logger.info(f"Fitted HMM with {self.n_regimes} regimes")
        for state, label in self.regime_labels.items():
            logger.info(
                f"  {label}: mean_return={regime_returns[state]:.5f}"
            )

        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        """Predict regime for each observation."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        hidden_states = self.model.predict(features.values)
        labels = [self.regime_labels.get(s, f"Regime {s}") for s in hidden_states]

        return pd.Series(labels, index=features.index, name="regime")

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        """Get regime probabilities for each observation."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        proba = self.model.predict_proba(features.values)
        columns = [self.regime_labels.get(i, f"Regime {i}") for i in range(self.n_regimes)]

        return pd.DataFrame(proba, index=features.index, columns=columns)

    def get_regime_info(
        self, features: pd.DataFrame, regimes: pd.Series
    ) -> list[RegimeInfo]:
        """Compute descriptive statistics for each regime."""
        infos = []

        for regime_id, label in self.regime_labels.items():
            mask = regimes == label
            regime_data = features[mask]

            # Average duration (consecutive days in same regime)
            durations = []
            current_run = 0
            for is_in_regime in mask:
                if is_in_regime:
                    current_run += 1
                elif current_run > 0:
                    durations.append(current_run)
                    current_run = 0
            if current_run > 0:
                durations.append(current_run)

            infos.append(
                RegimeInfo(
                    id=regime_id,
                    label=label,
                    mean_return=round(regime_data["return_mean"].mean() * 252, 4),
                    mean_volatility=round(
                        regime_data["return_vol"].mean() * np.sqrt(252), 4
                    ),
                    avg_duration_days=round(np.mean(durations) if durations else 0, 1),
                    frequency_pct=round(mask.sum() / len(mask) * 100, 1),
                )
            )

        return infos


# ──────────────────────────────────────────────
# Visualization
# ──────────────────────────────────────────────


REGIME_COLORS = {
    "Bull": "#22c55e",
    "Bear": "#ef4444",
    "Sideways": "#eab308",
    "Volatile": "#f97316",
}


def plot_regimes(
    price: pd.Series,
    regimes: pd.Series,
    title: str = "Market Regimes",
    output: str = "charts/regimes.png",
) -> None:
    """Plot price chart colored by regime."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 8), height_ratios=[3, 1], sharex=True
    )
    fig.patch.set_facecolor("#0a0a0b")

    for ax in (ax1, ax2):
        ax.set_facecolor("#111113")
        ax.tick_params(colors="#a1a1aa")
        ax.spines[:].set_color("#27272a")

    # Price with regime background
    aligned_price = price.loc[regimes.index]

    for regime, color in REGIME_COLORS.items():
        mask = regimes == regime
        if mask.any():
            ax1.fill_between(
                regimes.index,
                aligned_price.min() * 0.95,
                aligned_price.max() * 1.05,
                where=mask,
                alpha=0.15,
                color=color,
                label=regime,
            )

    ax1.plot(aligned_price.index, aligned_price.values, color="white", linewidth=0.8)
    ax1.set_title(title, color="white", fontsize=14, fontweight="bold")
    ax1.legend(loc="upper left", facecolor="#1a1a1d", edgecolor="#27272a", labelcolor="white")
    ax1.set_ylabel("Price", color="#a1a1aa")

    # Regime timeline
    regime_numeric = regimes.map(
        {label: i for i, label in enumerate(REGIME_COLORS.keys())}
    ).fillna(-1)
    colors = [REGIME_COLORS.get(r, "#666") for r in regimes]
    ax2.scatter(regimes.index, regime_numeric, c=colors, s=2, alpha=0.8)
    ax2.set_ylabel("Regime", color="#a1a1aa")
    ax2.set_yticks(range(len(REGIME_COLORS)))
    ax2.set_yticklabels(list(REGIME_COLORS.keys()), fontsize=9)

    plt.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Chart saved to {output}")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Market Regime Detector"
    )
    parser.add_argument("--ticker", type=str, default="SPY")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--n-regimes", type=int, default=3)
    parser.add_argument("--output", type=str, default="charts/regimes.png")

    args = parser.parse_args()

    # Download data
    import yfinance as yf

    logger.info(f"Downloading {args.ticker} ({args.period})")
    df = yf.download(args.ticker, period=args.period, progress=False)

    # Extract features
    features = RegimeFeatures.compute(df)
    logger.info(f"Extracted features: {features.shape}")

    # Fit & predict
    detector = RegimeDetector(n_regimes=args.n_regimes)
    detector.fit(features)
    regimes = detector.predict(features)

    # Regime info
    infos = detector.get_regime_info(features, regimes)
    print(f"\n{'═'*60}")
    print(f"  Market Regime Analysis: {args.ticker}")
    print(f"{'═'*60}")
    for info in infos:
        emoji = {"Bull": "🟢", "Bear": "🔴", "Sideways": "🟡", "Volatile": "🟠"}.get(
            info.label, "⚪"
        )
        print(
            f"  {emoji} {info.label:10s} | "
            f"Ann. Return: {info.mean_return:+.2%} | "
            f"Volatility: {info.mean_volatility:.2%} | "
            f"Avg Duration: {info.avg_duration_days:.0f}d | "
            f"Freq: {info.frequency_pct:.1f}%"
        )
    print(f"{'═'*60}")

    # Current regime
    current = regimes.iloc[-1]
    proba = detector.predict_proba(features).iloc[-1]
    print(f"\n  Current Regime: {current} (confidence: {proba[current]:.1%})")

    # Plot
    plot_regimes(df["Close"], regimes, f"{args.ticker} — Regime Detection", args.output)


if __name__ == "__main__":
    main()
