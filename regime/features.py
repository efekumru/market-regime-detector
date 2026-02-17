"""
Feature extraction for regime classification.
"""

import numpy as np
import pandas as pd


class RegimeFeatures:
    """Extract features that characterize market regimes."""

    @staticmethod
    def compute(df: pd.DataFrame, lookback: int = 21) -> pd.DataFrame:
        close = df["Close"]
        volume = df["Volume"]

        features = pd.DataFrame(index=df.index)

        # Return dynamics
        log_returns = np.log(close / close.shift(1))
        features["return_mean"] = log_returns.rolling(lookback).mean()
        features["return_vol"] = log_returns.rolling(lookback).std()
        features["return_skew"] = log_returns.rolling(lookback).skew()

        # Volume dynamics
        vol_ma = volume.rolling(lookback).mean()
        features["volume_ratio"] = volume / vol_ma.replace(0, np.nan)
        features["volume_std"] = volume.rolling(lookback).std() / vol_ma.replace(0, np.nan)

        # Price position
        rolling_high = close.rolling(lookback).max()
        rolling_low = close.rolling(lookback).min()
        price_range = rolling_high - rolling_low
        features["price_position"] = (close - rolling_low) / price_range.replace(0, np.nan)

        # Trend strength
        sma_short = close.rolling(10).mean()
        sma_long = close.rolling(lookback).mean()
        features["trend_strength"] = (sma_short - sma_long) / sma_long.replace(0, np.nan)

        # Realized volatility ratio (short vs long)
        vol_short = log_returns.rolling(5).std()
        vol_long = log_returns.rolling(lookback).std()
        features["vol_ratio"] = vol_short / vol_long.replace(0, np.nan)

        return features.dropna()
