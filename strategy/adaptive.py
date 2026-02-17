"""
Regime-adaptive strategy — adjusts parameters based on detected regime.
"""

import logging
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class RegimeParams:
    """Strategy parameters for a specific regime."""
    lookback: int = 20
    threshold: float = 0.02
    position_size_pct: float = 1.0
    stop_loss_pct: float = 0.05
    use_strategy: str = "momentum"


# Default parameter sets per regime
DEFAULT_REGIME_PARAMS = {
    "Bull": RegimeParams(
        lookback=20,
        threshold=0.015,
        position_size_pct=1.0,
        stop_loss_pct=0.07,
        use_strategy="momentum",
    ),
    "Bear": RegimeParams(
        lookback=10,
        threshold=0.03,
        position_size_pct=0.3,
        stop_loss_pct=0.03,
        use_strategy="mean_reversion",
    ),
    "Sideways": RegimeParams(
        lookback=15,
        threshold=0.01,
        position_size_pct=0.5,
        stop_loss_pct=0.04,
        use_strategy="mean_reversion",
    ),
    "Volatile": RegimeParams(
        lookback=5,
        threshold=0.04,
        position_size_pct=0.2,
        stop_loss_pct=0.02,
        use_strategy="none",
    ),
}


class AdaptiveStrategy:
    """Selects strategy and parameters based on current market regime."""

    def __init__(self, regime_params: dict[str, RegimeParams] = None):
        self.regime_params = regime_params or DEFAULT_REGIME_PARAMS
        self.current_regime: str = "Sideways"
        self.current_params: RegimeParams = self.regime_params["Sideways"]

    def update_regime(self, regime: str) -> None:
        if regime != self.current_regime:
            logger.info(f"Regime change: {self.current_regime} → {regime}")
            self.current_regime = regime
            self.current_params = self.regime_params.get(
                regime, self.regime_params["Sideways"]
            )

    def get_signal(self, prices: pd.Series) -> int:
        """Generate signal based on current regime parameters.

        Returns:
            1 = buy, -1 = sell, 0 = hold
        """
        if self.current_params.use_strategy == "none":
            return 0

        if len(prices) < self.current_params.lookback + 1:
            return 0

        lookback = self.current_params.lookback
        threshold = self.current_params.threshold

        if self.current_params.use_strategy == "momentum":
            ret = prices.iloc[-1] / prices.iloc[-lookback] - 1
            if ret > threshold:
                return 1
            elif ret < -threshold:
                return -1

        elif self.current_params.use_strategy == "mean_reversion":
            mean = prices.rolling(lookback).mean().iloc[-1]
            std = prices.rolling(lookback).std().iloc[-1]
            if std == 0:
                return 0
            z = (prices.iloc[-1] - mean) / std
            if z < -1.5:
                return 1
            elif z > 1.0:
                return -1

        return 0

    def get_position_size(self, base_size: int) -> int:
        return int(base_size * self.current_params.position_size_pct)
