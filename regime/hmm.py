"""
Gaussian HMM wrapper for regime detection.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class RegimeInfo:
    id: int
    label: str
    mean_return: float
    mean_volatility: float
    avg_duration_days: float
    frequency_pct: float


class RegimeDetector:
    """Fit a Gaussian HMM to classify market regimes."""

    def __init__(self, n_regimes: int = 3, random_state: int = 42):
        self.n_regimes = n_regimes
        self.random_state = random_state
        self.model = None
        self.regime_labels: dict[int, str] = {}

    def fit(self, features: pd.DataFrame) -> "RegimeDetector":
        from hmmlearn.hmm import GaussianHMM

        X = features.values
        self.model = GaussianHMM(
            n_components=self.n_regimes,
            covariance_type="full",
            n_iter=200,
            random_state=self.random_state,
        )
        self.model.fit(X)

        hidden_states = self.model.predict(X)

        # Label regimes by ascending mean return
        regime_returns = {}
        for state in range(self.n_regimes):
            mask = hidden_states == state
            regime_returns[state] = features["return_mean"][features.index[mask]].mean()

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
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        if self.model is None:
            raise ValueError("Call fit() first")
        states = self.model.predict(features.values)
        labels = [self.regime_labels.get(s, f"R{s}") for s in states]
        return pd.Series(labels, index=features.index, name="regime")

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        if self.model is None:
            raise ValueError("Call fit() first")
        proba = self.model.predict_proba(features.values)
        cols = [self.regime_labels.get(i, f"R{i}") for i in range(self.n_regimes)]
        return pd.DataFrame(proba, index=features.index, columns=cols)

    def get_regime_info(self, features: pd.DataFrame, regimes: pd.Series) -> list[RegimeInfo]:
        infos = []
        for regime_id, label in self.regime_labels.items():
            mask = regimes == label
            data = features[mask]

            durations = []
            run = 0
            for val in mask:
                if val:
                    run += 1
                elif run > 0:
                    durations.append(run)
                    run = 0
            if run > 0:
                durations.append(run)

            infos.append(RegimeInfo(
                id=regime_id,
                label=label,
                mean_return=round(data["return_mean"].mean() * 252, 4),
                mean_volatility=round(data["return_vol"].mean() * np.sqrt(252), 4),
                avg_duration_days=round(np.mean(durations) if durations else 0, 1),
                frequency_pct=round(mask.sum() / len(mask) * 100, 1),
            ))
        return infos
