"""
Tests for HMM regime detector.
"""

import numpy as np
import pandas as pd
import pytest


def make_synthetic_regimes(n: int = 500) -> pd.DataFrame:
    """Generate synthetic data with clear regime structure."""
    np.random.seed(42)
    dates = pd.bdate_range("2020-01-01", periods=n)

    # Bull regime (first 200 days)
    bull = np.random.normal(0.001, 0.01, 200)
    # Bear regime (next 150 days)
    bear = np.random.normal(-0.002, 0.02, 150)
    # Sideways (last 150 days)
    sideways = np.random.normal(0.0, 0.005, 150)

    returns = np.concatenate([bull, bear, sideways])
    prices = 100 * np.exp(np.cumsum(returns))

    return pd.DataFrame({
        "Open": prices * (1 + np.random.randn(n) * 0.001),
        "High": prices * (1 + abs(np.random.randn(n) * 0.005)),
        "Low": prices * (1 - abs(np.random.randn(n) * 0.005)),
        "Close": prices,
        "Volume": np.random.randint(1_000_000, 10_000_000, n),
    }, index=dates)


class TestRegimeFeatures:
    def test_features_shape(self):
        from regime.features import RegimeFeatures
        df = make_synthetic_regimes()
        features = RegimeFeatures.compute(df)

        assert len(features) < len(df)  # dropna removes some rows
        assert len(features.columns) > 5

    def test_no_nan_in_output(self):
        from regime.features import RegimeFeatures
        df = make_synthetic_regimes()
        features = RegimeFeatures.compute(df)

        assert features.isna().sum().sum() == 0


class TestRegimeDetector:
    def test_fit_predict(self):
        from regime.features import RegimeFeatures
        from regime.hmm import RegimeDetector

        df = make_synthetic_regimes()
        features = RegimeFeatures.compute(df)

        detector = RegimeDetector(n_regimes=3)
        detector.fit(features)
        regimes = detector.predict(features)

        assert len(regimes) == len(features)
        assert set(regimes.unique()).issubset({"Bull", "Bear", "Sideways"})

    def test_predict_proba_sums_to_one(self):
        from regime.features import RegimeFeatures
        from regime.hmm import RegimeDetector

        df = make_synthetic_regimes()
        features = RegimeFeatures.compute(df)

        detector = RegimeDetector(n_regimes=3)
        detector.fit(features)
        proba = detector.predict_proba(features)

        row_sums = proba.sum(axis=1)
        np.testing.assert_array_almost_equal(row_sums, 1.0, decimal=5)

    def test_regime_info(self):
        from regime.features import RegimeFeatures
        from regime.hmm import RegimeDetector

        df = make_synthetic_regimes()
        features = RegimeFeatures.compute(df)

        detector = RegimeDetector(n_regimes=3)
        detector.fit(features)
        regimes = detector.predict(features)
        infos = detector.get_regime_info(features, regimes)

        assert len(infos) == 3
        labels = [i.label for i in infos]
        assert "Bull" in labels
        assert "Bear" in labels

    def test_unfitted_raises(self):
        from regime.hmm import RegimeDetector
        detector = RegimeDetector()
        with pytest.raises(ValueError):
            detector.predict(pd.DataFrame())
