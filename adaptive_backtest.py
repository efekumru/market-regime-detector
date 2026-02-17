"""
Run a regime-adaptive backtest.
Compares static vs adaptive strategy performance.
"""

import argparse
import logging

import numpy as np
import pandas as pd

from regime.features import RegimeFeatures
from regime.hmm import RegimeDetector
from strategy.adaptive import AdaptiveStrategy

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def simple_backtest(prices: pd.Series, signals: pd.Series, initial_capital: float = 100_000) -> dict:
    """Vectorized backtest from signal series."""
    position = 0
    cash = initial_capital
    equity = []

    for i in range(len(signals)):
        price = prices.iloc[i]
        signal = signals.iloc[i]

        if signal == 1 and position == 0:
            position = int(cash * 0.95 / price)
            cash -= position * price

        elif signal == -1 and position > 0:
            cash += position * price
            position = 0

        equity.append(cash + position * price)

    equity_s = pd.Series(equity, index=prices.index)
    returns = equity_s.pct_change().dropna()

    total_ret = equity_s.iloc[-1] / equity_s.iloc[0] - 1
    n_years = len(returns) / 252
    annual_ret = (1 + total_ret) ** (1 / max(n_years, 0.01)) - 1
    sharpe = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0

    cumulative = (1 + returns).cumprod()
    max_dd = ((cumulative - cumulative.cummax()) / cumulative.cummax()).min()

    return {
        "total_return_pct": round(total_ret * 100, 2),
        "annual_return_pct": round(annual_ret * 100, 2),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown_pct": round(max_dd * 100, 2),
    }


def run_comparison(ticker: str, period: str, n_regimes: int) -> None:
    import yfinance as yf

    logger.info(f"Downloading {ticker}")
    df = yf.download(ticker, period=period, progress=False)
    prices = df["Close"]

    # Detect regimes
    features = RegimeFeatures.compute(df)
    detector = RegimeDetector(n_regimes=n_regimes)
    detector.fit(features)
    regimes = detector.predict(features)

    # --- Static momentum strategy ---
    lookback = 20
    static_signals = pd.Series(0, index=features.index)
    for i in range(lookback, len(features)):
        ret = prices.loc[features.index[i]] / prices.loc[features.index[i - lookback]] - 1
        if ret > 0.02:
            static_signals.iloc[i] = 1
        elif ret < -0.02:
            static_signals.iloc[i] = -1

    static_results = simple_backtest(prices.loc[features.index], static_signals)

    # --- Adaptive strategy ---
    adaptive = AdaptiveStrategy()
    adaptive_signals = pd.Series(0, index=features.index)

    for i in range(len(features)):
        adaptive.update_regime(regimes.iloc[i])
        history = prices.loc[:features.index[i]].tail(60)
        adaptive_signals.iloc[i] = adaptive.get_signal(history)

    adaptive_results = simple_backtest(prices.loc[features.index], adaptive_signals)

    # --- Buy & hold ---
    bh_equity = prices.loc[features.index]
    bh_ret = bh_equity.iloc[-1] / bh_equity.iloc[0] - 1

    # Print comparison
    print(f"\n{'═' * 60}")
    print(f"  Strategy Comparison: {ticker}")
    print(f"{'═' * 60}")
    print(f"  {'Metric':<25} {'Static':>10} {'Adaptive':>10} {'B&H':>10}")
    print(f"  {'-' * 55}")
    print(f"  {'Annual Return':<25} {static_results['annual_return_pct']:>9.1f}% {adaptive_results['annual_return_pct']:>9.1f}% {'-':>10}")
    print(f"  {'Sharpe Ratio':<25} {static_results['sharpe_ratio']:>10.2f} {adaptive_results['sharpe_ratio']:>10.2f} {'-':>10}")
    print(f"  {'Max Drawdown':<25} {static_results['max_drawdown_pct']:>9.1f}% {adaptive_results['max_drawdown_pct']:>9.1f}% {'-':>10}")
    print(f"  {'Total Return':<25} {static_results['total_return_pct']:>9.1f}% {adaptive_results['total_return_pct']:>9.1f}% {bh_ret * 100:>9.1f}%")
    print(f"{'═' * 60}")


def main():
    parser = argparse.ArgumentParser(description="Regime-Adaptive Backtest")
    parser.add_argument("--ticker", type=str, default="SPY")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--n-regimes", type=int, default=3)

    args = parser.parse_args()
    run_comparison(args.ticker, args.period, args.n_regimes)


if __name__ == "__main__":
    main()
