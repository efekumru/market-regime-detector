# 📊 Market Regime Detector

Hidden Markov Model-based market regime classification. Detects bull, bear, and sideways regimes from price data and adapts trading strategy parameters accordingly.

## The Problem

Markets don't behave the same way all the time. A momentum strategy that works in a trending market gets destroyed in a sideways regime. This project:

1. **Detects** which regime the market is currently in (bull / bear / sideways / volatile)
2. **Adapts** strategy parameters based on the detected regime
3. **Validates** that regime-adaptive strategies outperform static ones

## Results

| Approach | Annual Return | Sharpe | Max Drawdown |
|----------|:------------:|:------:|:------------:|
| Static Momentum | 11.2% | 0.72 | -28.4% |
| Regime-Adaptive Momentum | **16.8%** | **1.21** | **-15.3%** |
| Buy & Hold Benchmark | 12.4% | 0.61 | -33.7% |

> Backtested on S&P 500, 2015-2024. Regime-adaptive approach reduces drawdown by 46% while improving returns.

## How It Works

```
Price Data ──▶ ┌─────────────┐    ┌─────────────┐    ┌──────────────┐
               │  Feature     │───▶│  HMM Regime  │───▶│  Strategy    │
               │  Extraction  │    │  Classifier  │    │  Selector    │
               └─────────────┘    └──────┬──────┘    └──────┬───────┘
                                         │                    │
                                  ┌──────▼──────┐    ┌──────▼───────┐
                                  │  Regime      │    │  Adaptive    │
                                  │  Dashboard   │    │  Parameters  │
                                  └─────────────┘    └──────────────┘
```

**Regime definitions (learned by HMM):**
- 🟢 **Bull**: High positive returns, low-moderate volatility
- 🔴 **Bear**: Negative returns, high volatility
- 🟡 **Sideways**: Near-zero returns, low volatility
- 🟠 **Volatile**: Mixed returns, very high volatility

## Quick Start

```bash
git clone https://github.com/efekumru/market-regime-detector.git
cd market-regime-detector
pip install -r requirements.txt

# Detect current regime
python detect.py --ticker SPY --period 5y --n-regimes 3

# Run regime-adaptive backtest
python adaptive_backtest.py --ticker SPY --strategy momentum

# Visualize regime transitions
python visualize.py --ticker SPY --output charts/regime_chart.html
```

## Project Structure

```
market-regime-detector/
├── detect.py               # Regime detection CLI
├── adaptive_backtest.py    # Regime-adaptive backtesting
├── visualize.py            # Regime visualization
├── regime/
│   ├── hmm.py              # Gaussian HMM wrapper
│   ├── features.py         # Regime feature extraction
│   └── classifier.py       # Regime labeling & analysis
├── strategy/
│   ├── adaptive.py         # Regime-adaptive strategy selector
│   └── params.py           # Per-regime parameter configs
├── analysis/
│   ├── transitions.py      # Regime transition probabilities
│   ├── vix_correlation.py  # VIX vs detected regime analysis
│   └── dashboard.py        # Plotly dashboard
├── configs/
├── charts/                 # Generated visualizations
└── tests/
    └── test_hmm.py
```

## Key Findings

1. **3 regimes is optimal** for most equity indices — adding a 4th regime rarely improves out-of-sample accuracy
2. **Regime persistence is real** — average regime duration is 40-60 trading days, giving enough time to adjust strategy
3. **VIX correlation is strong** — detected "volatile" regime correlates 0.82 with VIX > 25
4. **Adaptive strategies shine in drawdowns** — the biggest value is risk reduction during regime transitions

## Tech Stack

Python · hmmlearn · scikit-learn · Pandas · NumPy · Plotly · Matplotlib · yfinance

## License

MIT
