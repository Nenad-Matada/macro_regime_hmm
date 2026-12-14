# Cross-Asset Regime Detection with Hidden Markov Models

Detects macro risk regimes in an Asian FX carry basket using a Gaussian HMM, with **causal (forward-filtered) regime probabilities** and a regime-conditioned backtest.

### Quick Results
Regime-conditioned overlay cuts max drawdown from −9.2% to −7.5% and vol by 26% vs unconditional Asian FX carry.

## What this does

1. Builds stationary features from Asian FX (INR, IDR, JPY) and US yield data
2. Fits a 2-state Gaussian HMM on a **rolling expanding window** (no look-ahead)
3. Computes **forward-filtered** regime probabilities — `P(regime_t | data_{1:t})`, causally valid
4. Backtests an Asian FX carry basket with regime-probability-scaled position sizing

## Key design choices (institutional-grade)

- **Stationary features only** — log returns, 20d realized vol, US 10Y–2Y spread. No raw prices.
- **No look-ahead bias** — expanding window refit every 5 days; regime on day `t` uses only data up to `t`.
- **Forward filtering, not smoothing** — `hmm_filter.py` implements the forward algorithm explicitly. `hmmlearn.predict_proba()` uses forward-backward smoothing, which peeks at future data and is invalid for backtesting.
- **State reordering per refit** — states are reordered by mean `basket_vol` after each fit so "risk-on" and "risk-off" labels are consistent across refits.
- **Carry leg included** — daily P&L = spot FX return + interest rate differential / 252. Spot-only FX returns are not a carry trade.
- **Transaction costs** — 5bps per leg per regime switch.

## Results

| Metric | Unconditional carry | Regime-conditioned |
|---|---|---|
| Annualized return | 4.38% | 1.46% |
| Annualized vol | 5.01% | 3.69% |
| Sharpe | 0.88 | 0.40 |
| Max drawdown | −9.18% | −7.46% |

**Interpretation:** the regime overlay reduces volatility by 26% and max drawdown by 19%, at the cost of lower return. The signal is a **risk-management tool**, not a return enhancer — the correct framing for a regime overlay.

![Backtest](regime_backtest.png)

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

```

Add your FRED API key to `.env` (copy `.env.example` and fill in):

```bash
FRED_API_KEY=your_key_here
```

## Run

```bash
python main.py
```

Outputs:
- `regime_backtest.png` — 3-panel chart (cumulative returns, regime probability, strategy drawdown)
- `results/metrics.csv` — performance statistics

## Project structure

```
macro_regime_hmm/
├── data_loader.py      # stationary feature construction
├── hmm_filter.py       # forward filtering (causal regime probabilities)
├── regime_labeler.py   # rolling expanding-window HMM fitting + state reordering
├── backtest.py         # carry basket + regime-conditioned backtest
├── main.py             # orchestration
├── requirements.txt
└── research_note.md    # 2-page write-up
```

## Data sources

- FX: `yfinance` (`USDINR=X`, `USDIDR=X`, `USDJPY=X`)
- Yield spread: FRED `T10Y2Y`
- Short rates: FRED `INDIR3TIB01STM`, `IR3TIB01IDM156N`, `IR3TIB01JPM156N`

## License

MIT — see [LICENSE](LICENSE).