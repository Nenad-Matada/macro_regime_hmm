# Cross-Asset Regime Detection with Hidden Markov Models
### A causal, forward-filtered approach to Asian FX carry risk management

## Summary

We detect macro risk regimes in an Asian FX carry basket (long INR/IDR, short JPY) using a 2-state Gaussian HMM on stationary features. Regime probabilities are computed via **explicit forward filtering** — `P(regime_t | data_{1:t})` — making them causally valid for backtesting. A regime-probability-scaled overlay reduces volatility by 26% and max drawdown by 19% versus an unconditional carry basket, at the cost of lower return. The signal is a risk-management tool, not a return enhancer.

## Method

**Features (all stationary):**
- Daily log return of equal-weight FX basket
- 20-day rolling realized volatility of the basket (annualized)
- US 10Y–2Y yield spread (FRED `T10Y2Y`)

**Model:** 2-state Gaussian HMM (`hmmlearn`, diagonal covariance), refit every 5 trading days on an expanding window starting at 504 days (~2 years). Features standardized before fitting.

**Causality — the critical detail:** `hmmlearn`'s default `predict_proba()` uses forward-backward smoothing, which conditions day-`t` labels on future observations. We implement the forward algorithm explicitly (`hmm_filter.py`), so the regime probability on day `t` uses only data up to day `t`. This is the difference between a backtest and a deployable signal.

**State identification:** HMM state labels are arbitrary and can flip across refits. After each fit, states are reordered by mean `basket_vol` — low-vol state becomes "risk-on" (state 0), high-vol becomes "risk-off" (state 1).

**Backtest:** Equal-weight carry basket (long INR, IDR; short JPY). Daily P&L = spot FX return + `(rate_long − rate_short)/252` (interest carry leg, short rates from FRED). Position weight = `1 − P(risk_off)` applied with a one-day lag. Transaction cost: 5bps per leg per regime switch.

## Results

| Metric | Unconditional carry | Regime-conditioned |
|---|---|---|
| Annualized return | 4.38% | 1.46% |
| Annualized vol | 5.01% | 3.69% |
| Sharpe | 0.88 | 0.40 |
| Max drawdown | −9.18% | −7.46% |

![Backtest](regime_backtest.png)

## Interpretation

The regime overlay reduces volatility and drawdown but lowers Sharpe — because it scales down exposure during high-vol periods, including some that turn out to be profitable. This is the expected trade-off of a **risk-reduction overlay**: it is not designed to enhance returns. The forward-filtered regime probability is the deployable signal; the unconditional carry basket is the baseline it manages risk against.

## Limitations

- 2-state model may be too coarse for multi-regime macro environments
- Short rates are monthly FRED series forward-filled to daily (small timing error)
- Single expanding-window configuration; no hyperparameter sweep (deliberately, to avoid overfitting)
- Backtest is in-sample for feature design; live deployment would require out-of-sample validation

## Code

GitHub: https://github.com/Nenad-Matada/macro_regime_hmm