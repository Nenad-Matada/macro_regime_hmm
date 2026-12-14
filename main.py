"""
Orchestrate: load data, build features, fit rolling HMM, backtest, output.
"""

import pandas as pd
import numpy as np
from data_loader import build_features
from regime_labeler import rolling_regime_probs
from backtest import carry_basket_returns, regime_conditioned_backtest, performance_stats
from dotenv import load_dotenv

load_dotenv()

# 1. Load your Data
import os
import pandas as pd
import yfinance as yf
from fredapi import Fred

START = "2015-01-01"
END = "2026-12-01"

# FX: USD/INR, USD/IDR, USD/JPY
fx_tickers = {"INR": "USDINR=X", "IDR": "USDIDR=X", "JPY": "USDJPY=X"}
fx_prices = pd.DataFrame()

for ccy, ticker in fx_tickers.items():
    s = yf.download(ticker, start=START, end=END, progress=False)["Close"]
    fx_prices[ccy] = s
fx_prices = fx_prices.dropna()

# Yield spread: FRED T10Y2Y
fred = Fred(api_key=os.environ["FRED_API_KEY"])
yield_spread = fred.get_series("T10Y2Y", observation_start=START, observation_end=END)
yield_spread.index = pd.to_datetime(yield_spread.index)

# Alingning index (daily, forward-fill FRED holidays)
df_all = fx_prices.join(yield_spread.rename("yield_spread"), how="inner")
fx_prices = df_all[["INR", "IDR", "JPY"]]
yield_spread = df_all["yield_spread"]

# --- Short rates for carry leg (monthly, forward-fill to daily) ---
rate_ids = {
    "INR": "INDIR3TIB01STM",
    "IDR": "IR3TIB01IDM156N",
    "JPY": "IR3TIB01JPM156N",
}
rates = pd.DataFrame()
for ccy, sid in rate_ids.items():
    s = fred.get_series(sid, observation_start=START, observation_end=END)
    s.index = pd.to_datetime(s.index)
    rates[ccy] = s

# Align to FX trading days, forward-fill monthly -> daily
rates_daily = rates.reindex(df_all.index).ffill()

# 2. Build features
features = build_features(fx_prices, yield_spread)

# 3. Standardize (critical for Gaussian HMM)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = pd.DataFrame(
    scaler.fit_transform(features),
    index=features.index,
    columns=features.columns
)

# 4. Rolling regime probabilities
regime_probs = rolling_regime_probs(
    X_scaled,
    n_states=2,
    min_train=504,
    refit_every=5
)

# 5. Determining which state is "risk-off"

p_risk_off = regime_probs['p_state_1']

# 6. Backtest
basket_ret = carry_basket_returns(fx_prices, rates_daily)
bt_df = regime_conditioned_backtest(basket_ret, p_risk_off, cost_bps=5.0)

# --- DIAGNOSTIC BLOCK (temporary, delete after) ---
print("p_risk_off mean:", bt_df['p_risk_off'].mean())
print("p_risk_off quantiles:\n", bt_df['p_risk_off'].quantile([0.1, 0.5, 0.9]))
# --- END DIAGNOSTIC ---

stats = performance_stats(bt_df)

print("=== Unconditional Carry Basket ===")
uncond_stats = performance_stats(pd.DataFrame({'net_ret': basket_ret}))
print(uncond_stats)

print("\n=== Regime-Conditioned Strategy ===")
print(stats)
print(f"\nMax drawdown improvement: {stats['max_drawdown'] - uncond_stats['max_drawdown']:.2%}")

import os; os.makedirs("results", exist_ok=True)
pd.DataFrame([uncond_stats, stats], index=["unconditional", "regime_conditioned"]).to_csv("results/metrics.csv")

# Backtest Charts

print("\n === Backtest results === \n")

import matplotlib.pyplot as plt

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

# Panel 1: cumulative returns
axes[0].plot(bt_df.index, bt_df['cum_basket'], label='Unconditional carry', lw=1.2)
axes[0].plot(bt_df.index, bt_df['cum_strategy'], label='Regime-conditioned', lw=1.2)
axes[0].set_ylabel('Cumulative return')
axes[0].legend(loc='upper left')
axes[0].set_title('Carry basket: unconditional vs regime-conditioned')
axes[0].grid(alpha=0.3)

# Panel 2: regime probability
axes[1].fill_between(bt_df.index, 0, bt_df['p_risk_off'],
                     color='firebrick', alpha=0.5, label='P(risk-off)')
axes[1].set_ylabel('P(risk-off)')
axes[1].set_ylim(0, 1)
axes[1].legend(loc='upper left')
axes[1].grid(alpha=0.3)

# Panel 3: drawdown of strategy
cum = bt_df['cum_strategy']
dd = (cum - cum.cummax()) / cum.cummax()
axes[2].fill_between(bt_df.index, dd, 0, color='gray', alpha=0.6)
axes[2].set_ylabel('Strategy drawdown')
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('regime_backtest.png', dpi=150)
plt.show()