"""
Backtest Asian FX carry basket with regime-conditioned position sizing.
"""

import numpy as np
import pandas as pd

def carry_basket_returns(fx_prices: pd.DataFrame,
                         rates_daily: pd.DataFrame,
                         long_ccys: list = ['INR', 'IDR'],
                         short_ccys: list = ['JPY']) -> pd.Series:
    """
    Daily P&L of equal-weight carry basket = spot return + interest carry.
    
    Spot convention: fx_prices columns are USD/XXX.
      Long INR = short USDINR = -log_return(USDINR)
      Short JPY = long USDJPY = +log_return(USDJPY)
    
    Carry: (rate_long - rate_short) / 252, averaged across legs.
    """
    spot = {}
    for ccy in long_ccys:
        spot[ccy] = -np.log(fx_prices[ccy] / fx_prices[ccy].shift(1))
    for ccy in short_ccys:
        spot[ccy] = np.log(fx_prices[ccy] / fx_prices[ccy].shift(1))
    spot_basket = pd.DataFrame(spot).mean(axis=1)
    
    # Carry leg: average long rate minus average short rate, dailyized
    long_rate = rates_daily[long_ccys].mean(axis=1)
    short_rate = rates_daily[short_ccys].mean(axis=1)
    carry_daily = (long_rate - short_rate) / 252.0 / 100.0  # percent -> decimal
    
    return spot_basket + carry_daily

def regime_conditioned_backtest(basket_returns: pd.Series,
                                p_risk_off: pd.Series,
                                cost_bps: float = 5.0) -> pd.DataFrame:
    """
    Position sizing: (1 - P(risk_off)). 
    Regime changes incur transaction costs.
    """

    df = pd.DataFrame({
        'basket_ret': basket_returns,
        'p_risk_off': p_risk_off
    }).dropna()

    # Position = 1 when risk-on probability is high, 0 when risk-off
    # More precisely: weight = 1 - p_risk_off
    df['weight'] = 1.0 - df['p_risk_off']

    df['weight_lagged'] = df['weight'].shift(1)
    df['gross_net'] = df['weight_lagged'] * df['basket_ret']

    # Transaction cost: |weight_t - weight_{t-1}| * cost_bps / 10000
    df['turnover'] = df['weight_lagged'].diff().abs()
    df['cost'] = df['turnover'] * cost_bps / 10000.0
    df['net_ret'] = df['gross_net'] - df['cost']

    # cumulative performance
    df['cum_basket'] = (1 + df['basket_ret']).cumprod()
    df['cum_strategy'] = (1 + df['net_ret']).cumprod()

    return df

def performance_stats(df: pd.DataFrame) -> dict:
    """Compute annualized return, vol, sharpe, max drawdown"""

    rets = df['net_ret'].dropna()
    ann_ret = rets.mean() * 252
    ann_vol = rets.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan

    cum = (1 + rets).cumprod()
    running_max = cum.cummax()
    drawdown = (cum - running_max) / running_max
    max_dd = drawdown.min()

    return {
        'ann_return': ann_ret,
        'ann_vol': ann_vol,
        'sharpe': sharpe,
        'max_drawdown': max_dd
    }