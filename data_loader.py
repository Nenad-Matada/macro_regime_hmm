"""
Building stationary features for HMM Regime detection.
All features are casual: feature at time t uses only data <=t 
"""
import numpy as np
import pandas as pd

def compute_log_returns(prices: pd.Series) -> pd.Series:
    # Stationary transform of prices
    return np.log(prices / prices.shift(1))

def compute_rolling_vol(returns: pd.Series, window: int = 20) -> pd.Series:
    # Annualized rolling realized volatility
    # Uses trailing window only - no future dates
    return returns.rolling(window=window).std()*np.sqrt(252)

def build_features(fx_prices: pd.DataFrame,
                   yield_spread: pd.Series,
                   vol_window: int = 20) -> pd.DataFrame:

    """
    Assemble the feature matrix for the HMM.
    
    Parameters
    ----------
    fx_prices : DataFrame with columns like ['INR', 'IDR', 'JPY'] as USD/XXX
    yield_spread : Series of US 10Y - 2Y spread (already stationary, in %)
    vol_window : trailing window for realized vol
    
    Returns
    -------
    DataFrame with columns:
        - basket_ret: daily log return of equal-weight FX basket
        - basket_vol: 20d rolling realized vol of basket_ret
        - yield_spread: US 10Y-2Y (stationary)
    """

    rets = pd.DataFrame({c: compute_log_returns(fx_prices[c]) for c in fx_prices.columns})

    basket_ret = rets.mean(axis=1)

    basket_vol = compute_rolling_vol(basket_ret, window=vol_window)

    features = pd.DataFrame({
        'basket_ret': basket_ret,
        'basket_vol': basket_vol,
        'yield_spread': yield_spread
    }).dropna()

    return features