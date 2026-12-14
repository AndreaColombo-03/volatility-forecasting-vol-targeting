"""
Volatility Forecasting & Volatility-Targeted Portfolio on SPY.

Clean, leakage-free pipeline comparing:
- Rolling 21d (naive baseline)
- Mixed-scale HAR-OLS (Parkinson 1d + close-to-close RV 5d & 21d)
- Full OLS (HAR + VIX + negative 5d return)
- Random Forest Regressor (same 5 features, shallow trees)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

HAR_FEATURES = ["parkinson_1d", "rv_5d", "rv_21d"]
ALL_FEATURES = ["parkinson_1d", "rv_5d", "rv_21d", "vix", "neg_ret_5d"]


def download_data(
    start: str = "2000-01-01",
    end: str = "2026-12-14",
    cache_path: str | None = "data/market_data.csv",
) -> pd.DataFrame:
    """Download SPY (auto_adjust=True), ^VIX, and ^IRX from Yahoo Finance."""
    if cache_path and Path(cache_path).exists():
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    spy = yf.download("SPY", start=start, end=end, auto_adjust=True, progress=False)
    vix = yf.download("^VIX", start=start, end=end, auto_adjust=True, progress=False)
    irx = yf.download("^IRX", start=start, end=end, auto_adjust=True, progress=False)

    # Flatten MultiIndex columns returned by newer yfinance versions
    for frame in (spy, vix, irx):
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)

    df = pd.DataFrame(index=spy.index)
    df["spy_high"] = spy["High"]
    df["spy_low"] = spy["Low"]
    df["spy_close"] = spy["Close"]
    df["vix"] = vix["Close"].reindex(spy.index).ffill()
    # ^IRX is 3M T-Bill annualized yield in % (e.g. 4.5 -> 0.045 / 252 daily)
    df["irx"] = irx["Close"].reindex(spy.index).ffill().fillna(0.0)
    df = df.dropna(subset=["spy_high", "spy_low", "spy_close", "vix"])

    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path)

    return df


def build_features(df: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """Create 5 causal features and forward close-to-close realized volatility target."""
    out = pd.DataFrame(index=df.index)
    ret = df["spy_close"].pct_change()
    out["spy_ret"] = ret
    out["rf_daily"] = (df["irx"] / 100.0) / 252.0

    # 1-day Parkinson range-based volatility (annualized)
    hl_log = np.log(df["spy_high"] / df["spy_low"])
    out["parkinson_1d"] = np.sqrt((252.0 / (4.0 * np.log(2.0))) * (hl_log**2))

    # Close-to-close rolling realized volatility (annualized)
    out["rv_5d"] = ret.rolling(5).std() * np.sqrt(252.0)
    out["rv_21d"] = ret.rolling(21).std() * np.sqrt(252.0)

    # Implied volatility (annualized decimal) and negative 5d return (leverage effect)
    out["vix"] = df["vix"] / 100.0
    out["neg_ret_5d"] = np.minimum(df["spy_close"].pct_change(5), 0.0)

    # Target: forward 21-day realized volatility using returns t+1 ... t+horizon
    out["target_rv"] = ret.rolling(horizon).std().shift(-horizon) * np.sqrt(252.0)
    return out


def run_walk_forward(
    data: pd.DataFrame,
    oos_start: str = "2010-01-01",
    horizon: int = 21,
    refit_every: int = 21,
    vol_floor: float = 0.05,
    return_diagnostics: bool = False,
):
    """
    Expanding-window walk-forward forecasting with strict purge (t + horizon <= T).
    Applies vol_floor before both evaluation and portfolio weighting.
    """
    df = data.dropna(subset=ALL_FEATURES).copy()
    oos_pos = int(df.index.searchsorted(pd.Timestamp(oos_start)))
    n = len(df)

    preds = pd.DataFrame(index=df.index[oos_pos:], dtype=float)
    preds["rolling_21d"] = np.maximum(df["rv_21d"].iloc[oos_pos:].values, vol_floor)
    for col in ("har_ols", "full_ols", "rf"):
        preds[col] = np.nan

    ols_coefs = []
    purge_checks = []

    for i in range(oos_pos, n, refit_every):
        # Purge: only include training rows whose target window ends on or before day i
        train_end = i - horizon
        train_df = df.iloc[: train_end + 1].dropna(subset=ALL_FEATURES + ["target_rv"])
        if len(train_df) < 50:
            continue

        purge_checks.append((i, train_end))
        block_end = min(i + refit_every, n)
        test_block = df.iloc[i:block_end]

        y_train = train_df["target_rv"].values

        # 1. Mixed-scale HAR-OLS
        har = LinearRegression().fit(train_df[HAR_FEATURES].values, y_train)
        har_pred = np.maximum(har.predict(test_block[HAR_FEATURES].values), vol_floor)

        # 2. Full OLS (5 features)
        full = LinearRegression().fit(train_df[ALL_FEATURES].values, y_train)
        full_pred = np.maximum(full.predict(test_block[ALL_FEATURES].values), vol_floor)
        ols_coefs.append(
            pd.Series(
                np.append(full.coef_, full.intercept_),
                index=ALL_FEATURES + ["intercept"],
                name=df.index[i],
            )
        )

        # 3. Shallow Random Forest (fixed hyperparameters to limit overfitting)
        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=4,
            min_samples_leaf=25,
            random_state=42,
            n_jobs=1,
        ).fit(train_df[ALL_FEATURES].values, y_train)
        rf_pred = np.maximum(rf.predict(test_block[ALL_FEATURES].values), vol_floor)

        idx = test_block.index
        preds.loc[idx, "har_ols"] = har_pred
        preds.loc[idx, "full_ols"] = full_pred
        preds.loc[idx, "rf"] = rf_pred

    if return_diagnostics:
        coefs_df = pd.DataFrame(ols_coefs)
        return preds, coefs_df, purge_checks
    return preds


def evaluate_forecasts(
    y_true: pd.Series, preds: pd.DataFrame, baseline_col: str = "rolling_21d"
) -> pd.DataFrame:
    """Compute QLIKE (primary), RMSE, and R2 OOS vs Rolling 21d."""
    valid = y_true.reindex(preds.index).dropna()
    p = preds.reindex(valid.index)
    y = valid.values
    y_base = p[baseline_col].values
    sse_base = np.sum((y - y_base) ** 2)

    rows = []
    for col in p.columns:
        y_hat = p[col].values
        v_true, v_hat = y**2, y_hat**2
        qlike = np.mean((v_true / v_hat) - np.log(v_true / v_hat) - 1.0)
        rmse = np.sqrt(np.mean((y - y_hat) ** 2))
        r2_oos = 1.0 - np.sum((y - y_hat) ** 2) / sse_base
        rows.append({"Model": col, "QLIKE": qlike, "RMSE": rmse, "R2_OOS": r2_oos})

    return pd.DataFrame(rows).set_index("Model")


def compute_target_weights(
    pred_vol: pd.Series,
    target_vol: float = 0.10,
    max_weight: float = 1.0,
    weekly: bool = True,
) -> pd.Series:
    """Compute clipped volatility-targeting weights, rebalanced on last trading day of each week."""
    raw_w = np.clip(target_vol / pred_vol, 0.0, max_weight)
    if not weekly:
        return raw_w

    iso = pred_vol.index.isocalendar()
    week_id = pd.Series(iso.year.values * 100 + iso.week.values, index=pred_vol.index)
    is_rebal = week_id != week_id.shift(-1)
    is_rebal.iloc[0] = True  # establish initial weight on day 1 of OOS
    return raw_w.where(is_rebal).ffill()


def run_backtest(
    spy_ret: pd.Series,
    rf_daily: pd.Series,
    weights: pd.Series,
    tc_bps: float = 5.0,
) -> tuple[pd.Series, dict]:
    """
    Backtest SPY + T-Bill cash portfolio with shift(1) execution and transaction costs.
    Note: intra-week weight drift between rebalances is ignored.
    """
    idx = weights.index
    r_spy = spy_ret.reindex(idx)
    r_rf = rf_daily.reindex(idx)

    # Weight decided at close of t-1 is applied to day t return
    w_exec = weights.shift(1).dropna()
    r_spy = r_spy.reindex(w_exec.index)
    r_rf = r_rf.reindex(w_exec.index)

    turnover = w_exec.diff().abs().fillna(0.0)
    tc = turnover * (tc_bps / 10000.0)
    port_ret = w_exec * r_spy + (1.0 - w_exec) * r_rf - tc

    cum = (1.0 + port_ret).cumprod()
    n_years = len(port_ret) / 252.0
    cagr = cum.iloc[-1] ** (1.0 / n_years) - 1.0
    ann_vol = port_ret.std() * np.sqrt(252.0)
    excess = port_ret - r_rf
    sharpe = (excess.mean() / excess.std()) * np.sqrt(252.0)
    max_dd = (cum / cum.cummax() - 1.0).min()

    stats = {
        "CAGR": cagr,
        "Ann_Vol": ann_vol,
        "Sharpe": sharpe,
        "Max_DD": max_dd,
        "Avg_Weight": w_exec.mean(),
        "Ann_Turnover": turnover.mean() * 252.0,
    }
    return port_ret, stats
