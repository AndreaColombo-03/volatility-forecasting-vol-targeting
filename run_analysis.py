"""Run full analysis on real SPY/^VIX/^IRX data, print tables, and save 4 figures."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from vol_forecast import (
    ALL_FEATURES,
    build_features,
    compute_target_weights,
    download_data,
    evaluate_forecasts,
    run_backtest,
    run_walk_forward,
)

START_DATE = "2000-01-01"
END_DATE = "2026-12-14"
OOS_START = "2010-01-01"
HORIZON = 21
TARGET_VOL = 0.10
TC_BPS = 5.0
FIG_DIR = Path("figures")


def main():
    pd.set_option("display.max_columns", 10)
    pd.set_option("display.width", 140)
    FIG_DIR.mkdir(exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    raw = download_data(start=START_DATE, end=END_DATE)
    data = build_features(raw, horizon=HORIZON)
    print(f"Data range: {raw.index.min().date()} -> {raw.index.max().date()} ({len(raw)} trading days)")

    preds, ols_coefs, _ = run_walk_forward(
        data,
        oos_start=OOS_START,
        horizon=HORIZON,
        refit_every=21,
        vol_floor=0.05,
        return_diagnostics=True,
    )

    # --- 1. Forecast Evaluation (Overall + Calendar Year Stress Regimes) ---
    y_true = data["target_rv"]
    metrics_all = evaluate_forecasts(y_true, preds)
    metrics_2020 = evaluate_forecasts(y_true.loc["2020"], preds.loc["2020"])
    metrics_2022 = evaluate_forecasts(y_true.loc["2022"], preds.loc["2022"])

    print("\n=== Forecast Metrics (OOS 2010 - End) ===")
    print(metrics_all.round(4))
    print("\n=== Regime 2020 (COVID) ===")
    print(metrics_2020.round(4))
    print("\n=== Regime 2022 (Inflation / Rate Hikes) ===")
    print(metrics_2022.round(4))

    print("\n=== Full OLS Average Coefficients (Expanding Window) ===")
    print(ols_coefs.mean().round(4))

    # Check whether 2020 RF predictions hit training ceiling
    max_train_pre2020 = data.loc[: "2019-12-31", "target_rv"].max()
    max_realized_2020 = y_true.loc["2020"].max()
    max_rf_2020 = preds.loc["2020", "rf"].max()
    print(
        f"\nPeak check -> Max train target (2000-2019): {max_train_pre2020:.2%}, "
        f"Max 2020 realized: {max_realized_2020:.2%}, Max 2020 RF pred: {max_rf_2020:.2%}"
    )

    # --- 2. Volatility-Targeting Backtest (Weekly Rebalance, ^IRX Cash, 5 bps) ---
    weights_map = {
        "Buy & Hold SPY": pd.Series(1.0, index=preds.index),
        "VolTarget Rolling 21d": compute_target_weights(preds["rolling_21d"], TARGET_VOL),
        "VolTarget HAR-OLS": compute_target_weights(preds["har_ols"], TARGET_VOL),
        "VolTarget Full OLS": compute_target_weights(preds["full_ols"], TARGET_VOL),
        "VolTarget Random Forest": compute_target_weights(preds["rf"], TARGET_VOL),
    }

    # Ex-post constant-exposure benchmark matching RF average executed weight
    rf_avg_w = weights_map["VolTarget Random Forest"].shift(1).dropna().mean()
    weights_map[f"Const. Exposure ({rf_avg_w:.0%} SPY)"] = pd.Series(rf_avg_w, index=preds.index)

    port_rets = {}
    stats_rows = []
    for name, w in weights_map.items():
        ret, stats = run_backtest(data["spy_ret"], data["rf_daily"], w, tc_bps=TC_BPS)
        port_rets[name] = ret
        stats["Portfolio"] = name
        stats_rows.append(stats)

    bt_df = pd.DataFrame(stats_rows).set_index("Portfolio")
    print("\n=== Backtest Performance (OOS 2010 - End, Weekly Rebal, 5 bps, ^IRX Cash) ===")
    print(bt_df.round(4))

    # --- 3. Save 4 Clean Figures ---
    # Figure 1: Forecast vs Realized (Overall + 2020/2022)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), gridspec_kw={"height_ratios": [1.3, 1]})
    valid_y = y_true.reindex(preds.index).dropna()
    p_valid = preds.reindex(valid_y.index)

    axes[0].plot(valid_y.index, valid_y * 100, label="Realized Vol (21d)", color="black", alpha=0.55, lw=1.2)
    axes[0].plot(p_valid.index, p_valid["full_ols"] * 100, label="Full OLS", color="#1f77b4", lw=1.2)
    axes[0].plot(p_valid.index, p_valid["rf"] * 100, label="Random Forest", color="#d62728", lw=1.1, alpha=0.85)
    axes[0].set_title("Out-of-Sample 21-Day Volatility Forecast vs. Realized Volatility (SPY)")
    axes[0].set_ylabel("Annualized Vol (%)")
    axes[0].legend(loc="upper right")

    zoom_y = valid_y.loc["2020-01-01":"2022-12-31"]
    zoom_p = p_valid.loc["2020-01-01":"2022-12-31"]
    axes[1].plot(zoom_y.index, zoom_y * 100, label="Realized Vol", color="black", alpha=0.6, lw=1.3)
    axes[1].plot(zoom_p.index, zoom_p["rolling_21d"] * 100, label="Rolling 21d", color="gray", ls="--", lw=1.0)
    axes[1].plot(zoom_p.index, zoom_p["full_ols"] * 100, label="Full OLS", color="#1f77b4", lw=1.3)
    axes[1].plot(zoom_p.index, zoom_p["rf"] * 100, label="Random Forest", color="#d62728", lw=1.2)
    axes[1].set_title("Zoom: 2020 COVID Shock & 2022 Rate-Hike Regime")
    axes[1].set_ylabel("Annualized Vol (%)")
    axes[1].legend(loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_forecast_vs_realized.png", dpi=150)
    plt.close(fig)

    # Figure 2: Full OLS Coefficients Over Time
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for col in ALL_FEATURES:
        ax.plot(ols_coefs.index, ols_coefs[col], label=col, lw=1.5)
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_title("Full OLS Coefficients Stability Across Expanding Window (2010 - End)")
    ax.set_ylabel("Coefficient Value")
    ax.legend(loc="best", ncol=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_ols_coefficients.png", dpi=150)
    plt.close(fig)

    # Figure 3: Equity Curve & Drawdown
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    const_key = [k for k in port_rets if k.startswith("Const.")][0]
    plot_keys = [
        ("Buy & Hold SPY", "black", "-"),
        (const_key, "gray", "--"),
        ("VolTarget HAR-OLS", "#2ca02c", "-"),
        ("VolTarget Full OLS", "#1f77b4", "-"),
        ("VolTarget Random Forest", "#d62728", "-"),
    ]
    for key, color, ls in plot_keys:
        cum = (1.0 + port_rets[key]).cumprod()
        dd = (cum / cum.cummax() - 1.0) * 100
        axes[0].plot(cum.index, cum, label=key, color=color, ls=ls, lw=1.4)
        axes[1].plot(dd.index, dd, label=key, color=color, ls=ls, lw=1.2)

    axes[0].set_title("Cumulative Growth of $1 (OOS, Net of 5 bps Costs + T-Bill Cash)")
    axes[0].set_ylabel("Portfolio Value ($)")
    axes[0].legend(loc="upper left")
    axes[1].set_title("Drawdown (%)")
    axes[1].set_ylabel("Drawdown (%)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_equity_and_drawdown.png", dpi=150)
    plt.close(fig)

    # Figure 4: Dynamic Weights Over Time
    fig, ax = plt.subplots(figsize=(11, 4))
    w_ols = weights_map["VolTarget Full OLS"]
    w_rf = weights_map["VolTarget Random Forest"]
    ax.plot(w_ols.index, w_ols * 100, label="Full OLS Weight", color="#1f77b4", alpha=0.85, lw=1.2)
    ax.plot(w_rf.index, w_rf * 100, label="Random Forest Weight", color="#d62728", alpha=0.8, lw=1.1)
    ax.axhline(rf_avg_w * 100, color="gray", ls="--", lw=1.0, label=f"RF Mean Weight ({rf_avg_w:.0%})")
    ax.set_title("Weekly Dynamic SPY Allocation (10% Target Vol, Max 100%, No Leverage)")
    ax.set_ylabel("SPY Weight (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_dynamic_weights.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved 4 figures to {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()
