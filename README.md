# Volatility Forecasting & Volatility-Targeted Portfolio on SPY

A clean, leakage-free quantitative finance project comparing econometric baselines and Machine Learning for **21-day realized volatility forecasting** on `SPY` (S&P 500 ETF), and evaluating whether better volatility forecasts improve a **Volatility-Targeted Portfolio**.

---

## Key Takeaways

1. **Market features matter more than model complexity:** Adding `^VIX` and recent negative returns (`Full OLS`) improves out-of-sample forecasting over both `Rolling 21d` and a mixed-scale `HAR-OLS` (`R² OOS: 36.0%` vs `30.6%`; `QLIKE: 0.4046` vs `0.4178`).
2. **Random Forest vs. Full OLS is essentially a tie:** Random Forest achieves the lowest overall `QLIKE` (`0.3987`), while `Full OLS` achieves slightly better `RMSE` (`7.24%` vs `7.27%`) and performs better in the 2022 rate-hike regime.
3. **Volatility Targeting controls risk, not Sharpe:** Compared to a **Constant-Exposure benchmark (74% SPY / 26% Cash)**, volatility targeting hits the ex-ante `10%` volatility target (`9.8%–10.0%` realized vs `12.7%`) and cuts Max Drawdown from **`-25.9%` to `-14.6% / -14.9%`** (and from `-33.7%` vs Buy & Hold). However, lower forecast QLIKE does **not** automatically produce a higher Sharpe Ratio.

---

## Methodology (Fixed Ex-Ante)

- **Data (`yfinance`, `auto_adjust=True`):** Daily `SPY` (OHLC), `^VIX`, and `^IRX` (3-month US T-Bill yield) from **`2000-01-03` to `2026-12-11`** (6,777 trading days). Downloaded data is cached locally in `data/` (gitignored) for reproducibility.
- **Train / Out-of-Sample Split:** Initial training `2000–2009` (includes dot-com and 2008 GFC); Out-of-Sample (OOS) evaluation **`2010-01-01` – `2026-12-11`**.
- **Target:** Forward 21-day close-to-close realized volatility (annualized), $\sigma_{t+1:t+21} = \sqrt{252}\cdot\text{std}(r_{t+1},\dots,r_{t+21})$.
- **5 Causal Features (all on annualized decimal scale):**
  1. `parkinson_1d`: 1-day range-based volatility from `High`/`Low` (less noisy than $r_t^2$).
  2. `rv_5d`: 5-day close-to-close realized volatility.
  3. `rv_21d`: 21-day close-to-close realized volatility.
  4. `vix`: implied volatility (`^VIX / 100`).
  5. `neg_ret_5d`: $\min(r_{5d, t}, 0)$ to capture the asymmetric leverage effect.
- **4 Models:**
  - `Rolling 21d` (naive baseline)
  - `Mixed-Scale HAR-OLS` (`LinearRegression` on `parkinson_1d`, `rv_5d`, `rv_21d` — note: mixed range-based/close-to-close proxy, not intraday HAR)
  - `Full OLS` (`LinearRegression` on all 5 features)
  - `Random Forest` (`RandomForestRegressor`, `n_estimators=100`, `max_depth=4`, `min_samples_leaf=25`)
- **Walk-Forward & Anti-Leakage:** Expanding window refit every 21 trading days with a strict **21-day purge** ($t + 21 \le T$) so no training target overlaps the refit date. A **5% annualized floor** ($\hat{\sigma}_t = \max(\hat{\sigma}_t, 0.05)$) is applied **before** computing QLIKE, RMSE, and weights to prevent negative linear forecasts from breaking QLIKE or creating unintended short weights.
- **Backtest Rules:** Target volatility `10%`, weight $w_t = \text{clip}(0.10 / \hat{\sigma}_t, 0, 1)$ (no leverage), **weekly rebalancing** on the last trading day of each week, executed with `shift(1)`, uninvested cash $(1 - w)$ earns daily `^IRX`, and `5 bps` transaction costs on weight changes.

---

## Results (Out-of-Sample: 2010–2026)

### 1. Volatility Forecasting (Descriptive OOS Metrics)

| Model | QLIKE (↓) | RMSE (↓) | R² OOS vs Rolling 21d (↑) | 2020 QLIKE (COVID) | 2022 QLIKE (Rates) |
|---|---:|---:|---:|---:|---:|
| **Rolling 21d** | 0.6693 | 9.05% | 0.00% | 2.0752 | 0.1805 |
| **HAR-OLS (mixed-scale)** | 0.4178 | 7.54% | 30.61% | 1.8275 | 0.1850 |
| **Full OLS** | 0.4046 | **7.24%** | **36.04%** | 1.8930 | **0.1557** |
| **Random Forest** | **0.3987** | 7.27% | 35.43% | **1.8512** | 0.1633 |

![Forecast vs Realized Volatility](figures/01_forecast_vs_realized.png)

**Full OLS Average Expanding-Window Coefficients:** `vix = +0.452`, `parkinson_1d = +0.145`, `rv_21d = +0.129`, `rv_5d = +0.120`, `neg_ret_5d = -0.784` (negative return $\times$ negative coefficient $\Rightarrow$ positive volatility spike), `intercept = +0.010`.

![Full OLS Coefficients Stability](figures/02_ols_coefficients.png)

> **2020 Peak Observation:** Although the 2008 crisis was inside the training window (max target `94.50%`), the Random Forest peaked at `62.59%` during the 2020 shock (realized peak `92.97%`) because `min_samples_leaf=25` averages across the top extreme leaves and dampens tail forecasts.

---

### 2. Volatility-Targeted Portfolio Backtest (Net of 5 bps, `^IRX` Cash)

| Portfolio | CAGR | Ann. Vol | Sharpe | Max DD | Avg Weight | Ann. Turnover |
|---|---:|---:|---:|---:|---:|---:|
| **Buy & Hold SPY** | 13.38% | 17.12% | 0.73 | -33.72% | 100.0% | 0.00x |
| **Const. Exposure (74% SPY)\*** | 10.50% | 12.70% | 0.73 | -25.85% | 74.2% | 0.00x |
| **VolTarget Rolling 21d** | 9.12% | 10.50% | **0.74** | **-13.51%** | 76.0% | 3.02x |
| **VolTarget HAR-OLS** | 8.64% | **9.99%** | 0.73 | -15.53% | 73.7% | 5.09x |
| **VolTarget Full OLS** | 8.15% | 9.78% | 0.70 | -14.59% | 74.4% | 5.09x |
| **VolTarget Random Forest** | 8.00% | 9.88% | 0.68 | -14.86% | 74.2% | 3.88x |

*\*Ex-post constant-weight benchmark matching the average executed weight of the Random Forest portfolio (not tradable live; used strictly to separate volatility timing from simple de-risking).*

![Equity Curve and Drawdown](figures/03_equity_and_drawdown.png)
![Dynamic SPY Allocation](figures/04_dynamic_weights.png)

---

## Project Structure

```text
volatility-forecasting-vol-targeting/
├── vol_forecast.py      # Data download, 5 features, walk-forward + purge, metrics, backtest
├── run_analysis.py      # End-to-end runner printing tables and generating figures/
├── analysis.ipynb       # Clean notebook walkthrough of results and plots
├── test_leakage.py      # Pytest checks for future-data leakage (features/pred/weight) & purge
├── figures/             # Generated PNG charts
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
pytest -v
python run_analysis.py
```

---

## Limitations & Methodological Notes

- **Training vs. Evaluation Loss:** OLS and Random Forest minimize MSE on volatility levels for simplicity, while evaluation emphasizes `QLIKE` (which penalizes proportional variance errors).
- **Daily Proxy vs. Intraday RV:** The HAR benchmark uses mixed scales (`parkinson_1d` + close-to-close `rv_5d`/`rv_21d`) rather than 5-minute intraday realized variance.
- **VIX Closing Time:** `^VIX` closes at 16:15 ET vs. 16:00 ET for `SPY`; negligible over a 21-day horizon, but worth noting in live execution.
- **No Formal Significance Tests:** Differences in QLIKE and Sharpe are descriptive (overlapping 21-day targets induce autocorrelation, and the OOS period contains only a few independent stress episodes).
- **Single Asset & Drift:** Tested on `SPY` only; intra-week portfolio weight drift between weekly rebalances is ignored.
