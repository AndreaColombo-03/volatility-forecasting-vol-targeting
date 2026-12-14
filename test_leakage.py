"""Anti-leakage and walk-forward purge tests."""

import numpy as np
import pandas as pd
from vol_forecast import (
    ALL_FEATURES,
    build_features,
    compute_target_weights,
    run_walk_forward,
)


def _make_synthetic_market(n_days: int = 800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    rets = rng.normal(0.0003, 0.012, size=n_days)
    close = 100.0 * np.cumprod(1.0 + rets)
    spread = rng.uniform(0.003, 0.015, size=n_days)
    return pd.DataFrame(
        {
            "spy_high": close * (1.0 + spread),
            "spy_low": close * (1.0 - spread),
            "spy_close": close,
            "vix": np.clip(18.0 + rng.normal(0, 3, size=n_days), 10.0, 60.0),
            "irx": np.full(n_days, 2.5),
        },
        index=dates,
    )


def test_no_future_leakage():
    """Altering prices strictly after T must not change features, predictions, or weight at T."""
    raw_a = _make_synthetic_market()
    raw_b = raw_a.copy()

    oos_start = str(raw_a.index[400].date())
    cutoff = raw_a.index[500]  # Date T inside OOS

    # Drastically perturb all prices after cutoff date T
    after_t = raw_b.index > cutoff
    raw_b.loc[after_t, ["spy_high", "spy_low", "spy_close"]] *= 3.5
    raw_b.loc[after_t, "vix"] = 75.0

    feat_a = build_features(raw_a, horizon=21)
    feat_b = build_features(raw_b, horizon=21)

    # 1. Features up to and including T must be identical
    pd.testing.assert_frame_equal(
        feat_a.loc[:cutoff, ALL_FEATURES],
        feat_b.loc[:cutoff, ALL_FEATURES],
    )

    # 2. Walk-forward predictions up to and including T must be identical
    preds_a = run_walk_forward(feat_a, oos_start=oos_start, horizon=21, refit_every=21)
    preds_b = run_walk_forward(feat_b, oos_start=oos_start, horizon=21, refit_every=21)
    pd.testing.assert_frame_equal(preds_a.loc[:cutoff], preds_b.loc[:cutoff])

    # 3. Portfolio weight decided at close of T (applied to T+1) must be identical
    w_a = compute_target_weights(preds_a["full_ols"], target_vol=0.10, weekly=True)
    w_b = compute_target_weights(preds_b["full_ols"], target_vol=0.10, weekly=True)
    pd.testing.assert_series_equal(w_a.loc[:cutoff], w_b.loc[:cutoff])


def test_walk_forward_purge():
    """Every walk-forward refit at step i must exclude training rows with t + horizon > i."""
    raw = _make_synthetic_market()
    feat = build_features(raw, horizon=21)
    oos_start = str(raw.index[400].date())

    _, _, purge_checks = run_walk_forward(
        feat, oos_start=oos_start, horizon=21, refit_every=21, return_diagnostics=True
    )

    assert len(purge_checks) > 0
    for refit_pos, last_train_pos in purge_checks:
        assert last_train_pos + 21 <= refit_pos
