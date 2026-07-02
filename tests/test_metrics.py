"""Tests for residual_surrogate.evaluation.metrics (pure numpy, no torch)."""

from __future__ import annotations

import numpy as np

from residual_surrogate import constants
from residual_surrogate.evaluation.metrics import (
    evaluate_by_stratum,
    force_metrics,
    induction_metrics,
    rmse_reduction_pct,
    worst_case_analysis,
)


def test_induction_metrics_perfect_prediction_is_zero_error():
    rng = np.random.default_rng(0)
    B_true = rng.normal(scale=0.5, size=(50, 24))
    m = induction_metrics(B_true.copy(), B_true)
    assert m.rmse_mT == 0.0
    assert m.mae_mT == 0.0
    assert abs(m.r2 - 1.0) < 1e-8
    assert m.relative_error_pct == 0.0
    assert len(m.rmse_per_output_mT) == 24


def test_induction_metrics_known_offset():
    B_true = np.zeros((10, 24)) + 0.5
    B_pred = B_true + 0.001  # +1 mT everywhere
    m = induction_metrics(B_pred, B_true)
    assert abs(m.rmse_mT - 1.0) < 1e-6
    assert abs(m.mae_mT - 1.0) < 1e-6


def test_force_metrics_perfect_prediction():
    rng = np.random.default_rng(1)
    Fx = rng.normal(scale=50, size=30)
    Fy = rng.normal(scale=50, size=30)
    m = force_metrics(Fx.copy(), Fy.copy(), Fx, Fy)
    assert m.rmse_Fx_N == 0.0
    assert m.rmse_Fmag_N == 0.0
    assert m.relative_error_Fmag_pct == 0.0


def test_rmse_reduction_pct():
    assert rmse_reduction_pct(analytical_rmse=10.0, surrogate_rmse=2.0) == 80.0
    assert rmse_reduction_pct(analytical_rmse=0.0, surrogate_rmse=2.0) == 0.0


def test_evaluate_by_stratum_covers_all_strata_and_matches_global_count():
    rng = np.random.default_rng(2)
    n = 200
    B_true = rng.normal(scale=0.6, size=(n, 24))
    B_pred = B_true + rng.normal(scale=0.01, size=(n, 24))
    Fx_true = rng.normal(scale=100, size=n)
    Fy_true = rng.normal(scale=100, size=n)
    Fx_pred = Fx_true + rng.normal(scale=1, size=n)
    Fy_pred = Fy_true + rng.normal(scale=1, size=n)
    strata = rng.integers(0, 3, size=n)

    results = evaluate_by_stratum(B_pred, B_true, Fx_pred, Fy_pred, Fx_true, Fy_true, strata)
    assert set(results.keys()) == set(constants.STRATUM_NAMES)
    counted = sum(
        r["n"] for r in results.values()
    )
    assert counted == n


def test_worst_case_analysis_returns_expected_keys_and_finite_values():
    rng = np.random.default_rng(3)
    n = 100
    B_true = rng.normal(scale=0.5, size=(n, 24))
    B_pred = B_true + rng.normal(scale=0.02, size=(n, 24))
    Fx_true = rng.normal(scale=100, size=n)
    Fy_true = rng.normal(scale=100, size=n)
    Fx_pred = Fx_true + rng.normal(scale=2, size=n)
    Fy_pred = Fy_true + rng.normal(scale=2, size=n)

    result = worst_case_analysis(B_pred, B_true, Fx_pred, Fy_pred, Fx_true, Fy_true, top_k=10)
    assert result["worst_case_B_mT"] >= 0
    assert len(result["top_k_indices_B"]) == 10
    assert np.isfinite(result["worst_case_F_pct"])
    for p in ("50", "95", "99"):
        assert p in result["percentiles_B_mT"]
