"""Evaluation metrics: induction/force accuracy, analytical-baseline
comparison, per-stratum breakdown, and worst-case analysis.

Consolidates the metrics computations scattered across notebook cells 15,
19, 24-27, 29, 40, 42, 43, and 49 (see
``notebooks/cleaned/notebook_audit.md``) into a single, non-duplicated,
torch-free module: every function here operates on already de-normalized
numpy arrays in physical units (Tesla for flux density, Newtons for force),
so it can be tested without a PyTorch/GPU runtime. Running the model itself
(and the analytical baseline) over a dataset is handled separately in
``evaluation/reports.py``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import r2_score

from residual_surrogate import constants


def _relative_error_pct(pred: np.ndarray, true: np.ndarray, axis=None):
    """Ratio of mean absolute error to mean absolute true value, as a percent.

    This is the "corrected relative error" used throughout the notebook: it
    is *not* a pointwise percentage error (which blows up as the true value
    approaches zero), but ``mean(|pred - true|) / mean(|true|) * 100``,
    computed per output column (or globally when ``axis=None``). Columns
    whose mean absolute true value is below 1e-3 are reported as 0 to avoid
    dividing by near-zero references, matching the notebook's guard.
    """
    denom = np.mean(np.abs(true), axis=axis)
    num = np.mean(np.abs(pred - true), axis=axis)
    if np.isscalar(denom) or np.ndim(denom) == 0:
        return float(num / denom * 100) if denom > 1e-3 else 0.0
    out = np.zeros_like(denom, dtype=float)
    mask = denom > 1e-3
    out[mask] = num[mask] / denom[mask] * 100
    return out


@dataclass
class InductionMetrics:
    """Flux-density accuracy metrics (24 half-pole outputs)."""

    rmse_mT: float
    mae_mT: float
    r2: float
    relative_error_pct: float
    rmse_per_output_mT: list
    relative_error_per_output_pct: list

    def to_dict(self) -> dict:
        return asdict(self)


def induction_metrics(B_pred: np.ndarray, B_true: np.ndarray) -> InductionMetrics:
    """Global and per-output flux-density metrics.

    Parameters
    ----------
    B_pred, B_true : numpy.ndarray, shape (N, 24)
        Physical flux-density values (Tesla).
    """
    B_pred, B_true = np.asarray(B_pred), np.asarray(B_true)

    rmse_global = float(np.sqrt(np.mean((B_pred - B_true) ** 2)) * 1e3)
    mae_global = float(np.mean(np.abs(B_pred - B_true)) * 1e3)
    r2_global = float(r2_score(B_true.flatten(), B_pred.flatten()))
    err_rel_global = float(_relative_error_pct(B_pred, B_true))

    n_out = B_pred.shape[1]
    rmse_per_output = [
        float(np.sqrt(np.mean((B_pred[:, k] - B_true[:, k]) ** 2)) * 1e3) for k in range(n_out)
    ]
    err_rel_per_output = [
        float(_relative_error_pct(B_pred[:, k], B_true[:, k])) for k in range(n_out)
    ]

    return InductionMetrics(
        rmse_mT=rmse_global,
        mae_mT=mae_global,
        r2=r2_global,
        relative_error_pct=err_rel_global,
        rmse_per_output_mT=rmse_per_output,
        relative_error_per_output_pct=err_rel_per_output,
    )


@dataclass
class ForceMetrics:
    """Suspension-force accuracy metrics (Fx, Fy, and |F|)."""

    rmse_Fx_N: float
    mae_Fx_N: float
    r2_Fx: float
    relative_error_Fx_pct: float
    rmse_Fy_N: float
    mae_Fy_N: float
    r2_Fy: float
    relative_error_Fy_pct: float
    rmse_Fmag_N: float
    mae_Fmag_N: float
    r2_Fmag: float
    relative_error_Fmag_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


def force_metrics(
    Fx_pred: np.ndarray, Fy_pred: np.ndarray, Fx_true: np.ndarray, Fy_true: np.ndarray
) -> ForceMetrics:
    """RMSE/MAE/R2/relative-error metrics for Fx, Fy, and the force magnitude."""
    Fx_pred, Fy_pred = np.asarray(Fx_pred), np.asarray(Fy_pred)
    Fx_true, Fy_true = np.asarray(Fx_true), np.asarray(Fy_true)
    F_pred = np.sqrt(Fx_pred**2 + Fy_pred**2)
    F_true = np.sqrt(Fx_true**2 + Fy_true**2)

    def _one(pred, true):
        rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
        mae = float(np.mean(np.abs(pred - true)))
        r2 = float(r2_score(true, pred)) if len(true) > 1 else float("nan")
        err = float(np.mean(np.abs(pred - true) / (np.abs(true) + 1e-8)) * 100)
        return rmse, mae, r2, err

    rmse_x, mae_x, r2_x, err_x = _one(Fx_pred, Fx_true)
    rmse_y, mae_y, r2_y, err_y = _one(Fy_pred, Fy_true)
    rmse_f, mae_f, r2_f, err_f = _one(F_pred, F_true)

    return ForceMetrics(
        rmse_Fx_N=rmse_x,
        mae_Fx_N=mae_x,
        r2_Fx=r2_x,
        relative_error_Fx_pct=err_x,
        rmse_Fy_N=rmse_y,
        mae_Fy_N=mae_y,
        r2_Fy=r2_y,
        relative_error_Fy_pct=err_y,
        rmse_Fmag_N=rmse_f,
        mae_Fmag_N=mae_f,
        r2_Fmag=r2_f,
        relative_error_Fmag_pct=err_f,
    )


def rmse_reduction_pct(analytical_rmse: float, surrogate_rmse: float) -> float:
    """Percent RMSE reduction of the surrogate relative to the analytical baseline."""
    if analytical_rmse <= 0:
        return 0.0
    return float((analytical_rmse - surrogate_rmse) / analytical_rmse * 100)


def evaluate_by_stratum(
    B_pred: np.ndarray,
    B_true: np.ndarray,
    Fx_pred: np.ndarray,
    Fy_pred: np.ndarray,
    Fx_true: np.ndarray,
    Fy_true: np.ndarray,
    strata: np.ndarray,
    min_samples: int = 5,
) -> dict[str, dict]:
    """Break down induction/force metrics by saturation stratum.

    Reproduces the per-stratum evaluation of notebook cells 29/40/42/43:
    linear, near-saturation, and saturated regimes (see
    ``constants.classify_saturation_stratum``).
    """
    results: dict[str, dict] = {}
    for s, name in enumerate(constants.STRATUM_NAMES):
        mask = strata == s
        n = int(mask.sum())
        if n < min_samples:
            results[name] = {"n": n, "insufficient_samples": True}
            continue
        ind = induction_metrics(B_pred[mask], B_true[mask])
        frc = force_metrics(Fx_pred[mask], Fy_pred[mask], Fx_true[mask], Fy_true[mask])
        results[name] = {"n": n, "induction": ind.to_dict(), "force": frc.to_dict()}
    return results


def worst_case_analysis(
    B_pred: np.ndarray,
    B_true: np.ndarray,
    Fx_pred: np.ndarray,
    Fy_pred: np.ndarray,
    Fx_true: np.ndarray,
    Fy_true: np.ndarray,
    top_k: int = 20,
    percentiles: tuple = (50, 75, 90, 95, 99, 99.9),
) -> dict:
    """Worst-case error analysis, reproducing notebook cell 49.

    Returns the maximum per-point flux-density error, its distribution
    percentiles, the indices of the ``top_k`` worst points, and the
    equivalent statistics for the relative force-magnitude error.
    """
    err_B_abs_mT = np.abs(B_pred - B_true) * 1e3
    err_B_point = err_B_abs_mT.max(axis=1)
    idx_worst_B = np.argsort(err_B_point)[::-1][:top_k]

    F_pred = np.sqrt(Fx_pred**2 + Fy_pred**2)
    F_true = np.sqrt(Fx_true**2 + Fy_true**2)
    err_F_rel_pct = np.abs(F_pred - F_true) / (F_true + 1e-8) * 100
    idx_worst_F = np.argsort(err_F_rel_pct)[::-1][:top_k]

    return {
        "worst_case_B_mT": float(err_B_point.max()),
        "percentiles_B_mT": {str(p): float(np.percentile(err_B_point, p)) for p in percentiles},
        "top_k_indices_B": idx_worst_B.tolist(),
        "worst_case_F_pct": float(err_F_rel_pct.max()),
        "percentiles_F_pct": {str(p): float(np.percentile(err_F_rel_pct, p)) for p in percentiles},
        "top_k_indices_F": idx_worst_F.tolist(),
    }
