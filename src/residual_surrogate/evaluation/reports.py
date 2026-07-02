"""Evaluation report generation.

Runs the trained surrogate (and, for reference, the analytical-only
baseline) over a ``DataLoader`` and assembles the full evaluation report
consumed by ``scripts/evaluate.py``. Reproduces the end-to-end evaluation
computation of notebook cells 15, 19, 24-27, 29, 36, 40-43, and 49, merged
into a single non-duplicated pipeline (see
``notebooks/cleaned/notebook_audit.md``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from residual_surrogate import constants
from residual_surrogate.data.preprocessing import Scalers
from residual_surrogate.data.splits import compute_strata
from residual_surrogate.evaluation.metrics import (
    evaluate_by_stratum,
    force_metrics,
    induction_metrics,
    rmse_reduction_pct,
    worst_case_analysis,
)
from residual_surrogate.models.surrogate import PhysicsConstrainedResidualSurrogate
from residual_surrogate.physics.analytical_layer import maxwell_stress_force


def run_inference(
    model: PhysicsConstrainedResidualSurrogate,
    loader: DataLoader,
    scalers: Scalers,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Run the surrogate over ``loader`` and return de-normalized numpy arrays.

    Also returns the raw 12-value analytical baseline (``B_analytical_phys``)
    so the caller can reconstruct the analytical-only comparison without a
    second pass over the data.
    """
    model.eval()
    X_list, Y_pred_list, Y_true_list, B_ana_list = [], [], [], []

    with torch.no_grad():
        for X_b, Y_b in loader:
            X_b = X_b.to(device)
            out = model(X_b)
            B_an = model.analytical(X_b)  # (N, 12)

            X_list.append(X_b.cpu().numpy())
            Y_pred_list.append(out.y_pred_norm.cpu().numpy())
            Y_true_list.append(Y_b.numpy())
            B_ana_list.append(B_an.cpu().numpy())

    X_norm = np.vstack(X_list)
    Y_pred_norm = np.vstack(Y_pred_list)
    Y_true_norm = np.vstack(Y_true_list)
    B_ana = np.vstack(B_ana_list)

    return {
        "X_phys": scalers.inverse_transform_x(X_norm),
        "Y_pred_phys": scalers.inverse_transform_y(Y_pred_norm),
        "Y_true_phys": scalers.inverse_transform_y(Y_true_norm),
        "B_analytical_phys": B_ana,
    }


def analytical_baseline_predictions(
    inference: dict[str, np.ndarray], model: PhysicsConstrainedResidualSurrogate
) -> dict[str, np.ndarray]:
    """Expand the analytical baseline to the 24 flux outputs + Fx, Fy.

    The analytical layer predicts one mean value per pole; it does not
    distinguish the left/right half of a pole, so the same value is used
    for both when comparing against the 24-dimensional flux targets
    (matches notebook cells 18-19, 22, 24-27, 36).
    """
    B_an = inference["B_analytical_phys"]  # (N, 12)
    n = B_an.shape[0]
    B_an_t = torch.as_tensor(B_an, dtype=torch.float32)

    B_flux_24 = np.zeros((n, constants.N_FLUX_OUTPUTS), dtype=np.float32)
    B_flux_24[:, model.idx_left] = B_an
    B_flux_24[:, model.idx_right] = B_an

    Fx_ana, Fy_ana = maxwell_stress_force(
        B_an_t,
        B_an_t,
        model.analytical.cos_theta.cpu(),
        model.analytical.sin_theta.cpu(),
        Sp=model.analytical.Sp.item(),
        mu0=model.analytical.mu0.item(),
    )
    return {"B_flux_phys": B_flux_24, "Fx_phys": Fx_ana.numpy(), "Fy_phys": Fy_ana.numpy()}


def build_evaluation_report(
    model: PhysicsConstrainedResidualSurrogate,
    loader: DataLoader,
    scalers: Scalers,
    device: torch.device,
    bsat: float = 1.4,
    top_k: int = 20,
    percentiles: tuple = (50, 75, 90, 95, 99, 99.9),
) -> dict[str, Any]:
    """Full evaluation report on one data split (typically the test set).

    Contains: surrogate metrics, analytical-baseline metrics, the RMSE
    reduction of the surrogate relative to the analytical baseline,
    per-saturation-stratum metrics, and worst-case analysis.
    """
    inference = run_inference(model, loader, scalers, device)
    ana = analytical_baseline_predictions(inference, model)

    Y_pred, Y_true = inference["Y_pred_phys"], inference["Y_true_phys"]
    n_flux = constants.N_FLUX_OUTPUTS
    B_pred, B_true = Y_pred[:, :n_flux], Y_true[:, :n_flux]
    Fx_pred, Fy_pred = Y_pred[:, n_flux], Y_pred[:, n_flux + 1]
    Fx_true, Fy_true = Y_true[:, n_flux], Y_true[:, n_flux + 1]

    surrogate_induction = induction_metrics(B_pred, B_true)
    surrogate_force = force_metrics(Fx_pred, Fy_pred, Fx_true, Fy_true)

    analytical_induction = induction_metrics(ana["B_flux_phys"], B_true)
    analytical_force = force_metrics(ana["Fx_phys"], ana["Fy_phys"], Fx_true, Fy_true)

    strata, _ = compute_strata(B_true, bsat=bsat)
    per_stratum = evaluate_by_stratum(B_pred, B_true, Fx_pred, Fy_pred, Fx_true, Fy_true, strata)

    worst_case = worst_case_analysis(
        B_pred, B_true, Fx_pred, Fy_pred, Fx_true, Fy_true, top_k=top_k, percentiles=percentiles
    )

    return {
        "n_test_samples": int(len(B_pred)),
        "surrogate": {
            "induction": surrogate_induction.to_dict(),
            "force": surrogate_force.to_dict(),
        },
        "analytical_baseline": {
            "induction": analytical_induction.to_dict(),
            "force": analytical_force.to_dict(),
        },
        "rmse_reduction_vs_analytical_pct": rmse_reduction_pct(
            analytical_induction.rmse_mT, surrogate_induction.rmse_mT
        ),
        "per_stratum": per_stratum,
        "worst_case": worst_case,
    }


def save_report(report: dict[str, Any], path: str | Path) -> None:
    """Write an evaluation report to disk as pretty-printed JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
