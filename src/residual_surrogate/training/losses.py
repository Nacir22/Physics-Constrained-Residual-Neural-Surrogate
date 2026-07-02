"""Physics-constrained training losses.

Reproduces ``compute_loss_26_v2`` from notebook cell 12: a composite loss
combining flux-density prediction fidelity, direct force supervision, and a
zero-gradient boundary condition, plus two additional physics terms
(antisymmetry between opposite poles and total-flux conservation) and a
saturation penalty. The latter three are implemented and configurable but
disabled (weight 0.0) by default, matching the notebook's actual training
run — see ``notebooks/cleaned/notebook_audit.md``, item 8.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from residual_surrogate import constants
from residual_surrogate.models.surrogate import PhysicsConstrainedResidualSurrogate


@dataclass
class LossWeights:
    """Weights of the 5 physics-constrained loss terms.

    - ``lambda1_grad_zero``: zero-gradient boundary condition. Active by
      default (0.05) — the only physics term used throughout the notebook's
      real training run.
    - ``lambda2_antisym``, ``lambda3_saturation``, ``lambda4_flux``:
      antisymmetry, saturation, and flux-conservation penalties. Implemented
      but left at 0.0 by default (unused in the notebook's real run; only
      exercised in its separate ablation study).
    - ``lambda5_force``: weight of the direct force-supervision term. 0.0 in
      phases 1-2 (induction only) and 0.5 in phase 3 (joint fine-tune) of
      the training schedule — see ``training/schedule.py``.
    """

    lambda1_grad_zero: float = 0.05
    lambda2_antisym: float = 0.0
    lambda3_saturation: float = 0.0
    lambda4_flux: float = 0.0
    lambda5_force: float = 0.0

    @classmethod
    def from_config(cls, loss_weights_cfg, lambda5_force: float = 0.0) -> "LossWeights":
        """Build from the ``training.loss_weights`` section of a YAML config."""
        return cls(
            lambda1_grad_zero=loss_weights_cfg.lambda1_grad_zero,
            lambda2_antisym=loss_weights_cfg.lambda2_antisym,
            lambda3_saturation=loss_weights_cfg.lambda3_saturation,
            lambda4_flux=loss_weights_cfg.lambda4_flux,
            lambda5_force=lambda5_force,
        )

    def with_lambda5(self, lambda5_force: float) -> "LossWeights":
        """Return a copy with a different force-supervision weight.

        Used to switch ``lambda5_force`` between training phases without
        touching the other (physics) weights.
        """
        return LossWeights(
            lambda1_grad_zero=self.lambda1_grad_zero,
            lambda2_antisym=self.lambda2_antisym,
            lambda3_saturation=self.lambda3_saturation,
            lambda4_flux=self.lambda4_flux,
            lambda5_force=lambda5_force,
        )


def physics_constrained_loss(
    model: PhysicsConstrainedResidualSurrogate,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    x_collocation: torch.Tensor,
    params: dict,
    weights: LossWeights,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute the total physics-constrained loss and its component terms.

    Parameters
    ----------
    model : PhysicsConstrainedResidualSurrogate
    x_batch, y_batch : torch.Tensor
        Normalized inputs, shape (N, 4), and targets, shape (N, 26), from
        labeled training data.
    x_collocation : torch.Tensor, shape (M, 4)
        Randomly sampled normalized inputs (no FEM labels required) used
        only to evaluate the physics-constraint terms.
    params : dict
        Physical parameters dict; only ``Phi0``, ``Sp``, ``Bsat`` are used.
    weights : LossWeights

    Returns
    -------
    total_loss : torch.Tensor
        Scalar tensor, differentiable with respect to all model parameters.
    details : dict[str, float]
        Individual loss terms and force-tracking metrics (for logging).
    """
    phi0 = params["Phi0"]
    sp = params["Sp"]
    bsat = params["Bsat"]

    out = model(x_batch)

    # -- Flux-density prediction fidelity: MSE on the 24 normalized B's. --
    l_data_flux = F.mse_loss(
        out.y_pred_norm[:, : constants.N_FLUX_OUTPUTS],
        y_batch[:, : constants.N_FLUX_OUTPUTS],
    )

    # -- Direct force supervision: MSE on normalized Fx, Fy. ---------------
    l_data_force = F.mse_loss(
        out.y_pred_norm[:, constants.N_FLUX_OUTPUTS :],
        y_batch[:, constants.N_FLUX_OUTPUTS :],
    )

    # -- Zero-gradient boundary condition -----------------------------------
    # At zero rotor eccentricity the bearing is geometrically symmetric, so
    # the intra-pole gradient delta must vanish there. Evaluated at the
    # collocation points with xc = yc = 0 in physical units (i.e. the
    # corresponding normalized value -mu_X / sig_X).
    x_zero = x_collocation.clone()
    x_zero[:, 2] = -(model.analytical.mu_X[2] / model.analytical.sig_X[2])
    x_zero[:, 3] = -(model.analytical.mu_X[3] / model.analytical.sig_X[3])
    _, delta_zero = model.get_mean_and_gradient(x_zero)
    l_grad_zero = delta_zero.pow(2).mean()

    # -- Additional physics terms (disabled by default) --------------------
    b_moy_c, delta_c = model.get_mean_and_gradient(x_collocation)
    # Antisymmetry between poles offset by 180 degrees (first/last 6 poles).
    l_antisym = (delta_c[:, :6] + delta_c[:, 6:]).pow(2).mean()
    # Penalize predictions whose half-pole boundary value exceeds Bsat.
    b_boundary = b_moy_c + delta_c.abs() / 2
    l_saturation = torch.relu(b_boundary - bsat).pow(2).mean()
    # Total-flux conservation across the 12 poles.
    l_flux = ((b_moy_c * sp).sum(dim=1) - phi0).pow(2).mean()

    total_loss = (
        l_data_flux
        + weights.lambda5_force * l_data_force
        + weights.lambda1_grad_zero * l_grad_zero
        + weights.lambda2_antisym * l_antisym
        + weights.lambda3_saturation * l_saturation
        + weights.lambda4_flux * l_flux
    )

    with torch.no_grad():
        fx_pred = out.y_pred_norm[:, 24] * model.sig_Y[24] + model.mu_Y[24]
        fy_pred = out.y_pred_norm[:, 25] * model.sig_Y[25] + model.mu_Y[25]
        fx_true = y_batch[:, 24] * model.sig_Y[24] + model.mu_Y[24]
        fy_true = y_batch[:, 25] * model.sig_Y[25] + model.mu_Y[25]
        f_pred = torch.sqrt(fx_pred**2 + fy_pred**2)
        f_true = torch.sqrt(fx_true**2 + fy_true**2)
        force_mae_pct = (torch.abs(f_pred - f_true) / (f_true + 1e-8)).mean().item() * 100
        fx_mae_n = torch.abs(fx_pred - fx_true).mean().item()
        fy_mae_n = torch.abs(fy_pred - fy_true).mean().item()

    details: dict[str, Any] = {
        "total": total_loss.item(),
        "data_B": l_data_flux.item(),
        "data_F": l_data_force.item(),
        "grad_zero": l_grad_zero.item(),
        "antisym": l_antisym.item(),
        "sat": l_saturation.item(),
        "flux": l_flux.item(),
        "force": l_data_force.item(),
        "F_mae_pct": force_mae_pct,
        "Fx_mae_N": fx_mae_n,
        "Fy_mae_N": fy_mae_n,
    }
    return total_loss, details
