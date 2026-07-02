"""The full 3-level physics-constrained residual neural surrogate.

Combines the differentiable analytical baseline
(``physics/analytical_layer.py::AnalyticalLayer``) with the three residual
networks in ``residual_networks.py`` into a single model that predicts all
26 outputs (24 signed half-pole flux densities + Fx + Fy) from the 4
operating-point inputs. Reproduces ``BearingPINN_26`` from notebook cell 10.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from residual_surrogate import constants
from residual_surrogate.physics.analytical_layer import AnalyticalLayer, maxwell_stress_force
from residual_surrogate.models.residual_networks import (
    ForceCorrectionNet,
    IntraPoleGradientNet,
    MeanInductionResidualNet,
)


class SurrogateOutput:
    """Container for a forward pass, avoiding an unlabeled tuple return.

    Attributes
    ----------
    y_pred_norm : torch.Tensor, shape (N, 26)
        Normalized predictions (24 flux densities + Fx + Fy).
    b_moy : torch.Tensor, shape (N, 12)
        Predicted mean induction per pole (analytical + level-1 correction).
    delta : torch.Tensor, shape (N, 12)
        Predicted intra-pole flux gradient per pole (level 2).
    b_left, b_right : torch.Tensor, shape (N, 12)
        Physical left ("g") / right ("d") flux density per pole.
    """

    __slots__ = ("y_pred_norm", "b_moy", "delta", "b_left", "b_right")

    def __init__(self, y_pred_norm, b_moy, delta, b_left, b_right):
        self.y_pred_norm = y_pred_norm
        self.b_moy = b_moy
        self.delta = delta
        self.b_left = b_left
        self.b_right = b_right

    def __iter__(self):
        # Allows the legacy tuple-unpacking style used by the training loop:
        # y_pred_norm, b_moy, delta, b_left, b_right = model(x)
        return iter((self.y_pred_norm, self.b_moy, self.delta, self.b_left, self.b_right))


class PhysicsConstrainedResidualSurrogate(nn.Module):
    """3-level physics-constrained residual surrogate for the hybrid bearing.

    Prediction pipeline:

    1. ``AnalyticalLayer`` predicts the analytical mean induction ``B_an``
       per pole (12 values) from the differentiable magnetic-circuit model.
    2. ``MeanInductionResidualNet`` (level 1) predicts a correction
       ``dB_moy``; ``B_moy = B_an + dB_moy`` is the corrected mean
       induction.
    3. ``IntraPoleGradientNet`` (level 2) predicts the intra-pole gradient
       ``delta``; the 24 half-pole flux densities are reconstructed as
       ``Bg = B_moy - delta / 2`` and ``Bd = B_moy + delta / 2``.
    4. A simple Maxwell-stress baseline force is computed from ``Bg``,
       ``Bd``; ``ForceCorrectionNet`` (level 3) predicts a residual
       correction ``(dFx, dFy)`` added to that baseline.

    Parameters
    ----------
    params : dict
        Physical parameters of the bearing (see ``constants.py`` /
        ``configs/default.yaml``, section ``physics:``).
    x_mean, x_scale, y_mean, y_scale : array-like
        Input (4) / output (26) normalization statistics
        (``data/preprocessing.py::Scalers``).
    level1_hidden, level2_hidden, level3_hidden : sequence of int
        Hidden layer sizes for the three residual networks (see
        ``configs/default.yaml``, section ``model:``).
    """

    def __init__(
        self,
        params: dict,
        x_mean,
        x_scale,
        y_mean,
        y_scale,
        level1_hidden: Sequence[int] = (48, 48, 24),
        level2_hidden: Sequence[int] = (32, 24),
        level3_hidden: Sequence[int] = (32, 16),
    ):
        super().__init__()

        self.analytical = AnalyticalLayer(params, x_mean, x_scale)
        self.mean_induction_net = MeanInductionResidualNet(level1_hidden)
        self.gradient_net = IntraPoleGradientNet(level2_hidden)
        self.force_net = ForceCorrectionNet(level3_hidden)

        self.register_buffer("mu_Y", torch.as_tensor(y_mean, dtype=torch.float32))
        self.register_buffer("sig_Y", torch.as_tensor(y_scale, dtype=torch.float32))

        # Interleaved indices of the 24 flux-density outputs: left ("g")
        # halves occupy even positions, right ("d") halves occupy odd
        # positions (B1g, B1d, B2g, B2d, ...).
        self.idx_left = list(range(0, constants.N_FLUX_OUTPUTS, 2))
        self.idx_right = list(range(1, constants.N_FLUX_OUTPUTS, 2))

    def forward(self, X_norm: torch.Tensor) -> SurrogateOutput:
        """Predict all 26 normalized outputs from normalized inputs.

        Parameters
        ----------
        X_norm : torch.Tensor, shape (N, 4)

        Returns
        -------
        SurrogateOutput
            ``y_pred_norm`` has shape (N, 26): columns 0-23 are the 24
            normalized flux densities, column 24 is normalized Fx, column
            25 is normalized Fy. Also exposes the intermediate physical
            quantities (``b_moy``, ``delta``, ``b_left``, ``b_right``) used
            by the physics-constrained loss.
        """
        n = X_norm.shape[0]

        # ---- Levels 1 & 2: flux densities -------------------------------
        b_an = self.analytical(X_norm)  # (N, 12)
        d_b_moy = self.mean_induction_net(X_norm)  # (N, 12)
        b_moy = b_an + d_b_moy  # (N, 12)

        # The level-2 network is conditioned on a detached B_moy: level 2
        # never back-propagates into levels 1's parameters, matching the
        # sequential 3-phase training procedure (training/schedule.py),
        # where level 1 is frozen while level 2 is trained.
        delta = self.gradient_net(X_norm, b_moy.detach())  # (N, 12)

        b_left = b_moy - delta / 2  # Bg, (N, 12)
        b_right = b_moy + delta / 2  # Bd, (N, 12)

        y_flux_phys = torch.zeros(n, constants.N_FLUX_OUTPUTS, device=X_norm.device)
        y_flux_phys[:, self.idx_left] = b_left
        y_flux_phys[:, self.idx_right] = b_right

        # ---- Level 3: force correction -----------------------------------
        fx_base, fy_base = maxwell_stress_force(
            b_left,
            b_right,
            self.analytical.cos_theta,
            self.analytical.sin_theta,
            Sp=self.analytical.Sp,
            mu0=self.analytical.mu0,
        )

        d_force_norm = self.force_net(X_norm, b_moy.detach())  # (N, 2), normalized
        fx_pred = fx_base + d_force_norm[:, 0] * self.sig_Y[24]
        fy_pred = fy_base + d_force_norm[:, 1] * self.sig_Y[25]

        # ---- Assemble the 26 outputs and normalize -----------------------
        y_pred_phys = torch.cat(
            [y_flux_phys, fx_pred.unsqueeze(1), fy_pred.unsqueeze(1)], dim=1
        )  # (N, 26)
        y_pred_norm = (y_pred_phys - self.mu_Y) / self.sig_Y

        return SurrogateOutput(y_pred_norm, b_moy, delta, b_left, b_right)

    def get_mean_and_gradient(self, X_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(B_moy, delta)`` without computing the force branch.

        Useful for the zero-gradient boundary-condition loss term, which
        only needs levels 1 and 2 evaluated at collocation points.
        """
        b_an = self.analytical(X_norm)
        d_b_moy = self.mean_induction_net(X_norm)
        b_moy = b_an + d_b_moy
        delta = self.gradient_net(X_norm, b_moy.detach())
        return b_moy, delta

    def predict_forces(self, X_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return de-normalized ``(Fx, Fy)`` in Newtons."""
        out = self.forward(X_norm)
        fx = out.y_pred_norm[:, 24] * self.sig_Y[24] + self.mu_Y[24]
        fy = out.y_pred_norm[:, 25] * self.sig_Y[25] + self.mu_Y[25]
        return fx, fy
