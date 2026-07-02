"""Residual neural network blocks of the 3-level physics-constrained surrogate.

Each block learns a *correction* on top of a physics-based or lower-level
quantity, rather than the full input-to-output mapping:

- :class:`MeanInductionResidualNet` (level 1) learns ``dB_moy``, a
  correction added to the analytical mean induction ``B_an`` (see
  ``physics/analytical_layer.py``).
- :class:`IntraPoleGradientNet` (level 2) learns ``delta_l = Bd_l - Bg_l``,
  the intra-pole flux gradient between the two halves of each pole, given
  the (corrected) mean induction.
- :class:`ForceCorrectionNet` (level 3) learns a residual correction on top
  of a simple Maxwell-stress force estimate.

Reproduces ``ResidualNetwork``, ``GradientNetwork``, and the inline
force-correction ``nn.Sequential`` of notebook cell 10.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from residual_surrogate import constants


def _build_mlp(in_dim: int, hidden_dims: Sequence[int], out_dim: int) -> nn.Sequential:
    """Build a ``Tanh``-activated MLP with Xavier-uniform initialized weights.

    ``Tanh`` (rather than ReLU/SiLU) and Xavier initialization are used
    throughout to match the original notebook's residual network
    definitions exactly.
    """
    dims = [in_dim, *hidden_dims, out_dim]
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.Tanh())
    net = nn.Sequential(*layers)
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return net


class MeanInductionResidualNet(nn.Module):
    """Level 1: predicts a correction ``dB_moy`` to the analytical mean induction.

    Architecture (default): ``4 -> 48 -> 48 -> 24 -> 12`` with ``Tanh``
    activations, matching notebook cell 10's ``ResidualNetwork``.
    """

    def __init__(self, hidden_dims: Sequence[int] = (48, 48, 24)):
        super().__init__()
        self.net = _build_mlp(constants.N_INPUTS, hidden_dims, constants.N_POLES)

    def forward(self, X_norm: torch.Tensor) -> torch.Tensor:
        """``X_norm`` (N, 4) -> ``dB_moy`` (N, 12)."""
        return self.net(X_norm)


class IntraPoleGradientNet(nn.Module):
    """Level 2: predicts the intra-pole flux gradient ``delta_l = Bd_l - Bg_l``.

    Takes the 4 operating-point inputs enriched with the (level-1-corrected)
    mean induction ``B_moy`` (12 values) as input, so the intra-pole
    asymmetry can depend on the local saturation level. By construction,
    ``delta_l = 0`` when the enriched input corresponds to zero rotor
    eccentricity — this is enforced softly during training via the
    zero-gradient boundary condition loss (``training/losses.py``), not
    architecturally.

    Architecture (default): ``(4 + 12) -> 32 -> 24 -> 12`` with ``Tanh``
    activations and no output activation (delta can be positive or
    negative), matching notebook cell 10's ``GradientNetwork``.
    """

    def __init__(self, hidden_dims: Sequence[int] = (32, 24)):
        super().__init__()
        self.net = _build_mlp(
            constants.N_INPUTS + constants.N_POLES, hidden_dims, constants.N_POLES
        )

    def forward(self, X_norm: torch.Tensor, B_moy: torch.Tensor) -> torch.Tensor:
        """``X_norm`` (N, 4), ``B_moy`` (N, 12) -> ``delta`` (N, 12)."""
        X_enriched = torch.cat([X_norm, B_moy], dim=1)  # (N, 16)
        return self.net(X_enriched)


class ForceCorrectionNet(nn.Module):
    """Level 3: predicts a residual correction to the Maxwell-stress force estimate.

    Takes the same enriched input as :class:`IntraPoleGradientNet` (4
    operating-point inputs + 12 mean-induction values) and outputs a
    2-dimensional, normalized correction ``(dFx, dFy)`` added to a simple
    Maxwell-stress-tensor force baseline computed from the predicted flux
    densities (see ``physics/analytical_layer.py::maxwell_stress_force``).

    Architecture (default): ``(4 + 12) -> 32 -> 16 -> 2`` with ``Tanh``
    activations, matching the inline force-correction network of notebook
    cell 10.
    """

    def __init__(self, hidden_dims: Sequence[int] = (32, 16)):
        super().__init__()
        self.net = _build_mlp(constants.N_INPUTS + constants.N_POLES, hidden_dims, 2)

    def forward(self, X_norm: torch.Tensor, B_moy: torch.Tensor) -> torch.Tensor:
        """``X_norm`` (N, 4), ``B_moy`` (N, 12) -> normalized ``(dFx, dFy)`` (N, 2)."""
        X_enriched = torch.cat([X_norm, B_moy], dim=1)  # (N, 16)
        return self.net(X_enriched)
