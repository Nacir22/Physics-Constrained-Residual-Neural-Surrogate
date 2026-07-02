"""Differentiable analytical magnetic-circuit baseline.

This module implements the physics-based approximation that anchors the
residual neural surrogate. It reproduces the reluctance-network model of
notebook cell 10 (``AnalyticalLayer``) and the Maxwell-stress force
reconstruction that appeared, duplicated, in cell 10 (inside
``BearingPINN_26.forward``) and cell 21 (``forces_analytical_simple``) — the
two are now a single shared function, :func:`maxwell_stress_force`.

Role of this layer
-------------------
The analytical layer provides a physics-based approximation of the 12
per-pole mean flux densities from a lumped-parameter magnetic-circuit model
(Clarke-transformed phase currents, variable air gaps from rotor
eccentricity, and a permanent-magnet/electromagnet reluctance network). It
is fast, interpretable, and fully differentiable (built entirely from
``torch`` tensor operations), but it neglects magnetic saturation and
intra-pole flux gradients. The residual neural networks in
``models/residual_networks.py`` learn *corrections* to this baseline instead
of learning the complete input-to-output mapping from scratch.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from residual_surrogate import constants


class AnalyticalLayer(nn.Module):
    """Differentiable lumped-parameter magnetic-circuit model.

    Predicts the 12 per-pole mean flux densities ``B_an`` from the 4
    normalized operating-point inputs ``(Ix, Iy, xc, yc)``. All physical
    parameters are registered as (non-trainable) buffers, so this module has
    zero learnable parameters — it is a fixed physics prior, not a fitted
    component.

    Parameters
    ----------
    params : dict
        Physical parameters of the bearing prototype (see
        ``constants.DEFAULT_PHYSICS_PARAMS`` / ``configs/default.yaml``,
        section ``physics:``): ``g0``, ``Nk``, ``l_ef``, ``Sp``, ``Phi0``,
        ``Rp``, ``Rs``, ``Fp``, ``cp``, ``ce``, ``Bsat``.
    x_mean, x_scale : array-like, shape (4,)
        Input normalization statistics (``Scalers.x_mean`` /
        ``Scalers.x_scale``), used to de-normalize inputs internally since
        the physical equations operate on physical units.
    """

    def __init__(self, params: dict, x_mean, x_scale):
        super().__init__()

        g0 = params["g0"]
        mu0 = constants.MU0
        Nk = params["Nk"]
        Sp = params["Sp"]
        Rp = params["Rp"]
        Rs = params["Rs"]
        cp = params["cp"]
        ce = params["ce"]
        Fp = params["Fp"]

        theta = torch.tensor(
            [angle * math.pi / 180.0 for angle in constants.POLE_ANGLES_DEG],
            dtype=torch.float32,
        )

        self.register_buffer("g0", torch.tensor(g0, dtype=torch.float32))
        self.register_buffer("mu0", torch.tensor(mu0, dtype=torch.float32))
        self.register_buffer("Nk", torch.tensor(float(Nk), dtype=torch.float32))
        self.register_buffer("cp", torch.tensor(cp, dtype=torch.float32))
        self.register_buffer("ce", torch.tensor(ce, dtype=torch.float32))
        self.register_buffer("Sp", torch.tensor(Sp, dtype=torch.float32))
        self.register_buffer("Rp", torch.tensor(Rp, dtype=torch.float32))
        self.register_buffer("Rs", torch.tensor(Rs, dtype=torch.float32))
        self.register_buffer("Fp", torch.tensor(Fp, dtype=torch.float32))
        self.register_buffer("cos_theta", torch.cos(theta))
        self.register_buffer("sin_theta", torch.sin(theta))

        self.register_buffer("mu_X", torch.as_tensor(x_mean, dtype=torch.float32))
        self.register_buffer("sig_X", torch.as_tensor(x_scale, dtype=torch.float32))

        # Alternating +1/-1 signs applied to the two poles of each C-Core
        # pair (permanent-magnet flux adds on one pole, subtracts on the
        # other; the electromagnet contribution follows the same pattern).
        self.register_buffer(
            "pair_signs",
            torch.tensor([1, -1, 1, -1, 1, -1], dtype=torch.float32),
        )

    def forward(self, X_norm: torch.Tensor) -> torch.Tensor:
        """Predict analytical mean flux density per pole.

        Parameters
        ----------
        X_norm : torch.Tensor, shape (N, 4)
            Normalized inputs ``(Ix, Iy, xc, yc)``.

        Returns
        -------
        torch.Tensor, shape (N, 12)
            Analytical mean induction for each of the 12 poles. The
            analytical model does not distinguish the left/right half of a
            pole; the caller duplicates this value across both halves when
            comparing against the 24-dimensional flux-density targets.
        """
        X = X_norm * self.sig_X + self.mu_X  # de-normalize to physical units
        ix, iy = X[:, 0:1], X[:, 1:2]
        xc, yc = X[:, 2:3], X[:, 3:4]

        # Inverse Clarke transform: (Ix, Iy) -> 3-phase currents.
        k_cl = constants.CLARKE_COEFF
        iA = k_cl * iy
        iB = k_cl * (-iy / 2 + ix * math.sqrt(3) / 2)
        iC = k_cl * (-iy / 2 - ix * math.sqrt(3) / 2)
        i_phases = torch.cat([iA, iB, iC], dim=1)  # (N, 3)

        # Variable air gap per pole from rotor eccentricity (xc, yc).
        gk = self.g0 - xc * self.cos_theta - yc * self.sin_theta  # (N, 12)
        gk = torch.clamp(gk, min=0.1 * self.g0)

        # Per-pole air-gap reluctance.
        Rl = gk / (self.mu0 * self.Sp)  # (N, 12)

        # Group poles into the 6 C-Core pairs (even/odd indices).
        Rl_k1, Rl_k2 = Rl[:, 0::2], Rl[:, 1::2]  # (N, 6) each
        denom = (Rl_k1 + Rl_k2) * (self.Rp + self.Rs) + self.Rp * self.Rs  # (N, 6)

        # Permanent-magnet flux and electromagnet gain per C-Core pair.
        Phi_PM = (self.Fp * self.Rs) / (self.cp * denom)  # (N, 6)
        K = (2 * self.Nk * (self.Rp + self.Rs)) / (self.ce * denom)  # (N, 6)

        # One phase current drives each C-Core pair (phase A -> pair 0 & 3,
        # phase B -> pair 1 & 4, phase C -> pair 2 & 5).
        i_core = torch.stack(
            [
                i_phases[:, 0],
                i_phases[:, 1],
                i_phases[:, 2],
                i_phases[:, 0],
                i_phases[:, 1],
                i_phases[:, 2],
            ],
            dim=1,
        )  # (N, 6)

        B_k1 = (self.pair_signs * Phi_PM + K * i_core) / self.Sp
        B_k2 = (-self.pair_signs * Phi_PM - K * i_core) / self.Sp

        B_an = torch.zeros(X_norm.shape[0], constants.N_POLES, device=X_norm.device)
        B_an[:, 0::2] = B_k1
        B_an[:, 1::2] = B_k2
        return B_an


def maxwell_stress_force(
    B_left: torch.Tensor,
    B_right: torch.Tensor,
    cos_theta: torch.Tensor,
    sin_theta: torch.Tensor,
    Sp: torch.Tensor | float,
    mu0: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct suspension forces from per-pole flux densities.

    Single shared implementation of the simple Maxwell-stress-tensor force
    reconstruction that appeared twice in the original notebook: inline in
    ``BearingPINN_26.forward`` (base force before the learned correction)
    and standalone as ``forces_analytical_simple`` (cell 21, used to
    evaluate the analytical-only baseline). Both call sites reduce to the
    same formula when ``B_left == B_right`` (the analytical layer does not
    distinguish the two halves of a pole).

    Parameters
    ----------
    B_left, B_right : torch.Tensor, shape (N, 12)
        Left ("g") and right ("d") flux density per pole. Pass the same
        tensor twice to reconstruct the force from a single per-pole value
        (e.g. the analytical baseline).
    cos_theta, sin_theta : torch.Tensor, shape (12,)
        Cosine/sine of the 12 pole angles.
    Sp : float
        Pole cross-sectional area (m^2).
    mu0 : float
        Vacuum permeability (H/m).

    Returns
    -------
    Fx, Fy : torch.Tensor, shape (N,)
        Suspension-force components (N).
    """
    coeff = Sp / (2.0 * mu0)
    F_elem = coeff * (B_left**2 + B_right**2) / 2.0  # (N, 12)
    Fx = (F_elem * cos_theta).sum(dim=1)
    Fy = (F_elem * sin_theta).sum(dim=1)
    return Fx, Fy
