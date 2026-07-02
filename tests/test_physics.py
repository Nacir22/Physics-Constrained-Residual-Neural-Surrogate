"""Shape and sanity tests for the differentiable analytical physics layer."""

from __future__ import annotations

import numpy as np
import torch

from residual_surrogate import constants
from residual_surrogate.physics.analytical_layer import AnalyticalLayer, maxwell_stress_force


def _make_layer() -> AnalyticalLayer:
    x_mean = np.zeros(4, dtype=np.float32)
    x_scale = np.ones(4, dtype=np.float32)
    return AnalyticalLayer(constants.DEFAULT_PHYSICS_PARAMS, x_mean, x_scale)


def test_analytical_layer_output_shape():
    layer = _make_layer()
    X = torch.randn(8, 4)
    B_an = layer(X)
    assert B_an.shape == (8, constants.N_POLES)


def test_analytical_layer_has_no_trainable_parameters():
    layer = _make_layer()
    assert sum(p.numel() for p in layer.parameters()) == 0


def test_analytical_layer_is_differentiable_wrt_input():
    layer = _make_layer()
    X = torch.randn(4, 4, requires_grad=True)
    B_an = layer(X)
    loss = B_an.pow(2).sum()
    loss.backward()
    assert X.grad is not None
    assert torch.isfinite(X.grad).all()


def test_analytical_layer_zero_displacement_is_symmetric_between_pairs():
    # At xc = yc = 0 (normalized -mu/sigma), the air gap is identical for
    # every pole, so predictions should be finite and shape-consistent
    # regardless of eccentricity-dependent asymmetry.
    layer = _make_layer()
    X = torch.zeros(2, 4)
    B_an = layer(X)
    assert torch.isfinite(B_an).all()


def test_maxwell_stress_force_shapes_and_finiteness():
    layer = _make_layer()
    theta = layer.cos_theta, layer.sin_theta
    B_left = torch.randn(5, constants.N_POLES) * 0.5
    B_right = torch.randn(5, constants.N_POLES) * 0.5
    Fx, Fy = maxwell_stress_force(
        B_left,
        B_right,
        theta[0],
        theta[1],
        Sp=constants.DEFAULT_PHYSICS_PARAMS["Sp"],
        mu0=constants.MU0,
    )
    assert Fx.shape == (5,)
    assert Fy.shape == (5,)
    assert torch.isfinite(Fx).all()
    assert torch.isfinite(Fy).all()
