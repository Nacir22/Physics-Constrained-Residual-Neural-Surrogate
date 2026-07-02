"""Tests for the physics-constrained training loss."""

from __future__ import annotations

import numpy as np
import torch

from residual_surrogate import constants
from residual_surrogate.models.surrogate import PhysicsConstrainedResidualSurrogate
from residual_surrogate.training.losses import LossWeights, physics_constrained_loss


def _make_model() -> PhysicsConstrainedResidualSurrogate:
    x_mean = np.zeros(constants.N_INPUTS, dtype=np.float32)
    x_scale = np.ones(constants.N_INPUTS, dtype=np.float32)
    y_mean = np.zeros(constants.N_OUTPUTS, dtype=np.float32)
    y_scale = np.ones(constants.N_OUTPUTS, dtype=np.float32)
    return PhysicsConstrainedResidualSurrogate(
        constants.DEFAULT_PHYSICS_PARAMS, x_mean, x_scale, y_mean, y_scale
    )


def _batch(n=10, m=32):
    x = torch.randn(n, constants.N_INPUTS)
    y = torch.randn(n, constants.N_OUTPUTS)
    x_coll = torch.empty(m, constants.N_INPUTS).uniform_(-3, 3)
    return x, y, x_coll


def test_loss_returns_scalar():
    model = _make_model()
    x, y, x_coll = _batch()
    total, details = physics_constrained_loss(
        model, x, y, x_coll, constants.DEFAULT_PHYSICS_PARAMS, LossWeights()
    )
    assert total.dim() == 0
    assert isinstance(details, dict)
    for key in ["total", "data_B", "data_F", "grad_zero", "antisym", "sat", "flux"]:
        assert key in details


def test_loss_is_differentiable():
    model = _make_model()
    x, y, x_coll = _batch()
    total, _ = physics_constrained_loss(
        model,
        x,
        y,
        x_coll,
        constants.DEFAULT_PHYSICS_PARAMS,
        LossWeights(
            lambda5_force=0.5, lambda2_antisym=0.02, lambda3_saturation=0.01, lambda4_flux=0.01
        ),
    )
    total.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None for g in grads)
    assert all(torch.isfinite(g).all() for g in grads if g is not None)


def test_loss_has_no_nan_for_valid_inputs():
    model = _make_model()
    x, y, x_coll = _batch()
    total, details = physics_constrained_loss(
        model, x, y, x_coll, constants.DEFAULT_PHYSICS_PARAMS, LossWeights()
    )
    assert torch.isfinite(total)
    for key, value in details.items():
        assert np.isfinite(value), f"{key} is not finite: {value}"


def test_force_weight_only_active_when_lambda5_nonzero():
    model = _make_model()
    x, y, x_coll = _batch()
    total_off, _ = physics_constrained_loss(
        model, x, y, x_coll, constants.DEFAULT_PHYSICS_PARAMS, LossWeights(lambda5_force=0.0)
    )
    total_on, _ = physics_constrained_loss(
        model, x, y, x_coll, constants.DEFAULT_PHYSICS_PARAMS, LossWeights(lambda5_force=0.5)
    )
    # Same data, only lambda5 differs, so the two totals should not be equal
    # in general (data_F term contributes only when lambda5 > 0).
    assert total_off.item() != total_on.item()
