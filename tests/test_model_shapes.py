"""Shape and gradient-flow tests for the full residual surrogate model."""

from __future__ import annotations

import numpy as np
import torch

from residual_surrogate import constants
from residual_surrogate.models.surrogate import PhysicsConstrainedResidualSurrogate


def _make_model() -> PhysicsConstrainedResidualSurrogate:
    x_mean = np.zeros(constants.N_INPUTS, dtype=np.float32)
    x_scale = np.ones(constants.N_INPUTS, dtype=np.float32)
    y_mean = np.zeros(constants.N_OUTPUTS, dtype=np.float32)
    y_scale = np.ones(constants.N_OUTPUTS, dtype=np.float32)
    return PhysicsConstrainedResidualSurrogate(
        constants.DEFAULT_PHYSICS_PARAMS, x_mean, x_scale, y_mean, y_scale
    )


def test_model_accepts_batch_of_4_inputs_and_returns_26_outputs():
    model = _make_model()
    batch_size = 16
    X = torch.randn(batch_size, constants.N_INPUTS)
    out = model(X)
    assert out.y_pred_norm.shape == (batch_size, constants.N_OUTPUTS)


def test_model_intermediate_shapes():
    model = _make_model()
    X = torch.randn(5, constants.N_INPUTS)
    out = model(X)
    assert out.b_moy.shape == (5, constants.N_POLES)
    assert out.delta.shape == (5, constants.N_POLES)
    assert out.b_left.shape == (5, constants.N_POLES)
    assert out.b_right.shape == (5, constants.N_POLES)


def test_gradients_flow_through_model():
    model = _make_model()
    X = torch.randn(6, constants.N_INPUTS)
    out = model(X)
    loss = out.y_pred_norm.pow(2).mean()
    loss.backward()

    trainable_params = [
        p for p in model.parameters() if p.requires_grad
    ]
    assert len(trainable_params) > 0
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable_params)


def test_predict_forces_returns_two_1d_tensors():
    model = _make_model()
    X = torch.randn(3, constants.N_INPUTS)
    fx, fy = model.predict_forces(X)
    assert fx.shape == (3,)
    assert fy.shape == (3,)


def test_analytical_layer_has_zero_parameters_within_full_model():
    model = _make_model()
    assert sum(p.numel() for p in model.analytical.parameters()) == 0
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_trainable > 0
