"""Optimizer/scheduler construction and the sequential training-phase schedule.

Reproduces ``make_optimizer`` and the freeze/unfreeze logic of ``run_phase``
in notebook cell 14.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import optim

from residual_surrogate.models.surrogate import PhysicsConstrainedResidualSurrogate


@dataclass
class PhaseSpec:
    """One phase of the sequential training schedule.

    Attributes
    ----------
    name : str
    epochs : int
    learning_rate : float
    freeze_level1 : bool
        Freeze the analytical layer's residual network (level 1,
        ``mean_induction_net``) — the analytical layer itself has no
        trainable parameters regardless.
    freeze_level2 : bool
        Freeze the intra-pole gradient network (level 2).
    lambda5_force : float
        Weight of the direct force-supervision loss term during this phase.
    monitor : str
        Either ``"total"`` (full validation loss) or ``"data_B"``
        (validation flux-density loss only) — the quantity used for
        learning-rate scheduling, best-checkpoint selection, and early
        stopping during this phase.
    """

    name: str
    epochs: int
    learning_rate: float
    freeze_level1: bool
    freeze_level2: bool
    lambda5_force: float
    monitor: str = "total"


def phases_from_config(training_cfg) -> list[PhaseSpec]:
    """Build the list of :class:`PhaseSpec` from ``training.phases`` in a config."""
    return [
        PhaseSpec(
            name=p.name,
            epochs=p.epochs,
            learning_rate=p.learning_rate,
            freeze_level1=p.freeze_level1,
            freeze_level2=p.freeze_level2,
            lambda5_force=p.lambda5_force,
            monitor=p.monitor,
        )
        for p in training_cfg.phases
    ]


def set_level_freeze(
    model: PhysicsConstrainedResidualSurrogate, freeze_level1: bool, freeze_level2: bool
) -> None:
    """Freeze/unfreeze the residual network levels for the current phase.

    The force-correction network (level 3) is always trainable — matching
    the notebook, which unconditionally sets ``net_force.requires_grad_(True)``
    in every phase (its loss contribution is simply zero-weighted via
    ``lambda5_force = 0`` in phases where force supervision is inactive).
    """
    for p in model.analytical.parameters():
        p.requires_grad_(not freeze_level1)  # no-op: analytical layer has 0 parameters
    for p in model.mean_induction_net.parameters():
        p.requires_grad_(not freeze_level1)
    for p in model.gradient_net.parameters():
        p.requires_grad_(not freeze_level2)
    for p in model.force_net.parameters():
        p.requires_grad_(True)


def build_optimizer_and_scheduler(
    model: PhysicsConstrainedResidualSurrogate,
    learning_rate: float,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    factor: float = 0.5,
    patience: int = 50,
    min_lr: float = 1e-6,
) -> tuple[optim.Optimizer, optim.lr_scheduler.ReduceLROnPlateau]:
    """Build a fresh Adam optimizer + ``ReduceLROnPlateau`` scheduler.

    A new optimizer/scheduler pair is created at the start of every phase
    (matching ``make_optimizer`` in the notebook), so momentum/adaptive
    learning-rate state does not carry over between phases.
    """
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=betas, eps=eps)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=factor, patience=patience, min_lr=min_lr
    )
    return optimizer, scheduler
