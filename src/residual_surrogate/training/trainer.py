"""Sequential multi-phase training loop and checkpoint I/O.

Reproduces ``run_phase`` and the phase-1/2/3 driver of notebook cell 14.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from residual_surrogate import constants
from residual_surrogate.data.preprocessing import Scalers
from residual_surrogate.models.surrogate import PhysicsConstrainedResidualSurrogate
from residual_surrogate.training.losses import LossWeights, physics_constrained_loss
from residual_surrogate.training.schedule import (
    PhaseSpec,
    build_optimizer_and_scheduler,
    set_level_freeze,
)
from residual_surrogate.utils.logging import get_logger

logger = get_logger(__name__)

_METRIC_KEYS = [
    "total",
    "data_B",
    "data_F",
    "grad_zero",
    "antisym",
    "sat",
    "flux",
    "force",
    "F_mae_pct",
]


@dataclass
class TrainerConfig:
    """Hyperparameters shared across all phases (see ``configs/training.yaml``)."""

    batch_size_collocation: int = 256
    grad_clip_norm: float = 1.0
    optimizer_betas: tuple[float, float] = (0.9, 0.999)
    optimizer_eps: float = 1e-8
    scheduler_factor: float = 0.5
    scheduler_patience: int = 50
    scheduler_min_lr: float = 1e-6
    early_stopping_patience: int = 100
    loss_weights: LossWeights = field(default_factory=LossWeights)
    log_every: int = 50

    @classmethod
    def from_config(cls, training_cfg) -> "TrainerConfig":
        return cls(
            batch_size_collocation=training_cfg.batch_size_collocation,
            grad_clip_norm=training_cfg.optimizer.grad_clip_norm,
            optimizer_betas=tuple(training_cfg.optimizer.betas),
            optimizer_eps=training_cfg.optimizer.eps,
            scheduler_factor=training_cfg.scheduler.factor,
            scheduler_patience=training_cfg.scheduler.patience,
            scheduler_min_lr=training_cfg.scheduler.min_lr,
            early_stopping_patience=training_cfg.early_stopping.patience,
            loss_weights=LossWeights.from_config(training_cfg.loss_weights),
        )


class Trainer:
    """Runs the sequential multi-phase training procedure.

    A fresh optimizer/scheduler is created at the start of every phase and
    gradients are clipped after each backward pass, matching ``run_phase``
    in notebook cell 14. The best checkpoint is tracked per *monitor
    context*: the running best-state is carried over between consecutive
    phases that monitor the same validation quantity, and reset whenever
    the monitor metric changes. In the default 3-phase schedule, phases 1
    and 2 both monitor total validation loss (sharing one running best) and
    phase 3 monitors validation flux-density loss only (starting a fresh
    context) — this reproduces the notebook's explicit reset of
    ``best_val_loss``/``best_state`` immediately before phase 3.

    Note that, exactly as in the notebook, the live model weights are
    *not* reverted to the best checkpoint between phases — each phase
    continues training from wherever the previous phase's loop ended (or
    early-stopped). Only the very final model, after all phases complete,
    is reverted to its best checkpoint (see :meth:`train`).
    """

    def __init__(
        self,
        model: PhysicsConstrainedResidualSurrogate,
        params: dict,
        device: torch.device,
        config: TrainerConfig,
    ):
        self.model = model.to(device)
        self.params = params
        self.device = device
        self.config = config
        self.history: dict[str, list] = {
            "phase": [],
            "train_total": [],
            "val_total": [],
            "lr": [],
            **{k: [] for k in _METRIC_KEYS if k != "total"},
        }

    def _run_epoch(
        self, loader: DataLoader, weights: LossWeights, optimizer: torch.optim.Optimizer | None
    ) -> dict[str, float]:
        """Run one epoch over ``loader``; trains if ``optimizer`` is given."""
        is_train = optimizer is not None
        self.model.train(is_train)

        totals = {k: 0.0 for k in _METRIC_KEYS}
        n_batches = 0

        for x_b, y_b in loader:
            x_b, y_b = x_b.to(self.device), y_b.to(self.device)
            x_coll = torch.empty(
                self.config.batch_size_collocation, constants.N_INPUTS, device=self.device
            ).uniform_(-3, 3)

            if is_train:
                loss, details = physics_constrained_loss(
                    self.model, x_b, y_b, x_coll, self.params, weights
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=self.config.grad_clip_norm
                )
                optimizer.step()
            else:
                with torch.no_grad():
                    loss, details = physics_constrained_loss(
                        self.model, x_b, y_b, x_coll, self.params, weights
                    )

            for k in totals:
                totals[k] += details.get(k, 0.0)
            n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in totals.items()}

    def run_phase(
        self,
        phase: PhaseSpec,
        train_loader: DataLoader,
        val_loader: DataLoader,
        best_tracker: dict[str, Any],
    ) -> None:
        """Train a single phase, updating ``best_tracker`` in place."""
        set_level_freeze(self.model, phase.freeze_level1, phase.freeze_level2)
        weights = self.config.loss_weights.with_lambda5(phase.lambda5_force)

        optimizer, scheduler = build_optimizer_and_scheduler(
            self.model,
            phase.learning_rate,
            betas=self.config.optimizer_betas,
            eps=self.config.optimizer_eps,
            factor=self.config.scheduler_factor,
            patience=self.config.scheduler_patience,
            min_lr=self.config.scheduler_min_lr,
        )

        patience_counter = 0
        t0 = time.time()
        logger.info(
            "Phase '%s' start: %d epochs, lr=%.2e, lambda5_force=%.3f, monitor=%s",
            phase.name,
            phase.epochs,
            phase.learning_rate,
            phase.lambda5_force,
            phase.monitor,
        )

        for epoch in range(phase.epochs):
            train_metrics = self._run_epoch(train_loader, weights, optimizer=optimizer)
            val_metrics = self._run_epoch(val_loader, weights, optimizer=None)

            monitor_val = (
                val_metrics["data_B"] if phase.monitor == "data_B" else val_metrics["total"]
            )
            scheduler.step(monitor_val)
            current_lr = optimizer.param_groups[0]["lr"]

            self.history["phase"].append(phase.name)
            self.history["train_total"].append(train_metrics["total"])
            self.history["val_total"].append(val_metrics["total"])
            self.history["lr"].append(current_lr)
            for k in _METRIC_KEYS:
                if k != "total":
                    self.history[k].append(train_metrics[k])

            if monitor_val < best_tracker["monitor_val"]:
                best_tracker["monitor_val"] = monitor_val
                best_tracker["state"] = copy.deepcopy(self.model.state_dict())
                best_tracker["monitor_key"] = phase.monitor
                patience_counter = 0
            else:
                patience_counter += 1

            if (epoch + 1) % self.config.log_every == 0 or epoch == 0:
                logger.info(
                    "[%s] epoch %4d/%d | train=%.5f val=%.5f monitor=%.5f " "F_mae=%.2f%% lr=%.2e",
                    phase.name,
                    epoch + 1,
                    phase.epochs,
                    train_metrics["total"],
                    val_metrics["total"],
                    monitor_val,
                    train_metrics["F_mae_pct"],
                    current_lr,
                )

            if patience_counter >= self.config.early_stopping_patience:
                logger.info("Early stopping phase '%s' at epoch %d", phase.name, epoch + 1)
                break

        dt_min = (time.time() - t0) / 60
        logger.info(
            "Phase '%s' finished in %.1f min | best monitor = %.6f",
            phase.name,
            dt_min,
            best_tracker["monitor_val"],
        )

    def train(
        self, phases: list[PhaseSpec], train_loader: DataLoader, val_loader: DataLoader
    ) -> dict[str, Any]:
        """Run every phase in sequence and load the best final checkpoint.

        Returns
        -------
        dict with keys ``"history"`` (per-epoch metrics across all phases)
        and ``"best_monitor_val"`` (best value of the final phase's monitor
        metric).
        """
        best_tracker: dict[str, Any] = {
            "monitor_val": float("inf"),
            "state": None,
            "monitor_key": None,
        }

        for phase in phases:
            if (
                best_tracker["monitor_key"] is not None
                and best_tracker["monitor_key"] != phase.monitor
            ):
                # Monitor metric changed: the running best is no longer
                # comparable to values from this phase, so start a fresh
                # best-tracking context (matches the notebook's explicit
                # reset of best_val_loss/best_state immediately before
                # phase 3).
                best_tracker = {"monitor_val": float("inf"), "state": None, "monitor_key": None}
            self.run_phase(phase, train_loader, val_loader, best_tracker)

        if best_tracker["state"] is not None:
            self.model.load_state_dict(best_tracker["state"])

        return {"history": self.history, "best_monitor_val": best_tracker["monitor_val"]}


def save_checkpoint(
    path: str | Path,
    model: PhysicsConstrainedResidualSurrogate,
    scalers: Scalers,
    params: dict,
    output_cols: list[str],
    history: dict | None = None,
    architecture: dict | None = None,
) -> None:
    """Save a self-contained checkpoint (model weights + everything needed for inference).

    Mirrors the fields saved in notebook cell 14's ``torch.save(...,
    'best_model.pt')`` call, so ``scripts/predict.py`` can reconstruct the
    model and run inference without access to the training CSVs.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "params_physics": params,
            "output_cols": output_cols,
            "history": history or {},
            "architecture": architecture or {},
            **{k: torch.as_tensor(v) for k, v in scalers.to_dict().items()},
        },
        path,
    )
    logger.info("Saved checkpoint to %s", path)


def load_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[PhysicsConstrainedResidualSurrogate, Scalers, dict, list[str]]:
    """Load a checkpoint saved by :func:`save_checkpoint` and rebuild the model."""
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)

    scalers = Scalers.from_dict(
        {
            "scaler_x_mean": checkpoint["scaler_x_mean"].numpy(),
            "scaler_x_scale": checkpoint["scaler_x_scale"].numpy(),
            "scaler_y_mean": checkpoint["scaler_y_mean"].numpy(),
            "scaler_y_scale": checkpoint["scaler_y_scale"].numpy(),
        }
    )
    params = checkpoint["params_physics"]
    architecture = checkpoint.get("architecture", {})

    model = PhysicsConstrainedResidualSurrogate(
        params,
        scalers.x_mean,
        scalers.x_scale,
        scalers.y_mean,
        scalers.y_scale,
        level1_hidden=architecture.get("level1_hidden", (48, 48, 24)),
        level2_hidden=architecture.get("level2_hidden", (32, 24)),
        level3_hidden=architecture.get("level3_hidden", (32, 16)),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    return model, scalers, params, checkpoint.get("output_cols", constants.OUTPUT_COLUMNS)
