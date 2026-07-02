"""Repeated stratified K-fold cross-validation.

Reproduces ``entrainer_fold_26`` / ``evaluer_fold_26`` (notebook cell 53):
for each fold, a fresh :class:`PhysicsConstrainedResidualSurrogate` is
trained with the same 3-micro-phase schedule as the main training run
(A: induction free, B: level-1 frozen, C: joint force fine-tune) and
evaluated on the held-out fold. Aggregates RMSECV mean, standard deviation,
and a 95% confidence interval across all repeat x fold combinations.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from residual_surrogate import constants
from residual_surrogate.data.preprocessing import Scalers
from residual_surrogate.data.splits import repeated_stratified_kfold
from residual_surrogate.evaluation.metrics import force_metrics, induction_metrics
from residual_surrogate.models.surrogate import PhysicsConstrainedResidualSurrogate
from residual_surrogate.training.losses import LossWeights, physics_constrained_loss
from residual_surrogate.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class CVConfig:
    """Cross-validation hyperparameters (see ``configs/evaluation.yaml``)."""

    n_splits: int = 5
    n_repeats: int = 3
    phase_a_epochs: int = 800
    phase_b_epochs: int = 400
    phase_c_epochs: int = 800
    patience: int = 100
    learning_rate_ab: float = 1e-3
    learning_rate_c: float = 5e-5
    lambda5_force_c: float = 0.5
    batch_size: int = 128
    grad_clip_norm: float = 1.0

    @classmethod
    def from_config(cls, cv_cfg) -> "CVConfig":
        return cls(
            n_splits=cv_cfg.n_splits,
            n_repeats=cv_cfg.n_repeats,
            phase_a_epochs=cv_cfg.phase_a_epochs,
            phase_b_epochs=cv_cfg.phase_b_epochs,
            phase_c_epochs=cv_cfg.phase_c_epochs,
            patience=cv_cfg.patience,
            learning_rate_ab=cv_cfg.learning_rate_ab,
            learning_rate_c=cv_cfg.learning_rate_c,
            lambda5_force_c=cv_cfg.lambda5_force_c,
            batch_size=cv_cfg.batch_size,
        )


def _train_micro_phase(
    model,
    loader_tr,
    loader_va,
    params,
    device,
    n_epochs,
    lambda5,
    freeze_level1,
    lr,
    patience,
    grad_clip_norm,
    loss_weights,
) -> tuple[dict, float]:
    """One CV micro-phase. Returns ``(best_state_dict, best_val_data_B)``."""
    for p in model.analytical.parameters():
        p.requires_grad_(not freeze_level1)
    for p in model.mean_induction_net.parameters():
        p.requires_grad_(not freeze_level1)
    for p in model.gradient_net.parameters():
        p.requires_grad_(True)
    for p in model.force_net.parameters():
        p.requires_grad_(True)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr, betas=(0.9, 0.999), eps=1e-8
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(15, patience // 4), min_lr=1e-6
    )

    weights = loss_weights.with_lambda5(lambda5)
    best_val_b = float("inf")
    best_state = None
    patience_counter = 0

    for _epoch in range(n_epochs):
        model.train()
        for x_b, y_b in loader_tr:
            x_b, y_b = x_b.to(device), y_b.to(device)
            x_coll = torch.empty(64, constants.N_INPUTS, device=device).uniform_(-3, 3)
            loss, _ = physics_constrained_loss(model, x_b, y_b, x_coll, params, weights)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()

        model.eval()
        val_b_total, n_val = 0.0, 0
        with torch.no_grad():
            for x_v, y_v in loader_va:
                x_v, y_v = x_v.to(device), y_v.to(device)
                x_coll_v = torch.empty(128, constants.N_INPUTS, device=device).uniform_(-3, 3)
                _, details = physics_constrained_loss(model, x_v, y_v, x_coll_v, params, weights)
                val_b_total += details["data_B"]
                n_val += 1
        val_b = val_b_total / max(n_val, 1)
        scheduler.step(val_b)

        if val_b < best_val_b:
            best_val_b = val_b
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= patience:
            break

    return best_state, best_val_b


def train_one_fold(
    X_tr,
    Y_tr,
    X_va,
    Y_va,
    params,
    x_mean,
    x_scale,
    y_mean,
    y_scale,
    device,
    cv_config: CVConfig,
    architecture: dict,
    loss_weights: LossWeights,
) -> PhysicsConstrainedResidualSurrogate:
    """Train one CV fold with the 3-micro-phase schedule (A -> B -> C)."""
    model = PhysicsConstrainedResidualSurrogate(
        params, x_mean, x_scale, y_mean, y_scale, **architecture
    ).to(device)

    ds_tr = TensorDataset(
        torch.as_tensor(X_tr, dtype=torch.float32), torch.as_tensor(Y_tr, dtype=torch.float32)
    )
    ds_va = TensorDataset(
        torch.as_tensor(X_va, dtype=torch.float32), torch.as_tensor(Y_va, dtype=torch.float32)
    )
    loader_tr = DataLoader(ds_tr, batch_size=cv_config.batch_size, shuffle=True, drop_last=True)
    loader_va = DataLoader(ds_va, batch_size=256, shuffle=False)

    common = dict(
        model=model,
        loader_tr=loader_tr,
        loader_va=loader_va,
        params=params,
        device=device,
        patience=cv_config.patience,
        grad_clip_norm=cv_config.grad_clip_norm,
        loss_weights=loss_weights,
    )

    # Micro-phase A: induction only, levels 1+2 free.
    state_a, val_a = _train_micro_phase(
        n_epochs=cv_config.phase_a_epochs,
        lambda5=0.0,
        freeze_level1=False,
        lr=cv_config.learning_rate_ab,
        **common,
    )

    # Micro-phase B: induction only, level 1 frozen; continues from A's best.
    model.load_state_dict(state_a)
    state_b, val_b = _train_micro_phase(
        n_epochs=cv_config.phase_b_epochs,
        lambda5=0.0,
        freeze_level1=True,
        lr=cv_config.learning_rate_ab,
        **common,
    )

    best_ab_state, best_ab_val = (state_b, val_b) if val_b <= val_a else (state_a, val_a)

    # Micro-phase C: joint force fine-tune; continues from the best of A/B.
    model.load_state_dict(best_ab_state)
    state_c, val_c = _train_micro_phase(
        n_epochs=cv_config.phase_c_epochs,
        lambda5=cv_config.lambda5_force_c,
        freeze_level1=False,
        lr=cv_config.learning_rate_c,
        **common,
    )

    final_state = state_c if val_c < best_ab_val else best_ab_state
    model.load_state_dict(final_state)
    model.eval()
    return model


def evaluate_fold(
    model: PhysicsConstrainedResidualSurrogate,
    X_va,
    Y_va,
    scalers: Scalers,
    device,
    bsat: float = 1.4,
    lower: float = 0.95,
    upper: float = 1.05,
) -> dict[str, Any]:
    """Evaluate a trained fold model on its held-out validation split."""
    ds = TensorDataset(
        torch.as_tensor(X_va, dtype=torch.float32), torch.as_tensor(Y_va, dtype=torch.float32)
    )
    loader = DataLoader(ds, batch_size=128, shuffle=False)

    B_pred_l, B_true_l, Fx_p_l, Fy_p_l, Fx_t_l, Fy_t_l = [], [], [], [], [], []
    model.eval()
    with torch.no_grad():
        for x_v, y_v in loader:
            x_v = x_v.to(device)
            out = model(x_v)
            y_p_phys = scalers.inverse_transform_y(out.y_pred_norm.cpu().numpy())
            y_t_phys = scalers.inverse_transform_y(y_v.numpy())
            B_pred_l.append(y_p_phys[:, : constants.N_FLUX_OUTPUTS])
            B_true_l.append(y_t_phys[:, : constants.N_FLUX_OUTPUTS])
            Fx_p_l.append(y_p_phys[:, 24])
            Fy_p_l.append(y_p_phys[:, 25])
            Fx_t_l.append(y_t_phys[:, 24])
            Fy_t_l.append(y_t_phys[:, 25])

    B_pred, B_true = np.vstack(B_pred_l), np.vstack(B_true_l)
    Fx_p, Fy_p = np.concatenate(Fx_p_l), np.concatenate(Fy_p_l)
    Fx_t, Fy_t = np.concatenate(Fx_t_l), np.concatenate(Fy_t_l)

    ind = induction_metrics(B_pred, B_true)
    frc = force_metrics(Fx_p, Fy_p, Fx_t, Fy_t)

    b_abs_max = np.max(np.abs(B_true), axis=1)
    strata = constants.classify_saturation_stratum(b_abs_max, bsat=bsat, lower=lower, upper=upper)

    per_stratum_rmse: dict[str, float | None] = {}
    per_stratum_err_f: dict[str, float | None] = {}
    for s, name in enumerate(constants.STRATUM_NAMES):
        mask = strata == s
        if mask.sum() < 5:
            per_stratum_rmse[name] = None
            per_stratum_err_f[name] = None
            continue
        per_stratum_rmse[name] = float(np.sqrt(np.mean((B_pred[mask] - B_true[mask]) ** 2)) * 1e3)
        f_p_m = np.sqrt(Fx_p[mask] ** 2 + Fy_p[mask] ** 2)
        f_t_m = np.sqrt(Fx_t[mask] ** 2 + Fy_t[mask] ** 2)
        per_stratum_err_f[name] = float(np.mean(np.abs(f_p_m - f_t_m) / (f_t_m + 1e-8)) * 100)

    return {
        "rmse_B_mT": ind.rmse_mT,
        "r2_B": ind.r2,
        "relative_error_B_pct": ind.relative_error_pct,
        "mae_F_N": frc.mae_Fmag_N,
        "relative_error_F_pct": frc.relative_error_Fmag_pct,
        "per_stratum_rmse_B_mT": per_stratum_rmse,
        "per_stratum_relative_error_F_pct": per_stratum_err_f,
    }


def _mean_std_ci95(values: list[float]) -> dict[str, float]:
    arr = np.array([v for v in values if v is not None], dtype=float)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    ci = 1.96 * std / np.sqrt(len(arr)) if len(arr) > 0 else 0.0
    return {
        "mean": mean,
        "std": std,
        "ci95_lower": mean - ci,
        "ci95_upper": mean + ci,
        "n_folds": int(len(arr)),
    }


def summarize_cv_results(fold_results: list[dict]) -> dict[str, Any]:
    """Aggregate mean/std/95% CI of RMSE_B and relative force error across folds.

    ``rmse_B_mT`` here is the RMSECV reported in the README: the mean +/-
    std of the per-fold flux-density RMSE across all
    ``n_repeats * n_splits`` folds, with a 95% confidence interval on the
    mean.
    """
    return {
        "rmse_B_mT": _mean_std_ci95([r["rmse_B_mT"] for r in fold_results]),
        "relative_error_F_pct": _mean_std_ci95([r["relative_error_F_pct"] for r in fold_results]),
    }


def run_cross_validation(
    X_norm: np.ndarray,
    Y_norm: np.ndarray,
    strata: np.ndarray,
    params: dict,
    scalers: Scalers,
    architecture: dict,
    loss_weights: LossWeights,
    cv_config: CVConfig,
    device,
) -> dict[str, Any]:
    """Run the full repeated stratified K-fold cross-validation study."""
    fold_results = []
    t0 = time.time()

    for rep, fold, idx_tr, idx_va in repeated_stratified_kfold(
        strata, n_splits=cv_config.n_splits, n_repeats=cv_config.n_repeats
    ):
        t_fold = time.time()
        model = train_one_fold(
            X_norm[idx_tr],
            Y_norm[idx_tr],
            X_norm[idx_va],
            Y_norm[idx_va],
            params,
            scalers.x_mean,
            scalers.x_scale,
            scalers.y_mean,
            scalers.y_scale,
            device,
            cv_config,
            architecture,
            loss_weights,
        )
        metrics = evaluate_fold(model, X_norm[idx_va], Y_norm[idx_va], scalers, device)
        metrics.update({"repeat": rep + 1, "fold": fold + 1, "n_val": int(len(idx_va))})
        fold_results.append(metrics)
        logger.info(
            "Repeat %d/%d fold %d/%d: RMSE_B=%.3f mT, err|F|=%.2f%% (%.0fs)",
            rep + 1,
            cv_config.n_repeats,
            fold + 1,
            cv_config.n_splits,
            metrics["rmse_B_mT"],
            metrics["relative_error_F_pct"],
            time.time() - t_fold,
        )

    summary = summarize_cv_results(fold_results)
    summary["fold_results"] = fold_results
    summary["total_time_minutes"] = (time.time() - t0) / 60
    return summary
