"""Reusable, low-level plotting primitives.

Each function builds one matplotlib figure from plain numpy arrays (no
dependency on the trained model or a specific evaluation report shape) and
optionally saves it to disk. ``visualization/figures.py`` composes these
primitives into the specific named figures used for reporting results.

Consolidates plotting code scattered across notebook cells 3, 7-9, 17,
20, 30-31, 33-34, 37-38, 40, 49, and 53 (see
``notebooks/cleaned/notebook_audit.md``) into one reusable module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


def _save(fig: plt.Figure, save_path: str | Path | None, dpi: int = 150) -> None:
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")


def plot_parity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "",
    xlabel: str = "FEM",
    ylabel: str = "Predicted",
    ax: plt.Axes | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Parity (predicted vs. ground-truth) scatter plot with a y=x reference line."""
    fig = ax.figure if ax is not None else plt.figure(figsize=(5, 5))
    ax = ax or fig.gca()

    ax.scatter(y_true, y_pred, s=6, alpha=0.4, c="steelblue")
    lo = min(np.min(y_true), np.min(y_pred))
    hi = max(np.max(y_true), np.max(y_pred))
    pad = 0.02 * (hi - lo + 1e-9)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "r-", lw=1.5, label="Ideal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    _save(fig, save_path)
    return fig


def plot_residual_histogram(
    residuals: np.ndarray,
    title: str = "",
    unit: str = "",
    ax: plt.Axes | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Histogram of prediction residuals (pred - true) with mean/zero markers."""
    fig = ax.figure if ax is not None else plt.figure(figsize=(6, 4))
    ax = ax or fig.gca()

    ax.hist(residuals, bins=50, color="steelblue", alpha=0.75, edgecolor="white", density=True)
    ax.axvline(0, color="red", lw=2, linestyle="--", label="Zero")
    ax.axvline(
        np.mean(residuals), color="green", lw=2, label=f"mean={np.mean(residuals):.3f} {unit}"
    )
    ax.set_xlabel(f"Residual ({unit})")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    _save(fig, save_path)
    return fig


def plot_per_output_bar(
    values: Sequence[float],
    labels: Sequence[str],
    ylabel: str,
    title: str = "",
    global_value: float | None = None,
    ax: plt.Axes | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Bar chart of a per-output metric (e.g. RMSE per flux-density column)."""
    fig = ax.figure if ax is not None else plt.figure(figsize=(10, 4))
    ax = ax or fig.gca()

    colors = ["#2196F3" if str(label).endswith("g") else "#FF5722" for label in labels]
    ax.bar(range(len(values)), values, color=colors, alpha=0.85)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if global_value is not None:
        ax.axhline(
            global_value, color="green", lw=2, linestyle="--", label=f"global = {global_value:.3f}"
        )
        ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    _save(fig, save_path)
    return fig


def plot_convergence(history: dict, save_path: str | Path | None = None) -> plt.Figure:
    """Multi-panel training-convergence figure across all phases.

    Reproduces the convergence plot at the end of notebook cell 14: total
    train/val loss (log scale), learning rate, and the individual
    physics-loss term decomposition, with vertical separators between
    training phases.
    """
    phases = np.array(history["phase"])
    epochs = np.arange(1, len(phases) + 1)
    phase_changes = np.where(phases[:-1] != phases[1:])[0] + 1

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    ax = axes[0, 0]
    ax.semilogy(epochs, history["train_total"], label="Train", color="steelblue", lw=1.5)
    ax.semilogy(epochs, history["val_total"], label="Val", color="coral", lw=1.5, ls="--")
    for change in phase_changes:
        ax.axvline(change, color="gray", lw=1, ls=":")
    ax.set_xlabel("Epoch (concatenated across phases)")
    ax.set_ylabel("Loss (log scale)")
    ax.set_title("Training / validation loss")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.semilogy(epochs, history["lr"], color="green", lw=1.5)
    for change in phase_changes:
        ax.axvline(change, color="gray", lw=1, ls=":")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate")
    ax.set_title("Learning-rate schedule")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    for key, color in [
        ("data_B", "#2196F3"),
        ("grad_zero", "#FF5722"),
        ("antisym", "#4CAF50"),
        ("sat", "#FF9800"),
        ("flux", "#9C27B0"),
        ("force", "#F44336"),
    ]:
        values = history.get(key, [])
        if values and any(v > 0 for v in values):
            ax.semilogy(epochs[: len(values)], values, label=key, color=color, lw=1.2)
    for change in phase_changes:
        ax.axvline(change, color="gray", lw=1, ls=":")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss term (log scale)")
    ax.set_title("Loss-term decomposition")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    f_mae = history.get("F_mae_pct", [])
    if f_mae:
        ax.plot(epochs[: len(f_mae)], f_mae, color="red", lw=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Force MAE (%)")
    ax.set_title("Force error over training")
    ax.grid(True, alpha=0.3)

    fig.suptitle("Training convergence — sequential multi-phase schedule", fontweight="bold")
    fig.tight_layout()

    _save(fig, save_path)
    return fig


def plot_b_theta(
    theta_left_deg: np.ndarray,
    theta_right_deg: np.ndarray,
    b_fem: np.ndarray,
    b_analytical: np.ndarray,
    b_surrogate: np.ndarray,
    point_label: str = "",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Per-pole B(theta) line plot returning to zero between poles.

    Reproduces the clearer of the two B(theta) plotting styles in the
    notebook (cell 34, which supersedes cell 31): each pole is drawn as an
    independent 0 -> Bg -> Bd -> 0 segment rather than a continuous line
    across pole boundaries, so adjacent poles are not visually connected.
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    series = [
        (b_fem, "blue", "o", "-", "FEM"),
        (b_analytical, "red", "s", "--", "Analytical"),
        (b_surrogate, "green", "^", "-", "Surrogate"),
    ]
    n_poles = len(theta_left_deg)

    for values, color, marker, linestyle, label in series:
        first = True
        for p in range(n_poles):
            theta_plot = (
                np.array(
                    [theta_left_deg[p], theta_left_deg[p], theta_right_deg[p], theta_right_deg[p]]
                )
                % 360
            )
            b_plot = np.array([0.0, values[2 * p], values[2 * p + 1], 0.0])
            ax.plot(
                theta_plot,
                b_plot,
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=2,
                markersize=4,
                alpha=0.9,
                label=label if first else None,
            )
            first = False

    ax.axhline(0, color="black", linewidth=1, alpha=0.5)
    ax.set_xlabel(r"$\theta$ (deg)")
    ax.set_ylabel(r"$B(\theta)$ (T)")
    ax.set_title(f"B(theta) per pole {point_label}".strip())
    ax.set_xlim([0, 360])
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    fig.tight_layout()

    _save(fig, save_path)
    return fig


def plot_polar_b_theta(
    theta_left_deg: np.ndarray,
    theta_right_deg: np.ndarray,
    b_fem: np.ndarray,
    b_analytical: np.ndarray,
    b_surrogate: np.ndarray,
    point_label: str = "",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Polar variant of :func:`plot_b_theta` for a single operating point.

    Optional figure. The original notebook (cell 33) overlaid an external
    FEM reference curve loaded from a ``.mat`` file not available in this
    repository (see ``notebooks/cleaned/notebook_audit.md``, item 3); that
    overlay is intentionally omitted here.
    """
    fig, ax = plt.subplots(figsize=(4, 4), subplot_kw={"projection": "polar"})
    n_poles = len(theta_left_deg)

    series = [
        (b_fem, "blue", "o", "-", "FEM"),
        (b_analytical, "red", "s", "--", "Analytical"),
        (b_surrogate, "black", "^", "-", "Surrogate"),
    ]
    for values, color, marker, linestyle, label in series:
        for p in range(n_poles):
            theta_pair_rad = np.deg2rad([theta_left_deg[p], theta_right_deg[p]])
            b_pair = np.abs([values[2 * p], values[2 * p + 1]])
            ax.plot(
                theta_pair_rad,
                b_pair,
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=1,
                markersize=2,
                alpha=0.85,
            )
        ax.plot([], [], color=color, marker=marker, linestyle=linestyle, label=label)

    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_title(f"Polar B(theta) {point_label}".strip(), fontsize=9)
    ax.legend(fontsize=6, loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=3)
    fig.tight_layout()

    _save(fig, save_path)
    return fig


def plot_error_map(
    x: np.ndarray,
    y: np.ndarray,
    error_values: np.ndarray,
    xlabel: str,
    ylabel: str,
    title: str = "",
    cbar_label: str = "",
    highlight_idx: np.ndarray | None = None,
    ax: plt.Axes | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Scatter map of an error metric over a 2D operating-point slice.

    Used for worst-case error localization (e.g. error vs. (Ix, Iy) or
    (xc, yc)), reproducing notebook cell 49.
    """
    fig = ax.figure if ax is not None else plt.figure(figsize=(6, 5))
    ax = ax or fig.gca()

    sc = ax.scatter(
        x,
        y,
        c=error_values,
        cmap="hot_r",
        s=15,
        alpha=0.8,
        vmin=0,
        vmax=np.percentile(error_values, 99),
    )
    fig.colorbar(sc, ax=ax, label=cbar_label)
    if highlight_idx is not None and len(highlight_idx) > 0:
        ax.scatter(x[highlight_idx], y[highlight_idx], s=80, marker="*", color="blue", zorder=5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    _save(fig, save_path)
    return fig


def plot_cv_summary(fold_results: list[dict], save_path: str | Path | None = None) -> plt.Figure:
    """Cross-validation summary figure: RMSE_B per fold, distribution, and per-stratum boxplot.

    Reproduces the CV summary figure of notebook cell 53.
    """
    rmse_b = np.array([r["rmse_B_mT"] for r in fold_results])
    repeats = sorted({r["repeat"] for r in fold_results})

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    ax = axes[0]
    for rep in repeats:
        folds = [r["fold"] for r in fold_results if r["repeat"] == rep]
        vals = [r["rmse_B_mT"] for r in fold_results if r["repeat"] == rep]
        ax.plot(folds, vals, "o-", label=f"Repeat {rep}")
    ax.axhline(rmse_b.mean(), color="black", lw=2, ls="--", label=f"mean={rmse_b.mean():.2f} mT")
    ax.set_xlabel("Fold")
    ax.set_ylabel("RMSE B (mT)")
    ax.set_title("RMSE B per fold")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.hist(rmse_b, bins=max(5, len(rmse_b) // 2), color="steelblue", alpha=0.75, edgecolor="white")
    ax.axvline(rmse_b.mean(), color="red", lw=2, label=f"mean={rmse_b.mean():.2f} mT")
    ax.set_xlabel("RMSE B (mT)")
    ax.set_ylabel("Count")
    ax.set_title("RMSECV distribution")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    strata_names = list(fold_results[0]["per_stratum_rmse_B_mT"].keys())
    data = [
        [
            r["per_stratum_rmse_B_mT"][s]
            for r in fold_results
            if r["per_stratum_rmse_B_mT"][s] is not None
        ]
        for s in strata_names
    ]
    ax.boxplot(data, labels=strata_names, patch_artist=True, boxprops=dict(facecolor="lightblue"))
    ax.set_ylabel("RMSE B (mT)")
    ax.set_title("RMSE B per saturation stratum")
    ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("Repeated stratified cross-validation summary", fontweight="bold")
    fig.tight_layout()

    _save(fig, save_path)
    return fig
