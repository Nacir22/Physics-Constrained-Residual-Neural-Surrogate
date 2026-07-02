"""Named report figures, composed from ``visualization/plots.py`` primitives.

Each function here produces one of the specific figures called for in the
project report: predicted-vs-FEM parity plots, analytical-vs-surrogate
comparison, residual distributions, per-zone (saturation stratum) error
analysis, worst-case examples, and the cross-validation summary. These are
meant to be called from ``scripts/evaluate.py`` / ``scripts/cross_validate.py``
after a report dict has been produced by
``evaluation/reports.py::build_evaluation_report`` or
``evaluation/cross_validation.py::run_cross_validation``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from residual_surrogate import constants
from residual_surrogate.visualization import plots


def figure_predicted_vs_fem_flux(
    B_pred: np.ndarray, B_true: np.ndarray, out_dir: str | Path
) -> Path:
    """Parity plot of all 24 predicted vs. FEM flux-density outputs (small multiples)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 6, figsize=(20, 14))
    for k, (ax, name) in enumerate(zip(axes.flat, constants.FLUX_COLUMNS)):
        rmse_k = float(np.sqrt(np.mean((B_pred[:, k] - B_true[:, k]) ** 2)) * 1e3)
        plots.plot_parity(
            B_true[:, k] * 1e3,
            B_pred[:, k] * 1e3,
            title=f"{name} (RMSE={rmse_k:.2f} mT)",
            xlabel="FEM (mT)",
            ylabel="Surrogate (mT)",
            ax=ax,
        )
        ax.title.set_fontsize(8)
    fig.suptitle("Predicted vs. FEM flux density (24 half-pole outputs)", fontweight="bold")
    fig.tight_layout()

    out_path = Path(out_dir) / "predicted_vs_fem_flux.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return out_path


def figure_predicted_vs_fem_force(Fx_pred, Fy_pred, Fx_true, Fy_true, out_dir: str | Path) -> Path:
    """Parity plots for Fx, Fy, and |F|."""
    import matplotlib.pyplot as plt

    F_pred = np.sqrt(Fx_pred**2 + Fy_pred**2)
    F_true = np.sqrt(Fx_true**2 + Fy_true**2)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, name, pred, true in zip(
        axes, ["Fx", "Fy", "|F|"], [Fx_pred, Fy_pred, F_pred], [Fx_true, Fy_true, F_true]
    ):
        rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
        plots.plot_parity(
            true,
            pred,
            title=f"{name} (RMSE={rmse:.2f} N)",
            xlabel="FEM (N)",
            ylabel="Surrogate (N)",
            ax=ax,
        )
    fig.suptitle("Predicted vs. FEM suspension force", fontweight="bold")
    fig.tight_layout()

    out_path = Path(out_dir) / "predicted_vs_fem_force.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return out_path


def figure_analytical_vs_surrogate(
    B_true: np.ndarray, B_surrogate: np.ndarray, B_analytical: np.ndarray, out_dir: str | Path
) -> Path:
    """Bar chart comparing surrogate vs. analytical-only RMSE, per output and globally."""
    import matplotlib.pyplot as plt

    rmse_sur = np.sqrt(np.mean((B_surrogate - B_true) ** 2, axis=0)) * 1e3
    rmse_ana = np.sqrt(np.mean((B_analytical - B_true) ** 2, axis=0)) * 1e3

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(constants.FLUX_COLUMNS))
    width = 0.35
    ax.bar(x - width / 2, rmse_ana, width, label="Analytical", color="#FF9800", alpha=0.85)
    ax.bar(x + width / 2, rmse_sur, width, label="Surrogate", color="#2196F3", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(constants.FLUX_COLUMNS, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("RMSE (mT)")
    ax.set_title("Analytical baseline vs. surrogate — RMSE per output")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()

    out_path = Path(out_dir) / "analytical_vs_surrogate.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return out_path


def figure_residual_error_distributions(
    B_pred: np.ndarray, B_true: np.ndarray, out_dir: str | Path
) -> Path:
    """Histogram + per-output boxplot of flux-density residuals."""
    import matplotlib.pyplot as plt

    residuals_mT = (B_pred - B_true) * 1e3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    plots.plot_residual_histogram(
        residuals_mT.flatten(), title="Residual distribution", unit="mT", ax=ax1
    )
    ax2.boxplot(
        [residuals_mT[:, k] for k in range(residuals_mT.shape[1])],
        labels=constants.FLUX_COLUMNS,
        patch_artist=True,
        boxprops=dict(facecolor="lightblue"),
    )
    ax2.axhline(0, color="red", lw=1.5, ls="--")
    ax2.set_xticklabels(constants.FLUX_COLUMNS, rotation=45, ha="right", fontsize=7)
    ax2.set_ylabel("Residual (mT)")
    ax2.set_title("Residuals per output")
    ax2.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()

    out_path = Path(out_dir) / "residual_error_distributions.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return out_path


def figure_physical_zone_error_analysis(per_stratum: dict, out_dir: str | Path) -> Path:
    """Bar chart of RMSE_B and relative |F| error per saturation stratum."""
    import matplotlib.pyplot as plt

    names = [
        n for n in constants.STRATUM_NAMES if not per_stratum.get(n, {}).get("insufficient_samples")
    ]
    rmse_b = [per_stratum[n]["induction"]["rmse_mT"] for n in names]
    err_f = [per_stratum[n]["force"]["relative_error_Fmag_pct"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].bar(names, rmse_b, color="#2196F3", alpha=0.85)
    axes[0].set_ylabel("RMSE B (mT)")
    axes[0].set_title("Flux-density RMSE by saturation zone")
    axes[0].grid(True, alpha=0.3, axis="y")

    axes[1].bar(names, err_f, color="#FF5722", alpha=0.85)
    axes[1].set_ylabel("Relative error |F| (%)")
    axes[1].set_title("Force error by saturation zone")
    axes[1].grid(True, alpha=0.3, axis="y")
    fig.tight_layout()

    out_path = Path(out_dir) / "physical_zone_error_analysis.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return out_path


def figure_worst_case_examples(
    X_phys: np.ndarray,
    B_pred: np.ndarray,
    B_true: np.ndarray,
    worst_case: dict,
    out_dir: str | Path,
) -> Path:
    """Error localization maps in (Ix, Iy) and (xc, yc) for the worst-case points."""
    err_point_mT = np.abs(B_pred - B_true).max(axis=1) * 1e3
    idx_worst = np.array(worst_case["top_k_indices_B"])

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    plots.plot_error_map(
        X_phys[:, 0],
        X_phys[:, 1],
        err_point_mT,
        xlabel="Ix (A)",
        ylabel="Iy (A)",
        title="Worst-case flux error in (Ix, Iy)",
        cbar_label="max |error| (mT)",
        highlight_idx=idx_worst,
        ax=axes[0],
    )
    plots.plot_error_map(
        X_phys[:, 2] * 1e6,
        X_phys[:, 3] * 1e6,
        err_point_mT,
        xlabel="xc (um)",
        ylabel="yc (um)",
        title="Worst-case flux error in (xc, yc)",
        cbar_label="max |error| (mT)",
        highlight_idx=idx_worst,
        ax=axes[1],
    )
    fig.tight_layout()

    out_path = Path(out_dir) / "worst_case_examples.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return out_path


def figure_cross_validation_summary(fold_results: list[dict], out_dir: str | Path) -> Path:
    """Cross-validation summary figure (RMSECV per fold, distribution, per-stratum boxplot)."""
    out_path = Path(out_dir) / "cross_validation_summary.png"
    plots.plot_cv_summary(fold_results, save_path=out_path)
    return out_path
