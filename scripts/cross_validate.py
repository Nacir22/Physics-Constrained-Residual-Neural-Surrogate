#!/usr/bin/env python3
"""Repeated stratified K-fold cross-validation.

Reproduces the repeated stratified 3x5-fold cross-validation study of
notebook cell 53. Trains a fresh model per fold (3 micro-phases each) on
the pooled train+validation data (the independent test set is never used
here), and reports RMSECV mean +/- std with a 95% confidence interval.

Usage
-----
    python scripts/cross_validate.py --config configs/evaluation.yaml

Note: this reproduces the *full* notebook study (3 repeats x 5 folds, each
with an 800+400+800-epoch micro-phase schedule) and is computationally
expensive — expect a long runtime on CPU. Reduce
``cross_validation.n_repeats`` / ``n_splits`` / phase epoch counts in
``configs/evaluation.yaml`` for a quicker, approximate check.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from residual_surrogate.config import load_config
from residual_surrogate.data.preprocessing import Scalers
from residual_surrogate.evaluation.cross_validation import CVConfig, run_cross_validation
from residual_surrogate.training.losses import LossWeights
from residual_surrogate.visualization import figures
from residual_surrogate.utils.logging import get_logger
from residual_surrogate.utils.paths import ensure_dir, find_project_root, resolve_path
from residual_surrogate.utils.seed import set_seed

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=str, default="configs/evaluation.yaml", help="Path to a YAML config file."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = find_project_root()
    cfg = load_config(resolve_path(args.config, root))

    set_seed(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    processed_path = resolve_path(cfg.data.processed_path, root) / "dataset.npz"
    if not processed_path.exists():
        raise FileNotFoundError(f"{processed_path} not found. Run scripts/prepare_data.py first.")
    data = np.load(processed_path, allow_pickle=True)

    scalers = Scalers.from_dict(
        {
            "scaler_x_mean": data["scaler_x_mean"],
            "scaler_x_scale": data["scaler_x_scale"],
            "scaler_y_mean": data["scaler_y_mean"],
            "scaler_y_scale": data["scaler_y_scale"],
        }
    )

    # Cross-validation pool: train + validation indices, excluding the
    # independent test set entirely (matches notebook cell 53's X_cv).
    idx_trainval = np.concatenate([data["idx_train"], data["idx_val"]])
    X_cv = data["X_norm"][idx_trainval]
    Y_cv = data["Y_norm"][idx_trainval]
    strata_cv = data["strata"][idx_trainval]
    logger.info(
        "Cross-validation pool: %d samples (test set of %d excluded)",
        len(idx_trainval),
        len(data["idx_test"]),
    )

    architecture = {
        "level1_hidden": list(cfg.model.level1_hidden),
        "level2_hidden": list(cfg.model.level2_hidden),
        "level3_hidden": list(cfg.model.level3_hidden),
    }
    cv_config = CVConfig.from_config(cfg.cross_validation)
    loss_weights = LossWeights(lambda1_grad_zero=0.05)

    summary = run_cross_validation(
        X_cv,
        Y_cv,
        strata_cv,
        cfg.physics.to_dict(),
        scalers,
        architecture,
        loss_weights,
        cv_config,
        device,
    )

    out_path = resolve_path(cfg.cross_validation.metrics_output_path, root)
    ensure_dir(out_path.parent)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    rmse = summary["rmse_B_mT"]
    err_f = summary["relative_error_F_pct"]
    logger.info(
        "RMSECV = %.2f +/- %.2f mT (95%% CI [%.2f, %.2f]) over %d folds | "
        "rel.err.|F| = %.2f +/- %.2f%%",
        rmse["mean"],
        rmse["std"],
        rmse["ci95_lower"],
        rmse["ci95_upper"],
        rmse["n_folds"],
        err_f["mean"],
        err_f["std"],
    )
    logger.info("Saved cross-validation report to %s", out_path)

    figures_dir = resolve_path(cfg.cross_validation.figures_path, root)
    figures.figure_cross_validation_summary(summary["fold_results"], figures_dir)
    logger.info("Saved cross-validation summary figure to %s", figures_dir)


if __name__ == "__main__":
    main()
