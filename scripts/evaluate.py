#!/usr/bin/env python3
"""Evaluate a trained checkpoint on the independent test set.

Reproduces the test-set evaluation of notebook cells 15, 19, 24-27, 29,
40-43, and 49: global + per-output flux-density and force metrics,
comparison against the analytical-only baseline, per-saturation-stratum
breakdown, and worst-case analysis. Writes a JSON report to
``results/metrics/evaluation_report.json``.

Usage
-----
    python scripts/evaluate.py --config configs/evaluation.yaml \\
        --checkpoint results/checkpoints/best_model.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from residual_surrogate.config import load_config
from residual_surrogate.data.dataset import to_tensor_dataset
from residual_surrogate.evaluation.reports import build_evaluation_report, save_report
from residual_surrogate.training.trainer import load_checkpoint
from residual_surrogate.utils.logging import get_logger
from residual_surrogate.utils.paths import find_project_root, resolve_path

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=str, default="configs/evaluation.yaml", help="Path to a YAML config file."
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to a trained model checkpoint (.pt)."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = find_project_root()
    cfg = load_config(resolve_path(args.config, root))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = resolve_path(args.checkpoint, root)
    model, scalers, params, output_cols = load_checkpoint(checkpoint_path, device=device)
    logger.info("Loaded checkpoint from %s", checkpoint_path)

    processed_path = resolve_path(cfg.data.processed_path, root) / "dataset.npz"
    if not processed_path.exists():
        raise FileNotFoundError(
            f"{processed_path} not found. Run scripts/prepare_data.py first."
        )
    data = np.load(processed_path, allow_pickle=True)

    test_dataset = to_tensor_dataset(data["X_norm"][data["idx_test"]], data["Y_norm"][data["idx_test"]])
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=256, shuffle=False)
    logger.info("Evaluating on %d independent test samples", len(test_dataset))

    report = build_evaluation_report(
        model, test_loader, scalers, device,
        bsat=cfg.strata.bsat,
        top_k=cfg.evaluation.worst_case_top_k,
        percentiles=tuple(cfg.evaluation.worst_case_percentiles),
    )

    out_path = resolve_path(cfg.evaluation.metrics_output_path, root)
    save_report(report, out_path)
    logger.info("Saved evaluation report to %s", out_path)

    ind = report["surrogate"]["induction"]
    frc = report["surrogate"]["force"]
    logger.info(
        "Test set (N=%d): RMSE_B=%.3f mT | rel.err.B=%.3f%% | rel.err.|F|=%.3f%% | "
        "RMSE reduction vs analytical=%.1f%%",
        report["n_test_samples"], ind["rmse_mT"], ind["relative_error_pct"],
        frc["relative_error_Fmag_pct"], report["rmse_reduction_vs_analytical_pct"],
    )


if __name__ == "__main__":
    main()
