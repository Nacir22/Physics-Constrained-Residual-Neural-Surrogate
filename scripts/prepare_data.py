#!/usr/bin/env python3
"""Build the processed, normalized, split dataset from raw FEM CSV exports.

Reproduces notebook cells 2, 5, and 6 (data loading, normalization, and
stratified 70/15/15 splitting) as a single reproducible CLI step. Writes a
single ``data/processed/dataset.npz`` archive consumed by
``scripts/train.py``, ``scripts/evaluate.py``, and ``scripts/cross_validate.py``.

Usage
-----
    python scripts/prepare_data.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from residual_surrogate.config import load_config
from residual_surrogate.data.preprocessing import (
    Scalers,
    apply_optional_displacement_filter,
    drop_nan_rows,
    load_raw_dataset,
    split_inputs_targets,
)
from residual_surrogate.data.splits import compute_strata, stratified_train_val_test_split
from residual_surrogate.utils.logging import get_logger
from residual_surrogate.utils.paths import ensure_dir, find_project_root, resolve_path
from residual_surrogate.utils.seed import set_seed

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to a YAML config file."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = find_project_root()
    cfg = load_config(resolve_path(args.config, root))

    set_seed(cfg.project.seed)

    raw_dir = resolve_path(cfg.data.raw_path, root)
    processed_dir = ensure_dir(resolve_path(cfg.data.processed_path, root))

    logger.info("Loading raw CSV files from %s", raw_dir)
    df = load_raw_dataset(raw_dir)
    logger.info("Loaded %d rows, %d columns", *df.shape)

    df = apply_optional_displacement_filter(
        df,
        threshold_m=cfg.data.r_filter_threshold_m,
        enabled=cfg.data.apply_r_filter,
    )
    if cfg.data.apply_r_filter:
        logger.info("Applied displacement filter -> %d rows remaining", len(df))

    X_raw, Y_raw, output_cols = split_inputs_targets(
        df,
        input_cols=list(cfg.data.input_features),
        flux_cols=list(cfg.data.flux_columns),
        force_cols=list(cfg.data.force_columns),
    )
    X_raw, Y_raw, n_dropped = drop_nan_rows(X_raw, Y_raw)
    if n_dropped:
        logger.warning("Dropped %d rows containing NaN values", n_dropped)

    n_flux = len(cfg.data.flux_columns)
    strata, b_abs_max = compute_strata(Y_raw[:, :n_flux], bsat=cfg.physics.Bsat)
    for s, name in enumerate(["linear", "near_saturation", "saturated"]):
        n = int((strata == s).sum())
        logger.info("Stratum %d (%s): %d samples (%.1f%%)", s, name, n, 100 * n / len(strata))

    # Fit scalers on the full dataset (matches notebook cell 5, which fits
    # StandardScaler before splitting).
    scalers = Scalers.fit(X_raw, Y_raw)
    X_norm = scalers.transform_x(X_raw)
    Y_norm = scalers.transform_y(Y_raw)

    split = stratified_train_val_test_split(
        n_samples=len(X_norm),
        strata=strata,
        train_fraction=cfg.data.train_fraction,
        val_fraction=cfg.data.val_fraction,
        test_fraction=cfg.data.test_fraction,
        seed=cfg.project.seed,
    )
    logger.info(
        "Split -> train: %d, val: %d, test: %d",
        len(split.train),
        len(split.val),
        len(split.test),
    )

    out_path = processed_dir / "dataset.npz"
    np.savez(
        out_path,
        X_raw=X_raw,
        Y_raw=Y_raw,
        X_norm=X_norm,
        Y_norm=Y_norm,
        strata=strata,
        b_abs_max=b_abs_max,
        idx_train=split.train,
        idx_val=split.val,
        idx_test=split.test,
        output_cols=np.array(output_cols),
        **scalers.to_dict(),
    )
    logger.info("Saved processed dataset to %s", out_path)


if __name__ == "__main__":
    main()
