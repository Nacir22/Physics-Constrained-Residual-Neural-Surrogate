#!/usr/bin/env python3
"""Train the physics-constrained residual surrogate.

Runs the sequential 3-phase training procedure (see
``configs/training.yaml`` and ``src/residual_surrogate/training/``) on the
processed dataset produced by ``scripts/prepare_data.py``, and writes:

- the best model checkpoint to ``results/checkpoints/best_model.pt``
- the full per-epoch training history to
  ``results/metrics/training_history.json``

Usage
-----
    python scripts/train.py --config configs/training.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from residual_surrogate.data.dataset import build_dataloaders
from residual_surrogate.data.preprocessing import Scalers
from residual_surrogate.data.splits import DatasetSplit
from residual_surrogate.config import load_config
from residual_surrogate.models.surrogate import PhysicsConstrainedResidualSurrogate
from residual_surrogate.training.schedule import phases_from_config
from residual_surrogate.training.trainer import Trainer, TrainerConfig, save_checkpoint
from residual_surrogate.utils.logging import get_logger
from residual_surrogate.utils.paths import ensure_dir, find_project_root, resolve_path
from residual_surrogate.utils.seed import set_seed

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=str, default="configs/training.yaml", help="Path to a YAML config file."
    )
    return parser.parse_args()


def resolve_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def main() -> None:
    args = parse_args()
    root = find_project_root()
    cfg = load_config(resolve_path(args.config, root))

    set_seed(cfg.project.seed)
    device = resolve_device(cfg.training.device)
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
    split = DatasetSplit(train=data["idx_train"], val=data["idx_val"], test=data["idx_test"])
    output_cols = data["output_cols"].tolist()

    architecture = {
        "level1_hidden": list(cfg.model.level1_hidden),
        "level2_hidden": list(cfg.model.level2_hidden),
        "level3_hidden": list(cfg.model.level3_hidden),
    }
    model = PhysicsConstrainedResidualSurrogate(
        cfg.physics.to_dict(),
        scalers.x_mean,
        scalers.x_scale,
        scalers.y_mean,
        scalers.y_scale,
        **architecture,
    )

    train_loader, val_loader, _test_loader = build_dataloaders(
        data["X_norm"],
        data["Y_norm"],
        split,
        batch_size=cfg.training.batch_size,
        eval_batch_size=256,
    )

    trainer_config = TrainerConfig.from_config(cfg.training)
    trainer = Trainer(model, cfg.physics.to_dict(), device, trainer_config)

    phases = phases_from_config(cfg.training)
    result = trainer.train(phases, train_loader, val_loader)

    checkpoint_path = resolve_path(cfg.checkpoint.output_path, root)
    save_checkpoint(
        checkpoint_path,
        trainer.model,
        scalers,
        cfg.physics.to_dict(),
        output_cols,
        history=result["history"],
        architecture=architecture,
    )

    metrics_path = resolve_path(cfg.checkpoint.metrics_path, root)
    ensure_dir(metrics_path.parent)
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(
            {"history": result["history"], "best_monitor_val": result["best_monitor_val"]},
            fh,
            indent=2,
        )
    logger.info("Saved training history to %s", metrics_path)


if __name__ == "__main__":
    main()
