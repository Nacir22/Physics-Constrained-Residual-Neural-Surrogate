#!/usr/bin/env python3
"""Single-point inference with the trained residual surrogate.

Loads a checkpoint and predicts the 24 signed half-pole flux-density
components and the 2 suspension-force components (Fx, Fy) for a single
operating point (Ix, Iy, xc, yc), and reports the inference time.

Usage
-----
    python scripts/predict.py \\
        --checkpoint results/checkpoints/best_model.pt \\
        --Ix 1.0 --Iy 0.5 --xc 0.0 --yc 0.0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from residual_surrogate.training.trainer import load_checkpoint
from residual_surrogate.utils.logging import get_logger
from residual_surrogate.utils.paths import find_project_root, resolve_path

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to a trained model checkpoint (.pt)."
    )
    parser.add_argument("--Ix", type=float, required=True, help="x-axis current component (A).")
    parser.add_argument("--Iy", type=float, required=True, help="y-axis current component (A).")
    parser.add_argument(
        "--xc", type=float, required=True, help="Rotor eccentricity, x component (m)."
    )
    parser.add_argument(
        "--yc", type=float, required=True, help="Rotor eccentricity, y component (m)."
    )
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=100,
        help="Number of repeated forward passes used to estimate a stable inference time.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = find_project_root()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = resolve_path(args.checkpoint, root)
    model, scalers, params, output_cols = load_checkpoint(checkpoint_path, device=device)

    x_phys = torch.tensor([[args.Ix, args.Iy, args.xc, args.yc]], dtype=torch.float32)
    x_norm = (x_phys.numpy() - scalers.x_mean) / scalers.x_scale
    x_norm_t = torch.as_tensor(x_norm, dtype=torch.float32, device=device)

    model.eval()
    with torch.no_grad():
        out = model(x_norm_t)  # warm-up call (first call may include lazy-init overhead)
        y_pred_phys = scalers.inverse_transform_y(out.y_pred_norm.cpu().numpy())[0]

        # Timed forward passes for a stable inference-time estimate.
        start = time.perf_counter()
        for _ in range(args.n_repeats):
            model(x_norm_t)
        elapsed_ms = (time.perf_counter() - start) / args.n_repeats * 1000

    print("=" * 60)
    print(f"Operating point: Ix={args.Ix} A, Iy={args.Iy} A, xc={args.xc} m, yc={args.yc} m")
    print("=" * 60)
    print("\nFlux density (mT):")
    for name, value in zip(output_cols[:24], y_pred_phys[:24]):
        print(f"  {name:>6s} = {value * 1e3:8.3f} mT")
    print("\nSuspension force (N):")
    print(f"  Fx = {y_pred_phys[24]:8.3f} N")
    print(f"  Fy = {y_pred_phys[25]:8.3f} N")
    print(
        f"\nInference time: {elapsed_ms:.4f} ms (device={device}, mean over {args.n_repeats} calls)"
    )


if __name__ == "__main__":
    main()
