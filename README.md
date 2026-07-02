# Physics-Constrained Residual Neural Surrogate for Hybrid Magnetic Bearing Modeling

A physics-constrained, three-level residual neural surrogate for
flux-density and suspension-force modeling in a 12-pole C-Core hybrid
magnetic bearing. The surrogate combines a differentiable analytical
magnetic-circuit model with residual neural networks that learn
corrections for magnetic saturation and intra-pole flux gradients caused by
rotor eccentricity, targeting real-time, embedded-deployable inference
while retaining the spatial flux resolution needed for saturation
characterization and demagnetization monitoring.

## Overview

Analytical magnetic-circuit models are fast and interpretable but become
inaccurate under magnetic saturation and rotor eccentricity, because their
linearized assumptions neglect intra-pole flux gradients. Finite-element
(FEM) simulation is accurate but far too slow for real-time control or
digital-twin use. This project bridges the two: an analytical baseline
provides a physics-grounded starting point, and a set of residual neural
networks learn the corrections needed to match FEM accuracy, at a fraction
of FEM's computational cost.

## Motivation

- **Analytical magnetic-circuit models are insufficient.** Their
  linearized reluctance-network assumptions do not capture magnetic
  saturation or the flux gradient that appears across a single pole face
  once the rotor is off-center.
- **FEM is accurate but too slow for real-time use.** Finite-element
  simulation of the full bearing geometry is not compatible with real-time
  control loops or digital-twin applications that need predictions in
  well under a millisecond.
- **Residual learning is useful** because the analytical model already
  captures most of the physics; the neural networks only need to learn the
  (typically smaller) correction terms, which is an easier learning problem
  than mapping operating points to flux densities from scratch.
- **Physics constraints improve generalization** by encoding known
  structural properties of the solution (e.g. the intra-pole gradient must
  vanish at zero rotor eccentricity) directly into the training loss,
  rather than relying on data alone.

## Problem Statement

Given the four operating-point inputs of a 12-pole C-Core hybrid magnetic
bearing — the x/y current components and the x/y rotor eccentricity — predict:

- the 24 signed half-pole flux-density components (left/right value for
  each of the 12 poles), and
- the 2 suspension-force components (Fx, Fy),

to within FEM accuracy, at inference times compatible with real-time
embedded deployment.

## Proposed Approach

The surrogate combines four components:

1. A differentiable analytical magnetic-circuit layer (a fixed,
   non-trainable reluctance-network model).
2. A residual neural network that corrects the mean induction per pole.
3. A residual neural network that predicts the intra-pole flux gradient
   (the difference between a pole's left and right half-values).
4. A residual neural network that corrects a simple Maxwell-stress force
   estimate directly.

The residual networks learn *corrections* on top of physics-based or
lower-level quantities rather than the complete input-to-output mapping,
which is both an easier learning problem and keeps the model's behavior
anchored to the underlying physics.

## Architecture

```
                     ┌────────────────────────┐
 (Ix, Iy, xc, yc) ──▶│   AnalyticalLayer       │──▶ B_an (12)
                     │ (differentiable, fixed) │
                     └────────────┬────────────┘
                                  │
                                  ▼
                     ┌────────────────────────┐
 (Ix, Iy, xc, yc) ──▶│ MeanInductionResidualNet│──▶ dB_moy (12)
                     │        (level 1)        │
                     └────────────┬────────────┘
                                  │  B_moy = B_an + dB_moy
                                  ▼
                     ┌────────────────────────┐
 (Ix,Iy,xc,yc,B_moy)▶│  IntraPoleGradientNet   │──▶ delta (12)
                     │        (level 2)        │      Bg = B_moy - delta/2
                     └────────────┬────────────┘      Bd = B_moy + delta/2
                                  │
                                  ▼               24 flux-density outputs
                     ┌────────────────────────┐
     Bg, Bd  ───────▶│  Maxwell-stress force   │──▶ Fx_base, Fy_base
                     │     baseline estimate   │
                     └────────────┬────────────┘
                                  │
 (Ix,Iy,xc,yc,B_moy)▶┌────────────────────────┐
                     │   ForceCorrectionNet    │──▶ dFx, dFy
                     │        (level 3)        │
                     └────────────┬────────────┘
                                  ▼
                       Fx = Fx_base + dFx
                       Fy = Fy_base + dFy
```

- `AnalyticalLayer` (`src/residual_surrogate/physics/analytical_layer.py`):
  a differentiable, non-trainable reluctance-network model of the bearing's
  magnetic circuit (Clarke-transformed phase currents, eccentricity-dependent
  air gaps, PM/electromagnet reluctance network).
- `MeanInductionResidualNet` (level 1): `4 -> 48 -> 48 -> 24 -> 12` MLP
  predicting a correction to the analytical mean induction.
- `IntraPoleGradientNet` (level 2): `16 -> 32 -> 24 -> 12` MLP predicting
  the intra-pole flux gradient from the operating point enriched with the
  corrected mean induction.
- `ForceCorrectionNet` (level 3): `16 -> 32 -> 16 -> 2` MLP predicting a
  residual correction on top of a simple Maxwell-stress force estimate.
- `PhysicsConstrainedResidualSurrogate`
  (`src/residual_surrogate/models/surrogate.py`): combines all of the above
  into the full 26-output model.

## Predicted Outputs

26 values per operating point:

- **24 signed half-pole flux densities**: `B1g, B1d, ..., B12g, B12d` (T) —
  left ("g") and right ("d") flux density for each of the 12 poles.
- **2 suspension-force components**: `Fx`, `Fy` (N).

## Dataset

The surrogate is trained on **8,288 finite-element simulations** spanning
the admissible operating domain of `(Ix, Iy, xc, yc)`. Raw FEM export CSVs
are not committed to this repository (see `data/README.md` for the expected
format and where to place them); `scripts/prepare_data.py` builds a
processed, normalized, stratified-split dataset from them.

Samples are stratified into three saturation regimes (linear,
near-saturation, saturated) based on `max(|B|)` relative to the saturation
induction, and split 70/15/15 into train/validation/test while preserving
stratum proportions in every split.

## Training Strategy

Training proceeds in **3 sequential phases**, each with a fresh Adam
optimizer and `ReduceLROnPlateau` scheduler:

1. **Phase 1 — induction (levels 1 + 2 free, 800 epochs, lr=1e-3):** the
   mean-induction and intra-pole-gradient networks train jointly, without
   force supervision.
2. **Phase 2 — intra-pole gradient refinement (level 1 frozen, 400 epochs,
   lr=1e-3):** the mean-induction network is frozen so its prediction is
   stable, and the intra-pole gradient network continues training against
   that fixed baseline.
3. **Phase 3 — joint force fine-tune (all levels trainable, 800 epochs,
   lr=5e-5, monitoring flux-density validation loss only):** the
   force-correction network is trained jointly with the rest of the model,
   with the direct force-supervision loss term active
   (`lambda5_force = 0.5`).

Gradients are clipped to a max norm of 1.0 in every phase. See
`configs/training.yaml` and `src/residual_surrogate/training/` for the
exact schedule.

## Physics-Constrained Loss

The training loss (`src/residual_surrogate/training/losses.py`) combines:

- **Flux-density prediction fidelity** — MSE between predicted and FEM
  flux density (24 outputs).
- **Direct force supervision** — MSE between predicted and FEM `(Fx, Fy)`,
  active only in phase 3.
- **Zero-gradient boundary condition** — the intra-pole flux gradient must
  vanish at zero rotor eccentricity (a known structural property of the
  physical system), enforced at randomly sampled collocation points.

Two additional physics terms — an antisymmetry penalty between poles offset
by 180 degrees, and a total-flux-conservation penalty — are implemented and
configurable but left at weight 0.0 by default, matching the notebook's
actual training run (see `notebooks/cleaned/notebook_audit.md`, item 8, for
the rationale).

## Evaluation Results

Reported results, from the original study this repository was refactored
from (not re-derived in this repository unless the pipeline above is
re-run — see Reproducibility below):

**Independent test set:**

- N_test = 1,235
- Global induction RMSE = 1.884 mT
- Relative induction error = 0.163%
- Force-magnitude relative error = 0.237%
- Flux-density RMSE reduction vs. the analytical-only model = 94.0%

**Repeated stratified 3x5-fold cross-validation:**

- RMSECV = 5.87 +/- 1.57 mT
- 95% confidence interval = [5.07, 6.66] mT

**Inference:**

- Below 1 ms per prediction (target for real-time embedded deployment; see
  `scripts/predict.py` for a local benchmark on your own hardware).

## Repository Structure

```
physics-constrained-residual-surrogate/
├── configs/                  YAML configuration (default/training/evaluation)
├── data/                     data/README.md + raw/processed data (not committed)
├── notebooks/
│   ├── original/              the original, unmodified exploratory notebook
│   └── cleaned/                notebook_audit.md (refactoring plan/decisions)
├── src/residual_surrogate/
│   ├── config.py, constants.py
│   ├── data/                  loading, preprocessing, splitting
│   ├── physics/                differentiable analytical magnetic-circuit layer
│   ├── models/                 residual networks + full surrogate
│   ├── training/                losses, schedule, trainer
│   ├── evaluation/              metrics, reports, cross-validation
│   ├── visualization/           plots and named report figures
│   └── utils/                   seed, paths, logging
├── scripts/                   prepare_data.py, train.py, evaluate.py,
│                                cross_validate.py, predict.py
├── results/                   figures/, metrics/, checkpoints/ (generated)
└── tests/                     pytest unit tests
```

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

Verify the package imports correctly:

```bash
python -c "import residual_surrogate"
```

## Data Preparation

Place raw FEM export CSVs under `data/raw/` (see `data/README.md` for the
expected schema), then run:

```bash
python scripts/prepare_data.py --config configs/default.yaml
```

This writes a normalized, stratified-split dataset to
`data/processed/dataset.npz`.

## Training

```bash
python scripts/train.py --config configs/training.yaml
```

Writes the best checkpoint to `results/checkpoints/best_model.pt` and the
full per-epoch training history to
`results/metrics/training_history.json`.

## Evaluation

```bash
python scripts/evaluate.py \
  --config configs/evaluation.yaml \
  --checkpoint results/checkpoints/best_model.pt
```

Writes a full metrics report to
`results/metrics/evaluation_report.json` and evaluation figures to
`results/figures/`.

## Cross-Validation

```bash
python scripts/cross_validate.py --config configs/evaluation.yaml
```

Runs the repeated stratified 3x5-fold cross-validation study and writes a
report to `results/metrics/cross_validation_report.json`. This reproduces
the full notebook study (3 repeats x 5 folds, each with an 800+400+800-epoch
per-fold schedule) and is computationally expensive; reduce
`cross_validation.n_repeats` / `n_splits` / phase epoch counts in
`configs/evaluation.yaml` for a quicker, approximate check.

## Single-Point Prediction

```bash
python scripts/predict.py \
  --checkpoint results/checkpoints/best_model.pt \
  --Ix 1.0 --Iy 0.5 --xc 0.0 --yc 0.0
```

Prints the 24 predicted flux densities, `Fx`, `Fy`, and the measured
inference time in milliseconds.

## Results and Figures

`scripts/evaluate.py` and `scripts/cross_validate.py` generate the
following figures under `results/figures/`:

- `predicted_vs_fem_flux.png` — parity plots, predicted vs. FEM flux density
- `predicted_vs_fem_force.png` — parity plots, predicted vs. FEM force
- `analytical_vs_surrogate.png` — RMSE comparison against the analytical baseline
- `residual_error_distributions.png` — residual histograms and per-output boxplots
- `physical_zone_error_analysis.png` — error broken down by saturation regime
- `worst_case_examples.png` — worst-case error localization maps
- `cross_validation_summary.png` — cross-validation summary

`src/residual_surrogate/visualization/plots.py` also provides `B(theta)`
(per-pole) and polar `B(theta)` plotting utilities used for single-point
inspection.

## Reproducibility

- All random number generators (Python, NumPy, PyTorch) are seeded via
  `project.seed` in the configuration files (`utils/seed.py`).
- The stratified train/validation/test split and the repeated
  cross-validation folds use fixed, documented random seeds
  (`data/splits.py`).
- Model checkpoints are self-contained: they store the input/output
  normalization statistics, the physical parameters used by the analytical
  layer, and the architecture configuration, so `scripts/predict.py` and
  `scripts/evaluate.py` do not need access to the original training data.
- See `notebooks/cleaned/notebook_audit.md` for a full account of what was
  extracted from the original exploratory notebook, what was removed as
  redundant, and which parts remain ambiguous (documented as TODOs) rather
  than silently reinterpreted.

## Future Work

- Re-run and publish a fresh evaluation report / cross-validation report
  from this repository's pipeline once raw FEM data is available in this
  environment, to confirm the reported metrics reproduce exactly.
- Promote the notebook's ablation study (loss-term importance) to a
  `scripts/ablation.py` CLI script (see `notebooks/cleaned/notebook_audit.md`,
  item 5).
- Extend the polar `B(theta)` figure to optionally overlay an external FEM
  reference curve, if one becomes available (item 3 in the audit).
- Investigate exporting the trained model (e.g. TorchScript/ONNX) for
  deployment on embedded targets, to complement the inference-time
  benchmark in `scripts/predict.py`.

## License

MIT — see `LICENSE`.
