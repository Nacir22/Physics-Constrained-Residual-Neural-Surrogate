# Notebook Audit — `surrogate_26_strate_B.ipynb`

This document records the analysis of the original Colab notebook before any
code was moved into the `src/residual_surrogate` package. It classifies every
cell, flags duplication, and lists the refactoring decisions that were made.
The notebook itself is preserved unmodified under `notebooks/original/`.

## 1. Summary of the notebook

The notebook trains and evaluates a **physics-constrained residual neural
surrogate** for a 12-pole C-Core hybrid magnetic bearing ("G\*" prototype). It
is organized as a linear sequence of Colab cells (54 cells total) mixing:
installation, data loading from Google Drive, exploratory plotting, model
definition, a 3-phase training loop, more than a dozen evaluation/plotting
cells (several of which repeat the same computation with small variations),
an ablation study, and a repeated stratified cross-validation study.

The scientific pipeline is:

1. Load two CSV datasets of FEM simulations, concatenate them, and separate
   inputs `(Ix, Iy, xc, yc)` from 26 outputs (24 signed half-pole flux
   densities `B{1..12}{g,d}` + `Fx` + `Fy`).
2. Z-score normalize inputs and outputs (`StandardScaler`).
3. Stratify samples into 3 saturation regimes (linear / near-saturation /
   saturated) from `max(|B|)` and split 70/15/15 (train/val/test) with
   `StratifiedShuffleSplit`, preserving strata proportions.
4. Define a differentiable analytical magnetic-circuit layer (`AnalyticalLayer`)
   plus three residual MLPs: mean-induction correction, intra-pole gradient
   correction, and a direct force correction — combined in `BearingPINN_26`.
5. Train sequentially in 3 phases (induction levels 1+2, then level 2 alone
   with level 1 frozen, then a joint force fine-tune) using a composite
   physics-constrained loss (`compute_loss_26_v2`).
6. Evaluate on the held-out test set: global/per-output RMSE, MAE, R²,
   relative error, comparison against the analytical baseline alone,
   per-saturation-stratum breakdown, and worst-case analysis.
7. Run a repeated stratified 3×5-fold cross-validation to estimate RMSECV
   with a 95% confidence interval.
8. Produce a large number of matplotlib/IEEE-style figures.

## 2. Cell-by-cell classification

| Cells | Category | Notes |
|---|---|---|
| 0 | imports, constants | `pip install`, all core imports, seeds, device selection. |
| 1 | data loading (Colab-specific) | Google Drive mount — not portable, replaced by local CSV loading. |
| 2 | data loading, preprocessing | Reads 2 CSVs, concatenates, computes `r_norm`, **filters by `r_norm <= 0.2e-3`**, splits `input_cols`/`output_cols`. See TODO-1. |
| 3 | plots (exploratory) | Input/output distribution scatter + histograms. Exploratory only. |
| 4 | empty | Dropped. |
| 5 | preprocessing | `StandardScaler` fit/transform for X and Y, tensor conversion. Kept. |
| 6 | preprocessing, data split | Stratification labels from `max(|B|)`, 70/15/15 `StratifiedShuffleSplit`, `DataLoader` construction. Kept (core split logic). |
| 7, 8, 9 | plots (exploratory) | Three near-duplicate figures validating the partition (same data, incrementally restyled). **Redundant — cell 9 supersedes 7 and 8.** |
| 10 | analytical model, neural model | `AnalyticalLayer`, `ResidualNetwork` (level 1), `GradientNetwork` (level 2), `BearingPINN_26` (full surrogate). Core architecture — kept. |
| 11 | model instantiation | `params_Gstar` physical constants dict + model instantiation + smoke test forward pass. Constants extracted to `constants.py`. |
| 12 | loss function | `compute_loss_26_v2` — the physics-constrained loss actually used for training. Kept. |
| 13 | empty | Dropped. |
| 14 | training loop | `run_phase` + the 3-phase sequential training call + checkpoint save + convergence plot. Core training logic — kept. |
| 15 | evaluation | First full test-set evaluation pass (global + per-output metrics for B and forces). Kept as the canonical metrics computation. |
| 16 | empty | Dropped. |
| 17 | plots (evaluation) | Parity plots (B, forces), per-output RMSE/R² bars, residual histograms/boxplots. Kept, refactored into reusable functions. |
| 18 | evaluation (analytical baseline) | Quick analytical-vs-surrogate RMSE comparison. **Superseded by cells 19, 24-27 which do the same comparison more completely.** Redundant. |
| 19 | evaluation (analytical baseline) | Analytical-only vs FEM metrics, global + per-output. Partially redundant with 24; kept the more complete version (24-27) and merged logic into `evaluation/metrics.py`. |
| 20 | evaluation, plots | Intra-pole gradient delta analysis (predicted vs FEM, error maps per pole). Kept — supports "intra-pole flux gradient" claim. |
| 21 | physics (utility) | `forces_analytical_simple` — Maxwell-stress force from analytical B alone. Duplicated logic already present inside `BearingPINN_26.forward`. **Consolidated into a single shared function** in `physics/analytical_layer.py`. |
| 22 | evaluation (analytical baseline) | Reconstructs analytical B/forces over the test loader. Superseded by 36 (more complete, saves CSV). |
| 23 | empty | Dropped. |
| 24, 25 | evaluation (analytical baseline) | Analytical-vs-FEM metrics + comparison table vs surrogate. Logic merged into `evaluation/metrics.py` (`analytical_vs_fem` + `compare_to_analytical`). |
| 26, 27 | evaluation | Two more full re-evaluations of the test set (B + forces), near-identical to cell 15/24-25 with minor formatting differences. **Redundant — same computation repeated 3 times across the notebook.** Consolidated into one metrics module. |
| 28 | empty | Dropped. |
| 29 | evaluation (per-stratum) | Evaluation split by saturation stratum (linear/near-sat/saturated) on the test set. Kept — matches the project's stratum-based reporting; consolidated with 40/42/43 (same idea, evolving implementations). |
| 30 | plots (summary figure) | Final composite results figure. Contains a **hardcoded analytical comparison array `vals_an = [30.302, 51.161, 2.042]`** — ambiguous provenance, not reproduced (see TODO-2). Plot logic kept as a template only. |
| 31 | plots | `B(theta)` per-pole line plot (FEM/analytical/surrogate) for a single test point. Kept, refactored as `plot_b_theta`. |
| 32 | debug | `X_sel_phys` — bare variable dump, no output. Dropped. |
| 33 | plots (polar, Colab-specific) | Polar `B(theta)` plot; loads an external `.mat` reference curve (`Axx1.mat`) not available in this repository. **Not reproducible without the external file** — kept as an optional/TODO figure using only the model's own analytical/surrogate/FEM curves (external overlay dropped, see TODO-3). |
| 34 | plots | `B(theta)` variant returning to zero between poles (clearer physical reading of each half-pole pair). Kept as the canonical `B(theta)` plot; supersedes cell 31. |
| 35 | empty | Dropped. |
| 36 | evaluation, data export | Full test-set surrogate/analytical/FEM comparison + CSV export. Logic merged into `evaluation/reports.py`. |
| 37 | plots | Force error distribution histograms/boxplots/scatter, surrogate vs analytical. Kept, refactored. |
| 38 | plots (IEEE style) | Single IEEE-format scatter of `Fy` (FEM vs analytical vs surrogate). Kept as a template `parity_plot` figure. |
| 39 | evaluation (utility) | `predict_on_loader` + `metriques_completes` — an early, generic version of the evaluation helpers. **Superseded by `predict_on_loader_26` (cells 40/42/43) — dropped.** |
| 40, 42, 43 | evaluation (per-stratum) | Three iterative rewrites of `predict_on_loader_26` / stratum evaluation, each adding a feature (analytical comparison, IEEE plot styling). **Redundant — only the final, most complete version (43) was kept**, generalized into `evaluate_by_stratum` in `evaluation/metrics.py`. |
| 41 | empty | Dropped. |
| 44 | evaluation (external MATLAB data) | Loads external `.mat` files (`my_variables.mat`, `ana_variables.mat`) not available in this repository. Colab/MATLAB-specific validation — **not reproducible here**, excluded from the package, referenced only in the audit (TODO-4). |
| 45, 47 | debug | Bare `Iy` variable dump. Dropped. |
| 46, 48 | plots (IEEE style) | Two near-identical IEEE-style `Fy` vs `Iy` line plots (color scheme differs). **Redundant — cell 48 supersedes 46.** Depends on external `.mat` data from cell 44 (TODO-4). |
| 49 | evaluation (worst-case) | Worst-case error analysis for B and forces (top-20 points, percentiles, error maps). Kept — `evaluation/reports.py::worst_case_report`. |
| 50 | data export (Colab-specific) | Saves test-set predictions to `.mat` and triggers a Colab file download. Colab-specific — dropped; `scripts/evaluate.py` writes JSON/CSV to `results/metrics/` instead. |
| 51 | empty | Dropped. |
| 52 | ablation study | `train_ablation_26` — trains 6 single-phase configurations to isolate the effect of each loss term. Scientifically informative but **not part of the core reproducible pipeline** requested; kept only as documented, notebook-only exploratory code (TODO-5). |
| 53 | cross-validation | Repeated stratified 3x5-fold CV (`entrainer_fold_26`, `evaluer_fold_26`) with a 3-micro-phase per-fold training schedule. Core CV logic — kept, refactored into `evaluation/cross_validation.py`. Contains a **hardcoded final-model reference (`RMSE_B_FINAL = 3.069`, `ERR_F_FINAL = 0.267`)** that does not match the officially reported test-set result (1.884 mT / 0.163%) — an earlier training run's numbers left in the notebook. Not reproduced (TODO-6). |

## 3. Useful components extracted into the package

- `AnalyticalLayer` (differentiable magnetic-circuit baseline) -> `physics/analytical_layer.py`
- `ResidualNetwork`, `GradientNetwork`, force-correction MLP -> `models/residual_networks.py`
- `BearingPINN_26` -> `models/surrogate.py` as `PhysicsConstrainedResidualSurrogate`
- `compute_loss_26_v2` -> `training/losses.py` as `physics_constrained_loss`
- `run_phase` + 3-phase schedule -> `training/trainer.py` + `training/schedule.py`
- Stratification (`creer_labels_strate_B`) + 70/15/15 split -> `data/splits.py`
- Normalization (`StandardScaler` usage) -> `data/preprocessing.py`
- Evaluation metrics (RMSE/MAE/R2/relative error, analytical comparison, per-stratum, worst-case) -> `evaluation/metrics.py`, `evaluation/reports.py`
- CV loop (`entrainer_fold_26`, `evaluer_fold_26`) -> `evaluation/cross_validation.py`
- Plotting functions (parity, residuals, convergence, delta maps, `B(theta)`, CV summary) -> `visualization/plots.py`, `visualization/figures.py`
- `params_Gstar` physical constants, pole angles -> `constants.py`

## 4. Redundant components removed

- Three successive rewrites of the partition-validation figure (cells 7, 8, 9) -> kept one.
- Three to four full re-evaluations of the test set with near-identical code (cells 15, 26, 27) -> kept one canonical implementation.
- Three iterative versions of `predict_on_loader_26` / per-stratum evaluation (cells 40, 42, 43) -> kept the final, most complete version.
- Duplicated Maxwell-stress force computation (inline in `BearingPINN_26.forward` and standalone in `forces_analytical_simple`, cell 21) -> single shared function.
- Two near-identical IEEE-style `Fy` vs `Iy` plots (cells 46, 48) -> kept one template.
- Repeated `import numpy as np` / `import matplotlib.pyplot as plt` / `import torch` at the top of nearly every cell -> collected once per module.
- Bare debug/dump cells with no side effect (`X_sel_phys`, `Iy` x2) -> dropped.
- Empty cells (4, 13, 16, 23, 28, 35, 41, 51) -> dropped.

## 5. Ambiguous parts requiring a TODO

1. **`r_norm` low-displacement filter (cell 2):** `df_r = df_concat[df_concat["r_norm"] <= seuil_r]` with `seuil_r = 0.2e-3` filters the dataset down to near-zero rotor eccentricity before any modeling happens. Applying this filter is inconsistent with a surrogate that must learn eccentricity-dependent effects (`xc`, `yc` are model inputs), and inconsistent with the reported dataset size (8,288 train / 1,235 test — far larger than the tiny subset this filter would leave). The comment above it ("low current threshold") does not match what the code computes (a displacement radius). Treated as **leftover experimental filtering, not part of the production pipeline** — `TODO` left in `data/preprocessing.py` documenting this and leaving the filter disabled by default with a configuration flag to re-enable it if a maintainer confirms its intent.
2. **Hardcoded analytical comparison values in cell 30** (`vals_an = [30.302, 51.161, 2.042]`): provenance/units unclear (no computation shown near the literal). Not reproduced in `evaluation/reports.py`; the module recomputes the analytical baseline from `AnalyticalLayer` directly instead.
3. **External `.mat` reference curve (`Axx1.mat`, cell 33):** a FEM reference curve for the polar plot, not included in this repository and not producible from the CSV dataset. The polar plot utility (`visualization/figures.py::plot_polar_b_theta`) is kept but only overlays FEM / analytical / surrogate from the model itself; the external overlay is a `TODO` if that file is later made available.
4. **External MATLAB validation data (`my_variables.mat`, `ana_variables.mat`, cell 44; consumed again in cells 46/48):** an independent MATLAB-side validation of `Fy` vs `Iy` at fixed operating points. Not reproducible without those files. Not ported to the package; noted as a `TODO` for anyone who has access to the original `.mat` exports.
5. **Ablation study (cell 52):** informative but not requested as part of the CLI pipeline (`train_ablation_26` retrains 6 single-phase model variants). Left undocumented as a script to avoid over-engineering; the notebook remains the reference if this study needs to be reproduced. `TODO`: promote to `scripts/ablation.py` if needed in the future.
6. **Cross-validation reference numbers in cell 53** (`RMSE_B_FINAL = 3.069`, `ERR_F_FINAL = 0.267`): these are hardcoded literals for an earlier training run and do not match the officially reported test-set metrics (RMSE = 1.884 mT, relative force error = 0.237%) from the project description. The clean CV module does not hardcode any comparison value — it only computes RMSECV, its standard deviation, and the 95% CI from the fold results themselves, as specified in the project description (RMSECV = 5.87 +/- 1.57 mT, 95% CI [5.07, 6.66] mT). `TODO`: if a maintainer re-runs cross-validation, the reproduced numbers should be compared against the values in the README, not against the stale notebook literals.
7. **Two source CSVs (`dataset_6000_data2.csv`, `dataset_final_6000.csv`):** neither file is included in this repository (large FEM simulation exports). `data/README.md` documents the expected schema; `scripts/prepare_data.py` expects one or more CSVs under `data/raw/` and concatenates them, generalizing the notebook's two-file concatenation to "all CSVs found in `data/raw/`".
8. **Loss weights `lambda2` (antisymmetry), `lambda3` (saturation), `lambda4` (flux conservation):** implemented in `compute_loss_26_v2` / `physics_constrained_loss`, but set to `0.0` in the actual 3-phase training run in the notebook (only `lambda1`, the zero-gradient boundary condition, and `lambda5`, the force term in phase 3, are active by default). The clean `configs/training.yaml` preserves these as configurable weights, defaulting to the same values actually used (`0.0` for antisymmetry/saturation/flux), so the reproduced training run matches the notebook's real behavior rather than its unused, more elaborate loss.

## 6. Refactoring decisions

- The package predicts **26 outputs** (`24` half-pole flux densities + `Fx` + `Fy`) as a single tensor, matching `BearingPINN_26`; class names were changed to the more descriptive `PhysicsConstrainedResidualSurrogate`, `MeanInductionResidualNet`, `IntraPoleGradientNet`, `ForceCorrectionNet`, `AnalyticalLayer` per the target architecture naming.
- All Google Colab-specific code (`!pip install`, `google.colab.drive`, `google.colab.files`) was removed; data is read from local CSV files under `data/raw/`.
- All scaling logic now goes through a single `FeatureScaler` / `TargetScaler` pair persisted alongside the checkpoint (so `scripts/predict.py` does not need the training CSVs to run inference).
- The 3-phase training procedure (levels 1+2 free -> level 1 frozen/level 2 trained -> joint fine-tune with force term) is preserved exactly, including per-phase epoch counts, learning rates, and the freeze/unfreeze logic, since these are explicit, deliberate modeling decisions in the notebook.
- Plotting code was reorganized around one function per figure type (parity, residuals, convergence, delta maps, `B(theta)`, worst-case maps, CV summary) rather than one script per experiment.
- The notebook is kept only as a historical/exploratory artifact under `notebooks/original/`; it is not imported or executed by any script in `src/` or `scripts/`.
