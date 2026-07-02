# Data

This project consumes finite-element (FEM) simulation exports of a 12-pole
C-Core hybrid magnetic bearing ("G\*" prototype) as CSV files.

## Where to place raw data

Place one or more CSV export files under `data/raw/`. All `*.csv` files in
that directory are loaded and concatenated by `scripts/prepare_data.py`
(generalizing the original notebook, which concatenated exactly two files).

```
data/raw/
  dataset_part_1.csv
  dataset_part_2.csv
  ...
```

Raw data is **not committed to this repository** (see `.gitignore`): FEM
simulation exports are large, are not source code, and are typically
regenerated or supplied separately from the training environment used to
produce the finite-element results reported in the project README.

## Expected format

Each CSV file must contain one row per finite-element simulation and, at
minimum, the following columns:

- **Inputs** (4 columns): `Ix`, `Iy`, `xc`, `yc` — the x/y current
  components and the rotor eccentricity (x, y displacement of the rotor
  center from the bearing center).
- **Targets** (26 columns):
  - 24 signed half-pole flux-density components:
    `B1g, B1d, B2g, B2d, ..., B12g, B12d` (one left/"g" and one right/"d"
    value per pole, 12 poles).
  - 2 suspension-force components: `Fx`, `Fy`.

Additional columns present in some raw exports (e.g. the three-phase
currents `IA`, `IB`, `IC` used upstream to derive `Ix`/`Iy`) are ignored by
the loading pipeline and do not need to be removed.

Column names, and which columns count as inputs/flux targets/force targets,
are configurable in `configs/default.yaml` under `data:` if a different raw
schema is used.

## Processed data

`scripts/prepare_data.py` reads the raw CSVs, drops rows with missing
values, computes saturation-stratum labels, fits input/output normalization
statistics, computes the stratified 70/15/15 train/validation/test split,
and writes a single archive to `data/processed/dataset.npz`. This file (also
git-ignored) is what `scripts/train.py`, `scripts/evaluate.py`, and
`scripts/cross_validate.py` consume.

## Known data-cleaning caveat

The original notebook applied an additional filter,
`r_norm = sqrt(xc**2 + yc**2) <= 0.2 mm`, before any modeling — this is
**disabled by default** in this repository because it drastically reduces
the admissible operating domain and is inconsistent with the reported
dataset size (8,288 training simulations, 1,235 independent test
simulations). See `notebooks/cleaned/notebook_audit.md` (item 1) for
details. It can be re-enabled via `data.apply_r_filter: true` in the config
if a maintainer confirms it was intentional.
