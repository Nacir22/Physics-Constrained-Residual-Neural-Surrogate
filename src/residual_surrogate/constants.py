"""Physical constants and fixed architectural parameters.

These values are extracted from the original notebook (cells 0, 10, 11) and
are treated as ground truth for the "G*" C-Core hybrid magnetic bearing
prototype the surrogate was trained on. Values that are configurable per
experiment (loss weights, training schedule, hidden layer sizes) live in
``configs/*.yaml`` and are loaded through :mod:`residual_surrogate.config`
instead of being hardcoded here.
"""

from __future__ import annotations

import math
from typing import Final

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

#: Number of poles of the hybrid bearing.
N_POLES: Final[int] = 12

#: Central angle (degrees) of each of the 12 poles, in the same order used
#: throughout the notebook and in every flux-density column below.
POLE_ANGLES_DEG: Final[list[float]] = [
    75, 105, 135, 165, 195, 225, 255, 285, 315, 345, 15, 45,
]

#: Half angular width (degrees) of a pole face, used only for plotting the
#: B(theta) figures (visualization/figures.py).
POLE_HALF_WIDTH_DEG: Final[float] = 0.75 * 8.5

#: Vacuum permeability (H/m).
MU0: Final[float] = 4 * math.pi * 1e-7

#: Clarke transform coefficient used to derive 3-phase currents from (Ix, Iy).
CLARKE_COEFF: Final[float] = math.sqrt(2 / 3)

# ---------------------------------------------------------------------------
# Default physical parameters of the "G*" bearing prototype
# (notebook cell 11, `params_Gstar`). These are the defaults used by
# configs/default.yaml under the `physics:` section; the YAML values take
# precedence when a config is loaded, this dict is a documented fallback.
# ---------------------------------------------------------------------------

DEFAULT_PHYSICS_PARAMS: Final[dict[str, float]] = {
    "g0": 0.5e-3,        # m, nominal air gap
    "Nk": 543.7,         # turns per coil
    "l_ef": 0.0595,      # m, effective pole length
    "Sp": 14e-4,         # m^2, pole cross-section
    "Phi0": 12e-4,       # Wb, nominal permanent-magnet flux
    "Rp": 1.6013e06,     # H^-1, permanent-magnet reluctance
    "Rs": 8.7314e05,     # H^-1, secondary air-gap reluctance
    "Fp": 4.1969e03,     # A, permanent-magnet magnetomotive force
    "cp": 1.09,          # PM leakage coefficient
    "ce": 1.025,         # electromagnet leakage coefficient
    "Bsat": 1.4,         # T, saturation induction
}

# ---------------------------------------------------------------------------
# Inputs / outputs
# ---------------------------------------------------------------------------

#: Operating-point inputs: x/y current components and rotor eccentricity.
INPUT_COLUMNS: Final[list[str]] = ["Ix", "Iy", "xc", "yc"]
N_INPUTS: Final[int] = len(INPUT_COLUMNS)

#: 24 signed half-pole flux-density targets, ordered pole 1..12, left("g")
#: then right("d") within each pole.
FLUX_COLUMNS: Final[list[str]] = [
    f"B{p}{side}" for p in range(1, N_POLES + 1) for side in ("g", "d")
]
N_FLUX_OUTPUTS: Final[int] = len(FLUX_COLUMNS)  # 24

#: Suspension-force targets.
FORCE_COLUMNS: Final[list[str]] = ["Fx", "Fy"]

#: Full 26-dimensional target vector: 24 flux densities + Fx + Fy.
OUTPUT_COLUMNS: Final[list[str]] = FLUX_COLUMNS + FORCE_COLUMNS
N_OUTPUTS: Final[int] = len(OUTPUT_COLUMNS)  # 26

#: Columns present in the raw FEM export CSVs that are neither model inputs
#: nor prediction targets (phase currents used upstream to derive Ix, Iy).
NON_TARGET_COLUMNS: Final[list[str]] = ["IA", "IB", "IC"]

# ---------------------------------------------------------------------------
# Saturation strata (used for stratified splitting, cross-validation, and
# per-regime evaluation reporting).
# ---------------------------------------------------------------------------

STRATUM_NAMES: Final[list[str]] = ["linear", "near_saturation", "saturated"]


def classify_saturation_stratum(
    b_abs_max, bsat: float = 1.4, lower: float = 0.95, upper: float = 1.05
):
    """Classify samples into saturation regimes from ``max(|B|)``.

    Reproduces ``creer_labels_strate_B`` from the original notebook
    (cell 6): stratum 0 is the linear/unsaturated regime, 1 is the
    near-saturation transition band, and 2 is the saturated regime.

    Parameters
    ----------
    b_abs_max : array-like, shape (N,)
        Per-sample maximum of ``|B|`` across all 24 flux-density outputs.
    bsat : float
        Saturation induction (T).
    lower, upper : float
        Fractions of ``bsat`` defining the near-saturation band, i.e. a
        sample falls in stratum 1 if
        ``lower * bsat < max(|B|) <= upper * bsat``.

    Returns
    -------
    numpy.ndarray of int
        Stratum label (0, 1, or 2) for each sample.
    """
    import numpy as np

    b_abs_max = np.asarray(b_abs_max)
    threshold_low = lower * bsat
    threshold_high = upper * bsat

    strata = np.zeros(len(b_abs_max), dtype=int)
    strata[(b_abs_max > threshold_low) & (b_abs_max <= threshold_high)] = 1
    strata[b_abs_max > threshold_high] = 2
    return strata
