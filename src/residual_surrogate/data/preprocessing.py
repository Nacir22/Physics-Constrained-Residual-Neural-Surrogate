"""Loading, cleaning, and normalizing the raw FEM simulation dataset.

Reproduces the data-loading and normalization logic of notebook cells 2 and
5 (see ``notebooks/cleaned/notebook_audit.md``), generalized from two
hardcoded Google Drive CSV paths to "every CSV file placed under
``data/raw/``".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from residual_surrogate import constants


def load_raw_dataset(raw_dir: str | Path) -> pd.DataFrame:
    """Load and concatenate every ``*.csv`` file found under ``raw_dir``.

    Reproduces ``pd.concat([df1, df2], axis=0, ignore_index=True)`` from
    notebook cell 2, generalized to any number of raw export files.
    """
    raw_dir = Path(raw_dir)
    csv_paths = sorted(raw_dir.glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(
            f"No CSV files found in '{raw_dir}'. Place one or more FEM "
            "simulation exports there — see data/README.md for the "
            "expected format."
        )
    frames = [pd.read_csv(p) for p in csv_paths]
    df = pd.concat(frames, axis=0, ignore_index=True)
    return df


def apply_optional_displacement_filter(
    df: pd.DataFrame, threshold_m: float, enabled: bool = False
) -> pd.DataFrame:
    """Optional near-zero rotor-displacement filter, disabled by default.

    The original notebook (cell 2) unconditionally filtered rows by
    ``r_norm = sqrt(xc**2 + yc**2) <= 0.2mm`` before any modeling. This is
    disabled by default here: it is inconsistent with the reported dataset
    size (8,288 train / 1,235 test) and with ``xc``/``yc`` being model
    inputs that the surrogate must learn eccentricity-dependent behavior
    from. See ``notebooks/cleaned/notebook_audit.md``, item 1 (TODO).
    """
    if not enabled:
        return df
    r_norm = np.sqrt(df["xc"].to_numpy() ** 2 + df["yc"].to_numpy() ** 2)
    return df[r_norm <= threshold_m].reset_index(drop=True)


def split_inputs_targets(
    df: pd.DataFrame,
    input_cols: Sequence[str] | None = None,
    flux_cols: Sequence[str] | None = None,
    force_cols: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Separate a raw dataframe into input matrix ``X`` and target matrix ``Y``.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw (concatenated) FEM export.
    input_cols : sequence of str, optional
        Defaults to ``constants.INPUT_COLUMNS`` (``Ix, Iy, xc, yc``).
    flux_cols, force_cols : sequence of str, optional
        Default to ``constants.FLUX_COLUMNS`` (24 half-pole inductions) and
        ``constants.FORCE_COLUMNS`` (``Fx, Fy``).

    Returns
    -------
    X : numpy.ndarray, shape (N, 4)
    Y : numpy.ndarray, shape (N, 26)
        Columns ordered as ``flux_cols + force_cols``.
    output_cols : list of str
        The 26 output column names, in the order used by ``Y``.
    """
    input_cols = list(input_cols or constants.INPUT_COLUMNS)
    flux_cols = list(flux_cols or constants.FLUX_COLUMNS)
    force_cols = list(force_cols or constants.FORCE_COLUMNS)
    output_cols = flux_cols + force_cols

    missing = [c for c in (*input_cols, *output_cols) if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing expected columns in raw dataset: {missing}. "
            "See data/README.md for the expected schema."
        )

    X = df[input_cols].to_numpy(dtype=np.float32)
    Y = df[output_cols].to_numpy(dtype=np.float32)
    return X, Y, output_cols


def drop_nan_rows(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop rows containing NaNs in either ``X`` or ``Y``.

    Returns the cleaned arrays and the number of dropped rows.
    """
    mask = ~(np.isnan(X).any(axis=1) | np.isnan(Y).any(axis=1))
    n_dropped = int((~mask).sum())
    return X[mask], Y[mask], n_dropped


@dataclass
class Scalers:
    """Z-score normalization statistics for inputs and targets.

    Mirrors the two ``sklearn.preprocessing.StandardScaler`` instances
    fitted in notebook cell 5 (``scaler_X``, ``scaler_Y``), but stores only
    the plain ``mean_``/``scale_`` arrays so they can be embedded directly
    in a training checkpoint (see ``training/trainer.py``) without
    depending on scikit-learn at inference time.
    """

    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray, Y: np.ndarray) -> "Scalers":
        x_scaler = StandardScaler().fit(X)
        y_scaler = StandardScaler().fit(Y)
        return cls(
            x_mean=x_scaler.mean_.astype(np.float32),
            x_scale=x_scaler.scale_.astype(np.float32),
            y_mean=y_scaler.mean_.astype(np.float32),
            y_scale=y_scaler.scale_.astype(np.float32),
        )

    def transform_x(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.x_mean) / self.x_scale).astype(np.float32)

    def transform_y(self, Y: np.ndarray) -> np.ndarray:
        return ((Y - self.y_mean) / self.y_scale).astype(np.float32)

    def inverse_transform_x(self, X_norm: np.ndarray) -> np.ndarray:
        return X_norm * self.x_scale + self.x_mean

    def inverse_transform_y(self, Y_norm: np.ndarray) -> np.ndarray:
        return Y_norm * self.y_scale + self.y_mean

    def to_dict(self) -> dict[str, np.ndarray]:
        return {
            "scaler_x_mean": self.x_mean,
            "scaler_x_scale": self.x_scale,
            "scaler_y_mean": self.y_mean,
            "scaler_y_scale": self.y_scale,
        }

    @classmethod
    def from_dict(cls, state: dict[str, np.ndarray]) -> "Scalers":
        return cls(
            x_mean=np.asarray(state["scaler_x_mean"], dtype=np.float32),
            x_scale=np.asarray(state["scaler_x_scale"], dtype=np.float32),
            y_mean=np.asarray(state["scaler_y_mean"], dtype=np.float32),
            y_scale=np.asarray(state["scaler_y_scale"], dtype=np.float32),
        )

    def save(self, path: str | Path) -> None:
        np.savez(path, **self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "Scalers":
        with np.load(path) as npz:
            return cls.from_dict({k: npz[k] for k in npz.files})
