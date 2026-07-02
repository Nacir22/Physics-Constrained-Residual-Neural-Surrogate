"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from residual_surrogate import constants


@pytest.fixture
def synthetic_raw_df() -> pd.DataFrame:
    """A small synthetic dataframe matching the expected raw CSV schema."""
    rng = np.random.default_rng(0)
    n = 64
    data = {c: rng.normal(size=n) * 0.3 for c in constants.INPUT_COLUMNS}
    for c in constants.FLUX_COLUMNS:
        data[c] = rng.normal(loc=0.0, scale=0.5, size=n)
    for c in constants.FORCE_COLUMNS:
        data[c] = rng.normal(loc=0.0, scale=50.0, size=n)
    # extra, non-target columns that should be ignored
    for c in constants.NON_TARGET_COLUMNS:
        data[c] = rng.normal(size=n)
    return pd.DataFrame(data)


@pytest.fixture
def synthetic_raw_csv(tmp_path, synthetic_raw_df) -> Path:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    synthetic_raw_df.to_csv(raw_dir / "synthetic.csv", index=False)
    return raw_dir
