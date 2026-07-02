"""Tests for residual_surrogate.data (loading, preprocessing, splitting)."""

from __future__ import annotations

import numpy as np

from residual_surrogate import constants
from residual_surrogate.data.preprocessing import (
    Scalers,
    drop_nan_rows,
    load_raw_dataset,
    split_inputs_targets,
)
from residual_surrogate.data.splits import compute_strata, stratified_train_val_test_split


def test_raw_dataset_can_be_loaded(synthetic_raw_csv):
    df = load_raw_dataset(synthetic_raw_csv)
    assert len(df) == 64
    for col in constants.INPUT_COLUMNS + constants.FLUX_COLUMNS + constants.FORCE_COLUMNS:
        assert col in df.columns


def test_input_dimension_is_correct(synthetic_raw_df):
    X, Y, output_cols = split_inputs_targets(synthetic_raw_df)
    assert X.shape[1] == 4
    assert X.shape[1] == len(constants.INPUT_COLUMNS)


def test_target_dimension_is_26(synthetic_raw_df):
    X, Y, output_cols = split_inputs_targets(synthetic_raw_df)
    assert Y.shape[1] == 26
    assert len(output_cols) == 26


def test_no_nan_after_preprocessing(synthetic_raw_df):
    df = synthetic_raw_df.copy()
    df.loc[3, "Ix"] = np.nan
    df.loc[10, "B4g"] = np.nan
    X, Y, _ = split_inputs_targets(df)
    X_clean, Y_clean, n_dropped = drop_nan_rows(X, Y)
    assert n_dropped == 2
    assert not np.isnan(X_clean).any()
    assert not np.isnan(Y_clean).any()
    assert X_clean.shape[0] == Y_clean.shape[0] == len(df) - 2


def test_scalers_roundtrip(synthetic_raw_df):
    X, Y, _ = split_inputs_targets(synthetic_raw_df)
    scalers = Scalers.fit(X, Y)
    X_norm = scalers.transform_x(X)
    Y_norm = scalers.transform_y(Y)
    X_back = scalers.inverse_transform_x(X_norm)
    Y_back = scalers.inverse_transform_y(Y_norm)
    np.testing.assert_allclose(X, X_back, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(Y, Y_back, rtol=1e-4, atol=1e-4)
    # Normalized data should be approximately zero-mean, unit-variance.
    assert abs(X_norm.mean()) < 1e-3
    assert abs(X_norm.std() - 1.0) < 1e-2


def test_stratified_split_covers_all_rows_without_overlap(synthetic_raw_df):
    X, Y, _ = split_inputs_targets(synthetic_raw_df)
    strata, _ = compute_strata(Y[:, :24], bsat=constants.DEFAULT_PHYSICS_PARAMS["Bsat"])
    split = stratified_train_val_test_split(
        n_samples=len(X), strata=strata, seed=0
    )
    all_idx = np.concatenate([split.train, split.val, split.test])
    assert len(all_idx) == len(X)
    assert len(set(all_idx.tolist())) == len(X)  # no overlap
