"""Stratified train/validation/test splitting and cross-validation folds.

Reproduces the stratification and 70/15/15 splitting logic of notebook
cell 6 (``creer_labels_strate_B`` + two chained ``StratifiedShuffleSplit``
calls) and the repeated ``StratifiedKFold`` scheme of cell 53.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from residual_surrogate import constants


@dataclass
class DatasetSplit:
    """Row indices (into the full dataset) for each partition."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def compute_strata(
    Y_flux_phys: np.ndarray,
    bsat: float = 1.4,
    lower: float = 0.95,
    upper: float = 1.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute saturation-stratum labels from physical flux-density values.

    Parameters
    ----------
    Y_flux_phys : numpy.ndarray, shape (N, 24)
        De-normalized flux-density outputs only (no forces).

    Returns
    -------
    strata : numpy.ndarray of int, shape (N,)
        0 = linear, 1 = near-saturation, 2 = saturated.
    b_abs_max : numpy.ndarray, shape (N,)
        ``max(|B|)`` per sample, used as the stratification statistic.
    """
    b_abs_max = np.max(np.abs(Y_flux_phys), axis=1)
    strata = constants.classify_saturation_stratum(b_abs_max, bsat=bsat, lower=lower, upper=upper)
    return strata, b_abs_max


def stratified_train_val_test_split(
    n_samples: int,
    strata: np.ndarray,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> DatasetSplit:
    """Stratified 70/15/15 train/val/test split.

    Two chained ``StratifiedShuffleSplit`` calls, exactly as in notebook
    cell 6: first carve out the test set, then split the remainder into
    train/val while preserving stratum proportions in all three partitions.
    """
    fractions_sum = train_fraction + val_fraction + test_fraction
    if not np.isclose(fractions_sum, 1.0):
        raise ValueError(
            f"train/val/test fractions must sum to 1.0, got {fractions_sum}"
        )

    dummy_X = np.zeros((n_samples, 1))

    splitter_test = StratifiedShuffleSplit(
        n_splits=1, test_size=test_fraction, random_state=seed
    )
    idx_trainval, idx_test = next(splitter_test.split(dummy_X, strata))

    val_of_trainval = val_fraction / (train_fraction + val_fraction)
    splitter_val = StratifiedShuffleSplit(
        n_splits=1, test_size=val_of_trainval, random_state=seed
    )
    strata_trainval = strata[idx_trainval]
    idx_train_rel, idx_val_rel = next(
        splitter_val.split(dummy_X[idx_trainval], strata_trainval)
    )

    idx_train = idx_trainval[idx_train_rel]
    idx_val = idx_trainval[idx_val_rel]

    return DatasetSplit(train=idx_train, val=idx_val, test=idx_test)


def repeated_stratified_kfold(
    strata: np.ndarray,
    n_splits: int = 5,
    n_repeats: int = 3,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield ``(repeat_index, fold_index, train_idx, val_idx)`` tuples.

    Reproduces the repeated stratified 3x5-fold cross-validation scheme of
    notebook cell 53: for each repeat ``rep`` (0-indexed here), a fresh
    ``StratifiedKFold`` is built with ``random_state = rep * 100``.
    """
    dummy_X = np.zeros((len(strata), 1))
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rep * 100)
        for fold, (idx_tr, idx_va) in enumerate(skf.split(dummy_X, strata)):
            yield rep, fold, idx_tr, idx_va
