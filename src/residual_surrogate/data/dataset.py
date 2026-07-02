"""PyTorch ``Dataset``/``DataLoader`` construction for the residual surrogate.

Reproduces the ``TensorDataset`` + ``Subset`` + ``DataLoader`` pattern of
notebook cell 6.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from residual_surrogate.data.splits import DatasetSplit


def to_tensor_dataset(X_norm: np.ndarray, Y_norm: np.ndarray) -> TensorDataset:
    """Wrap normalized numpy arrays as a ``TensorDataset`` of float32 tensors."""
    X_t = torch.as_tensor(X_norm, dtype=torch.float32)
    Y_t = torch.as_tensor(Y_norm, dtype=torch.float32)
    return TensorDataset(X_t, Y_t)


def build_dataloaders(
    X_norm: np.ndarray,
    Y_norm: np.ndarray,
    split: DatasetSplit,
    batch_size: int = 128,
    eval_batch_size: int = 256,
    drop_last_train: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/val/test ``DataLoader``s from a full dataset + split.

    The training loader shuffles and (by default) drops the last partial
    batch, matching notebook cell 6; validation and test loaders are
    sequential and use a larger batch size since no gradients are computed.
    """
    full_dataset = to_tensor_dataset(X_norm, Y_norm)

    train_loader = DataLoader(
        Subset(full_dataset, split.train),
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last_train,
    )
    val_loader = DataLoader(
        Subset(full_dataset, split.val), batch_size=eval_batch_size, shuffle=False
    )
    test_loader = DataLoader(
        Subset(full_dataset, split.test), batch_size=eval_batch_size, shuffle=False
    )
    return train_loader, val_loader, test_loader
