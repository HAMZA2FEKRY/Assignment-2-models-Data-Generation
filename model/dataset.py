"""
dataset.py
----------
Shared data loading, splitting, and tf.data pipeline utilities.
"""

from __future__ import annotations
import numpy as np
import tensorflow as tf
from typing import Tuple
from tokenizer import load_dataset, COND_DIM, DATE_DIGITS

SEED = 42


def get_tf_dataset(
    data_path: str,
    batch_size: int = 256,
    val_split: float = 0.1,
    test_split: float = 0.1,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Load data.txt and return (train_ds, val_ds, test_ds) as tf.data.Dataset.
    Each batch yields (conditions, dates) tensors.
    """
    np.random.seed(SEED)
    conditions, dates = load_dataset(data_path)
    N = len(conditions)

    # Shuffle indices
    idx = np.random.permutation(N)
    conditions, dates = conditions[idx], dates[idx]

    n_test = int(N * test_split)
    n_val  = int(N * val_split)
    n_train = N - n_test - n_val

    c_train, d_train = conditions[:n_train],        dates[:n_train]
    c_val,   d_val   = conditions[n_train:n_train+n_val],  dates[n_train:n_train+n_val]
    c_test,  d_test  = conditions[n_train+n_val:],  dates[n_train+n_val:]

    def make_ds(c, d, shuffle: bool = False) -> tf.data.Dataset:
        ds = tf.data.Dataset.from_tensor_slices((c, d))
        if shuffle:
            ds = ds.shuffle(buffer_size=10_000, seed=SEED)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return make_ds(c_train, d_train, shuffle=True), \
           make_ds(c_val,   d_val), \
           make_ds(c_test,  d_test)
