"""
Load and preprocess S-PLUS DR6 quasar data from preprocessed CSV files.

Preprocessing for model features follows the DR6 preprocessing pipeline:
  1. Spectroscopic data: crossmatch_splus_concatenated_quasars_corrected.parquet
  2. Photometric data: match_qso_all_rows_merged.csv
  3. Feature engineering: magnitudes, colors, W1, W2, errors
  4. Train/test split (no validation holdout)
  5. Photometric sample size matched to training spectroscopic size

All missing values are already filled with the sentinel value 99.0.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

# Configuration
_DATA_DIR = Path("data/dr6")
_MISSING_SENTINEL = 99.0

# Fixed random seed for weight computation
_WEIGHT_SEED = 123


def load_metadata():
    """Load preprocessing metadata."""
    meta_path = _DATA_DIR / "metadata.json"
    with open(meta_path) as f:
        return json.load(f)


def _load_split(split_name):
    """Load a preprocessed split (train or test)."""
    path = _DATA_DIR / f"spec_{split_name}.csv"
    df = pd.read_csv(path)
    return df


def load_quasar_data_dr6():
    """Load and return DR6 spectroscopic train/test arrays.

    Returns
    -------
    X_train : ndarray, shape (n_train, d)
    z_train : ndarray, shape (n_train,)
    X_test  : ndarray, shape (n_test, d)
    z_test  : ndarray, shape (n_test,)
    feature_names : list of str
    test_ids : ndarray of str
    """
    meta = load_metadata()
    feature_cols = meta['feature_columns']

    # Load splits
    df_train = _load_split("train")
    df_test = _load_split("test")

    # Extract features and redshifts
    X_train = df_train[feature_cols].values.astype(np.float64)
    z_train = df_train['z'].values.astype(np.float64)

    X_test = df_test[feature_cols].values.astype(np.float64)
    z_test = df_test['z'].values.astype(np.float64)

    test_ids = df_test['id'].values

    print(f"Loaded DR6 quasar data: train={len(z_train)}, "
          f"test={len(z_test)}, d={X_train.shape[1]}")

    return X_train, z_train, X_test, z_test, feature_cols, test_ids


def load_photometric_sample_dr6(seed=_WEIGHT_SEED):
    """Load the photometric sample for weight computation.

    Parameters
    ----------
    seed : int
        Random seed (not used here since sample is already fixed during preprocessing).

    Returns
    -------
    X_photo : ndarray, shape (n_photo, d)
        Feature matrix (same columns as spectroscopic train).
    """
    meta = load_metadata()
    feature_cols = meta['feature_columns']

    # Load photometric sample
    photo_path = _DATA_DIR / "photo_sample.csv"
    df_photo = pd.read_csv(photo_path)

    X_photo = df_photo[feature_cols].values.astype(np.float64)

    print(f"Loaded DR6 photometric sample: n={len(X_photo)}, d={X_photo.shape[1]}")

    return X_photo


def replace_missing_sentinel_with_nan(X, missing_sentinel=_MISSING_SENTINEL):
    """Return a float array where the sentinel is restored to NaN.

    The benchmark keeps the historical 99 sentinel for compatibility with
    foundation-model variants that can benefit from native/imputed NaN handling.
    """
    X = np.asarray(X, dtype=np.float64)
    return np.where(X == missing_sentinel, np.nan, X)
