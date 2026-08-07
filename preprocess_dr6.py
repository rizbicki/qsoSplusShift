"""
Preprocess S-PLUS DR6 quasar data for photo-z training and weight estimation.

This script processes:
  - spectroscopic: crossmatch_splus_concatenated_quasars_corrected.parquet
  - photometric: match_qso_all_rows_merged.csv

Following preprocessing from FlexCode Mar 2026.R, with the optical
magnitude family switched to PSF for this run:
  1. Load and deduplicate spectroscopic data
  2. Filter spectroscopic rows to flags_det == 0
  3. Replace FW1/FW2 zeros with NaN, compute W1/W2 magnitudes
  4. Extract magnitude columns and compute colors
  5. Replace missing values (NaN) with sentinel (99)
  6. Split spectroscopic data into train/test (no validation holdout)
  7. Remove photometric objects overlapping with spectroscopic sample
  8. Load photometric data (renaming FW1pm/FW2pm → FW1/FW2) and
     select equal number to training spectroscopic

Output:
  - data/dr6/spec_train.csv
  - data/dr6/spec_test.csv
  - data/dr6/photo_sample.csv
  - data/dr6/metadata.json (feature columns, split info)
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

# Configuration
SPEC_FILE = "crossmatch_splus_concatenated_quasars_corrected.parquet"
PHOTO_FILE = "match_qso_all_rows_merged.csv"
OUTPUT_DIR = Path("data/dr6")
MISSING_SENTINEL = 99.0
RANDOM_SEED = 42
MAG_PREFIX = "mag_psf"
ERR_MAG_PREFIX = "err_mag_psf"
REF_MAG = f"{MAG_PREFIX}_r"
IDS_UNIQUE_FILE = "ids_unique.csv"

# R split boundaries (0-indexed into the unique-ID sequence):
#   train 0:120147, val 120147:135207, test 135207:150268
_N_TRAIN_VAL = 135207  # first 135207 unique IDs → training
_N_TOTAL_UNIQUE = 150268


def require_inputs():
    """Fail early, and legibly, when the DR6 source catalogues are absent."""
    missing = [
        name
        for name in (SPEC_FILE, PHOTO_FILE, IDS_UNIQUE_FILE)
        if not Path(name).exists()
    ]
    if not missing:
        return

    listing = "".join(f"  - {name}\n" for name in missing)
    raise SystemExit(
        f"Missing required S-PLUS DR6 input file(s) in {Path.cwd()}:\n"
        f"{listing}"
        "These object-level catalogues are not distributed with this "
        "repository and are not public until the S-PLUS DR6 release. See "
        "DATA_AVAILABILITY.md for the expected filenames and layout.\n\n"
        "To exercise the pipeline without them, run the synthetic smoke test:\n"
        "  python scripts/generate_synthetic_data.py"
    )


def load_and_clean_spec(spec_path):
    """Load spectroscopic data and apply basic cleaning."""
    print(f"Loading spectroscopic data from {spec_path}...")
    spec = pd.read_parquet(spec_path)

    # Remove duplicates by ID
    print(f"  Initial shape: {spec.shape}")
    spec = spec[~spec['id'].duplicated(keep='first')]
    print(f"  After removing duplicates: {spec.shape}")

    # Filter flags_det == 0
    spec = spec[spec['flags_det'] == 0]
    print(f"  After filtering flags_det == 0: {spec.shape}")

    return spec.reset_index(drop=True)


def load_photometric(photo_path):
    """Load photometric data."""
    print(f"Loading photometric data from {photo_path}...")
    photo = pd.read_csv(photo_path)
    print(f"  Shape: {photo.shape}")

    # Filter flags_det <= 2
    photo = photo[photo['flags_det'] <= 2]
    print(f"  After filtering flags_det <= 2: {photo.shape}")

    return photo.reset_index(drop=True)


def compute_magnitudes(spec):
    """Compute W1, W2 magnitudes from FW1, FW2 (flux columns).

    Follows the R reference code:
      df$FW1[df$FW1 == 0] = NA
      df$W1 <- 22.5 - 2.5 * log10(df$FW1)
    """
    spec = spec.copy()

    # Substitute 0 with NaN for FW1 and FW2 (matching R code)
    for col in ['FW1', 'FW2']:
        if col in spec.columns:
            spec.loc[spec[col] == 0, col] = np.nan

    # Compute W magnitudes from FW1/FW2
    if 'FW1' in spec.columns:
        spec['W1'] = 22.5 - 2.5 * np.log10(spec['FW1'])
    if 'FW2' in spec.columns:
        spec['W2'] = 22.5 - 2.5 * np.log10(spec['FW2'])

    return spec


def extract_magnitude_features(spec):
    """Extract and compute magnitude features and colors."""
    spec = spec.copy()

    # Select magnitude columns
    mag_cols = [c for c in spec.columns if MAG_PREFIX in c and 'err_mag' not in c]
    err_cols = [c for c in spec.columns if ERR_MAG_PREFIX in c]

    # Compute colors (each band relative to r)
    color_cols_new = []

    if REF_MAG in mag_cols:
        for col in mag_cols:
            if col != REF_MAG:
                new_name = f"{col}.{REF_MAG}"
                spec[new_name] = spec[col] - spec[REF_MAG]
                color_cols_new.append(new_name)

    # Collect final features
    fw_cols = [c for c in ['W1', 'W2'] if c in spec.columns]
    uv_cols = [c for c in ['FUVmag', 'NUVmag'] if c in spec.columns]

    feature_cols = mag_cols + color_cols_new + err_cols + fw_cols + uv_cols

    print(f"Feature columns ({len(feature_cols)}): {feature_cols[:5]}...")

    return spec, feature_cols


def replace_missing_values(data, feature_cols, sentinel=MISSING_SENTINEL):
    """Replace NaN with sentinel value."""
    data = data.copy()

    # Count missing before
    n_missing_before = data[feature_cols].isna().sum().sum()

    # Replace NaN with sentinel
    data[feature_cols] = data[feature_cols].fillna(sentinel)

    print(f"  Replaced {n_missing_before} NaN values with {sentinel}")

    return data


def _get_split_ids(ids_unique_df):
    """Derive the R-workflow split IDs from the corrected parquet's row order.

    The corrected parquet is the concatenation of train/val/test originals
    (150,602 rows, 334 duplicates → 150,268 unique IDs).  Its first-occurrence
    ordering of IDs reproduces R's `unique(c(train_ids, val_ids, test_ids))`,
    so the split boundaries are the same as FlexCode Mar 2026.R lines 59-61:
      ids_train = ids_unique[1:120147]
      ids_val   = ids_unique[120148:135207]
      ids_test  = ids_unique[135208:150268]
    Train and val are merged into a single training set.
    """
    ids_unique = ids_unique_df['x'].tolist() # Changing to a list
    assert len(ids_unique) == _N_TOTAL_UNIQUE, (
        f"Expected {_N_TOTAL_UNIQUE} unique IDs, got {len(ids_unique)}"
    )
    ids_train_val = set(ids_unique[:_N_TRAIN_VAL])
    ids_test = set(ids_unique[_N_TRAIN_VAL:])
    print(f"  Split IDs derived from corrected parquet row order: "
          f"train+val={len(ids_train_val)}, test={len(ids_test)}")
    return ids_train_val, ids_test


def split_spectroscopic(spec, ids_unique_df, feature_cols):
    """Split spectroscopic data into train/test using the R-workflow ID order.

    Uses the row ordering of the corrected parquet to reproduce the exact same
    test IDs as FlexCode Mar 2026.R (train+val merged into training).
    """
    print(f"\nSplitting spectroscopic data...")

    ids_train_val, ids_test = _get_split_ids(ids_unique_df)

    spec_train = spec[spec['id'].isin(ids_train_val)].copy()
    spec_test = spec[spec['id'].isin(ids_test)].copy()

    print(f"  Train: {len(spec_train)}")
    print(f"  Test:  {len(spec_test)}")
    print(f"  Total: {len(spec_train) + len(spec_test)}")

    for split_name, df in [('train', spec_train), ('test', spec_test)]:
        assert 'z' in df.columns, f"Redshift column 'z' not found in {split_name}"

    cols_to_keep = ['id', 'z'] + feature_cols
    spec_train = spec_train[cols_to_keep]
    spec_test = spec_test[cols_to_keep]

    return spec_train, spec_test


def process_photometric_for_features(photo, feature_cols):
    """Process photometric data to compute the same features as spectroscopic.

    Note: photometric data doesn't have redshift (z), but we need to ensure
    it has all the feature columns for consistent dimensionality.

    The photometric CSV uses FW1pm/FW2pm while the spectroscopic parquet uses
    FW1/FW2.  We rename and apply the same zero→NaN cleaning so the features
    are comparable.
    """
    print(f"\nProcessing photometric data for feature extraction...")

    photo = photo.copy()

    # Rename FW1pm/FW2pm → FW1/FW2 to match spectroscopic column names
    rename_map = {}
    if 'FW1pm' in photo.columns and 'FW1' not in photo.columns:
        rename_map['FW1pm'] = 'FW1'
    if 'FW2pm' in photo.columns and 'FW2' not in photo.columns:
        rename_map['FW2pm'] = 'FW2'
    if rename_map:
        photo = photo.rename(columns=rename_map)
        print(f"    Renamed columns: {rename_map}")

    # Compute W magnitudes from FW1/FW2 (same logic as spectroscopic)
    for col in ['FW1', 'FW2']:
        if col in photo.columns:
            photo.loc[photo[col] == 0, col] = np.nan

    if 'FW1' in photo.columns:
        photo['W1'] = 22.5 - 2.5 * np.log10(photo['FW1'])
    if 'FW2' in photo.columns:
        photo['W2'] = 22.5 - 2.5 * np.log10(photo['FW2'])

    # Compute colors
    mag_cols_photo = [c for c in photo.columns if MAG_PREFIX in c and 'err_mag' not in c]

    if REF_MAG in mag_cols_photo:
        for col in mag_cols_photo:
            if col != REF_MAG:
                new_name = f"{col}.{REF_MAG}"
                if new_name not in photo.columns:
                    photo[new_name] = photo[col] - photo[REF_MAG]

    # Keep only columns that exist in feature_cols
    cols_to_keep = ['id'] + [f for f in feature_cols if f in photo.columns]
    photo = photo[cols_to_keep]

    # Fill missing feature columns with sentinel value
    for f in feature_cols:
        if f not in photo.columns:
            print(f"    Warning: feature '{f}' not in photometric data, filling with {MISSING_SENTINEL}")
            photo[f] = MISSING_SENTINEL

    # Reorder to match feature column order
    photo = photo[['id'] + feature_cols]

    print(f"  Photometric processed with {len(feature_cols)} features")
    return photo


def subsample_photometric(photo, n_sample, seed=123):
    """Sample photometric quasars without replacement."""
    print(f"\nSubsampling photometric data to {n_sample} objects...")

    rng = np.random.RandomState(seed)
    if n_sample > len(photo):
        print(f"  Warning: requested {n_sample} but only {len(photo)} available, using all")
        n_sample = len(photo)

    idx = rng.choice(len(photo), size=n_sample, replace=False)
    photo_sample = photo.iloc[idx].reset_index(drop=True)

    print(f"  Sampled {len(photo_sample)} photometric objects")
    return photo_sample


def main():
    """Main preprocessing pipeline."""

    require_inputs()

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load unique ids for the spec file
    print("Loading unique ids for split ID ordering...")
    ids_unique_df = pd.read_csv(IDS_UNIQUE_FILE)

    # Load, deduplicate, and filter
    spec = load_and_clean_spec(SPEC_FILE)
    photo = load_photometric(PHOTO_FILE)

    # Compute magnitudes
    spec = compute_magnitudes(spec)

    # Extract features
    spec, feature_cols = extract_magnitude_features(spec)

    # Replace missing values
    spec = replace_missing_values(spec, feature_cols)

    # Split spectroscopic data using R-workflow ID order from the raw parquet
    spec_train, spec_test = split_spectroscopic(spec, ids_unique_df, feature_cols)

    # Remove photometric objects that overlap with spectroscopic sample
    spec_ids = set(spec['id'].values)
    n_before = len(photo)
    photo = photo[~photo['id'].isin(spec_ids)].reset_index(drop=True)
    n_overlap = n_before - len(photo)
    if n_overlap > 0:
        print(f"\n  Removed {n_overlap} photometric objects overlapping with spectroscopic sample")
    else:
        print("\n  No overlap between photometric and spectroscopic samples")

    # Sample photometric data to match training spectroscopic size
    n_train = len(spec_train)
    photo_sample = subsample_photometric(photo, n_sample=n_train, seed=123)

    # Process photometric data for features
    photo_sample = process_photometric_for_features(photo_sample, feature_cols)

    # Replace missing values in photometric data (to match spec treatment)
    photo_sample = replace_missing_values(photo_sample, feature_cols)

    # Save splits (remove stale spec_val.csv if present from an old run)
    stale_val = OUTPUT_DIR / "spec_val.csv"
    if stale_val.exists():
        stale_val.unlink()
        print(f"  Removed stale {stale_val}")
    print(f"\nSaving preprocessing results to {OUTPUT_DIR}...")
    spec_train.to_csv(OUTPUT_DIR / "spec_train.csv", index=False)
    spec_test.to_csv(OUTPUT_DIR / "spec_test.csv", index=False)
    photo_sample.to_csv(OUTPUT_DIR / "photo_sample.csv", index=False)

    # Save metadata
    metadata = {
        "source": "DR6",
        "spec_source": SPEC_FILE,
        "photo_source": PHOTO_FILE,
        "magnitude_prefix": MAG_PREFIX,
        "magnitude_error_prefix": ERR_MAG_PREFIX,
        "reference_magnitude": REF_MAG,
        "feature_columns": feature_cols,
        "missing_sentinel": MISSING_SENTINEL,
        "n_train": len(spec_train),
        "n_test": len(spec_test),
        "n_photo": len(photo_sample),
        "random_seed": RANDOM_SEED,
        "n_train_val_boundary": _N_TRAIN_VAL,
        "n_total_unique": _N_TOTAL_UNIQUE,
    }

    with open(OUTPUT_DIR / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"✓ Preprocessing complete!")
    print(f"\nSummary:")
    print(f"  Spectroscopic train: {len(spec_train)}")
    print(f"  Spectroscopic test:  {len(spec_test)}")
    print(f"  Photometric sample:  {len(photo_sample)}")
    print(f"  Feature dimensions:  {len(feature_cols)}")
    print(f"  Missing sentinel:    {MISSING_SENTINEL}")


if __name__ == "__main__":
    main()
