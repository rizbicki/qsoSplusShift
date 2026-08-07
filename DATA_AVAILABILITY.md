# Data availability and reproducibility

## Current status

The S-PLUS DR6 object-level data underlying the paper *Tabular foundation
models for the estimation of probabilistic quasar photometric redshifts in
S-PLUS* are not publicly available at the time of this code release. This
repository therefore contains analysis code and non-object-level metadata, but
no source catalogues, processed analysis tables, train/test identifiers,
per-object predictions, or per-object importance weights.

The data will become publicly available after the S-PLUS DR6 public release.
This document will then be updated with the official access URL, release
version, license or terms of use, exact filenames, checksums, and a permanent
identifier when one is available. It does not assert a date or download URL
before S-PLUS confirms them.

Until that release, this is a code release rather than a complete executable
reproduction package. The numerical results become reproducible when the files
below are placed in the documented locations.

## Required inputs

`preprocess_dr6.py` expects these files at the repository root:

| File | Role | Included now? |
|---|---|---:|
| `crossmatch_splus_concatenated_quasars_corrected.parquet` | Spectroscopic catalogue used to construct the training and test samples | No |
| `match_qso_all_rows_merged.csv` | Photometric catalogue used to estimate covariate shift | No |
| `ids_unique.csv` | Ordered identifiers used to reproduce the paper's fixed spectroscopic split | No |

Preprocessing creates the following local files under `data/dr6/`; Git ignores
all of them:

- `spec_train.csv`
- `spec_test.csv`
- `photo_sample.csv`

`data/dr6/metadata.json` is public because it contains only the feature
contract, preprocessing constants, seeds, and sample counts. It contains no
object-level measurements or identifiers.

Everything under `results/` is a generated artifact. In particular,
`test_weights*.npz` contains identifiers and per-object derived values and must
not be committed before the data release permits it.

## Expected layout after release

```text
splusTabShift-reproducibility/
├── crossmatch_splus_concatenated_quasars_corrected.parquet
├── match_qso_all_rows_merged.csv
├── ids_unique.csv
├── data/
│   └── dr6/
│       └── metadata.json
├── preprocess_dr6.py
└── ...
```

If the official archive uses different names, the documentation and
preprocessing interface will be updated rather than requiring users to infer a
conversion.

## Full workflow after release

Create the environment described in `README.md`, place the required inputs at
the repository root, and run:

```bash
# Reconstruct features and the fixed train/test split.
python preprocess_dr6.py

# Estimate the default and ESS-target covariate-shift weights.
python compute_weights_dr6.py --device cuda
python compute_weights_dr6.py --ess-target-frac 0.30 --device cuda

# Run five repetitions at all paper training sizes.
python run_experiment_dr6.py \
  --sample-sizes 500,1000,5000,50000,full \
  --n-reps 5 \
  --device cuda

# Aggregate results and rebuild publication outputs.
python plot_partial_results.py
python paper/build_plots.py
python paper/build_tables.py
```

Some foundation models download weights on first use and may require users to
accept upstream terms or authenticate with the model provider. Package and
hardware notes are documented in `requirements.txt` and `README.md`.

## Public-release checklist

When S-PLUS DR6 becomes public, maintainers should add:

- the official landing page, release number, and permanent identifier;
- the data license or terms of use;
- exact filenames and checksums;
- any required query or catalogue-selection version;
- a tagged code release archived with a software DOI; and
- a permanent identifier for any separate reproduction bundle.
