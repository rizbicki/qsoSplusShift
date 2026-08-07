# Data availability and reproducibility

## Current status

The S-PLUS DR6 object-level data underlying the paper *Tabular foundation
models for the estimation of probabilistic quasar photometric redshifts in
S-PLUS* are not publicly available at the time of this code release. This
repository therefore contains analysis code and non-object-level metadata, but
no source catalogues, processed analysis tables, train/test identifiers,
per-object predictions, or per-object importance weights.

S-PLUS DR6 photometry will be made public at <https://www.splus.cloud>
following the survey's data release schedule. This document will then be
updated with the exact access path, release version, license or terms of use,
filenames, checksums, and a permanent identifier when one is available. It does
not assert a release date or a direct download URL before S-PLUS confirms them.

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
qsoSplusShift/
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
# 1. Reconstruct features and the fixed train/test split.
python preprocess_dr6.py

# 2. Estimate covariate-shift weights.
#    TabICL discriminator (main text): default alpha and the ESS-30% target.
python compute_weights_dr6.py --device cuda
python compute_weights_dr6.py --ess-target-frac 0.30 --device cuda
#    Gradient-boosting discriminator (appendix sensitivity analysis).
python compute_weights_dr6.py --estimator gbm --missing-representation nan
python compute_weights_dr6.py --estimator gbm --missing-representation nan \
  --ess-target-frac 0.30

# 3. Run five repetitions at all paper training sizes.
python run_experiment_dr6.py \
  --sample-sizes 500,1000,5000,50000,full \
  --n-reps 5 \
  --device cuda

# 4. Compute Shapley values for the interpretability figure.
python compute_tabpfn_shap_dr6.py --device cuda --n-explain 100 \
  --ignore-pretraining-limits

# 5. Aggregate results and rebuild publication outputs.
python plot_partial_results.py
python paper/build_plots.py
python paper/build_tables.py
python paper/make_rank_heatmap.py
python paper/make_difficult_density_examples.py
python plot_tabpfn_shap_summary.py \
  results/dr6/xai/tabpfn_shap/tabpfn25_shapiq_DR6-5000_rep0_random_n100.npz \
  --style waterfall --waterfall-row 0 --top-n 25
```

All four weight files from step 2 must exist before step 5.
`plot_partial_results.py` aggregates every `results/dr6/test_weights*.npz` it
discovers into a single `partial_results_aggregated.json`, and
`paper/build_tables.py` silently skips any table panel whose weighting scheme is
absent from that file. Omitting the two `--estimator gbm` runs therefore
produces the main-text tables but not the appendix tables
(`table_density_gbm.tex`, `table_point_gbm.tex`); omitting step 4 produces every
figure except the SHAP one.

Step 2 is evaluation-only: the weights are applied when aggregating cached
per-object metric components, never during training. Adding or changing a
weighting scheme therefore requires re-running steps 2 and 5, but not the
benchmark in step 3.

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
