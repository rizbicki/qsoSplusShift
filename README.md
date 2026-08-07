# Tabular foundation models for probabilistic quasar photo-z estimation in S-PLUS

Code companion to *Tabular foundation models for the estimation of
probabilistic quasar photometric redshifts in S-PLUS*, by Raquel R. Valença,
Lilianne Nakazono, Rafael Izbicki, Marco Henrique de Almeida Inácio, Bruno
Marcondes e Resende, Maycon Jorge Deláqua da Silva, Kiana Coimbra Buin Lins,
Natanael M. Cardoso, Claudia Mendes de Oliveira, and the S-PLUS collaboration.

This repository contains the preprocessing, model-fitting,
importance-weighting, evaluation, and figure/table-generation code used for the
S-PLUS DR6 quasar photometric-redshift benchmark under covariate shift.

> [!IMPORTANT]
> **The underlying S-PLUS DR6 data are not yet public and are not included.**
> S-PLUS DR6 photometry will be made public at
> [splus.cloud](https://www.splus.cloud) following the survey's data release
> schedule.
> Until then, the repository documents and tests the analysis implementation,
> but it cannot regenerate the paper's numerical results. See
> [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) for the required files and
> expected layout.

Repository: <https://github.com/rizbicki/qsoSplusShift>

## Overview

Quasar photo-z models are trained on spectroscopically confirmed sources but deployed on photometric-only sources. The two populations differ in their feature distributions (covariate shift). Standard metrics on the spectroscopic test set may not reflect real-world performance.

**Approach:**
1. Train photo-z models on subsets of spectroscopic quasars.
2. Estimate importance weights via a TabICL classifier that distinguishes spectroscopic from photometric sources.
3. Evaluate each model with both standard and importance-weighted metrics.

## What is reproducible now?

The code, feature contract, random seeds, environment requirements, and full
command sequence are public now. A synthetic-data smoke test exercises the
core runner without using or approximating the scientific sample. The exact
numerical results, plots, and tables become reproducible when the public data
release supplies the three inputs listed in
[DATA_AVAILABILITY.md](DATA_AVAILABILITY.md).

| Component | Available now? | Entry point |
|---|---:|---|
| Environment and method inventory | Yes | `requirements.txt`, `run_experiment_dr6.py --list-methods` |
| Synthetic smoke test | Yes | `scripts/generate_synthetic_data.py` |
| Paper preprocessing and fixed split | Code only | `preprocess_dr6.py` |
| Covariate-shift weights | Code only | `compute_weights_dr6.py` |
| Model benchmark and metrics | Code only | `run_experiment_dr6.py` |
| Analysis plots and LaTeX tables | Code only | `plot_partial_results.py`, `paper/` |
| Object-level data and derived results | No | Public S-PLUS DR6 release |

## Project structure

```
qsoSplusShift/
├── Data loading & preprocessing
│   ├── data_loader_dr6.py          # Load preprocessed DR6 quasar data
│   └── preprocess_dr6.py           # Preprocess raw DR6 data
│
├── Experiment runners
│   ├── compute_weights_dr6.py      # Compute importance weights via TabICL
│   ├── compute_tabicl_shap_dr6.py  # Compute TabICL SHAP explanations
│   ├── run_experiment_dr6.py       # Main benchmark script
│   ├── plot_partial_results.py     # Generate performance-vs-n and scatter plots
│   └── plot_tabpfn_shap_summary.py # Plot saved DR6 SHAP outputs
│
├── models/
│   ├── baselines.py        # Linear-Gaussian, MDN, normalizing flow, RF, GBM
│   ├── flexcode.py         # FlexZBoost (FlexCode wrapper)
│   ├── native.py           # TabPFN, TabICL native density estimators
│   └── tuning.py           # Hyperparameter tuning helpers
│
├── evaluation/
│   └── metrics.py          # CDE loss, log-lik, CRPS, PIT, coverage, RMSE, NMAD, ...
│
├── utils/
│   └── io.py               # Caching, summary printing, aggregation
│
├── results/
│   └── dr6/                # Generated locally; never tracked
│       ├── cache/
│       ├── plots/
│       └── test_weights.npz
│
├── data/
│   └── dr6/                # Feature metadata; local splits ignored
│
├── paper/
│   ├── build_plots.py       # Rebuild publication figures
│   ├── build_tables.py      # Rebuild LaTeX result tables
│   ├── make_rank_heatmap.py # Appendix metric-rank heatmap
│   └── make_difficult_density_examples.py  # Difficult-case density panels
├── scripts/
│   ├── check_repository.py # Guard against publishing data files
│   └── generate_synthetic_data.py
├── .github/workflows/
│   └── repository-checks.yml # CI: publication safety + source compilation
├── DATA_AVAILABILITY.md
├── CITATION.cff
└── requirements.txt
```

Additional paper diagnostics are kept as explicit top-level entry points:

- `check_grid_resolution_sensitivity.py` tests metric sensitivity to a coarser
  retained redshift grid.
- `compare_tabpfn_gbm_importance_dr6.py` compares TabPFN and GBM SHAP feature
  rankings on the same held-out objects.
- `plot_missing_bands_vs_zspec.py` visualizes missing-band patterns over
  spectroscopic redshift.
- `make_paper_extra_figs.py` rebuilds supplementary prediction, weighting, and
  redshift-bin figures from generated caches.

## Features

**39 input features** per quasar:
- 12 S-PLUS magnitudes (u, J0378, J0395, J0410, J0430, g, J0515, r, J0660, i, J0861, z)
- 11 colors relative to r-band
- 12 magnitude errors
- W1, W2, FUVmag, NUVmag

Missing values are stored as the sentinel value 99 in the preprocessed files.
At runtime, tree-based methods keep the sentinel as-is, `-NA` methods restore
NaN, and other methods replace 99 with 0.

**Methods benchmarked:**
| Method | Type |
|---|---|
| LinGauss-Homo-Ridge / Hetero-Ridge | Linear Gaussian density |
| FlexZBoost | FlexCode + XGBoost |
| TabPFN-2.5 / RealTabPFN-2.5 | Foundation model |
| TabICL-Quantiles | Foundation model |
| TabPFN-2.5-NA / RealTabPFN-2.5-NA / TabICL-Quantiles-NA | Foundation model with NaNs restored for missing values |
| MDN | Mixture Density Network |
| MDN2 | MDN 2026 architecture |
| Flow-Spline | Normalizing flow |
| RF-Point | Random Forest (point prediction) |
| GBM-Point | Gradient Boosting (point prediction) |

**Evaluation metrics:**
- Density: CDE loss, log-likelihood, CRPS, PIT KS statistic, 90% credible interval coverage and width
- Point: RMSE, bias, NMAD, outlier fractions at thresholds 0.15 and 0.30
- Importance-weighted versions (prefixed `w_`) are computed for expectation-based metrics:
  CDE loss, log-likelihood, CRPS, coverage, interval width, RMSE, bias, and outlier rates
- PIT KS and NMAD remain unweighted because their standard definitions are not simple weighted expectations

## Installation

The reference environment uses Python 3.12. A CUDA-capable GPU is required for
the full foundation-model benchmark; CPU-only installation is sufficient for
preprocessing, plotting, the repository checks, and classical baselines.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

Confirm that the runner imports and lists the implemented methods without
loading scientific data:

```bash
python run_experiment_dr6.py --list-methods
python scripts/check_repository.py
```

On Ubuntu/Debian, `python` may not exist until the virtual environment is
activated, so use `python3` to create the environment first. If
`python3 -m venv venv` fails, install the venv support package for your Python
version (for example `python3-venv`).

For PyTorch CPU:
```bash
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

For GPU support (CUDA 12.4):
```bash
pip3 install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

For GPU support (ROCm):
```bash
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/rocm7.2 -U
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
```

## Synthetic smoke test

This test creates small, explicitly synthetic **processed** splits and runs two
lightweight baselines. It verifies plumbing only; its values are not scientific
results and must not be compared with the paper.

```bash
python scripts/generate_synthetic_data.py
python run_experiment_dr6.py \
  --sample-sizes 100 \
  --methods LinGauss-Homo-Ridge,RF-Point \
  --n-reps 1 \
  --device cpu
```

The generated files are ignored by Git. Remove them before installing the real
released data in the same local checkout.

## Usage

### 1. Preprocess DR6 data (one-time setup)

Place the raw data files in the project root, then run:

```bash
python preprocess_dr6.py
```

**Required files:**
- `crossmatch_splus_concatenated_quasars_corrected.parquet` (spectroscopic)
- `match_qso_all_rows_merged.csv` (photometric)

Creates preprocessed splits in `data/dr6/`:
- `spec_train.csv` (spectroscopic train + val merged)
- `spec_test.csv` (spectroscopic test)
- `photo_sample.csv` (photometric data, same size as training)
- `metadata.json` (feature information)

### 2. Compute importance weights

```bash
python compute_weights_dr6.py
python compute_weights_dr6.py --device cuda
python compute_weights_dr6.py --missing-representation nan
python compute_weights_dr6.py --tune-alpha-cv --alpha-cv-sample-size 20000 --device cuda
python compute_weights_dr6.py --ess-target-frac 0.30 --device cuda

# Weight-estimator sensitivity analysis: gradient boosting
# (HistGradientBoosting, native NaN) instead of the default TabICL classifier
python compute_weights_dr6.py --estimator gbm --missing-representation nan
python compute_weights_dr6.py --estimator gbm --missing-representation nan --ess-target-frac 0.30
```

The default `--estimator tabicl` classifier saves weights to
`results/dr6/test_weights.npz`.
The alpha-CV run saves a separate `results/dr6/test_weights_alpha_cv.npz`
containing the selected `weight_alpha`, the CV Brier-score grid, and the
effective sample size of the recalibrated weights. To benchmark with it, pass
`--weights-file results/dr6/test_weights_alpha_cv.npz`.
The ESS-target run saves a separate file such as
`results/dr6/test_weights_ess_0p3.npz`; it chooses the largest alpha no greater
than `--alpha` (or the CV-selected alpha when `--tune-alpha-cv` is also used)
with `n_eff / n_test >= --ess-target-frac`. To compare it without overwriting
existing plots:

```bash
python plot_partial_results.py \
  --weights-file results/dr6/test_weights_ess_0p3.npz
```

### 3. Run the benchmark

```bash
# Small scale (for testing with limited GPU)
python run_experiment_dr6.py --sample-sizes 500,1000,5000
python run_experiment_dr6.py --sample-sizes 500,1000 --methods FlexZBoost,RF-Point --device cpu
python run_experiment_dr6.py --list-methods

# Full scale
python run_experiment_dr6.py --sample-sizes full --device cuda
```

To run the main benchmark in the background and print progress from the log:

```bash
nohup python -u run_experiment_dr6.py --device cuda > experiment_dr6.log 2>&1 &
tail -f experiment_dr6.log
```

Results are cached under `results/dr6/cache/`.

### 4. Plot results

```bash
python plot_partial_results.py
```

Generates plots under `results/dr6/plots/partial/`:

- `noweights/` contains the unweighted metric, scatter, and heatmap plots.
- `weights_default/`, `weights_alpha_cv/`, `weights_ess_*`, etc. contain
  weighted plots for each discovered `results/dr6/test_weights*.npz` file.
- `partial_results_aggregated.json` is written directly in
  `results/dr6/plots/partial/` and contains the no-weight aggregate plus all
  weighted-scheme aggregates.

Use `--weights-file none` to skip weighted plots, or pass one path (or a
comma-separated list of paths) to limit the weighting schemes.

### 5. Compute SHAP for one foundation-model fit

```bash
python compute_tabpfn_shap_dr6.py --device cuda --n-explain 100 --ignore-pretraining-limits
python compute_tabpfn_shap_dr6.py --device cuda --n-train 5000 --n-explain 100 --missing-representation nan --ignore-pretraining-limits
python compute_tabicl_shap_dr6.py --device cuda --n-explain 100
```

You may need to downgrade numpy for the TabPFN shapiq workflow:
```bash
python -m pip install "numpy<2.4"
```

This refits one `TabPFN-2.5` model on the full DR6 training split, defaulting
to TabPFN's internal `SUBSAMPLE_SAMPLES=5000`, then computes shapiq Shapley
values through `tabpfn-extensions[interpretability]`. The
`--missing-representation nan` option mirrors the benchmark's `TabPFN-2.5-NA`
path by restoring the sentinel value `99` to native `NaN` before fitting and
explaining. Outputs are written under `results/dr6/xai/tabpfn_shap/`.

The TabICL script mirrors the benchmark `TabICL-Quantiles` setup with
`n_estimators=8` and defaults to `--n-train full`, the maximum DR6 training
size used by the benchmark. It uses only held-out rows from `spec_test.csv` for
SHAP, with `--n-explain 100` matching the TabPFN script default. Outputs are
written under `results/dr6/xai/tabicl_shap/`.

To plot the resulting SHAP values:

```bash
python plot_tabpfn_shap_summary.py results/dr6/xai/tabpfn_shap/tabpfn25_shapiq_DR6-5000_rep0_random_n100.npz
python plot_tabpfn_shap_summary.py results/dr6/xai/tabicl_shap/tabicl_quantiles_shap_DR6-full_rep0_random_n100.npz
```

By default this saves two native SHAP-style figures: a global beeswarm summary
for the explained sample and a local waterfall explanation for row 0. Use
`--waterfall-row` to choose another explained row, or `--style beeswarm`,
`--style waterfall`, `--style bar`, or `--style legacy-bar` to save one plot.

## Data

The files below are inputs to the released code, not files included while
S-PLUS DR6 is unavailable. S-PLUS DR6 photometry will be made public at
[splus.cloud](https://www.splus.cloud) following the survey's data release
schedule; the release version, terms, and permanent identifier will be added to
[DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) after that release.

Source files:
- **Spectroscopic data:** `crossmatch_splus_concatenated_quasars_corrected.parquet` (150,602 objects, 316 columns)
- **Photometric data:** `match_qso_all_rows_merged.csv`

Preprocessing (`preprocess_dr6.py`):
1. Load and deduplicate spectroscopic data (removes 334 duplicates → 150,268 unique objects)
2. Filter rows with `flags_det == 0`
3. Compute W1, W2 magnitudes from FW1, FW2 flux measurements
4. Extract magnitude columns and compute colors relative to r-band
5. Replace missing values with sentinel value (99.0)
6. Split into train and test (no validation holdout; ≈90%/10%)
7. Sample photometric data to match training spectroscopic size

**Data splits:**
- Spectroscopic train: original R-workflow train + val rows merged → used for model training
- Spectroscopic test: original R-workflow test rows → used for metric evaluation
- Photometric sample: same size as training set → used for weight computation

The corrected spectroscopic parquet is the concatenation of the original
train/validation/test parquets, whose IDs are not ordered consistently.
Therefore, `ids_unique.csv` is required to reproduce the paper's fixed training
and test sets. It will be distributed with, or alongside, the public data
release.

## Covariate Shift Correction

Importance weights are computed as:

```
beta(x) = P(photometric | x) / P(spectroscopic | x)
```

A TabICL classifier is trained to distinguish spectroscopic training objects (class 1) from a same-size random subsample of photometric objects (class 0). Probabilities are clipped to [0.01, 0.99] before computing the ratio. Weighted metrics use these beta values renormalized to sum to 1.

### Sensitivity to the weight estimator

The importance weights enter only at **evaluation time**, as a weighted average
of the cached per-test-object metric components; they never affect model
training or the per-object predictions. Alternative weight estimators can
therefore be compared **without re-running the benchmark** (`run_experiment_dr6.py`)
— only the weights and the aggregation change.

`--estimator gbm` replaces the default TabICL discriminator with scikit-learn's
`HistGradientBoostingClassifier` (gradient-boosted decision trees with native
NaN handling; pair with `--missing-representation nan`). Non-default estimators
tag their output filenames — e.g. `test_weights_gbm_nan_missing.npz` and
`test_weights_gbm_ess_0p3_nan_missing.npz` — so they sit parallel to the TabICL
files and are auto-discovered by the plotting/aggregation pipeline as their own
weighting schemes.

Full workflow (no `run_experiment_dr6.py` re-run required):

```bash
# 1. Compute GBM weights (alpha = 1 and the ESS-30% target), native NaN
python compute_weights_dr6.py --estimator gbm --missing-representation nan
python compute_weights_dr6.py --estimator gbm --missing-representation nan --ess-target-frac 0.30

# 2. Re-aggregate: reweights the cached per-sample metrics for every discovered
#    test_weights*.npz scheme and refreshes partial_results_aggregated.json.
#    Keep the default --weights-file auto; passing a subset would drop the other
#    schemes from the aggregated JSON.
python plot_partial_results.py

# 3. Regenerate the LaTeX tables. build_tables.py emits, for each estimator, a
#    density and a point table with three panels (unweighted, ESS-30%, alpha=1):
#      - TabICL -> table_density.tex,     table_point.tex      (main text)
#      - GBM    -> table_density_gbm.tex, table_point_gbm.tex  (appendix)
python paper/build_tables.py
```

## License

Licensed under the Apache License, Version 2.0.

This license applies to the software, not to S-PLUS data. The public data will
remain subject to the official S-PLUS release terms.

## Citation

Please cite the associated paper when using this workflow. GitHub and citation
managers can read the current author/title metadata from
[`CITATION.cff`](CITATION.cff). The paper DOI and archived software DOI will be
added when they exist.
