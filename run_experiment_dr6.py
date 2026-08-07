"""
S-PLUS DR6 Quasar photo-z scaling experiment.

Simplified version focusing on efficient GPU usage with limited resources.
Benchmarks conditional density estimation methods at increasing training-set sizes.

Methods included (subset for efficiency):
  - LinearGauss-Homo-Ridge / Hetero-Ridge
  - TabPFN-2.5, RealTabPFN-2.5, TabICL-Quantiles
  - MDN, MDN2, Flow-Spline
  - FlexZBoost, RF-Point, GBM-Point

USAGE:
  python run_experiment_dr6.py --sample-sizes 500,1000,5000,50000
  python run_experiment_dr6.py --methods FlexZBoost,RF-Point --device cpu
  python run_experiment_dr6.py --sample-sizes full --device cuda
  python run_experiment_dr6.py --batch-size-tabpfn all --batch-size-icl 1024
"""

import argparse
import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
warnings.filterwarnings('ignore')

# Try importing foundation models
try:
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    from tabpfn.model_loading import prepend_cache_path
    HAS_TABPFN = True
    print("+ TabPFN available")
except ImportError:
    HAS_TABPFN = False
    print("- TabPFN not found")

try:
    from tabicl import TabICLRegressor
    HAS_TABICL = True
    print("+ TabICLv2 available")
except ImportError:
    HAS_TABICL = False
    print("- TabICLv2 not found")
# Fast path: list methods
import sys as _sys
if '--list-methods' in _sys.argv:
    _METHODS = [
        "LinGauss-Homo-Ridge", "LinGauss-Hetero-Ridge",
        "TabPFN-2.5", "TabPFN-2.5-NA",
        "RealTabPFN-2.5", "RealTabPFN-2.5-NA",
        "TabICL-Quantiles", "TabICL-Quantiles-NA",
        "MDN", "MDN2", "Flow-Spline", "FlexZBoost", "RF-Point", "GBM-Point",
    ]
    print('\n'.join(_METHODS))
    raise SystemExit(0)

from data_loader_dr6 import load_quasar_data_dr6, replace_missing_sentinel_with_nan
from models import (
    linear_gaussian_homo_density, linear_gaussian_hetero_density,
    tabpfn_native_density, tabicl_quantile_density,
    mdn2_density, mdn_density_tuned, normalizing_flow_density_tuned,
    XGBFlexRegressor, random_forest_point_prediction,
    boosting_point_prediction_tuned,
)
from evaluation import (
    compute_all_metrics,
    compute_all_metrics_weighted,
    compute_density_metric_components,
    compute_point_metric_components,
    compute_point_metrics_weighted,
)
from evaluation.metrics import compute_point_metrics, posterior_mean_from_density, _normalize_density_rows
from utils import (
    BOOTSTRAP_SE_REPS,
    PER_SAMPLE_METRICS_KEY,
    aggregate_reps, load_cache, save_cache, resolve_weights_file,
    has_required_per_sample_metrics,
    parse_batch_size,
    print_summary, save_partial_metrics_file, load_partial_metrics_file,
    load_per_sample_metrics_file, load_per_sample_metrics_pkl_file,
    load_test_weights,
    save_per_sample_metrics_file,
    save_per_sample_metrics_pkl_file,
)

# Configuration for DR6
DEFAULT_SAMPLE_SIZE_SPEC = "500,1000,5000,50000,full"
DEFAULT_METHODS = [
    "LinGauss-Homo-Ridge", "LinGauss-Hetero-Ridge",
    "TabPFN-2.5", "RealTabPFN-2.5", "TabICL-Quantiles",
    "MDN", "MDN2", "Flow-Spline", "FlexZBoost", "RF-Point", "GBM-Point",
]
OPTIONAL_METHODS = ["TabPFN-2.5-NA", "RealTabPFN-2.5-NA", "TabICL-Quantiles-NA"]
FLEXCODE_BASIS_CAP_DEFAULT = 120
RUN_SIGNATURE_VERSION = 4
TREE_BASED_METHODS = {"FlexZBoost", "RF-Point", "GBM-Point"}


def _key(name):
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def _parse_methods_arg(raw):
    return [m.strip() for m in raw.split(",") if m.strip()]


def _uses_nan_missing(method):
    return method.endswith("-NA")


def _is_tabpfn_method(method):
    return method.startswith("TabPFN") or method.startswith("RealTabPFN")


def _replace_sentinel(X, old=99.0, new=0.0):
    """Replace the missing-value sentinel with a new value."""
    return np.where(X == old, new, X)


def _nan_safe_scale(X_train, X_test):
    """StandardScaler that computes stats ignoring NaN, preserves NaN positions."""
    mean = np.nanmean(X_train, axis=0)
    std = np.nanstd(X_train, axis=0)
    std[std == 0] = 1.0
    X_train_sc = (X_train - mean) / std
    X_test_sc = (X_test - mean) / std
    return X_train_sc, X_test_sc


def _as_feature_frame(X, feature_names):
    return pd.DataFrame(X, columns=feature_names)


def _parse_sample_sizes(raw, full_n):
    sizes = []
    capped = []
    for token in _parse_methods_arg(raw):
        token_l = token.lower()
        if token_l == "full":
            sizes.append(full_n)
        else:
            requested_n = int(token_l.replace("_", ""))
            if requested_n < 1:
                raise ValueError("Sample sizes must be positive")
            effective_n = min(requested_n, full_n)
            if effective_n != requested_n:
                capped.append((requested_n, effective_n))
            sizes.append(effective_n)
    return sorted(dict.fromkeys(sizes)), capped


def _subsample_train(X_train, z_train, target_n, seed):
    """Subsample the training set to target_n observations."""
    if target_n >= len(X_train):
        return X_train, z_train
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X_train), size=target_n, replace=False)
    return X_train[idx], z_train[idx]


def run_method(method_name, X_train, z_train, X_test,
               feature_names, device='auto', random_state=42,
               log_label=None, tabpfn_batch_size=1024,
               icl_batch_size=1024):
    """Train a single method and return predictions and elapsed time."""
    method_label = f"{log_label}: {method_name}" if log_label else method_name
    print(f"\n  {method_label}...", end=" ", flush=True)
    t0 = time.time()

    use_nan = _uses_nan_missing(method_name)
    is_tree = method_name in TREE_BASED_METHODS

    if use_nan:
        X_train_m = replace_missing_sentinel_with_nan(X_train)
        X_test_m = replace_missing_sentinel_with_nan(X_test)
    elif not is_tree:
        X_train_m = _replace_sentinel(X_train)
        X_test_m = _replace_sentinel(X_test)
    else:
        X_train_m = X_train
        X_test_m = X_test

    # Scale
    if use_nan:
        X_train_sc, X_test_sc = _nan_safe_scale(X_train_m, X_test_m)
        X_train_frame = _as_feature_frame(X_train_sc, feature_names)
        X_test_frame = _as_feature_frame(X_test_sc, feature_names)
    else:
        scaler = StandardScaler().fit(X_train_m)
        X_train_sc = scaler.transform(X_train_m)
        X_test_sc = scaler.transform(X_test_m)
        X_train_frame = X_train_sc
        X_test_frame = X_test_sc

    # Redshift range for density grids
    z_lo = z_train.min() - 0.1 * np.ptp(z_train)
    z_hi = z_train.max() + 0.1 * np.ptp(z_train)
    n_grid = 200

    # Train
    zpred = None
    if method_name in ("LinGauss-Homo-Ridge",):
        cdes, zgrid = linear_gaussian_homo_density(
            X_train_frame, z_train, X_test_frame,
            n_grid=n_grid, z_min=z_lo, z_max=z_hi, regularized=True
        )
    elif method_name in ("LinGauss-Hetero-Ridge",):
        cdes, zgrid = linear_gaussian_hetero_density(
            X_train_frame, z_train, X_test_frame,
            n_grid=n_grid, z_min=z_lo, z_max=z_hi, regularized=True
        )
    elif method_name.startswith("TabPFN") or method_name.startswith("RealTabPFN"):
        flavor = "RealTabPFN" if "Real" in method_name else "TabPFN"
        if flavor == "RealTabPFN" and HAS_TABPFN:
            from tabpfn.model_loading import prepend_cache_path
            real_ckpt = prepend_cache_path('tabpfn-v2.5-regressor-v2.5_real.ckpt')
            pfn_reg = TabPFNRegressor(model_path=real_ckpt, device=device,
                n_estimators=8,
                ignore_pretraining_limits=True,
                random_state=random_state,
                memory_saving_mode=False,
                inference_config={
                    "ENABLE_GPU_PREPROCESSING": True
                    # "SUBSAMPLE_SAMPLES": 50000
                }
            )
        elif HAS_TABPFN:
            pfn_reg = TabPFNRegressor.create_default_for_version(
                ModelVersion.V2_5, device=device,
                n_estimators=8,
                ignore_pretraining_limits=True,
                random_state=random_state,
                memory_saving_mode=False,
                inference_config={
                    "ENABLE_GPU_PREPROCESSING": True
                    # "SUBSAMPLE_SAMPLES": 50000
                }
            )
        else:
            raise RuntimeError("TabPFN not available")
        pfn_reg.fit(X_train_frame, z_train)
        cdes, zgrid = tabpfn_native_density(
            pfn_reg, X_test_frame,
            batch_size=tabpfn_batch_size,
            n_grid=n_grid, z_min=z_lo, z_max=z_hi
        )
    elif method_name.startswith("TabICL"):
        if not HAS_TABICL:
            raise RuntimeError("TabICL not available")
        icl_reg = TabICLRegressor(
            n_estimators=8, use_fa3="auto",
            offload_mode="auto", verbose=True,
            device=device if device != 'auto' else 'cpu',
        )
        icl_reg.fit(X_train_frame, z_train)
        cdes, zgrid = tabicl_quantile_density(
            icl_reg, X_test_frame,
            batch_size=icl_batch_size,
            n_grid=n_grid, z_min=z_lo, z_max=z_hi
        )
    elif method_name == "MDN":
        cdes, zgrid = mdn_density_tuned(
            X_train_frame, z_train, X_test_frame,
            n_grid=n_grid, z_min=z_lo, z_max=z_hi,
            random_state=random_state, log_prefix=log_label,
        )
    elif method_name == "MDN2":
        cdes, zgrid = mdn2_density(
            X_train_frame, z_train, X_test_frame,
            n_grid=n_grid, z_min=z_lo, z_max=z_hi,
            device=device, random_state=random_state,
        )
    elif method_name == "Flow-Spline":
        cdes, zgrid = normalizing_flow_density_tuned(
            X_train_frame, z_train, X_test_frame,
            n_grid=n_grid, z_min=z_lo, z_max=z_hi, device=device,
            random_state=random_state, log_prefix=log_label,
        )
    elif method_name == "FlexZBoost":
        from models.flexcode import FlexCodeEstimator
        sharpen_grid = np.linspace(0.5, 3.0, 26)
        model = FlexCodeEstimator(
            lambda **kw: XGBFlexRegressor(random_state=random_state),
            max_basis=FLEXCODE_BASIS_CAP_DEFAULT,
            name='FlexZBoost', sharpen_grid=sharpen_grid,
            random_state=random_state,
        )
        model.fit_cv(X_train_sc, z_train, n_folds=3)
        cdes, zgrid = model.predict(X_test_sc, n_grid=n_grid)
    elif method_name == "RF-Point":
        zpred = random_forest_point_prediction(X_train_frame, z_train, X_test_frame)
        cdes = None
        zgrid = None
    elif method_name == "GBM-Point":
        zpred = boosting_point_prediction_tuned(
            X_train_frame, z_train, X_test_frame,
            random_state=random_state, log_prefix=log_label,
        )
        cdes = None
        zgrid = None
    else:
        raise ValueError(f"Unknown method: {method_name}")

    # Derive point prediction from density if available
    if cdes is not None and zpred is None:
        zpred = posterior_mean_from_density(cdes, zgrid)

    elapsed = time.time() - t0
    print(f"{elapsed:.1f}s")

    return cdes, zgrid, zpred, elapsed


def _build_per_sample_metrics(cdes, z_grid, z_test, z_pred):
    if cdes is not None:
        return compute_density_metric_components(cdes, z_grid, z_test)
    if z_pred is not None:
        return compute_point_metric_components(z_test, z_pred)
    return None


def _load_cached_per_sample_metrics(rep_dir, dataset_name, method, z_test):
    per_sample = load_per_sample_metrics_file(rep_dir, dataset_name, method)
    if per_sample is not None:
        return per_sample

    zpred_file = rep_dir / f"{dataset_name}_{_key(method)}_zpred.npy"
    if not zpred_file.exists():
        return None
    per_sample = compute_point_metric_components(z_test, np.load(zpred_file))
    save_per_sample_metrics_file(rep_dir, dataset_name, method, per_sample)
    return per_sample


def main():
    parser = argparse.ArgumentParser(description="DR6 Quasar photo-z benchmark")
    parser.add_argument("--sample-sizes", default=DEFAULT_SAMPLE_SIZE_SPEC,
                        help=f"Comma-separated sizes (default: {DEFAULT_SAMPLE_SIZE_SPEC})")
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS),
                        help="Comma-separated method names")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-reps", type=int, default=5,
                        help="Number of repetitions per sample size (default: 5)")
    parser.add_argument("--batch-size-tabpfn", type=parse_batch_size, default=1024,
                        help="TabPFN density prediction batch size, or 'all' (default: 1024)")
    parser.add_argument("--batch-size-icl", type=parse_batch_size, default=1024,
                        help="TabICL density prediction batch size, or 'all' (default: 1024)")
    parser.add_argument("--output-dir", default="results/dr6")
    parser.add_argument("--weights-file", default=None,
                        help="Path to weights file (auto-detect if None)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "cache" / "partial"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading DR6 data...")
    X_train, z_train, X_test, z_test, feature_names, test_ids = \
        load_quasar_data_dr6()

    # Parse arguments
    sample_sizes, capped = _parse_sample_sizes(args.sample_sizes, len(X_train))
    methods = _parse_methods_arg(args.methods)

    if capped:
        print(f"Note: Some sample sizes were capped: {capped}")

    print(f"\nConfiguration:")
    print(f"  Methods: {len(methods)} - {', '.join(methods[:3])}...")
    print(f"  Sample sizes: {sample_sizes}")
    print(f"  Test set size: {len(z_test)}")
    print(f"  Features: {len(feature_names)}")
    print(f"  Repetitions per size: {args.n_reps}")
    print(f"  TabPFN batch size: {args.batch_size_tabpfn}")
    print(f"  TabICL batch size: {args.batch_size_icl}")

    # Load weights (with ID alignment)
    weights_file = resolve_weights_file(output_dir, args.weights_file or "auto")
    test_weights = None
    if weights_file and weights_file.exists():
        print(f"Loading weights from {weights_file}...")
        test_weights, weights_reordered = load_test_weights(weights_file, test_ids)
        reorder_msg = " (reordered to current test IDs)" if weights_reordered else ""
        print(f"  Loaded weights for {len(test_weights)} test objects{reorder_msg}")
    else:
        print("No importance weights found; weighted metrics will be skipped")

    print(f"\nRunning experiments...")
    per_dataset_rep_results = {
        f"DR6-{sample_size}": [] for sample_size in sample_sizes
    }

    for rep in range(args.n_reps):
        rep_seed = args.random_state + rep

        # Keep the first repetition aligned with the existing DR6 cache layout
        # so previously computed seed=random_state outputs remain repetition 1.
        rep_dir = cache_dir / f"rep{rep}_rs{args.random_state}"
        rep_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'#' * 72}")
        print(f"Starting repetition {rep + 1}/{args.n_reps} (seed={rep_seed})")
        print(f"{'#' * 72}")

        for sample_size in sample_sizes:
            X_train_sub, z_train_sub = _subsample_train(
                X_train, z_train, sample_size, rep_seed
            )
            dataset_name = f"DR6-{sample_size}"
            log_label = f"{dataset_name} rep {rep + 1}/{args.n_reps}"
            print(
                f"\nSample size: {sample_size} "
                f"(dataset: {dataset_name}, rep {rep + 1}/{args.n_reps}, "
                f"seed={rep_seed}, n_train={len(z_train_sub):,})"
            )

            rep_metrics = {}
            partial_file = rep_dir / f"{dataset_name}_metrics.json"
            partial_metadata = {
                'weights_loaded': test_weights is not None,
                'selected_methods': methods,
                'rep_index': rep,
                'rep_seed': rep_seed,
            }

            existing_partial = {}
            if partial_file.exists():
                try:
                    _, cached_methods = load_partial_metrics_file(partial_file)
                    existing_partial = {
                        method: cached_methods[method]
                        for method in methods
                        if method in cached_methods
                    }
                    for cached_method, cached_metrics in list(existing_partial.items()):
                        if cached_metrics.get('OOM'):
                            continue
                        per_sample = _load_cached_per_sample_metrics(
                            rep_dir, dataset_name, cached_method, z_test
                        )
                        if per_sample is not None:
                            cached_metrics = dict(cached_metrics)
                            cached_metrics[PER_SAMPLE_METRICS_KEY] = per_sample
                            existing_partial[cached_method] = cached_metrics
                    if existing_partial:
                        print(
                            f"  [resume] {len(existing_partial)} cached method(s): "
                            f"{', '.join(existing_partial)}"
                        )
                except Exception:
                    existing_partial = {}

            partial_dirty = False
            for method in methods:
                status_label = f"{log_label}: {method}"

                if method in existing_partial:
                    cached_metrics = existing_partial[method]
                    if (
                        not cached_metrics.get('OOM')
                        and not has_required_per_sample_metrics(cached_metrics)
                    ):
                        print(
                            f"  {status_label}... [stale] cached metrics lack "
                            "per-sample losses; recomputing"
                        )
                    else:
                        rep_metrics[method] = cached_metrics
                        if cached_metrics.get('OOM'):
                            print(f"  {status_label}... [cached: OOM]")
                        else:
                            print(f"  {status_label}... [cached]")
                        continue

                try:
                    cached_run = load_per_sample_metrics_pkl_file(
                        rep_dir, dataset_name, method,
                        cache_version=RUN_SIGNATURE_VERSION,
                    )
                    if cached_run is not None:
                        cdes, zgrid, zpred, elapsed = cached_run
                        print(f"  {status_label}... [cached]")
                    else:
                        cdes, zgrid, zpred, elapsed = run_method(
                            method, X_train_sub, z_train_sub, X_test,
                            feature_names, device=args.device,
                            random_state=rep_seed, log_label=log_label,
                            tabpfn_batch_size=args.batch_size_tabpfn,
                            icl_batch_size=args.batch_size_icl,
                        )
                        try:
                            save_per_sample_metrics_pkl_file(
                                rep_dir, dataset_name, method,
                                cdes, zgrid, zpred, elapsed,
                                cache_version=RUN_SIGNATURE_VERSION,
                            )
                        except Exception as cache_exc:
                            print(
                                f"    [cache] failed to save {method} pkl cache: "
                                f"{cache_exc}"
                            )

                    # Compute metrics
                    metrics = {'fit_time': elapsed}
                    if cdes is not None:
                        metrics.update(compute_all_metrics(cdes, zgrid, z_test))
                        if test_weights is not None:
                            metrics.update(compute_all_metrics_weighted(
                                cdes, zgrid, z_test, test_weights
                            ))

                    if zpred is not None:
                        point_metrics = compute_point_metrics(z_test, zpred)
                        metrics.update(point_metrics)
                        if test_weights is not None:
                            metrics.update(compute_point_metrics_weighted(
                                z_test, zpred, test_weights
                            ))
                        # Preserve existing predictions if metrics were dropped from
                        # a previous partial JSON but the array survived on disk.
                        zpred_file = rep_dir / f"{dataset_name}_{_key(method)}_zpred.npy"
                        if zpred_file.exists():
                            print(
                                f"    [preserve] {zpred_file.relative_to(output_dir)} "
                                "exists; not overwriting"
                            )
                        else:
                            np.save(zpred_file, zpred)

                    per_sample_metrics = _build_per_sample_metrics(
                        cdes, zgrid, z_test, zpred
                    )
                    if per_sample_metrics is not None:
                        save_per_sample_metrics_file(
                            rep_dir, dataset_name, method, per_sample_metrics
                        )
                        metrics[PER_SAMPLE_METRICS_KEY] = per_sample_metrics

                    rep_metrics[method] = metrics
                    partial_dirty = True
                    print(f"    ✓ {status_label} done")

                except Exception as e:
                    print(f"    ✗ {status_label} error: {e}")
                    continue

            # Save per-dataset partial metrics in the format expected by plot_partial_results.py
            if rep_metrics and (partial_dirty or not partial_file.exists()):
                save_metadata = dict(partial_metadata)
                save_metadata['requested_methods'] = methods
                save_metadata['selected_methods'] = list(rep_metrics)
                save_partial_metrics_file(partial_file, rep_metrics, metadata=save_metadata)
                print(f"  Saved {partial_file.relative_to(output_dir)}")

            per_dataset_rep_results[dataset_name].append(rep_metrics)

    all_results = {}
    for dataset_name, per_rep_results in per_dataset_rep_results.items():
        agg = aggregate_reps(per_rep_results, test_weights=test_weights)
        if agg:
            all_results[dataset_name] = agg

    if all_results:
        print_summary(
            all_results,
            se_caption=(
                f"mean over train reps; test-set bootstrap SE "
                f"(B={BOOTSTRAP_SE_REPS})"
            ),
        )

    print(f"\n✓ Experiments complete! Results in {output_dir}")


if __name__ == "__main__":
    main()
