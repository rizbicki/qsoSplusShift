"""
I/O utilities: caching, formatting, summary printing.
"""

import json
import argparse
import re
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np


EXCLUDED_SUMMARY_METHODS = set()
PARTIAL_METRICS_CACHE_VERSION = 2
PER_SAMPLE_METRICS_KEY = '_per_sample_metrics'
BOOTSTRAP_SE_REPS = 100
BOOTSTRAP_SEED = 1729

BOOTSTRAP_MEAN_METRICS = [
    'CDE_loss', 'log_lik', 'CRPS',
    'coverage_90', 'interval_width',
    'RMSE', 'bias', 'outlier_0.15', 'outlier_0.30',
]

WEIGHTED_BOOTSTRAP_METRICS = {
    'w_CDE_loss': 'CDE_loss',
    'w_log_lik': 'log_lik',
    'w_CRPS': 'CRPS',
    'w_coverage_90': 'coverage_90',
    'w_interval_width': 'interval_width',
    'w_RMSE': 'RMSE',
    'w_bias': 'bias',
    'w_outlier_0.15': 'outlier_0.15',
    'w_outlier_0.30': 'outlier_0.30',
}

ROOT_MEAN_METRICS = {'RMSE', 'w_RMSE'}
REP_VARIATION_SE_METRICS = {'fit_time', 'pred_time'}


def _key(name):
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def parse_batch_size(raw):
    raw_l = str(raw).strip().lower()
    if raw_l == "all":
        return "all"
    value = int(raw_l.replace("_", ""))
    if value < 1:
        raise argparse.ArgumentTypeError("Batch size must be positive or 'all'")
    return value


def resolve_weights_file(output_dir, weights_file="auto"):
    """Resolve the benchmark weights file path.

    Parameters
    ----------
    output_dir : str or Path
        Benchmark output directory containing weight files.
    weights_file : str or Path
        Explicit file path, or ``"auto"`` to use the first available standard
        filename. The auto-search order prefers the historical sentinel-based
        file and then the NaN-missing variant.
    """
    if weights_file not in (None, "auto"):
        return Path(weights_file)

    output_dir = Path(output_dir)
    candidates = [
        output_dir / "test_weights.npz",
        output_dir / "test_weights_nan_missing.npz",
        output_dir / "test_weights_excl_trivial.npz",
        output_dir / "test_weights_nan_missing_excl_trivial.npz",
        output_dir / "test_weights_alpha_cv.npz",
        output_dir / "test_weights_alpha_cv_nan_missing.npz",
        output_dir / "test_weights_alpha_cv_excl_trivial.npz",
        output_dir / "test_weights_alpha_cv_nan_missing_excl_trivial.npz",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _align_array_by_test_ids(values, saved_ids, target_ids, label):
    values = np.asarray(values, dtype=np.float64)
    saved_ids = np.asarray(saved_ids, dtype=str)
    target_ids = np.asarray(target_ids, dtype=str)

    if len(values) != len(saved_ids):
        raise ValueError(
            f"{label} stores {len(values)} values but {len(saved_ids)} test IDs"
        )
    if len(np.unique(saved_ids)) != len(saved_ids):
        raise ValueError(f"{label} contains duplicate saved test IDs")
    if len(np.unique(target_ids)) != len(target_ids):
        raise ValueError("Current test split contains duplicate test IDs")

    saved_index = {obj_id: i for i, obj_id in enumerate(saved_ids)}
    target_id_set = set(target_ids.tolist())
    missing = [obj_id for obj_id in target_ids if obj_id not in saved_index]
    extras = [obj_id for obj_id in saved_ids if obj_id not in target_id_set]
    if missing or extras:
        raise ValueError(
            f"{label} test IDs do not match the current test split "
            f"(missing={len(missing)}, extra={len(extras)})"
        )

    aligned = values[[saved_index[obj_id] for obj_id in target_ids]]
    return aligned, not np.array_equal(saved_ids, target_ids)


def load_test_weights(weights_file, test_ids):
    """Load and align normalized test-set importance weights."""
    with np.load(weights_file, allow_pickle=True) as wdata:
        if 'weights_norm' in wdata:
            weights = np.asarray(wdata['weights_norm'], dtype=np.float64)
        elif 'weights' in wdata:
            weights = np.asarray(wdata['weights'], dtype=np.float64)
        else:
            raise ValueError(
                f"Weights file {weights_file} must contain `weights_norm` or `weights`"
            )
        saved_ids = (
            np.asarray(wdata['test_ids'], dtype=str)
            if 'test_ids' in wdata else None
        )

    if saved_ids is None:
        if len(weights) != len(test_ids):
            raise ValueError(
                f"Weight length {len(weights)} != test set {len(test_ids)}"
            )
        reordered = False
    else:
        weights, reordered = _align_array_by_test_ids(
            weights, saved_ids, test_ids, str(weights_file)
        )

    if not np.all(np.isfinite(weights)):
        raise ValueError(f"Weights file {weights_file} contains non-finite values")
    if np.any(weights < 0):
        raise ValueError(f"Weights file {weights_file} contains negative weights")
    weight_sum = float(weights.sum())
    if weight_sum <= 0:
        raise ValueError(f"Weights file {weights_file} sums to zero")

    return weights / weight_sum, reordered


def save_cache(cache_file, cdes, zgrids, X_te, z_te, n_total):
    """Save per-dataset run data to a .npz cache file."""
    arrays = {
        'methods': np.array(list(cdes.keys())),
        'X_te': X_te,
        'z_te': z_te,
        'n_total': np.array(n_total),
    }
    for m in cdes:
        arrays[f'cde_{m}'] = cdes[m]
        arrays[f'zgrid_{m}'] = zgrids[m]
    np.savez(cache_file, **arrays)


def load_cache(cache_file):
    """Load per-dataset run data from a .npz cache file."""
    data = np.load(cache_file, allow_pickle=True)
    methods = data['methods'].tolist()
    cdes   = {m: data[f'cde_{m}']   for m in methods}
    zgrids = {m: data[f'zgrid_{m}'] for m in methods}
    X_te   = data['X_te']
    z_te   = data['z_te']
    n_total = int(data['n_total'])
    return cdes, zgrids, X_te, z_te, n_total


def per_sample_metrics_path(rep_dir, dataset_name, method):
    return Path(rep_dir) / f"{dataset_name}_{_key(method)}_per_sample_metrics.npz"


def per_sample_metrics_path_pkl(rep_dir, dataset_name, method):
    return Path(rep_dir) / f"{dataset_name}_{_key(method)}_per_sample_metrics.pkl"


def load_per_sample_metrics_pkl_file(rep_dir, dataset_name, method, cache_version=None):
    """Load cached run outputs from the per-sample .pkl sidecar if present."""
    path = per_sample_metrics_path_pkl(rep_dir, dataset_name, method)
    if not path.exists():
        return None

    try:
        with path.open('rb') as f:
            cached = pickle.load(f)
    except Exception:
        return None

    if isinstance(cached, dict):
        if cache_version is not None and cached.get('run_signature_version') != cache_version:
            return None
        try:
            return (
                cached['cdes'],
                cached['zgrid'],
                cached['zpred'],
                float(cached['elapsed']),
            )
        except KeyError:
            return None

    return None


def save_per_sample_metrics_pkl_file(
    rep_dir, dataset_name, method, cdes, zgrid, zpred, elapsed, cache_version=None
):
    """Save cached run outputs to the per-sample .pkl sidecar."""
    path = per_sample_metrics_path_pkl(rep_dir, dataset_name, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'cdes': cdes,
        'zgrid': zgrid,
        'zpred': zpred,
        'elapsed': float(elapsed),
    }
    if cache_version is not None:
        payload['run_signature_version'] = cache_version
    with path.open('wb') as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def save_per_sample_metrics_file(rep_dir, dataset_name, method, per_sample_metrics):
    """Save per-test-object metric components for one method/repetition."""
    path = per_sample_metrics_path(rep_dir, dataset_name, method)
    arrays = {
        key: np.asarray(value, dtype=np.float64)
        for key, value in per_sample_metrics.items()
        if value is not None
    }
    np.savez_compressed(path, **arrays)
    return path


def load_per_sample_metrics_file(rep_dir, dataset_name, method):
    """Load per-test-object metric components if the sidecar cache exists."""
    path = per_sample_metrics_path(rep_dir, dataset_name, method)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key], dtype=np.float64) for key in data.files}


def has_required_per_sample_metrics(method_metrics):
    """Return whether cached metrics have all components needed for bootstrap."""
    if method_metrics.get('OOM'):
        return True
    components = method_metrics.get(PER_SAMPLE_METRICS_KEY)
    if not isinstance(components, dict):
        return False

    for metric in BOOTSTRAP_MEAN_METRICS:
        if method_metrics.get(metric) is not None and metric not in components:
            return False
    for weighted_metric, component_key in WEIGHTED_BOOTSTRAP_METRICS.items():
        if (
            method_metrics.get(weighted_metric) is not None
            and component_key not in components
        ):
            return False
    return True


def unpack_partial_metrics_payload(payload):
    """Return (metadata, method_metrics) from a partial-metrics JSON payload."""
    if isinstance(payload, dict) and isinstance(payload.get('methods'), dict):
        metadata = payload.get('_metadata') or {}
        return metadata, payload['methods']
    if not isinstance(payload, dict):
        raise ValueError("partial-metrics payload must be a JSON object")
    return {}, payload


def load_partial_metrics_file(partial_metrics_file):
    """Load a partial-metrics JSON file, handling legacy and wrapped payloads."""
    with open(partial_metrics_file) as f:
        payload = json.load(f)
    return unpack_partial_metrics_payload(payload)


def _json_safe_metrics(method_metrics):
    """Drop transient arrays and convert NumPy scalars before JSON writing."""
    out = {}
    for key, value in method_metrics.items():
        if key.startswith('_'):
            continue
        if isinstance(value, np.generic):
            out[key] = value.item()
        elif isinstance(value, np.ndarray):
            out[key] = value.tolist()
        else:
            out[key] = value
    return out


def save_partial_metrics_file(partial_metrics_file, method_metrics, metadata=None):
    """Write a partial-metrics JSON file with explicit cache metadata."""
    meta = dict(metadata or {})
    meta.setdefault('cache_format_version', PARTIAL_METRICS_CACHE_VERSION)
    payload = {
        '_metadata': meta,
        'methods': {
            method: _json_safe_metrics(metrics)
            for method, metrics in method_metrics.items()
        },
    }
    with open(partial_metrics_file, 'w') as f:
        json.dump(payload, f, indent=2)


MEAN_METRICS = ['CDE_loss', 'log_lik', 'CRPS', 'PIT_KS',
                'coverage_90', 'interval_width', 'fit_time', 'pred_time']

POINT_METRICS = ['RMSE', 'bias', 'NMAD', 'outlier_0.15', 'outlier_0.30']

WEIGHTED_METRICS = [
    'w_CDE_loss', 'w_log_lik', 'w_CRPS',
    'w_coverage_90', 'w_interval_width',
    'w_RMSE', 'w_bias', 'w_outlier_0.15', 'w_outlier_0.30',
]

ALL_METRICS = MEAN_METRICS + POINT_METRICS + WEIGHTED_METRICS


@lru_cache(maxsize=None)
def _fixed_bootstrap_indices(n_test, n_boot=BOOTSTRAP_SE_REPS,
                             seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_test, size=(n_boot, n_test))


def _normalize_aggregate_weights(weights, n_test):
    if weights is None:
        return None
    w = np.asarray(weights, dtype=np.float64)
    if len(w) != n_test:
        raise ValueError(f"weights length {len(w)} != n_test {n_test}")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights contain non-finite values")
    if np.any(w < 0):
        raise ValueError("weights must be non-negative")
    w_sum = float(w.sum())
    if w_sum <= 0:
        raise ValueError("weights must have positive sum")
    return w / w_sum


def _weighted_average(values, weights):
    values = np.asarray(values, dtype=np.float64)
    if weights is None:
        return float(np.mean(values))
    denom = float(np.sum(weights))
    if denom <= 0:
        return None
    return float(np.dot(weights, values) / denom)


def _bootstrap_mean_and_se(values, weights=None,
                           n_boot=BOOTSTRAP_SE_REPS,
                           seed=BOOTSTRAP_SEED):
    values = np.asarray(values, dtype=np.float64)
    n_test = len(values)
    w = _normalize_aggregate_weights(weights, n_test)
    estimate = _weighted_average(values, w)

    boot_idx = _fixed_bootstrap_indices(n_test, n_boot, seed)
    boot_values = values[boot_idx]
    if w is None:
        boot_estimates = np.mean(boot_values, axis=1)
    else:
        boot_weights = w[boot_idx]
        denom = boot_weights.sum(axis=1)
        valid = denom > 0
        boot_estimates = np.full(n_boot, np.nan, dtype=np.float64)
        boot_estimates[valid] = (
            boot_weights[valid] * boot_values[valid]
        ).sum(axis=1) / denom[valid]

    boot_estimates = boot_estimates[np.isfinite(boot_estimates)]
    if len(boot_estimates) > 1:
        se = float(np.std(boot_estimates, ddof=1))
    else:
        se = None
    return estimate, se, boot_estimates


def _apply_metric_transform(metric, value):
    if value is None:
        return None
    if metric in ROOT_MEAN_METRICS:
        return float(np.sqrt(max(value, 0.0)))
    return float(value)


def _aggregate_component_metric(rep_components, component_key, output_key,
                                weights=None, n_boot=BOOTSTRAP_SE_REPS,
                                seed=BOOTSTRAP_SEED):
    arrays = [
        np.asarray(components[component_key], dtype=np.float64)
        for components in rep_components
        if component_key in components
    ]
    if not arrays:
        return None, None, 0
    lengths = {len(arr) for arr in arrays}
    if len(lengths) != 1:
        raise ValueError(
            f"Per-sample metric {component_key} has inconsistent lengths: {lengths}"
        )

    loss_bar = np.mean(np.vstack(arrays), axis=0)
    raw_estimate, _, boot_raw = _bootstrap_mean_and_se(
        loss_bar, weights=weights, n_boot=n_boot, seed=seed
    )
    estimate = _apply_metric_transform(output_key, raw_estimate)
    if len(boot_raw) > 1:
        boot_transformed = np.array([
            _apply_metric_transform(output_key, value)
            for value in boot_raw
        ], dtype=np.float64)
        se = float(np.std(boot_transformed, ddof=1))
    else:
        se = None
    return estimate, se, len(arrays)


def _scalar_mean_and_no_bootstrap_se(values, loss_based=False):
    arr = np.array(values, dtype=np.float64)
    if len(arr) == 0:
        return None, None
    mean = float(np.mean(arr))
    if loss_based:
        return mean, None
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else None
    return mean, se


def aggregate_reps(per_rep_results, test_weights=None,
                   bootstrap_B=BOOTSTRAP_SE_REPS,
                   bootstrap_seed=BOOTSTRAP_SEED):
    """Aggregate metrics across train repetitions.

    For expectation-based metrics with saved per-test-object components, this
    first averages the components across training repetitions and then estimates
    SE by bootstrapping test-set observations with fixed bootstrap indices.
    """
    n_total_reps = len(per_rep_results)
    methods = sorted(
        m for m in set(m for rep in per_rep_results for m in rep)
        if m not in EXCLUDED_SUMMARY_METHODS
    )
    agg = {}
    for m in methods:
        oom_reps = sum(1 for rep in per_rep_results if rep.get(m, {}).get('OOM'))
        ok_reps  = [rep for rep in per_rep_results
                    if m in rep and not rep[m].get('OOM')]

        # Only mark the whole method OOM if no rep succeeded
        if oom_reps > 0 and not ok_reps:
            agg[m] = {'OOM': True}
            continue

        if oom_reps > 0:
            print(f"  [warn] {m}: {oom_reps} rep(s) had OOM; "
                  f"averaging {len(ok_reps)} successful rep(s)")

        n_ok = len(ok_reps)
        if n_ok < n_total_reps:
            print(f"  [warn] {m}: only {n_ok}/{n_total_reps} reps have results")

        vals = {k: [] for k in ALL_METRICS}
        n_basis_vals = []
        for rep in ok_reps:
            for k in ALL_METRICS:
                if k in rep[m] and rep[m][k] is not None:
                    vals[k].append(rep[m][k])
            if rep[m].get('n_basis') is not None:
                n_basis_vals.append(rep[m]['n_basis'])

        agg_m = {}
        rep_components = [
            rep[m][PER_SAMPLE_METRICS_KEY]
            for rep in ok_reps
            if isinstance(rep[m].get(PER_SAMPLE_METRICS_KEY), dict)
        ]
        component_counts = {}

        for k in ALL_METRICS:
            if k in BOOTSTRAP_MEAN_METRICS and rep_components:
                value, se, n_component_reps = _aggregate_component_metric(
                    rep_components, k, k, weights=None,
                    n_boot=bootstrap_B, seed=bootstrap_seed,
                )
                component_counts[k] = n_component_reps
                if value is not None:
                    agg_m[k] = value
                    agg_m[f'{k}_se'] = se
                    continue
            elif k in WEIGHTED_BOOTSTRAP_METRICS and rep_components and test_weights is not None:
                component_key = WEIGHTED_BOOTSTRAP_METRICS[k]
                value, se, n_component_reps = _aggregate_component_metric(
                    rep_components, component_key, k, weights=test_weights,
                    n_boot=bootstrap_B, seed=bootstrap_seed,
                )
                component_counts[k] = n_component_reps
                if value is not None:
                    agg_m[k] = value
                    agg_m[f'{k}_se'] = se
                    continue

            loss_based = k not in REP_VARIATION_SE_METRICS
            agg_m[k], agg_m[f'{k}_se'] = _scalar_mean_and_no_bootstrap_se(
                vals[k], loss_based=loss_based
            )

        for metric, n_component_reps in component_counts.items():
            if 0 < n_component_reps < n_ok:
                print(
                    f"  [warn] {m}: {metric} bootstrap used "
                    f"{n_component_reps}/{n_ok} rep(s) with per-sample losses"
                )
        agg_m['n_basis'] = (float(np.mean(n_basis_vals))
                            if n_basis_vals else None)
        agg_m['n_reps_ok'] = n_ok
        agg_m['bootstrap_B'] = bootstrap_B
        agg[m] = agg_m
    return agg


def fmt_metric(val, se, fmt='.4f'):
    """Format metric value with standard error in parentheses."""
    if val is None:
        return '-'
    if se is None:
        return f"{val:{fmt}}"
    return f"{val:{fmt}} ({se:{fmt}})"


def print_summary(all_results, se_caption='mean +/- SE'):
    methods = sorted(
        m for m in set(m for ds in all_results.values() for m in ds.keys())
        if m not in EXCLUDED_SUMMARY_METHODS
    )
    datasets = list(all_results.keys())

    W = 24
    C = 18

    print(f"\n{'='*160}")
    print(f"FULL RESULTS TABLE  ({se_caption})")
    print(f"{'='*160}")

    for ds, res in all_results.items():
        print(f"\n--- {ds} ---")
        header = (f"{'Method':<{W}} {'CDE loss':<{C}} {'Log-lik':<{C}} "
                  f"{'CRPS':<{C}} {'PIT KS':<14} {'90% Cov':<{C}} "
                  f"{'Width':<{C}} {'RMSE':<12} {'NMAD':<12} "
                  f"{'Bias':<12} {'η₀.₁₅':<10} {'η₀.₃₀':<10} "
                  f"{'Basis':>5} {'Runtime':>9}")
        print(header)
        print("-" * len(header))
        for m in methods:
            if m not in res:
                continue
            r = res[m]
            if r.get('OOM'):
                print(f"{m:<{W}} [OOM]")
                continue
            basis = str(r['n_basis']) if r.get('n_basis') else '-'

            def _f(key, fmt_s='.4f'):
                v = r.get(key)
                s = r.get(f'{key}_se')
                return fmt_metric(v, s, fmt_s)

            print(
                f"{m:<{W}} "
                f"{_f('CDE_loss', '.4f'):<{C}} "
                f"{_f('log_lik', '.3f'):<{C}} "
                f"{_f('CRPS', '.4f'):<{C}} "
                f"{_f('PIT_KS', '.3f'):<14} "
                f"{_f('coverage_90', '.3f'):<{C}} "
                f"{_f('interval_width', '.3f'):<{C}} "
                f"{_f('RMSE', '.4f'):<12} "
                f"{_f('NMAD', '.4f'):<12} "
                f"{_f('bias', '.4f'):<12} "
                f"{_f('outlier_0.15', '.4f'):<10} "
                f"{_f('outlier_0.30', '.4f'):<10} "
                f"{basis:>5} {r.get('fit_time', 0):>8.1f}s"
            )

    # Rankings
    metrics_dirs = {'CDE_loss': 'lower', 'log_lik': 'higher',
                    'CRPS': 'lower', 'PIT_KS': 'lower'}

    all_ranks = {m: [] for m in methods}
    for metric, direction in metrics_dirs.items():
        for ds in datasets:
            vals, avail = [], []
            for m in methods:
                if m in all_results[ds] and not all_results[ds][m].get('OOM'):
                    v = all_results[ds][m].get(metric)
                    if v is not None:
                        vals.append(v)
                        avail.append(m)
            if not vals:
                continue
            vals = np.array(vals)
            ranks = (np.argsort(np.argsort(vals)) + 1 if direction == 'lower'
                     else np.argsort(np.argsort(-vals)) + 1)
            for m, r in zip(avail, ranks):
                all_ranks[m].append(r)

    print(f"\n{'='*50}")
    print("OVERALL AVERAGE RANKINGS")
    print(f"{'='*50}")
    sorted_m = sorted(all_ranks,
                      key=lambda m: np.mean(all_ranks[m]) if all_ranks[m] else 99)
    for m in sorted_m:
        if all_ranks[m]:
            print(f"  {m:<22} avg rank = {np.mean(all_ranks[m]):.2f}")
