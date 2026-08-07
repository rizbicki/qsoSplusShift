"""
Compute shapiq Shapley values for one DR6 TabPFN-2.5 fit.

This script intentionally handles a single fit, not the full benchmark grid.
By default it mirrors the benchmark preprocessing for the non-NA TabPFN-2.5
method: missing sentinel 99 -> 0, StandardScaler fitted on the full training
split, and TabPFNRegressor v2.5 with n_estimators=8. Pass
--missing-representation nan to mirror the TabPFN-2.5-NA branch instead:
missing sentinel 99 -> NaN, with NaNs preserved through fitting and SHAP.

Requires:
  pip install "tabpfn-extensions[interpretability]"

Example:
  python compute_tabpfn_shap_dr6.py --device cuda --n-explain 100 --ignore-pretraining-limits
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from data_loader_dr6 import load_quasar_data_dr6
from utils import load_test_weights, resolve_weights_file

MISSING_SENTINEL = 99.0
TABPFN25_MAX_SUPPORTED_ROWS = 50_000


def _load_tabpfn_shapiq_dependencies():
    try:
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        from tabpfn_extensions.interpretability.shapiq import get_tabpfn_explainer
    except ImportError as exc:
        raise SystemExit(
            "Missing TabPFN shapiq dependency. Install it with:\n"
            '  python -m pip install "tabpfn-extensions[interpretability]"\n'
            f"Original import error: {exc}"
        ) from exc

    return TabPFNRegressor, ModelVersion, get_tabpfn_explainer


def _load_cloudpickle():
    try:
        import cloudpickle
    except ImportError as exc:
        raise SystemExit(
            "Missing cache dependency `cloudpickle`. Install it with:\n"
            "  python -m pip install cloudpickle\n"
            f"Original import error: {exc}"
        ) from exc

    return cloudpickle


def _replace_sentinel(X, old=MISSING_SENTINEL, new=0.0):
    return np.where(np.asarray(X, dtype=np.float64) == old, new, X)


def _nan_safe_scale(X_train, X_test):
    mean = np.nanmean(X_train, axis=0)
    std = np.nanstd(X_train, axis=0)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std


def _preprocess_features(X_train, X_test, missing_representation):
    if missing_representation == "zero":
        X_train_m = _replace_sentinel(X_train, new=0.0)
        X_test_m = _replace_sentinel(X_test, new=0.0)
        scaler = StandardScaler().fit(X_train_m)
        return (
            scaler.transform(X_train_m),
            scaler.transform(X_test_m),
            "missing sentinel 99 -> 0; StandardScaler fit on full training split",
        )
    if missing_representation == "nan":
        X_train_m = _replace_sentinel(X_train, new=np.nan)
        X_test_m = _replace_sentinel(X_test, new=np.nan)
        X_train_sc, X_test_sc = _nan_safe_scale(X_train_m, X_test_m)
        return (
            X_train_sc,
            X_test_sc,
            "missing sentinel 99 -> NaN; nan-safe scaling fit on full training split",
        )
    raise ValueError(f"Unknown missing representation: {missing_representation}")

def _parse_indices(raw):
    if raw is None or not raw.strip():
        return None
    return np.array([int(tok.strip()) for tok in raw.split(",") if tok.strip()], dtype=int)


def _select_test_indices(n_test, n_explain, seed, selection, weights=None, explicit=None):
    if explicit is not None:
        if explicit.ndim != 1 or len(explicit) == 0:
            raise ValueError("--test-indices must contain at least one row index")
        if np.any(explicit < 0) or np.any(explicit >= n_test):
            raise ValueError("--test-indices contains an index outside the test set")
        return np.unique(explicit)

    n_explain = min(int(n_explain), n_test)
    if n_explain < 1:
        raise ValueError("--n-explain must be positive")

    if selection == "first":
        return np.arange(n_explain)

    rng = np.random.RandomState(seed)
    if selection == "random":
        return np.sort(rng.choice(n_test, size=n_explain, replace=False))

    if weights is None:
        raise ValueError(
            f"--selection {selection!r} requires a weights file; pass --weights-file "
            "or use --selection random"
        )
    weights = np.asarray(weights, dtype=np.float64)

    if selection == "weighted":
        return np.sort(rng.choice(n_test, size=n_explain, replace=False, p=weights / weights.sum()))
    if selection == "top-weight":
        return np.argsort(weights)[::-1][:n_explain]

    raise ValueError(f"Unknown selection mode: {selection}")


def _as_frame(X, feature_names):
    return pd.DataFrame(X, columns=feature_names)


def _extract_shap_array(shap_values):
    values = getattr(shap_values, "values", shap_values)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[:, :, 0]
    if values.ndim != 2:
        raise ValueError(f"Expected regression SHAP values with 2 dimensions, got {values.shape}")
    return values


def _check_finite_shap_values(values):
    if np.all(np.isfinite(values)):
        return
    n_bad = int(np.size(values) - np.isfinite(values).sum())
    raise ValueError(
        "SHAP returned non-finite attribution values "
        f"({n_bad} of {values.size}); this configuration is not supported."
    )

def _pickle_load_if_exists(path):
    if not path.exists():
        return None

    try:
        cloudpickle = _load_cloudpickle()
        with path.open("rb") as f:
            return cloudpickle.load(f)
    except Exception as exc:
        print(f"  WARNING: failed to load cache file {path}: {exc}")
        return None


def _pickle_save_atomic(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    cloudpickle = _load_cloudpickle()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        cloudpickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

    tmp_path.replace(path)


def _get_shapiq_cache_dir(output_dir, output_prefix, args):
    return output_dir / (
        f"{output_prefix}_DR6-{args.n_train}_rep{args.rep}_"
        f"{args.selection}_n{args.n_explain}_cache"
    )


def _get_or_create_cached_shapiq_explainer(
    *,
    reg,
    X_train_frame,
    z_train,
    cache_dir,
    get_tabpfn_explainer,
):
    explainer_cache_path = cache_dir / "explainer_index-SV_max-order-1.pkl"

    explainer = _pickle_load_if_exists(explainer_cache_path)
    if explainer is not None:
        print(f"  loaded cached shapiq explainer: {explainer_cache_path}")
        return explainer

    print("  creating shapiq explainer...")
    explainer = get_tabpfn_explainer(
        model=reg,
        data=X_train_frame.to_numpy(dtype=np.float64),
        labels=np.asarray(z_train, dtype=np.float64),
        max_order=1,
        index="SV",
    )

    _pickle_save_atomic(explainer, explainer_cache_path)
    print(f"  saved shapiq explainer cache: {explainer_cache_path}")

    return explainer


def _get_row_shapiq_cache_path(*, cache_dir, test_index, budget, random_state):
    return cache_dir / (
        f"row_{int(test_index)}_index-SV_max-order-1_"
        f"budget-{int(budget)}_seed-{int(random_state)}.pkl"
    )


def _load_or_compute_row_shapiq_value(
    *,
    explainer,
    x_i,
    test_index,
    cache_dir,
    budget,
    random_state,
    overwrite,
):
    row_cache_path = _get_row_shapiq_cache_path(
        cache_dir=cache_dir,
        test_index=test_index,
        budget=budget,
        random_state=random_state,
    )

    if not overwrite:
        cached = _pickle_load_if_exists(row_cache_path)
        if cached is not None:
            return cached

    interaction_values = explainer.explain(
        x_i.reshape(1, -1),
        budget=budget,
        random_state=random_state,
    )

    _pickle_save_atomic(interaction_values, row_cache_path)
    return interaction_values


def _predict_and_explain_with_shapiq_cache(
    *,
    reg,
    X_explain,
    X_train_frame,
    z_train,
    test_indices,
    output_dir,
    output_prefix,
    args,
    rep_seed,
    get_tabpfn_explainer,
):
    cache_dir = _get_shapiq_cache_dir(
        output_dir=output_dir,
        output_prefix=output_prefix,
        args=args,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)

    predictions_cache_path = cache_dir / "predictions.pkl"

    if not args.overwrite:
        predictions = _pickle_load_if_exists(predictions_cache_path)
    else:
        predictions = None

    if predictions is None:
        predictions = reg.predict(X_explain)
        _pickle_save_atomic(predictions, predictions_cache_path)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names, but TabPFNRegressor was fitted with feature names",
            category=UserWarning,
        )

        explainer = _get_or_create_cached_shapiq_explainer(
            reg=reg,
            X_train_frame=X_train_frame,
            z_train=z_train,
            cache_dir=cache_dir,
            get_tabpfn_explainer=get_tabpfn_explainer,
        )

        X_explain_np = X_explain.to_numpy(dtype=np.float64)
        shap_values = []

        for row_number, (test_index, x_i) in enumerate(zip(test_indices, X_explain_np), start=1):
            row_random_state = int(rep_seed) + int(test_index)

            row_cache_path = _get_row_shapiq_cache_path(
                cache_dir=cache_dir,
                test_index=test_index,
                budget=args.shapiq_budget,
                random_state=row_random_state,
            )

            if row_cache_path.exists() and not args.overwrite:
                print(
                    f"  [{row_number}/{len(test_indices)}] loading cached shapiq row "
                    f"test_index={int(test_index)}"
                )
            else:
                print(
                    f"  [{row_number}/{len(test_indices)}] computing shapiq row "
                    f"test_index={int(test_index)}"
                )

            interaction_values = _load_or_compute_row_shapiq_value(
                explainer=explainer,
                x_i=x_i,
                test_index=test_index,
                cache_dir=cache_dir,
                budget=args.shapiq_budget,
                random_state=row_random_state,
                overwrite=args.overwrite,
            )
            shap_values.append(interaction_values)

    return predictions, shap_values


def _extract_base_values(shap_values):
    base_values = getattr(shap_values, "base_values", None)
    if base_values is not None:
        return base_values

    if not isinstance(shap_values, list):
        return None

    values = []
    for interaction_values in shap_values:
        baseline = getattr(interaction_values, "baseline_value", None)
        if baseline is None:
            return None

        baseline = np.asarray(baseline, dtype=np.float64).squeeze()
        if baseline.ndim != 0:
            return None
        values.append(float(baseline))

    return np.asarray(values, dtype=np.float64)


def _save_outputs(
    out_npz,
    shap_values,
    values,
    explained_data,
    predictions,
    z_test_subset,
    test_indices,
    test_ids_subset,
    feature_names,
    metadata,
):
    base_values = _extract_base_values(shap_values)
    data = getattr(shap_values, "data", None)
    if data is None:
        data = explained_data

    arrays = {
        "shap_values": values,
        "predictions": np.asarray(predictions, dtype=np.float64),
        "z_test": np.asarray(z_test_subset, dtype=np.float64),
        "test_indices": np.asarray(test_indices, dtype=np.int64),
        "test_ids": np.asarray(test_ids_subset, dtype=str),
        "feature_names": np.asarray(feature_names, dtype=str),
        "explained_data": np.asarray(data, dtype=np.float64),
    }
    if base_values is not None:
        arrays["base_values"] = np.asarray(base_values, dtype=np.float64)

    np.savez_compressed(out_npz, **arrays)

    summary = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": np.mean(np.abs(values), axis=0),
            "mean_shap": np.mean(values, axis=0),
            "std_shap": np.std(values, axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    summary.to_csv(out_npz.with_name(out_npz.stem + "_feature_summary.csv"), index=False)

    with open(out_npz.with_suffix(".json"), "w") as f:
        json.dump(metadata, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Compute official TabPFN-extension SHAP values for one DR6 TabPFN-2.5 fit."
    )
    parser.add_argument("--n-train", type=int, default=5000,
                        help="TabPFN SUBSAMPLE_SAMPLES value for the one TabPFN-2.5 fit (default: 5000)")
    parser.add_argument("--rep", type=int, default=0,
                        help="Benchmark repetition index used to reproduce the training subsample")
    parser.add_argument("--random-state", type=int, default=42,
                        help="Base random state; training seed is random_state + rep")
    parser.add_argument("--model-random-state", type=int, default=0,
                        help="TabPFN internal random_state (default matches TabPFN default: 0)")
    parser.add_argument("--n-estimators", type=int, default=8,
                        help="TabPFN ensemble size (default matches benchmark: 8)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--n-explain", type=int, default=100,
                        help="Number of test rows to explain unless --test-indices is set")
    parser.add_argument("--selection", default="random",
                        choices=["random", "first", "weighted", "top-weight"],
                        help="How to choose test rows for SHAP")
    parser.add_argument("--test-indices", default=None,
                        help="Comma-separated explicit zero-based test row indices to explain")
    parser.add_argument("--weights-file", default="auto",
                        help="Weights file for weighted/top-weight selection; use 'none' to skip")
    parser.add_argument("--algorithm", default="permutation",
                        help=argparse.SUPPRESS)
    parser.add_argument("--missing-representation", default="zero", choices=["zero", "nan"],
                        help="Use benchmark missing-value handling: zero for TabPFN-2.5, "
                             "nan for TabPFN-2.5-NA")
    parser.add_argument("--output-dir", default="results/dr6/xai/tabpfn_shap")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save-fit-state", action="store_true",
                        help="Also save the fitted TabPFN state next to the SHAP output")
    parser.add_argument("--ignore-pretraining-limits", action="store_true",
                        help="Allow fitting on the full DR6 split above TabPFN-2.5's official 50k-row limit")
    parser.add_argument("--shapiq-budget", type=int, default=83,
                        help="Coalition-sampling budget per explained row for shapiq")
    parser.add_argument("--shapiq-n-jobs", type=int, default=1,
                        help="Reserved for future shapiq parallelism; must be 1")
    args = parser.parse_args()

    if args.n_train > TABPFN25_MAX_SUPPORTED_ROWS and not args.ignore_pretraining_limits:
        raise SystemExit(
            f"TabPFN-2.5 officially supports at most {TABPFN25_MAX_SUPPORTED_ROWS:,} "
            "training rows. Use --ignore-pretraining-limits to override."
        )
    if args.shapiq_n_jobs != 1:
        raise SystemExit("--shapiq-n-jobs is reserved for future use; rows are explained serially.")

    TabPFNRegressor, ModelVersion, get_tabpfn_explainer = _load_tabpfn_shapiq_dependencies()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_prefix = (
        "tabpfn25_na_shapiq" if args.missing_representation == "nan" else "tabpfn25_shapiq"
    )
    out_npz = output_dir / (
        f"{output_prefix}_DR6-{args.n_train}_rep{args.rep}_"
        f"{args.selection}_n{args.n_explain}.npz"
    )
    if out_npz.exists() and not args.overwrite:
        raise SystemExit(f"Output already exists: {out_npz} (use --overwrite)")

    print("Loading DR6 data...")
    X_train, z_train, X_test, z_test, feature_names, test_ids = load_quasar_data_dr6()
    if len(z_train) > TABPFN25_MAX_SUPPORTED_ROWS and not args.ignore_pretraining_limits:
        raise SystemExit(
            f"TabPFN sees the full DR6 training split ({len(z_train):,} rows), which exceeds "
            f"the official {TABPFN25_MAX_SUPPORTED_ROWS:,}-row limit. Use "
            "--ignore-pretraining-limits to match the benchmark configuration."
        )

    rep_seed = args.random_state + args.rep

    X_train_sc, X_test_sc, preprocessing = _preprocess_features(
        X_train, X_test, args.missing_representation
    )

    X_train_frame = _as_frame(X_train_sc, feature_names)
    X_test_frame = _as_frame(X_test_sc, feature_names)

    weights = None
    weights_path = None
    if args.weights_file != "none" and args.selection in {"weighted", "top-weight"}:
        weights_path = resolve_weights_file("results/dr6", args.weights_file)
        weights, _ = load_test_weights(weights_path, test_ids)

    test_indices = _select_test_indices(
        n_test=len(z_test),
        n_explain=args.n_explain,
        seed=rep_seed,
        selection=args.selection,
        weights=weights,
        explicit=_parse_indices(args.test_indices),
    )
    X_explain = X_test_frame.iloc[test_indices]

    method_label = "TabPFN-2.5-NA" if args.missing_representation == "nan" else "TabPFN-2.5"
    print(
        f"Fitting {method_label} once: full_train={len(z_train):,}, "
        f"tabpfn_subsample_samples={args.n_train:,}, "
        f"rep={args.rep}, seed={rep_seed}, n_estimators={args.n_estimators}"
    )
    t0 = time.time()
    reg = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2_5,
        device=args.device,
        n_estimators=args.n_estimators,
        random_state=args.model_random_state,
        ignore_pretraining_limits=args.ignore_pretraining_limits,
        memory_saving_mode=False,
        inference_config={
            "ENABLE_GPU_PREPROCESSING": True,
            "SUBSAMPLE_SAMPLES": args.n_train
        }
    )
    reg.fit(X_train_frame, z_train)
    fit_time = time.time() - t0
    print(f"  fit_time={fit_time:.1f}s")

    print(
        f"Computing shapiq for {len(test_indices)} test rows with "
        f"budget={args.shapiq_budget}..."
    )
    t0 = time.time()
    predictions, shap_values = _predict_and_explain_with_shapiq_cache(
        reg=reg,
        X_explain=X_explain,
        X_train_frame=X_train_frame,
        z_train=z_train,
        test_indices=test_indices,
        output_dir=output_dir,
        output_prefix=output_prefix,
        args=args,
        rep_seed=rep_seed,
        get_tabpfn_explainer=get_tabpfn_explainer,
    )
    shap_time = time.time() - t0

    values = np.stack(
        [interaction_values.get_n_order_values(1) for interaction_values in shap_values],
        axis=0,
    )
    _check_finite_shap_values(values)

    print(f"  shapiq_time={shap_time:.1f}s")

    explained_data = X_explain.to_numpy(dtype=np.float64)
    metadata = {
        "method": method_label,
        "shap_backend": "tabpfn_extensions.interpretability.shapiq.get_tabpfn_explainer",
        "shap_algorithm": "shapiq",
        "shapiq_budget": int(args.shapiq_budget),
        "shapiq_n_jobs": int(args.shapiq_n_jobs),
        "missing_representation": args.missing_representation,
        "n_train": int(args.n_train),
        "n_train_full": int(len(z_train)),
        "requested_n_train": int(args.n_train),
        "rep": int(args.rep),
        "random_state": int(args.random_state),
        "rep_seed": int(rep_seed),
        "model_random_state": int(args.model_random_state),
        "n_estimators": int(args.n_estimators),
        "device": args.device,
        "n_explain": int(len(test_indices)),
        "selection": args.selection,
        "weights_file": str(weights_path) if weights_path is not None else None,
        "preprocessing": preprocessing,
        "n_missing_train_scaled": int(np.isnan(X_train_sc).sum()),
        "n_missing_explain_scaled": int(np.isnan(explained_data).sum()),
        "fit_time_seconds": fit_time,
        "shap_time_seconds": shap_time,
    }
    _save_outputs(
        out_npz=out_npz,
        shap_values=shap_values,
        values=values,
        explained_data=explained_data,
        predictions=predictions,
        z_test_subset=z_test[test_indices],
        test_indices=test_indices,
        test_ids_subset=np.asarray(test_ids)[test_indices],
        feature_names=feature_names,
        metadata=metadata,
    )

    if args.save_fit_state:
        model_path = out_npz.with_name(out_npz.stem + "_fit_state")
        reg.save_fit_state(model_path)
        print(f"Saved fitted TabPFN state to {model_path}")

    print(f"Saved SHAP arrays to {out_npz}")
    print(f"Saved feature summary to {out_npz.with_name(out_npz.stem + '_feature_summary.csv')}")


if __name__ == "__main__":
    main()
