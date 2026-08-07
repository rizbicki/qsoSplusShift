"""
Compute standard SHAP values for one DR6 TabICL fit.

This script mirrors the benchmark's TabICL-Quantiles setup rather than the
TabPFN-2.5 cap: by default it uses the full DR6 training split, TabICL's
benchmark ensemble size, and held-out DR6 test rows only.

Requires:
  pip install "tabicl[shap]"

Example:
  python compute_tabicl_shap_dr6.py --device cuda --n-explain 100
  python plot_tabpfn_shap_summary.py results/dr6/xai/tabicl_shap/tabicl_quantiles_shap_DR6-full_rep0_random_n100.npz
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import pandas as pd

from compute_tabpfn_shap_dr6 import (
    _as_frame,
    _check_finite_shap_values,
    _extract_shap_array,
    _parse_indices,
    _preprocess_features,
    _select_test_indices
)
from data_loader_dr6 import load_quasar_data_dr6
from utils import load_test_weights, resolve_weights_file


def _resolve_n_train(raw: str, full_n: int) -> tuple[int, str]:
    label = str(raw).strip().lower()
    if label == "full":
        return full_n, "full"

    try:
        n_train = int(label.replace("_", ""))
    except ValueError as exc:
        raise SystemExit("--n-train must be a positive integer or 'full'") from exc

    if n_train < 1:
        raise SystemExit("--n-train must be positive")
    if n_train > full_n:
        raise SystemExit(
            f"--n-train={n_train:,} exceeds the available DR6 training split "
            f"({full_n:,}); use --n-train full for the maximum benchmark size."
        )
    return n_train, str(n_train)


def _load_split_ids(data_dir: Path = Path("data/dr6")) -> tuple[np.ndarray, np.ndarray]:
    train_ids = pd.read_csv(data_dir / "spec_train.csv", usecols=["id"])["id"]
    test_ids = pd.read_csv(data_dir / "spec_test.csv", usecols=["id"])["id"]
    return train_ids.astype(str).to_numpy(), test_ids.astype(str).to_numpy()


def _assert_disjoint_train_test_ids(loader_test_ids: np.ndarray) -> int:
    train_ids, file_test_ids = _load_split_ids()
    loader_test_ids = np.asarray(loader_test_ids, dtype=str)

    if not np.array_equal(file_test_ids, loader_test_ids):
        raise ValueError("Loaded test IDs do not match data/dr6/spec_test.csv")

    overlap = np.intersect1d(train_ids, loader_test_ids)
    if len(overlap):
        preview = ", ".join(overlap[:5])
        raise ValueError(
            "DR6 train/test split is not disjoint; refusing to explain training rows "
            f"as test rows. Overlap count={len(overlap)}, examples={preview}"
        )
    return 0


def _model_inputs(X_train_sc, X_test_sc, feature_names, missing_representation):
    if missing_representation == "nan":
        return _as_frame(X_train_sc, feature_names), _as_frame(X_test_sc, feature_names)
    return X_train_sc, X_test_sc

def _subsample_train(X_train, z_train, target_n, seed):
    if target_n >= len(X_train):
        return X_train, z_train
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X_train), size=target_n, replace=False)
    return X_train[idx], z_train[idx]

def _slice_rows(X, indices):
    if hasattr(X, "iloc"):
        return X.iloc[indices]
    return X[indices]


def _sample_background(X, max_background: int, seed: int):
    n_rows = len(X)
    if max_background < 1 or max_background >= n_rows:
        return X
    rng = np.random.RandomState(seed)
    indices = np.sort(rng.choice(n_rows, size=max_background, replace=False))
    return _slice_rows(X, indices)


def _compute_shap_values(
    reg,
    X_train_model,
    X_explain,
    feature_names: list[str],
    algorithm: str,
    background_size: int,
    seed: int,
):
    try:
        from tabicl.shap import get_shap_values

        shap_values = get_shap_values(
            estimator=reg,
            X_test=X_explain,
            attribute_names=feature_names,
        )
        return shap_values, "tabicl.shap.get_shap_values", None
    except ImportError:
        import shap

        background = _sample_background(X_train_model, background_size, seed)
        explainer = shap.Explainer(
            reg.predict,
            background,
            algorithm=algorithm,
            feature_names=feature_names,
            seed=seed,
        )
        shap_values = explainer(X_explain)
        return shap_values, "shap.Explainer fallback", len(background)


def _save_outputs(
    out_npz: Path,
    shap_values,
    values: np.ndarray,
    explained_data: np.ndarray,
    predictions: np.ndarray,
    z_test_subset: np.ndarray,
    test_indices: np.ndarray,
    test_ids_subset: np.ndarray,
    feature_names: list[str],
    metadata: dict,
) -> None:
    base_values = getattr(shap_values, "base_values", None)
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute TabICL SHAP values for one DR6 benchmark-sized fit."
    )
    parser.add_argument(
        "--n-train",
        default="full",
        help="Training subset size, or 'full' for the maximum DR6 benchmark size (default: full)",
    )
    parser.add_argument("--rep", type=int, default=0)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=8,
        help="TabICL ensemble size (default mirrors run_experiment_dr6.py: 8)",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--n-explain",
        type=int,
        default=100,
        help="Number of held-out test rows to explain; default matches compute_tabpfn_shap_dr6.py",
    )
    parser.add_argument(
        "--selection",
        default="random",
        choices=["random", "first", "weighted", "top-weight"],
        help="How to choose held-out test rows for SHAP",
    )
    parser.add_argument(
        "--test-indices",
        default=None,
        help="Comma-separated explicit zero-based held-out test row indices to explain",
    )
    parser.add_argument(
        "--weights-file",
        default="auto",
        help="Weights file for weighted/top-weight selection; use 'none' to skip",
    )
    parser.add_argument(
        "--algorithm",
        default="permutation",
        help="SHAP algorithm for the shap.Explainer fallback when tabicl.shap is unavailable",
    )
    parser.add_argument(
        "--background-size",
        type=int,
        default=100,
        help="Training rows used as fallback SHAP background when tabicl.shap is unavailable",
    )
    parser.add_argument(
        "--missing-representation",
        default="zero",
        choices=["zero", "nan"],
        help="Use benchmark missing-value handling: zero for TabICL-Quantiles, "
        "nan for TabICL-Quantiles-NA",
    )
    parser.add_argument("--output-dir", default="results/dr6/xai/tabicl_shap")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.background_size < 1:
        raise SystemExit("--background-size must be at least 1")

    try:
        from tabicl import TabICLRegressor
    except ImportError as exc:
        raise SystemExit(
            "Missing TabICL dependency. Install it with:\n"
            '  python -m pip install "tabicl[shap]"\n'
            f"Original import error: {exc}"
        ) from exc

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading DR6 data...")
    X_train, z_train, X_test, z_test, feature_names, test_ids = load_quasar_data_dr6()
    _assert_disjoint_train_test_ids(test_ids)

    requested_n_train, n_train_label = _resolve_n_train(args.n_train, len(z_train))
    rep_seed = args.random_state + args.rep
    X_train_sub, z_train_sub = _subsample_train(
        X_train, z_train, requested_n_train, rep_seed
    )

    output_prefix = (
        "tabicl_quantiles_na_shap"
        if args.missing_representation == "nan"
        else "tabicl_quantiles_shap"
    )
    out_npz = output_dir / (
        f"{output_prefix}_DR6-{n_train_label}_rep{args.rep}_"
        f"{args.selection}_n{args.n_explain}.npz"
    )
    if out_npz.exists() and not args.overwrite:
        raise SystemExit(f"Output already exists: {out_npz} (use --overwrite)")

    X_train_sc, X_test_sc, preprocessing = _preprocess_features(
        X_train_sub, X_test, args.missing_representation
    )
    X_train_model, X_test_model = _model_inputs(
        X_train_sc, X_test_sc, feature_names, args.missing_representation
    )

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
    X_explain = _slice_rows(X_test_model, test_indices)

    method_label = (
        "TabICL-Quantiles-NA"
        if args.missing_representation == "nan"
        else "TabICL-Quantiles"
    )
    device = args.device if args.device != "auto" else "cpu"
    print(
        f"Fitting {method_label} once: n_train={len(z_train_sub):,}, "
        f"rep={args.rep}, seed={rep_seed}, n_estimators={args.n_estimators}, "
        f"device={device}"
    )
    t0 = time.time()
    reg = TabICLRegressor(n_estimators=args.n_estimators, device=device)
    reg.fit(X_train_model, z_train_sub)
    fit_time = time.time() - t0
    print(f"  fit_time={fit_time:.1f}s")

    print(f"Computing SHAP for {len(test_indices)} held-out test rows...")
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names.*",
            category=UserWarning,
        )
        shap_values, shap_backend, effective_background_size = _compute_shap_values(
            reg=reg,
            X_train_model=X_train_model,
            X_explain=X_explain,
            feature_names=feature_names,
            algorithm=args.algorithm,
            background_size=args.background_size,
            seed=rep_seed,
        )
    shap_time = time.time() - t0
    values = _extract_shap_array(shap_values)
    _check_finite_shap_values(values)
    predictions = reg.predict(X_explain)
    print(f"  shap_time={shap_time:.1f}s")

    explained_data = (
        X_explain.to_numpy(dtype=np.float64)
        if hasattr(X_explain, "to_numpy")
        else np.asarray(X_explain, dtype=np.float64)
    )
    metadata = {
        "method": method_label,
        "shap_backend": shap_backend,
        "shap_algorithm": args.algorithm,
        "shap_background_size": effective_background_size,
        "shap_target": "TabICLRegressor.predict",
        "missing_representation": args.missing_representation,
        "n_train": int(len(z_train_sub)),
        "requested_n_train": args.n_train,
        "rep": int(args.rep),
        "random_state": int(args.random_state),
        "rep_seed": int(rep_seed),
        "n_estimators": int(args.n_estimators),
        "device": device,
        "n_explain": int(len(test_indices)),
        "selection": args.selection,
        "weights_file": str(weights_path) if weights_path is not None else None,
        "train_test_overlap_count": 0,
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

    print(f"Saved SHAP arrays to {out_npz}")
    print(f"Saved feature summary to {out_npz.with_name(out_npz.stem + '_feature_summary.csv')}")


if __name__ == "__main__":
    main()
