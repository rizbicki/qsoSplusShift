"""
Compute importance weights for DR6 covariate shift correction.

Uses TabICL to estimate P(labeled | x) by training a classifier on:
  - labeled class (1): spectroscopic training sample
  - unlabeled class (0): photometric sample, same size as spectroscopic training

Then computes weights for each test quasar:
  beta_i = P(unlabeled | x_i) / P(labeled | x_i)

Optionally recalibrates the odds by beta_i ** alpha, choosing alpha by
cross-validated Brier score on the spectroscopic-vs-photometric classifier or
by the largest alpha that satisfies a target effective sample size fraction.

Weights are saved to results/dr6/test_weights.npz with keys:
  - test_ids: IDs of test quasars (same order as data_loader_dr6)
  - weights: raw beta values (not normalized)
  - weights_norm: beta values normalized to sum to 1

USAGE:
  python compute_weights_dr6.py
  python compute_weights_dr6.py --device auto
  python compute_weights_dr6.py --device cuda
  python compute_weights_dr6.py --tune-alpha-cv --alpha-cv-sample-size 20000
  python compute_weights_dr6.py --ess-target-frac 0.3 --device cuda
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier

from data_loader_dr6 import (
    load_quasar_data_dr6,
    load_photometric_sample_dr6,
    replace_missing_sentinel_with_nan,
)

warnings.filterwarnings('ignore')


def _resolve_device(requested):
    if requested in {"cpu", "cuda"}:
        return requested
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _as_feature_frame(X, feature_names):
    return pd.DataFrame(X, columns=feature_names)


_TRIVIAL_DISCRIMINATOR_FEATURES = {'FW1', 'FW2', 'W1', 'W2', 'FUVmag', 'NUVmag'}
_DEFAULT_ALPHA_GRID = "0.0:2.0:0.05"
_PROBABILITY_CLIP = 0.01


def _parse_alpha_grid(raw):
    """Parse comma-separated values or start:stop:step into sorted alphas."""
    raw = str(raw).strip()
    if not raw:
        raise ValueError("alpha grid must not be empty")

    if ":" in raw and "," not in raw:
        parts = [float(p) for p in raw.split(":")]
        if len(parts) not in {2, 3}:
            raise ValueError(
                "alpha grid range must be start:stop or start:stop:step"
            )
        start, stop = parts[:2]
        if len(parts) == 2:
            grid = np.linspace(start, stop, 41)
        else:
            step = parts[2]
            if step <= 0:
                raise ValueError("alpha grid step must be positive")
            if stop < start:
                raise ValueError("alpha grid stop must be >= start")
            n_steps = int(np.floor((stop - start) / step + 1e-12))
            grid = start + step * np.arange(n_steps + 1)
            if grid[-1] < stop - 1e-10:
                grid = np.append(grid, stop)
    else:
        grid = np.array(
            [float(v.strip()) for v in raw.split(",") if v.strip()],
            dtype=np.float64,
        )

    if grid.size == 0:
        raise ValueError("alpha grid must contain at least one value")
    if np.any(~np.isfinite(grid)):
        raise ValueError("alpha grid contains non-finite values")
    if np.any(grid < 0):
        raise ValueError("alpha grid values must be non-negative")
    return np.unique(np.round(grid.astype(np.float64), 12))


def _alpha_slug(alpha):
    return f"{alpha:.6g}".replace("-", "m").replace(".", "p")


def _target_slug(value):
    return f"{value:.6g}".replace("-", "m").replace(".", "p")


def _recalibrated_p_labeled(p_labeled, alpha):
    """Apply beta^alpha odds scaling and return implied P(labeled | x)."""
    p_labeled = np.clip(
        np.asarray(p_labeled, dtype=np.float64),
        _PROBABILITY_CLIP,
        1.0 - _PROBABILITY_CLIP,
    )
    log_beta = np.log1p(-p_labeled) - np.log(p_labeled)
    scaled_log_beta = np.clip(alpha * log_beta, -700.0, 700.0)
    return 1.0 / (1.0 + np.exp(scaled_log_beta))


def _weights_from_p_labeled(p_labeled, alpha):
    p_alpha = _recalibrated_p_labeled(p_labeled, alpha)
    return (1.0 - p_alpha) / p_alpha


def _effective_sample_size(weights):
    weights = np.asarray(weights, dtype=np.float64)
    denom = float(np.sum(weights ** 2))
    if denom <= 0:
        return 0.0
    return float((weights.sum() ** 2) / denom)


def _ess_at_alpha(p_labeled_raw, alpha):
    """Return raw ESS and ESS fraction for beta ** alpha weights."""
    weights = _weights_from_p_labeled(p_labeled_raw, alpha)
    ess = _effective_sample_size(weights)
    return ess, ess / len(weights)


def tune_alpha_to_ess_target(p_labeled_raw, target_fraction, max_alpha=1.0):
    """Choose the largest alpha under max_alpha with ESS/n >= target_fraction."""
    if not np.isfinite(target_fraction) or not (0.0 < target_fraction <= 1.0):
        raise ValueError("--ess-target-frac must be in (0, 1]")
    if not np.isfinite(max_alpha) or max_alpha < 0:
        raise ValueError("max_alpha must be non-negative")

    p_labeled_raw = np.asarray(p_labeled_raw, dtype=np.float64)
    if p_labeled_raw.ndim != 1 or len(p_labeled_raw) == 0:
        raise ValueError("p_labeled_raw must be a non-empty one-dimensional array")

    ess_zero, frac_zero = _ess_at_alpha(p_labeled_raw, 0.0)
    ess_max, frac_max = _ess_at_alpha(p_labeled_raw, max_alpha)
    binding = frac_max < target_fraction

    if max_alpha == 0 or not binding:
        selected_alpha = float(max_alpha)
    else:
        lo, hi = 0.0, float(max_alpha)
        # ESS(beta ** alpha) is non-increasing for alpha >= 0, so bisection
        # finds the strongest correction that stays within the variance budget.
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            _, frac_mid = _ess_at_alpha(p_labeled_raw, mid)
            if frac_mid >= target_fraction:
                lo = mid
            else:
                hi = mid
        selected_alpha = lo

    ess_selected, frac_selected = _ess_at_alpha(p_labeled_raw, selected_alpha)
    diagnostic_alphas = np.unique(np.array([
        0.0,
        0.25 * max_alpha,
        0.5 * max_alpha,
        0.75 * max_alpha,
        max_alpha,
        selected_alpha,
        1.0,
    ], dtype=np.float64))
    diagnostic_ess = np.array([
        _ess_at_alpha(p_labeled_raw, alpha)[0]
        for alpha in diagnostic_alphas
    ], dtype=np.float64)
    diagnostic_frac = diagnostic_ess / len(p_labeled_raw)

    print("\nESS-target alpha summary:")
    print(f"  Target n_eff/n: {target_fraction:.6g}")
    print(f"  Max allowed alpha: {max_alpha:.6g}")
    print(f"  ESS at alpha=0: {ess_zero:.1f} ({frac_zero:.3f} of n_test)")
    print(f"  ESS at max alpha: {ess_max:.1f} ({frac_max:.3f} of n_test)")
    print(f"  Selected alpha: {selected_alpha:.6g}")
    print(
        f"  ESS at selected alpha: {ess_selected:.1f} "
        f"({frac_selected:.3f} of n_test)"
    )
    if binding:
        print("  Target is binding; alpha was reduced to meet ESS budget")
    else:
        print("  Target is non-binding; using max allowed alpha")

    return {
        'alpha': float(selected_alpha),
        'target_fraction': float(target_fraction),
        'max_alpha': float(max_alpha),
        'target_binding': bool(binding),
        'selected_ess': float(ess_selected),
        'selected_ess_fraction': float(frac_selected),
        'max_alpha_ess': float(ess_max),
        'max_alpha_ess_fraction': float(frac_max),
        'diagnostic_alphas': diagnostic_alphas,
        'diagnostic_ess': diagnostic_ess,
        'diagnostic_ess_fraction': diagnostic_frac,
    }


def _prepare_classifier_inputs(X_spec_train, X_photo, X_eval=None,
                               feature_names=None,
                               missing_representation='sentinel99',
                               exclude_features=None,
                               verbose=False):
    """Apply feature dropping and missing-value representation for TabICL."""
    feature_names_out = list(feature_names) if feature_names is not None else None

    if exclude_features and feature_names_out is not None:
        keep_mask = np.array([f not in exclude_features for f in feature_names_out])
        excluded = [f for f in feature_names_out if f in exclude_features]
        if excluded and verbose:
            print(f"  Excluding {len(excluded)} features from classifier: {excluded}")
        X_spec_train = X_spec_train[:, keep_mask]
        X_photo = X_photo[:, keep_mask]
        if X_eval is not None:
            X_eval = X_eval[:, keep_mask]
        feature_names_out = [f for f in feature_names_out if f not in exclude_features]

    if missing_representation == 'nan':
        X_spec_train = replace_missing_sentinel_with_nan(X_spec_train)
        X_photo = replace_missing_sentinel_with_nan(X_photo)
        if X_eval is not None:
            X_eval = replace_missing_sentinel_with_nan(X_eval)
        if feature_names_out is None:
            feature_names_out = [f"x{i}" for i in range(X_spec_train.shape[1])]
    else:
        X_spec_train = np.where(X_spec_train == 99.0, 0.0, X_spec_train)
        X_photo = np.where(X_photo == 99.0, 0.0, X_photo)
        if X_eval is not None:
            X_eval = np.where(X_eval == 99.0, 0.0, X_eval)

    return X_spec_train, X_photo, X_eval, feature_names_out


def _scale_classifier_train_eval(X_train, X_eval, feature_names,
                                 missing_representation):
    """Fit preprocessing on a classifier train split and transform eval rows."""
    if missing_representation == 'nan':
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Mean of empty slice",
                category=RuntimeWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="Degrees of freedom <= 0 for slice.",
                category=RuntimeWarning,
            )
            mean = np.nanmean(X_train, axis=0)
            std = np.nanstd(X_train, axis=0)
        mean[~np.isfinite(mean)] = 0.0
        std[(std == 0) | ~np.isfinite(std)] = 1.0
        X_train_sc = _as_feature_frame((X_train - mean) / std, feature_names)
        X_eval_sc = _as_feature_frame((X_eval - mean) / std, feature_names)
    else:
        scaler = StandardScaler().fit(X_train)
        X_train_sc = scaler.transform(X_train)
        X_eval_sc = scaler.transform(X_eval)
    return X_train_sc, X_eval_sc


def _make_classifier(estimator, device, random_state, n_estimators):
    """Build the spec-vs-photo classifier for the requested weight estimator.

    Parameters
    ----------
    estimator : {'tabicl', 'gbm'}
        'tabicl' uses the TabICL in-context foundation-model classifier.
        'gbm' uses scikit-learn's HistGradientBoostingClassifier, a
        gradient-boosted decision-tree classifier with native NaN handling
        (used for the weight-estimator sensitivity analysis).
    device : str
        Runtime device, only relevant for TabICL. GBM runs on CPU.
    """
    if estimator == "tabicl":
        return TabICLClassifier(
            n_estimators=n_estimators,
            device=_resolve_device(device),
            random_state=random_state,
        )
    if estimator == "gbm":
        # Imported lazily so the sentinel/TabICL path has no sklearn-ensemble
        # dependency at import time. HistGradientBoosting consumes NaN natively,
        # which pairs with --missing-representation nan.
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(random_state=random_state)
    raise ValueError(
        f"Unknown weight estimator {estimator!r}; expected 'tabicl' or 'gbm'"
    )


def _fit_predict_p_labeled(X_train, y_train, X_eval, *, estimator, device,
                           random_state, n_estimators):
    """Fit the chosen classifier and return clipped P(labeled | x_eval).

    Both TabICL and HistGradientBoosting order classes as ``[0.0, 1.0]``, so
    column 1 of ``predict_proba`` is P(labeled | x) in each case.
    """
    clf = _make_classifier(estimator, device, random_state, n_estimators)
    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_eval)
    return np.clip(proba[:, 1], _PROBABILITY_CLIP, 1.0 - _PROBABILITY_CLIP)


def _subsample_balanced_cv_data(X_spec_train, X_photo, max_total, random_state):
    if max_total is None or max_total <= 0:
        return X_spec_train, X_photo

    rng = np.random.RandomState(random_state)
    per_class = max(1, max_total // 2)
    target_per_class = min(per_class, len(X_spec_train), len(X_photo))
    if target_per_class == len(X_spec_train) and target_per_class == len(X_photo):
        return X_spec_train, X_photo

    spec_idx = rng.choice(len(X_spec_train), size=target_per_class, replace=False)
    photo_idx = rng.choice(len(X_photo), size=target_per_class, replace=False)
    print(
        f"  Alpha CV subsample: {target_per_class} spectroscopic + "
        f"{target_per_class} photometric rows"
    )
    return X_spec_train[spec_idx], X_photo[photo_idx]


def tune_alpha_by_brier_cv(X_spec_train, X_photo, device='auto',
                           random_state=42, feature_names=None,
                           missing_representation='sentinel99',
                           exclude_features=None, alpha_grid=None,
                           cv_folds=5, cv_sample_size=0,
                           n_estimators=8, estimator='tabicl'):
    """Choose alpha by out-of-fold Brier score on spec/photo classification."""
    if missing_representation not in {'sentinel99', 'nan'}:
        raise ValueError(
            "missing_representation must be 'sentinel99' or 'nan'"
        )
    if alpha_grid is None:
        alpha_grid = _parse_alpha_grid(_DEFAULT_ALPHA_GRID)
    alpha_grid = np.asarray(alpha_grid, dtype=np.float64)
    if cv_folds < 2:
        raise ValueError("alpha CV requires at least 2 folds")

    X_spec_cv, X_photo_cv = _subsample_balanced_cv_data(
        X_spec_train, X_photo, cv_sample_size, random_state
    )
    X_spec_cv, X_photo_cv, _, feature_names_cv = _prepare_classifier_inputs(
        X_spec_cv, X_photo_cv, None,
        feature_names=feature_names,
        missing_representation=missing_representation,
        exclude_features=exclude_features,
        verbose=True,
    )

    X_cls = np.vstack([X_spec_cv, X_photo_cv])
    y_cls = np.concatenate([
        np.ones(len(X_spec_cv), dtype=np.float64),
        np.zeros(len(X_photo_cv), dtype=np.float64),
    ])

    min_class_count = int(min(np.sum(y_cls == 0), np.sum(y_cls == 1)))
    n_splits = min(cv_folds, min_class_count)
    if n_splits < 2:
        raise ValueError("alpha CV needs at least 2 rows in each class")
    if n_splits != cv_folds:
        print(f"  Reducing alpha CV folds from {cv_folds} to {n_splits}")

    runtime_device = _resolve_device(device)
    print(
        f"\nTuning alpha with {n_splits}-fold CV Brier score "
        f"on {len(X_cls)} classifier rows..."
    )
    print(f"  Runtime device: {runtime_device}")
    print(f"  Missing-value mode: {missing_representation}")
    print(f"  Alpha grid: {alpha_grid[0]:.6g} ... {alpha_grid[-1]:.6g} "
          f"({len(alpha_grid)} values)")

    oof_p_labeled = np.empty(len(y_cls), dtype=np.float64)
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    for fold_idx, (train_idx, valid_idx) in enumerate(splitter.split(X_cls, y_cls), start=1):
        X_train_sc, X_valid_sc = _scale_classifier_train_eval(
            X_cls[train_idx], X_cls[valid_idx],
            feature_names_cv, missing_representation,
        )
        print(
            f"  Alpha CV fold {fold_idx}/{n_splits}: "
            f"train={len(train_idx)}, valid={len(valid_idx)}"
        )
        t0 = time.time()
        oof_p_labeled[valid_idx] = _fit_predict_p_labeled(
            X_train_sc, y_cls[train_idx], X_valid_sc,
            estimator=estimator,
            device=runtime_device,
            random_state=random_state + fold_idx,
            n_estimators=n_estimators,
        )
        fold_time = time.time() - t0
        fold_brier = float(np.mean((oof_p_labeled[valid_idx] - y_cls[valid_idx]) ** 2))
        print(f"    Fold Brier at alpha=1: {fold_brier:.6f} ({fold_time:.1f}s)")

    brier_scores = np.array([
        np.mean((_recalibrated_p_labeled(oof_p_labeled, alpha) - y_cls) ** 2)
        for alpha in alpha_grid
    ], dtype=np.float64)
    best_idx = int(np.argmin(brier_scores))
    alpha = float(alpha_grid[best_idx])
    brier_alpha1 = float(
        np.mean((_recalibrated_p_labeled(oof_p_labeled, 1.0) - y_cls) ** 2)
    )

    print("\nAlpha CV summary:")
    print(f"  Best alpha: {alpha:.6g}")
    print(f"  Best Brier: {brier_scores[best_idx]:.6f}")
    print(f"  Brier at alpha=1: {brier_alpha1:.6f}")

    return {
        'alpha': alpha,
        'best_brier': float(brier_scores[best_idx]),
        'brier_alpha1': brier_alpha1,
        'alpha_grid': alpha_grid,
        'brier_scores': brier_scores,
        'cv_folds': int(n_splits),
        'cv_sample_size': int(len(y_cls)),
    }


def compute_importance_weights(X_spec_train, X_photo, X_test,
                               device='auto', random_state=42,
                               feature_names=None,
                               missing_representation='sentinel99',
                               exclude_features=None,
                               alpha=1.0,
                               n_estimators=8,
                               estimator='tabicl'):
    """Train the spec-vs-photo classifier and compute importance weights.

    Parameters
    ----------
    X_spec_train : ndarray, shape (n_train, d)
        Spectroscopic training features.
    X_photo : ndarray, shape (n_photo, d)
        Photometric subsample features (same size as X_spec_train).
    X_test : ndarray, shape (n_test, d)
        Spectroscopic test features (weights computed for these).
    device : str
        'auto', 'cpu', or 'cuda'. 'auto' uses CUDA when available.
    random_state : int
    feature_names : sequence of str or None
        Optional feature names used when the NaN-based path constructs
        DataFrames for TabICL's internal preprocessing/imputation.
    missing_representation : {'sentinel99', 'nan'}
        Whether to keep the historical 99 sentinel or restore NaNs for the
        TabICL classifier variant.
    exclude_features : set of str or None
        Feature names to drop before training the classifier.  Useful for
        removing features that are nearly all-missing in one population
        (e.g. FW1/FW2/W1/W2/FUVmag/NUVmag in the photometric sample),
        which would otherwise let the classifier trivially separate
        spectroscopic from photometric objects.

    Returns
    -------
    weights : ndarray, shape (n_test,)
        Recalibrated raw importance weights
        beta_alpha = (P(unlabeled|x) / P(labeled|x)) ** alpha.
    p_labeled : ndarray, shape (n_test,)
        Recalibrated P(labeled|x) implied by beta_alpha.
    p_labeled_raw : ndarray, shape (n_test,)
        Estimated P(labeled|x) before alpha recalibration.
    """
    if missing_representation not in {'sentinel99', 'nan'}:
        raise ValueError(
            "missing_representation must be 'sentinel99' or 'nan'"
        )

    X_spec_train, X_photo, X_test, feature_names = _prepare_classifier_inputs(
        X_spec_train, X_photo, X_test,
        feature_names=feature_names,
        missing_representation=missing_representation,
        exclude_features=exclude_features,
        verbose=True,
    )

    # Build classification dataset: labeled=1, unlabeled=0
    X_cls = np.vstack([X_spec_train, X_photo])
    y_cls = np.concatenate([np.ones(len(X_spec_train)),
                            np.zeros(len(X_photo))])

    # Standardize features (fit on classification training data)
    X_cls_sc, X_test_sc = _scale_classifier_train_eval(
        X_cls, X_test, feature_names, missing_representation
    )

    # Train the spec-vs-photo classifier for the chosen weight estimator
    runtime_device = _resolve_device(device)
    print(f"Training {estimator} classifier on {len(X_cls)} samples "
          f"({len(X_spec_train)} labeled + {len(X_photo)} unlabeled)...")
    print(f"  Runtime device: {runtime_device}")
    print(f"  Missing-value mode: {missing_representation}")
    t0 = time.time()
    p_labeled_raw = _fit_predict_p_labeled(
        X_cls_sc, y_cls, X_test_sc,
        estimator=estimator,
        device=runtime_device,
        random_state=random_state,
        n_estimators=n_estimators,
    )
    print(f"  Fit+predict time: {time.time() - t0:.1f}s")
    p_labeled = _recalibrated_p_labeled(p_labeled_raw, alpha)
    weights = _weights_from_p_labeled(p_labeled_raw, alpha)

    print(
        f"  Weight alpha: {alpha:.6g}"
    )
    print(f"  Weight stats: min={weights.min():.4f}, median={np.median(weights):.4f}, "
          f"max={weights.max():.4f}, mean={weights.mean():.4f}")

    return weights, p_labeled, p_labeled_raw


def main():
    parser = argparse.ArgumentParser(
        description="Compute importance weights for DR6 via TabICL classifier"
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-dir", default="results/dr6")
    parser.add_argument("--n-estimators", type=int, default=8,
                        help="Number of TabICL classifier estimators (default: 8)")
    parser.add_argument(
        "--estimator",
        default="tabicl",
        choices=["tabicl", "gbm"],
        help=(
            "Weight estimator (the spec-vs-photo classifier). 'tabicl' is the "
            "default foundation-model classifier; 'gbm' is scikit-learn's "
            "HistGradientBoostingClassifier, a gradient-boosted decision-tree "
            "classifier with native NaN handling, used for the weight-estimator "
            "sensitivity analysis (pair with --missing-representation nan). "
            "Non-default estimators tag the output filename, e.g. "
            "test_weights_gbm_nan_missing.npz."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help=(
            "Fixed odds-scaling exponent for beta_alpha = beta ** alpha. "
            "Also used as the max alpha for --ess-target-frac unless "
            "--tune-alpha-cv is set."
        ),
    )
    parser.add_argument(
        "--tune-alpha-cv",
        action="store_true",
        default=False,
        help=(
            "Choose alpha by K-fold CV Brier score on the spectroscopic vs "
            "photometric classifier task, then save recalibrated weights."
        ),
    )
    parser.add_argument(
        "--alpha-grid",
        default=_DEFAULT_ALPHA_GRID,
        help=(
            "Alpha values for CV tuning. Use comma-separated values or "
            "start:stop:step (default: 0.0:2.0:0.05)."
        ),
    )
    parser.add_argument(
        "--ess-target-frac",
        type=float,
        default=None,
        help=(
            "Choose the largest alpha with test-set n_eff / n_test at least "
            "this value. The search is capped at --alpha, or at the CV-selected "
            "alpha when --tune-alpha-cv is also used."
        ),
    )
    parser.add_argument(
        "--alpha-cv-folds",
        type=int,
        default=5,
        help="Number of CV folds for --tune-alpha-cv (default: 5)",
    )
    parser.add_argument(
        "--alpha-cv-sample-size",
        type=int,
        default=0,
        help=(
            "Maximum total classifier rows for alpha CV, balanced across "
            "classes. Use 0 for all rows (default: 0)."
        ),
    )
    parser.add_argument(
        "--missing-representation",
        default="sentinel99",
        choices=["sentinel99", "nan"],
        help=(
            "How to represent missing values for the TabICL classifier. "
            "'sentinel99' preserves the historical path; 'nan' restores NaN "
            "and routes through TabICL's DataFrame preprocessing."
        ),
    )
    parser.add_argument(
        "--exclude-trivial",
        action="store_true",
        default=False,
        help=(
            "Exclude features that are nearly all-missing in the photometric "
            "sample (FW1, FW2, W1, W2, FUVmag, NUVmag), which otherwise let "
            "the classifier trivially separate spec from photo."
        ),
    )
    args = parser.parse_args()
    if args.alpha < 0:
        raise ValueError("--alpha must be non-negative")
    if (
        args.ess_target_frac is not None
        and not (0.0 < args.ess_target_frac <= 1.0)
    ):
        raise ValueError("--ess-target-frac must be in (0, 1]")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load spectroscopic train/val/test from DR6
    X_train, z_train, X_test, z_test, feature_names, test_ids = \
        load_quasar_data_dr6()

    # Load photometric subsample
    X_photo = load_photometric_sample_dr6()

    # Subsample the larger set so classifier sees balanced classes
    rng = np.random.RandomState(args.random_state)
    n_spec, n_photo = len(X_train), len(X_photo)
    if n_spec > n_photo:
        idx = rng.choice(n_spec, size=n_photo, replace=False)
        X_train_cls = X_train[idx]
        print(f"Subsampled spec training from {n_spec} to {n_photo} "
              f"to match photometric sample size")
    elif n_photo > n_spec:
        idx = rng.choice(n_photo, size=n_spec, replace=False)
        X_photo = X_photo[idx]
        X_train_cls = X_train
        print(f"Subsampled photometric from {n_photo} to {n_spec} "
              f"to match spec training size")
    else:
        X_train_cls = X_train

    alpha = float(args.alpha)
    # Compute weights
    exclude = _TRIVIAL_DISCRIMINATOR_FEATURES if args.exclude_trivial else None
    cv_result = None
    ess_target_result = None
    if args.tune_alpha_cv:
        alpha_grid = _parse_alpha_grid(args.alpha_grid)
        cv_result = tune_alpha_by_brier_cv(
            X_train_cls, X_photo,
            device=args.device,
            random_state=args.random_state,
            feature_names=feature_names,
            missing_representation=args.missing_representation,
            exclude_features=exclude,
            alpha_grid=alpha_grid,
            cv_folds=args.alpha_cv_folds,
            cv_sample_size=args.alpha_cv_sample_size,
            n_estimators=args.n_estimators,
            estimator=args.estimator,
        )
        alpha = cv_result['alpha']

    weights, p_labeled, p_labeled_raw = compute_importance_weights(
        X_train_cls, X_photo, X_test,
        device=args.device, random_state=args.random_state,
        feature_names=feature_names,
        missing_representation=args.missing_representation,
        exclude_features=exclude,
        alpha=alpha,
        n_estimators=args.n_estimators,
        estimator=args.estimator,
    )

    if args.ess_target_frac is not None:
        ess_target_result = tune_alpha_to_ess_target(
            p_labeled_raw,
            target_fraction=args.ess_target_frac,
            max_alpha=alpha,
        )
        alpha = ess_target_result['alpha']
        p_labeled = _recalibrated_p_labeled(p_labeled_raw, alpha)
        weights = _weights_from_p_labeled(p_labeled_raw, alpha)
        print(
            f"  Retuned weight stats: min={weights.min():.4f}, "
            f"median={np.median(weights):.4f}, max={weights.max():.4f}, "
            f"mean={weights.mean():.4f}"
        )

    # Normalize to sum to 1
    weights_norm = weights / weights.sum()
    ess = _effective_sample_size(weights)
    ess_fraction = ess / len(weights)
    weights_alpha1 = _weights_from_p_labeled(p_labeled_raw, 1.0)
    ess_alpha1 = _effective_sample_size(weights_alpha1)

    # Save. The estimator tag is prepended so alternative-estimator files sit
    # parallel to the default TabICL files (test_weights_gbm_...npz), which the
    # plot/aggregation pipeline discovers and slugs as its own weighting scheme.
    suffix = ""
    if args.estimator != "tabicl":
        suffix += f"_{args.estimator}"
    if args.tune_alpha_cv:
        suffix += "_alpha_cv"
    if args.ess_target_frac is not None:
        suffix += f"_ess_{_target_slug(args.ess_target_frac)}"
    elif abs(alpha - 1.0) > 1e-12:
        suffix += f"_alpha_{_alpha_slug(alpha)}"
    if args.missing_representation == "nan":
        suffix += "_nan_missing"
    if args.exclude_trivial:
        suffix += "_excl_trivial"
    out_name = f"test_weights{suffix}.npz" if suffix else "test_weights.npz"
    out_file = output_dir / out_name
    save_payload = {
        'test_ids': np.array(test_ids, dtype=str),
        'weights': weights,
        'weights_norm': weights_norm,
        'p_labeled': p_labeled,
        'p_labeled_raw': p_labeled_raw,
        'weight_estimator': np.array(args.estimator),
        'weight_alpha': np.array(alpha, dtype=np.float64),
        'effective_sample_size': np.array(ess, dtype=np.float64),
        'effective_sample_size_fraction': np.array(ess_fraction, dtype=np.float64),
        'effective_sample_size_alpha1': np.array(ess_alpha1, dtype=np.float64),
    }
    if cv_result is not None:
        save_payload.update({
            'cv_alpha_grid': cv_result['alpha_grid'],
            'cv_brier_scores': cv_result['brier_scores'],
            'cv_best_brier': np.array(cv_result['best_brier'], dtype=np.float64),
            'cv_brier_alpha1': np.array(cv_result['brier_alpha1'], dtype=np.float64),
            'cv_folds': np.array(cv_result['cv_folds'], dtype=np.int64),
            'cv_sample_size': np.array(cv_result['cv_sample_size'], dtype=np.int64),
        })
    if ess_target_result is not None:
        save_payload.update({
            'ess_target_fraction': np.array(
                ess_target_result['target_fraction'], dtype=np.float64
            ),
            'ess_target_max_alpha': np.array(
                ess_target_result['max_alpha'], dtype=np.float64
            ),
            'ess_target_binding': np.array(
                ess_target_result['target_binding'], dtype=bool
            ),
            'ess_at_max_alpha': np.array(
                ess_target_result['max_alpha_ess'], dtype=np.float64
            ),
            'ess_fraction_at_max_alpha': np.array(
                ess_target_result['max_alpha_ess_fraction'], dtype=np.float64
            ),
            'ess_diagnostic_alphas': ess_target_result['diagnostic_alphas'],
            'ess_diagnostic_values': ess_target_result['diagnostic_ess'],
            'ess_diagnostic_fractions': ess_target_result[
                'diagnostic_ess_fraction'
            ],
        })
    np.savez(out_file, **save_payload)
    print(f"\nWeights saved to {out_file}")
    print(f"  n_test={len(weights)}, sum(weights_norm)={weights_norm.sum():.6f}")
    print(f"  alpha={alpha:.6g}")
    print(f"  n_eff={ess:.1f} ({ess_fraction:.3f} of n_test)")
    if abs(alpha - 1.0) > 1e-12:
        print(
            f"  n_eff at alpha=1: {ess_alpha1:.1f} "
            f"({ess_alpha1 / len(weights):.3f} of n_test)"
        )


if __name__ == "__main__":
    main()
