"""
Lightweight hyperparameter tuning via random search with K-fold CV.

Uses CDE loss as the selection criterion (proper scoring rule).
"""

import numpy as np
from sklearn.model_selection import KFold
from evaluation.metrics import compute_all_metrics


RANDOM_SEARCH_N_CONFIGS = 200


# ── Search spaces ────────────────────────────────────────────────────────────

MDN_SPACE = {
    'n_components': [1, 2, 3, 5, 8, 12, 16],
    'n_hidden':     [8, 16, 32, 64, 128, 256],
    'lr':           [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
    'n_epochs':     [200, 300, 500, 800, 1200, 1600],
}

FLOW_SPACE = {
    'n_bins':       [2, 4, 8, 12, 16, 24, 32],
    'n_layers':     [1, 2, 3, 4, 5, 6],
    'hidden_units': [16, 32, 64, 128, 256, 512],
    'lr':           [2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2],
    'weight_decay': [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3],
}

QUANTILE_GBM_SPACE = {
    'n_estimators':  [25, 50, 100, 200, 400, 800, 1200],
    'max_depth':     [2, 3, 4, 6, 8, 10],
    'learning_rate': [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3],
}

CATEGORICAL_MLP_SPACE = {
    'n_bins':   [30, 50, 100, 150],
    'n_hidden': [32, 64, 128, 256],
    'lr':       [0.001, 0.002, 0.005, 0.01, 0.02],
    'n_epochs': [300, 500, 800, 1200],
}

BOOSTING_POINT_SPACE = {
    'n_estimators':  [25, 50, 100, 200, 400, 800, 1200],
    'max_depth':     [2, 3, 4, 6, 8, 10],
    'learning_rate': [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3],
    'subsample':     [0.4, 0.5, 0.6, 0.8, 1.0],
}


def _sample_configs(space, n_configs, rng):
    """Draw up to n_configs unique random configurations from a search space."""
    if n_configs < 1:
        raise ValueError("n_configs must be positive")

    keys = list(space)
    values = [list(space[key]) for key in keys]
    if not keys:
        return [{}]
    if any(len(v) == 0 for v in values):
        raise ValueError("search space values must be non-empty")

    n_total = int(np.prod([len(v) for v in values]))
    n_draws = min(n_configs, n_total)
    flat_indices = rng.choice(n_total, size=n_draws, replace=False)

    configs = []
    for flat_idx in flat_indices:
        idx = int(flat_idx)
        cfg = {}
        for key, vals in reversed(list(zip(keys, values))):
            idx, val_idx = divmod(idx, len(vals))
            val = vals[val_idx]
            cfg[key] = val.item() if hasattr(val, 'item') else val
        cfg = {key: cfg[key] for key in keys}
        configs.append(cfg)
    return configs


def _edge_hit_keys(space, cfg):
    """Return which hyperparameters sit on the boundary of their search grid."""
    edge_keys = []
    for key, values in space.items():
        if not values:
            continue
        lo = min(values)
        hi = max(values)
        if cfg[key] == lo or cfg[key] == hi:
            edge_keys.append(key)
    return edge_keys


def _tune_log_prefix(log_prefix):
    """Format the optional caller context for tuning progress lines."""
    return f"    [tune {log_prefix}]" if log_prefix else "    [tune]"


# ── Generic CV tuning ────────────────────────────────────────────────────────

def tune_density_method(density_fn, X_train, z_train, search_space,
                        n_configs=RANDOM_SEARCH_N_CONFIGS, n_folds=3, n_grid=200,
                        extra_kwargs=None, random_state=42,
                        z_range=None, log_prefix=None):
    """Tune a density estimation method via random-search + K-fold CV.

    Parameters
    ----------
    z_range : tuple of (z_lo, z_hi), optional
        Fixed grid range for all CV folds.  When *None* (legacy behaviour),
        each fold derives the range from its own training split.
    """
    rng = np.random.RandomState(random_state)
    configs = _sample_configs(search_space, n_configs, rng)
    extra_kwargs = extra_kwargs or {}
    tune_prefix = _tune_log_prefix(log_prefix)

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    best_score = np.inf
    best_params = configs[0]

    for i, cfg in enumerate(configs):
        fold_scores = []
        kwargs = {**cfg, **extra_kwargs}

        for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
            X_tr, X_val = X_train[tr_idx], X_train[val_idx]
            z_tr, z_val = z_train[tr_idx], z_train[val_idx]

            if z_range is not None:
                z_lo, z_hi = z_range
            else:
                z_lo = z_tr.min() - 0.05 * np.ptp(z_tr)
                z_hi = z_tr.max() + 0.05 * np.ptp(z_tr)

            try:
                cdes, z_grid = density_fn(
                    X_tr, z_tr, X_val, n_grid=n_grid,
                    z_min=z_lo, z_max=z_hi,
                    random_state=random_state, **kwargs
                )
                metrics = compute_all_metrics(cdes, z_grid, z_val)
                fold_scores.append(metrics['CDE_loss'])
            except Exception as e:
                print(f"{tune_prefix} config {i} fold {fold_idx} failed: {e}")
                fold_scores.append(np.inf)

        mean_score = np.mean(fold_scores)
        print(f"{tune_prefix} config {i}: {cfg} -> CDE={mean_score:.4f}")

        if mean_score < best_score:
            best_score = mean_score
            best_params = cfg

    print(f"{tune_prefix} best: {best_params} -> CDE={best_score:.4f}")
    edge_keys = _edge_hit_keys(search_space, best_params)
    if edge_keys:
        joined = ", ".join(edge_keys)
        print(f"{tune_prefix} warning: best config hit search boundary for {joined}")
    return best_params, best_score


# ── Generic CV tuning for point predictors ───────────────────────────────────

def tune_point_method(point_fn, X_train, z_train, search_space,
                      n_configs=RANDOM_SEARCH_N_CONFIGS, n_folds=3,
                      extra_kwargs=None, random_state=42, log_prefix=None):
    """Tune a point prediction method via random-search + K-fold CV (MSE)."""
    rng = np.random.RandomState(random_state)
    configs = _sample_configs(search_space, n_configs, rng)
    extra_kwargs = extra_kwargs or {}
    tune_prefix = _tune_log_prefix(log_prefix)

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    best_score = np.inf
    best_params = configs[0]

    for i, cfg in enumerate(configs):
        fold_scores = []
        kwargs = {**cfg, **extra_kwargs}

        for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
            X_tr, X_val = X_train[tr_idx], X_train[val_idx]
            z_tr, z_val = z_train[tr_idx], z_train[val_idx]

            try:
                z_pred = point_fn(X_tr, z_tr, X_val,
                                  random_state=random_state, **kwargs)
                mse = np.mean((z_val - z_pred) ** 2)
                fold_scores.append(mse)
            except Exception as e:
                print(f"{tune_prefix} config {i} fold {fold_idx} failed: {e}")
                fold_scores.append(np.inf)

        mean_score = np.mean(fold_scores)
        print(f"{tune_prefix} config {i}: {cfg} -> MSE={mean_score:.6f}")

        if mean_score < best_score:
            best_score = mean_score
            best_params = cfg

    print(f"{tune_prefix} best: {best_params} -> MSE={best_score:.6f}")
    edge_keys = _edge_hit_keys(search_space, best_params)
    if edge_keys:
        joined = ", ".join(edge_keys)
        print(f"{tune_prefix} warning: best config hit search boundary for {joined}")
    return best_params, best_score


# ── Tuned wrapper functions ──────────────────────────────────────────────────

def mdn_density_tuned(X_train, z_train, X_test, n_grid=200,
                      z_min=None, z_max=None,
                      n_configs=RANDOM_SEARCH_N_CONFIGS, n_folds=3,
                      random_state=42, log_prefix=None):
    """MDN with random-search tuning."""
    from models.baselines import mdn_density

    z_range = (z_min, z_max) if z_min is not None and z_max is not None else None
    best_params, _ = tune_density_method(
        mdn_density, X_train, z_train, MDN_SPACE,
        n_configs=n_configs, n_folds=n_folds, n_grid=n_grid,
        random_state=random_state, z_range=z_range, log_prefix=log_prefix,
    )
    return mdn_density(X_train, z_train, X_test, n_grid=n_grid,
                       z_min=z_min, z_max=z_max, random_state=random_state,
                       **best_params)


def normalizing_flow_density_tuned(X_train, z_train, X_test, n_grid=200,
                                    z_min=None, z_max=None, device='auto',
                                    n_configs=RANDOM_SEARCH_N_CONFIGS,
                                    n_folds=3, random_state=42,
                                    log_prefix=None):
    """Spline flow with random-search tuning."""
    from models.baselines import normalizing_flow_density

    z_range = (z_min, z_max) if z_min is not None and z_max is not None else None
    best_params, best_score = tune_density_method(
        normalizing_flow_density, X_train, z_train, FLOW_SPACE,
        n_configs=n_configs, n_folds=n_folds, n_grid=n_grid,
        extra_kwargs={'device': device},
        random_state=random_state, z_range=z_range, log_prefix=log_prefix,
    )
    if not np.isfinite(best_score):
        raise RuntimeError(
            "CUDA out of memory: all Flow-Spline tuning configurations failed")
    return normalizing_flow_density(X_train, z_train, X_test, n_grid=n_grid,
                                    z_min=z_min, z_max=z_max, device=device,
                                    random_state=random_state, **best_params)


def quantile_gbm_density_tuned(X_train, z_train, X_test, n_grid=200,
                                z_min=None, z_max=None,
                                n_configs=RANDOM_SEARCH_N_CONFIGS, n_folds=3,
                                random_state=42, log_prefix=None):
    """Quantile GBM/XGBoost with random-search tuning."""
    from models.baselines import quantile_gbm_density

    z_range = (z_min, z_max) if z_min is not None and z_max is not None else None
    best_params, _ = tune_density_method(
        quantile_gbm_density, X_train, z_train, QUANTILE_GBM_SPACE,
        n_configs=n_configs, n_folds=n_folds, n_grid=n_grid,
        random_state=random_state, z_range=z_range, log_prefix=log_prefix,
    )
    return quantile_gbm_density(X_train, z_train, X_test, n_grid=n_grid,
                                z_min=z_min, z_max=z_max,
                                random_state=random_state, **best_params)


def categorical_mlp_density_tuned(X_train, z_train, X_test, n_grid=200,
                                   z_min=None, z_max=None,
                                   n_configs=RANDOM_SEARCH_N_CONFIGS,
                                   n_folds=3, random_state=42,
                                   log_prefix=None):
    """Categorical MLP with random-search tuning."""
    from models.baselines import categorical_mlp_density

    z_range = (z_min, z_max) if z_min is not None and z_max is not None else None
    best_params, _ = tune_density_method(
        categorical_mlp_density, X_train, z_train, CATEGORICAL_MLP_SPACE,
        n_configs=n_configs, n_folds=n_folds, n_grid=n_grid,
        random_state=random_state, z_range=z_range, log_prefix=log_prefix,
    )
    return categorical_mlp_density(X_train, z_train, X_test, n_grid=n_grid,
                                    z_min=z_min, z_max=z_max,
                                    random_state=random_state, **best_params)


def boosting_point_prediction_tuned(X_train, z_train, X_test,
                                     n_configs=RANDOM_SEARCH_N_CONFIGS,
                                     n_folds=3,
                                     random_state=42, log_prefix=None):
    """Gradient boosting point predictor with random-search tuning (MSE CV)."""
    from models.baselines import boosting_point_prediction

    best_params, _ = tune_point_method(
        boosting_point_prediction, X_train, z_train, BOOSTING_POINT_SPACE,
        n_configs=n_configs, n_folds=n_folds,
        random_state=random_state, log_prefix=log_prefix,
    )
    return boosting_point_prediction(X_train, z_train, X_test,
                                      random_state=random_state, **best_params)
