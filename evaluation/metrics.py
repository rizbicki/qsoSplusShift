"""
Evaluation metrics for conditional density estimation and point predictions.

Includes both density-based metrics (CDE loss, log-likelihood, CRPS, PIT,
coverage, interval width) and point-prediction metrics from the QuCatS paper
(arXiv:2404.09925v2): RMSE, NMAD, bias, outlier fractions.
"""

import numpy as np
from scipy import stats
from scipy.integrate import cumulative_trapezoid

# np.trapezoid was added in NumPy 2.0; np.trapz was removed in 2.0
_trapezoid = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')


# ── Density helpers ──────────────────────────────────────────────────────────

def _normalize_density_rows(cdes, z_grid):
    """Normalize density rows onto the evaluation grid."""
    cdes = np.array(cdes, dtype=float, copy=True)
    integrals = _trapezoid(cdes, z_grid, axis=1)
    integrals[integrals <= 0] = 1.0
    return cdes / integrals[:, None]


def _cdf_from_density_row(cde_row, z_grid):
    """Numerically integrate a density row into a CDF on the same grid."""
    total = _trapezoid(cde_row, z_grid)
    if total > 0:
        cde_row = cde_row / total
    cdf = cumulative_trapezoid(cde_row, z_grid, initial=0.0)
    if cdf[-1] > 0:
        cdf = cdf / cdf[-1]
    return np.clip(cdf, 0.0, 1.0)


def _density_at_targets(cdes, z_grid, z_test):
    """Evaluate densities at targets, using zero mass outside the grid support."""
    return np.array([
        np.interp(z_test[i], z_grid, cdes[i], left=0.0, right=0.0)
        for i in range(len(z_test))
    ])


# ── Density-based metrics ────────────────────────────────────────────────────

def eval_cde_loss(cdes, z_grid, z_test):
    cdes = _normalize_density_rows(cdes, z_grid)
    integral_sq = _trapezoid(cdes ** 2, z_grid, axis=1)
    f_at_z = _density_at_targets(cdes, z_grid, z_test)
    return np.mean(integral_sq - 2 * f_at_z)


def eval_log_lik(cdes, z_grid, z_test):
    cdes = _normalize_density_rows(cdes, z_grid)
    f_at_z = _density_at_targets(cdes, z_grid, z_test)
    return np.mean(np.log(np.maximum(f_at_z, 1e-10)))


def eval_crps(cdes, z_grid, z_test):
    cdes = _normalize_density_rows(cdes, z_grid)
    vals = np.zeros(len(z_test))
    for i in range(len(z_test)):
        cdf = _cdf_from_density_row(cdes[i], z_grid)
        indicator = (z_grid >= z_test[i]).astype(float)
        vals[i] = _trapezoid((cdf - indicator) ** 2, z_grid)
    return np.mean(vals)


def eval_pit(cdes, z_grid, z_test):
    cdes = _normalize_density_rows(cdes, z_grid)
    pit = np.zeros(len(z_test))
    for i in range(len(z_test)):
        cdf = _cdf_from_density_row(cdes[i], z_grid)
        pit[i] = np.interp(z_test[i], z_grid, cdf, left=0.0, right=1.0)
    return np.clip(pit, 0, 1)


def eval_pit_ks(pit_vals):
    return stats.kstest(pit_vals, 'uniform').statistic


def eval_coverage_width(cdes, z_grid, z_test, level=0.90):
    cdes = _normalize_density_rows(cdes, z_grid)
    covers = np.zeros(len(z_test))
    widths = np.zeros(len(z_test))
    alpha = (1 - level) / 2
    for i in range(len(z_test)):
        cdf = _cdf_from_density_row(cdes[i], z_grid)
        lo = np.interp(alpha, cdf, z_grid, left=z_grid[0], right=z_grid[-1])
        hi = np.interp(1 - alpha, cdf, z_grid, left=z_grid[0], right=z_grid[-1])
        covers[i] = (z_test[i] >= lo) and (z_test[i] <= hi)
        widths[i] = hi - lo
    return np.mean(covers), np.mean(widths)


# ── Point prediction from density ────────────────────────────────────────────

def posterior_mean_from_density(cdes, z_grid):
    """Compute E[Z|X] = integral z * f(z|x) dz for each row."""
    cdes = _normalize_density_rows(cdes, z_grid)
    return _trapezoid(cdes * z_grid[None, :], z_grid, axis=1)


def posterior_mode_from_density(cdes, z_grid):
    """Compute the MAP (mode) from each density row."""
    cdes = _normalize_density_rows(cdes, z_grid)
    return z_grid[np.argmax(cdes, axis=1)]


# ── Point-prediction metrics (QuCatS paper, arXiv:2404.09925v2) ─────────────

def eval_rmse(z_true, z_pred):
    """Root-mean-squared error: sqrt(mean((z - z_hat)^2))."""
    delta = z_true - z_pred
    return float(np.sqrt(np.mean(delta ** 2)))


def eval_bias(z_true, z_pred):
    """Mean bias: mean(z - z_hat)."""
    return float(np.mean(z_true - z_pred))


def eval_nmad(z_true, z_pred):
    """Normalized median absolute deviation:
    1.48 * median(|delta_z_norm - median(delta_z_norm)|)
    where delta_z_norm = (z - z_hat) / (1 + z).
    """
    delta_norm = (z_true - z_pred) / (1.0 + z_true)
    return float(1.48 * np.median(np.abs(delta_norm - np.median(delta_norm))))


def eval_outlier_fraction(z_true, z_pred, threshold=0.15):
    """Fraction of sources with |delta_z| / (1+z) > threshold."""
    delta_norm = np.abs(z_true - z_pred) / (1.0 + z_true)
    return float(np.mean(delta_norm > threshold))


# ── Combined metrics ─────────────────────────────────────────────────────────

def compute_all_metrics(cdes, z_grid, z_test):
    """Compute all density + point-prediction metrics."""
    n = len(z_test)
    cdes = _normalize_density_rows(cdes, z_grid)
    f_at_z = _density_at_targets(cdes, z_grid, z_test)

    # CDE loss (per-sample)
    integral_sq = _trapezoid(cdes ** 2, z_grid, axis=1)
    cde_per = integral_sq - 2 * f_at_z

    # Log-likelihood (per-sample)
    ll_per = np.log(np.maximum(f_at_z, 1e-10))

    # CRPS, 90% credible interval, and PIT — computed in one loop (one CDF per sample)
    crps_per = np.zeros(n)
    covers = np.zeros(n)
    widths = np.zeros(n)
    pit_v = np.zeros(n)
    alpha = 0.05
    for i in range(n):
        cdf = _cdf_from_density_row(cdes[i], z_grid)
        indicator = (z_grid >= z_test[i]).astype(float)
        crps_per[i] = _trapezoid((cdf - indicator) ** 2, z_grid)
        lo = np.interp(alpha, cdf, z_grid, left=z_grid[0], right=z_grid[-1])
        hi = np.interp(1 - alpha, cdf, z_grid, left=z_grid[0], right=z_grid[-1])
        covers[i] = float(z_test[i] >= lo and z_test[i] <= hi)
        widths[i] = hi - lo
        pit_v[i] = np.interp(z_test[i], z_grid, cdf, left=0.0, right=1.0)
    pit_v = np.clip(pit_v, 0, 1)
    pit_ks = eval_pit_ks(pit_v)

    # Point predictions from density (posterior mean) — cdes already normalized
    z_pred = _trapezoid(cdes * z_grid[None, :], z_grid, axis=1)

    def se(arr):
        return np.std(arr, ddof=1) / np.sqrt(n)

    return {
        'CDE_loss':       np.mean(cde_per),  'CDE_loss_se':      se(cde_per),
        'log_lik':        np.mean(ll_per),   'log_lik_se':       se(ll_per),
        'CRPS':           np.mean(crps_per), 'CRPS_se':          se(crps_per),
        'PIT_KS':         pit_ks,            'PIT_KS_se':        None,
        'coverage_90':    np.mean(covers),   'coverage_90_se':   se(covers),
        'interval_width': np.mean(widths),   'interval_width_se': se(widths),
        # Point-prediction metrics (from posterior mean)
        'RMSE':           eval_rmse(z_test, z_pred),
        'bias':           eval_bias(z_test, z_pred),
        'NMAD':           eval_nmad(z_test, z_pred),
        'outlier_0.15':   eval_outlier_fraction(z_test, z_pred, threshold=0.15),
        'outlier_0.30':   eval_outlier_fraction(z_test, z_pred, threshold=0.30),
    }


def compute_point_metrics(z_test, z_pred):
    """Compute point-prediction metrics only (for RF baseline etc.)."""
    return {
        'RMSE':         eval_rmse(z_test, z_pred),
        'bias':         eval_bias(z_test, z_pred),
        'NMAD':         eval_nmad(z_test, z_pred),
        'outlier_0.15': eval_outlier_fraction(z_test, z_pred, threshold=0.15),
        'outlier_0.30': eval_outlier_fraction(z_test, z_pred, threshold=0.30),
    }


def compute_density_metric_components(cdes, z_grid, z_test):
    """Return per-test-object quantities for expectation-based metrics.

    These arrays are the objects later averaged across training repetitions
    before applying the test-set weighted mean and bootstrap.
    """
    n = len(z_test)
    cdes = _normalize_density_rows(cdes, z_grid)
    f_at_z = _density_at_targets(cdes, z_grid, z_test)

    integral_sq = _trapezoid(cdes ** 2, z_grid, axis=1)
    cde_per = integral_sq - 2 * f_at_z
    ll_per = np.log(np.maximum(f_at_z, 1e-10))

    crps_per = np.zeros(n)
    covers = np.zeros(n)
    widths = np.zeros(n)
    alpha = 0.05
    for i in range(n):
        cdf = _cdf_from_density_row(cdes[i], z_grid)
        indicator = (z_grid >= z_test[i]).astype(float)
        crps_per[i] = _trapezoid((cdf - indicator) ** 2, z_grid)
        lo = np.interp(alpha, cdf, z_grid, left=z_grid[0], right=z_grid[-1])
        hi = np.interp(1 - alpha, cdf, z_grid, left=z_grid[0], right=z_grid[-1])
        covers[i] = float(z_test[i] >= lo and z_test[i] <= hi)
        widths[i] = hi - lo

    components = {
        'CDE_loss': cde_per,
        'log_lik': ll_per,
        'CRPS': crps_per,
        'coverage_90': covers,
        'interval_width': widths,
    }
    components.update(
        compute_point_metric_components(
            z_test, _trapezoid(cdes * z_grid[None, :], z_grid, axis=1)
        )
    )
    return components


def compute_point_metric_components(z_test, z_pred):
    """Return per-test-object quantities for point expectation metrics.

    The ``RMSE`` component stores squared error; aggregation applies the square
    root after averaging so the public metric remains RMSE.
    """
    sq_err = (z_test - z_pred) ** 2
    delta_norm = np.abs(z_test - z_pred) / (1.0 + z_test)
    return {
        'RMSE': sq_err,
        'bias': z_test - z_pred,
        'outlier_0.15': (delta_norm > 0.15).astype(float),
        'outlier_0.30': (delta_norm > 0.30).astype(float),
    }


# ── Weighted metrics ────────────────────────────────────────────────────────
#
# For metrics expressible as E_w[h(x_i)] = sum_i w_i * h(x_i) where weights
# are non-negative and sum to 1.  Applicable to: CDE loss, log-lik, CRPS,
# coverage, interval width, RMSE (via weighted MSE), bias, outlier fractions.
# NOT applicable to NMAD (median-based) or PIT KS (distribution test).

def _normalize_weights(weights, n):
    """Normalize weights to sum to 1.  If None, return uniform weights."""
    if weights is None:
        return np.ones(n) / n
    w = np.asarray(weights, dtype=np.float64)
    assert len(w) == n, f"weights length {len(w)} != n_test {n}"
    assert np.all(w >= 0), "weights must be non-negative"
    w_sum = w.sum()
    assert w_sum > 0, "weights must not all be zero"
    return w / w_sum


def compute_all_metrics_weighted(cdes, z_grid, z_test, weights):
    """Compute weighted density + point-prediction metrics.

    Parameters
    ----------
    cdes : ndarray, shape (n, n_grid)
    z_grid : ndarray, shape (n_grid,)
    z_test : ndarray, shape (n,)
    weights : array-like, shape (n,)
        Non-negative importance weights (one per test quasar).
        They are renormalized internally to sum to 1.

    Returns
    -------
    dict with weighted metric values (keys prefixed with 'w_').
    """
    n = len(z_test)
    w = _normalize_weights(weights, n)
    cdes = _normalize_density_rows(cdes, z_grid)
    f_at_z = _density_at_targets(cdes, z_grid, z_test)

    # Per-sample quantities (same as compute_all_metrics)
    integral_sq = _trapezoid(cdes ** 2, z_grid, axis=1)
    cde_per = integral_sq - 2 * f_at_z
    ll_per = np.log(np.maximum(f_at_z, 1e-10))

    crps_per = np.zeros(n)
    covers = np.zeros(n)
    widths = np.zeros(n)
    alpha = 0.05
    for i in range(n):
        cdf = _cdf_from_density_row(cdes[i], z_grid)
        indicator = (z_grid >= z_test[i]).astype(float)
        crps_per[i] = _trapezoid((cdf - indicator) ** 2, z_grid)
        lo = np.interp(alpha, cdf, z_grid, left=z_grid[0], right=z_grid[-1])
        hi = np.interp(1 - alpha, cdf, z_grid, left=z_grid[0], right=z_grid[-1])
        covers[i] = float(z_test[i] >= lo and z_test[i] <= hi)
        widths[i] = hi - lo

    # Point predictions (posterior mean)
    z_pred = _trapezoid(cdes * z_grid[None, :], z_grid, axis=1)
    sq_err = (z_test - z_pred) ** 2
    delta_norm_015 = (np.abs(z_test - z_pred) / (1.0 + z_test)) > 0.15
    delta_norm_030 = (np.abs(z_test - z_pred) / (1.0 + z_test)) > 0.30

    return {
        'w_CDE_loss':       float(np.dot(w, cde_per)),
        'w_log_lik':        float(np.dot(w, ll_per)),
        'w_CRPS':           float(np.dot(w, crps_per)),
        'w_coverage_90':    float(np.dot(w, covers)),
        'w_interval_width': float(np.dot(w, widths)),
        'w_RMSE':           float(np.sqrt(np.dot(w, sq_err))),
        'w_bias':           float(np.dot(w, z_test - z_pred)),
        'w_outlier_0.15':   float(np.dot(w, delta_norm_015.astype(float))),
        'w_outlier_0.30':   float(np.dot(w, delta_norm_030.astype(float))),
    }


def compute_point_metrics_weighted(z_test, z_pred, weights):
    """Compute weighted point-prediction metrics.

    Parameters
    ----------
    z_test : ndarray, shape (n,)
    z_pred : ndarray, shape (n,)
    weights : array-like, shape (n,)
        Non-negative importance weights; renormalized to sum to 1.

    Returns
    -------
    dict with weighted metric values (keys prefixed with 'w_').
    """
    n = len(z_test)
    w = _normalize_weights(weights, n)
    sq_err = (z_test - z_pred) ** 2
    delta_norm = np.abs(z_test - z_pred) / (1.0 + z_test)

    return {
        'w_RMSE':         float(np.sqrt(np.dot(w, sq_err))),
        'w_bias':         float(np.dot(w, z_test - z_pred)),
        'w_outlier_0.15': float(np.dot(w, (delta_norm > 0.15).astype(float))),
        'w_outlier_0.30': float(np.dot(w, (delta_norm > 0.30).astype(float))),
    }
