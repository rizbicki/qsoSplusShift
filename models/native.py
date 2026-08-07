"""
Native density extraction from tabular foundation models (TabPFN, TabICL).
"""

from typing import Literal

import numpy as np

# np.trapezoid was added in NumPy 2.0; np.trapz was removed in 2.0
_trapezoid = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')


def _slice_rows(X, start, stop):
    """Slice array-like inputs by row, supporting pandas DataFrames."""
    if hasattr(X, 'iloc'):
        return X.iloc[start:stop]
    return X[start:stop]


def tabpfn_native_density(pfn_reg, X_test, n_grid=200, z_min=None, z_max=None,
                          batch_size: int | Literal["all"] = 512):
    """Extract density from a fitted TabPFN regressor via its bar distribution.

    Processes X_test in batches of `batch_size` to keep CPU memory manageable.
    Pass `batch_size="all"` to process the whole test set in one batch.
    Falls back to quantile-based CDF → PDF if bar distribution is unavailable.
    """
    z_grid = np.linspace(z_min, z_max, n_grid)
    n_test = X_test.shape[0]
    batch_size = n_test if batch_size == "all" else int(batch_size)

    # Try bar distribution via output_type='full' (tabpfn >= v7 API)
    try:
        import torch
        all_densities = []
        borders = None
        for start in range(0, n_test, batch_size):
            xb = _slice_rows(X_test, start, start + batch_size)
            full_out = pfn_reg.predict(xb, output_type='full')
            if borders is None:
                bar_dist = pfn_reg.raw_space_bardist_
                borders = bar_dist.borders.detach().cpu().numpy()   # (B+1,)
                bin_centers = (borders[:-1] + borders[1:]) / 2
                bin_widths = np.maximum(borders[1:] - borders[:-1], 1e-10)
            logits_tensor = full_out['logits']
            if logits_tensor.ndim == 3:
                logits_tensor = logits_tensor.mean(0)
            probs = torch.softmax(logits_tensor, dim=-1).detach().cpu().numpy()
            densities = probs / bin_widths                          # (batch, B)
            nb = xb.shape[0]
            batch_cdes = np.zeros((nb, n_grid))
            for i in range(nb):
                batch_cdes[i] = np.interp(z_grid, bin_centers, densities[i],
                                          left=0.0, right=0.0)
            all_densities.append(batch_cdes)
        cdes = np.vstack(all_densities)
        integrals = _trapezoid(cdes, z_grid, axis=1)
        integrals[integrals <= 0] = 1.0
        cdes /= integrals[:, None]
        return cdes, z_grid
    except Exception:
        pass

    # Fallback: quantile-based (output_type='quantiles', plural, tabpfn >= v7)
    n_q = 99
    alphas = np.linspace(0.01, 0.99, n_q).tolist()
    alphas_arr = np.array(alphas)
    all_Q = []
    for start in range(0, n_test, batch_size):
        xb = _slice_rows(X_test, start, start + batch_size)
        Q_list = pfn_reg.predict(xb, output_type='quantiles', quantiles=alphas)
        all_Q.append(np.column_stack(Q_list))                      # (batch, n_q)
    Q = np.vstack(all_Q)
    for i in range(n_test):
        Q[i, :] = np.sort(Q[i, :])

    cdes = np.zeros((n_test, n_grid))
    dz = z_grid[1] - z_grid[0]
    for i in range(n_test):
        cdf_interp = np.interp(z_grid, Q[i, :], alphas_arr, left=0.0, right=1.0)
        pdf = np.gradient(cdf_interp, dz)
        pdf = np.maximum(pdf, 0)
        total = pdf.sum() * dz
        if total > 0:
            pdf /= total
        cdes[i] = pdf

    return cdes, z_grid


def tabicl_quantile_density(icl_reg, X_test,
                            n_grid=200, z_min=None, z_max=None,
                            batch_size: int | Literal["all"] = 256,
                            z_grid=None, grid_dz=None):
    """Extract density from a fitted TabICL regressor via quantile predictions.

    Uses the batched ``output_type="quantiles"`` API with all alphas in a
    single call (much faster than per-quantile loops, especially after the
    postprocessing fix in tabicl PR #42).
    Processes X_test in batches of ``batch_size`` to keep memory manageable.
    Pass ``batch_size="all"`` to process the whole test set in one batch.
    """
    n_test = X_test.shape[0]
    if z_grid is None:
        z_grid = np.linspace(z_min, z_max, n_grid)
    else:
        z_grid = np.asarray(z_grid, dtype=np.float64)
        if z_grid.ndim != 1 or len(z_grid) < 2:
            raise ValueError("z_grid must be a one-dimensional array with >=2 points")
        if not np.all(np.diff(z_grid) > 0):
            raise ValueError("z_grid must be strictly increasing")
        n_grid = len(z_grid)
    batch_size = n_test if batch_size == "all" else int(batch_size)

    def _predict_quantiles_batched(X, alphas):
        chunks = []
        for start in range(0, len(X), batch_size):
            xb = _slice_rows(X, start, start + batch_size)
            res = icl_reg.predict(xb, output_type="quantiles", alphas=alphas)
            chunks.append(res["quantiles"] if isinstance(res, dict) else res)
        return np.vstack(chunks)

    try:
        n_q = 199
        alphas = np.linspace(0.005, 0.995, n_q).tolist()
        Q = _predict_quantiles_batched(X_test, alphas)
    except Exception:
        n_q = 49
        alphas = np.linspace(0.02, 0.98, n_q).tolist()
        Q = _predict_quantiles_batched(X_test, alphas)

    alphas_arr = np.array(alphas)

    # Enforce monotonicity
    for i in range(n_test):
        Q[i, :] = np.sort(Q[i, :])

    cdes = np.zeros((n_test, n_grid))
    dz = float(z_grid[1] - z_grid[0]) if grid_dz is None else float(grid_dz)
    for i in range(n_test):
        cdf_interp = np.interp(z_grid, Q[i, :], alphas_arr, left=0.0, right=1.0)
        pdf = np.gradient(cdf_interp, dz)
        pdf = np.maximum(pdf, 0)
        total = pdf.sum() * dz
        if total > 0:
            pdf /= total
        cdes[i] = pdf

    return cdes, z_grid
