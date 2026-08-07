"""
FlexCode: Conditional Density Estimation via orthonormal basis expansion.

Reference: Izbicki & Lee (2017), Electronic Journal of Statistics.
"""

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


class FlexCodeEstimator:
    """
    FlexCode: f(z|x) = sum_{i=0}^{I-1} beta_i(x) * phi_i(z)

    where beta_i(x) = E[phi_i(Z)|X=x], estimated by regressing phi_i(Z) on X.
    """

    def __init__(self, regressor_factory, max_basis=31, basis_system='cosine',
                 regressor_params=None, name='FlexCode', n_jobs=-1,
                 sharpen_grid=None, random_state=42):
        self.regressor_factory = regressor_factory
        self.max_basis = max_basis
        self.basis_system = basis_system
        self.regressor_params = regressor_params or {}
        self.name = name
        self.n_jobs = n_jobs
        self.sharpen_grid = sharpen_grid
        self.random_state = random_state
        self.regressors_ = []
        self.z_min_ = None
        self.z_max_ = None
        self.best_basis_ = None
        self.sharpen_alpha_ = None

    def _normalize_z(self, z):
        return (z - self.z_min_) / (self.z_max_ - self.z_min_)

    def _cosine_basis(self, z_norm, i):
        if i == 0:
            return np.ones_like(z_norm)
        return np.sqrt(2) * np.cos(i * np.pi * z_norm)

    @staticmethod
    def _make_density(cdes, dz):
        """Project to valid density: non-negative + normalize."""
        cdes = np.maximum(cdes, 0)
        row_sums = cdes.sum(axis=1) * dz
        row_sums[row_sums == 0] = 1.0
        return cdes / row_sums[:, None]

    @staticmethod
    def _apply_sharpen(cdes, alpha, dz):
        """Raise density to power alpha and renormalize."""
        cdes = np.power(np.maximum(cdes, 0), alpha)
        row_sums = cdes.sum(axis=1) * dz
        row_sums[row_sums == 0] = 1.0
        return cdes / row_sums[:, None]

    def _fit_one_basis(self, X, z_norm, i):
        phi_values = self._cosine_basis(z_norm, i)
        reg = self.regressor_factory(**self.regressor_params)
        reg.fit(X, phi_values)
        return reg

    def _fit_and_predict_fold(self, X_tr, z_norm_tr, X_va, i):
        """Fit basis i on training fold and return (i, predictions on val fold)."""
        phi_tr = self._cosine_basis(z_norm_tr, i)
        reg = self.regressor_factory(**self.regressor_params)
        reg.fit(X_tr, phi_tr)
        return i, reg.predict(X_va)

    def fit(self, X, z):
        margin = 0.05 * (z.max() - z.min())
        self.z_min_ = z.min() - margin
        self.z_max_ = z.max() + margin
        z_norm = self._normalize_z(z)

        self.regressors_ = Parallel(n_jobs=self.n_jobs)(
            delayed(self._fit_one_basis)(X, z_norm, i)
            for i in range(self.max_basis)
        )
        return self

    def fit_cv(self, X, z, n_folds=5):
        """Fit with K-fold CV for tuning I, then refit on all data."""
        margin = 0.05 * (z.max() - z.min())
        self.z_min_ = z.min() - margin
        self.z_max_ = z.max() + margin
        z_norm = self._normalize_z(z)

        scale = 1.0 / (self.z_max_ - self.z_min_)
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=self.random_state)
        tune_sharpen = self.sharpen_grid is not None and len(self.sharpen_grid) > 0
        cv_fold_cache = []

        oof_loss = np.zeros(self.max_basis)
        oof_count = 0

        for train_idx, val_idx in kf.split(X):
            X_tr_fold = X[train_idx]
            X_va_fold = X[val_idx]
            z_norm_tr = z_norm[train_idx]
            z_norm_va = z_norm[val_idx]
            n_va = len(val_idx)

            fold_beta_hat = np.zeros((n_va, self.max_basis))
            results_list = Parallel(n_jobs=self.n_jobs)(
                delayed(self._fit_and_predict_fold)(X_tr_fold, z_norm_tr, X_va_fold, i)
                for i in range(self.max_basis)
            )
            for i, preds in results_list:
                fold_beta_hat[:, i] = preds

            cumul_sq = np.zeros(n_va)
            cumul_eval = np.zeros(n_va)
            for I in range(1, self.max_basis + 1):
                idx = I - 1
                phi_va = self._cosine_basis(z_norm_va, idx)
                cumul_sq += fold_beta_hat[:, idx] ** 2
                cumul_eval += fold_beta_hat[:, idx] * phi_va
                oof_loss[idx] += np.sum(cumul_sq * scale - 2 * cumul_eval * scale)
            oof_count += n_va
            if tune_sharpen:
                cv_fold_cache.append((fold_beta_hat, z[val_idx]))

        oof_loss /= oof_count
        self.best_basis_ = int(np.argmin(oof_loss)) + 1
        self.best_loss_ = oof_loss[self.best_basis_ - 1]

        # Tune sharpening if requested
        if tune_sharpen:
            from evaluation.metrics import eval_cde_loss as _cde_loss
            n_grid_tune = 200
            z_grid = np.linspace(self.z_min_, self.z_max_, n_grid_tune)
            z_grid_norm = self._normalize_z(z_grid)
            phi_grid = np.zeros((self.best_basis_, n_grid_tune))
            for i in range(self.best_basis_):
                phi_grid[i, :] = self._cosine_basis(z_grid_norm, i)
            dz = z_grid[1] - z_grid[0]

            # Reuse the same OOF fold predictions from basis selection.
            base_cdes_folds = []
            for fold_beta_hat, z_va_orig in cv_fold_cache:
                fold_beta = fold_beta_hat[:, :self.best_basis_]
                cdes_fold = (fold_beta @ phi_grid) * scale
                cdes_fold = self._make_density(cdes_fold, dz)
                base_cdes_folds.append((cdes_fold, z_va_orig))

            best_alpha = 1.0
            best_sharp_loss = np.inf
            for alpha in self.sharpen_grid:
                oof_sharp_loss = 0.0
                oof_sharp_n = 0
                for cdes_fold, z_va_orig in base_cdes_folds:
                    cdes_eval = cdes_fold
                    if alpha != 1.0:
                        cdes_eval = self._apply_sharpen(cdes_fold, alpha, dz)
                    oof_sharp_loss += _cde_loss(cdes_eval, z_grid, z_va_orig) * len(z_va_orig)
                    oof_sharp_n += len(z_va_orig)

                avg_loss = oof_sharp_loss / oof_sharp_n
                if avg_loss < best_sharp_loss:
                    best_sharp_loss = avg_loss
                    best_alpha = alpha
            self.sharpen_alpha_ = best_alpha

        # Refit all regressors on the full data
        self.regressors_ = Parallel(n_jobs=self.n_jobs)(
            delayed(self._fit_one_basis)(X, z_norm, i)
            for i in range(self.max_basis)
        )
        return self

    def predict(self, X, n_grid=200):
        z_grid = np.linspace(self.z_min_, self.z_max_, n_grid)
        z_grid_norm = self._normalize_z(z_grid)
        n_test = X.shape[0]
        I = self.best_basis_ or self.max_basis

        beta_hat = np.zeros((n_test, I))
        for i in range(I):
            beta_hat[:, i] = self.regressors_[i].predict(X)

        phi_grid = np.zeros((I, n_grid))
        for i in range(I):
            phi_grid[i, :] = self._cosine_basis(z_grid_norm, i)

        scale = 1.0 / (self.z_max_ - self.z_min_)
        cdes = (beta_hat @ phi_grid) * scale

        dz = z_grid[1] - z_grid[0]
        cdes = self._make_density(cdes, dz)

        if self.sharpen_alpha_ is not None and self.sharpen_alpha_ != 1.0:
            cdes = self._apply_sharpen(cdes, self.sharpen_alpha_, dz)

        return cdes, z_grid


# ── Regressor wrappers ──────────────────────────────────────────────────────

class RFFlexRegressor:
    """Random Forest wrapper."""
    def __init__(self, random_state=42):
        self.random_state = random_state
    def fit(self, X, y):
        self.model_ = RandomForestRegressor(
            n_estimators=100, max_depth=8, random_state=self.random_state
        )
        self.model_.fit(X, y)
        return self
    def predict(self, X):
        return self.model_.predict(X)


class XGBFlexRegressor:
    """XGBoost wrapper (FlexZBoost regression engine)."""
    def __init__(self, random_state=42):
        self.random_state = random_state
    def fit(self, X, y):
        self.model_ = XGBRegressor(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            random_state=self.random_state, verbosity=0,
        )
        self.model_.fit(X, y)
        return self
    def predict(self, X):
        return self.model_.predict(X)
