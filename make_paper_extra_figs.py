"""Build additional paper figures the user is considering:

1. fig/zphot_vs_zspec.png and fig/zphot_vs_zspec_alt.png
   Hex-density scatter plots at n_train = 121626, rep0, on the DR6 test set.
2. fig/weight_distribution.png -- log-scale histogram of the recalibrated importance
                                  weights for alpha = 0.36 and alpha = 1, with the
                                  resulting ESS annotated.
3. fig/rmse_vs_zbin.png and fig/rmse_vs_zbin_alt.png
   Per-redshift-bin RMSE charts for selected top competitors, using the
   unweighted test set at n_train = 121626.

All figures are written to paper/fig/.
The script reads only the cached zpred and the precomputed weight files; no model
inference is required.
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_loader_dr6 import load_quasar_data_dr6

REPO = Path(__file__).resolve().parent
CACHE = REPO / "results/dr6/cache/partial/rep0_rs42"
ALL_REPS = sorted((REPO / "results/dr6/cache/partial").glob("rep*_rs42"))
WEIGHTS_TUNED = REPO / "results/dr6/test_weights_ess_0p3.npz"
FIG_DIR = REPO / "paper/fig"
N = "121626"


def _load_zpred(method):
    return np.load(CACHE / f"DR6-{N}_{method}_zpred.npy")


def _draw_zphot_vs_zspec(z_test, methods, out_name):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharex=True, sharey=True)
    z_lo, z_hi = 0.0, max(z_test.max(), 5.0)
    for ax, (mkey, mlabel) in zip(axes, methods):
        zp = _load_zpred(mkey)
        hb = ax.hexbin(z_test, zp, gridsize=70, extent=(z_lo, z_hi, z_lo, z_hi),
                       cmap="viridis", bins="log", mincnt=1)
        ax.plot([z_lo, z_hi], [z_lo, z_hi], color="white", lw=1.0, ls="--")
        for delta, ls in [(0.15, ":"), (0.30, "-.")]:
            zs = np.linspace(z_lo, z_hi, 200)
            ax.plot(zs, zs + delta * (1 + zs), color="white", lw=0.8, ls=ls)
            ax.plot(zs, zs - delta * (1 + zs), color="white", lw=0.8, ls=ls)
        rmse = float(np.sqrt(np.mean((zp - z_test) ** 2)))
        out15 = float(np.mean(np.abs(zp - z_test) / (1 + z_test) > 0.15))
        ax.text(0.04, 0.96,
                f"{mlabel}\nRMSE = {rmse:.3f}\nOut$_{{0.15}}$ = {out15:.3f}",
                transform=ax.transAxes, ha="left", va="top",
                color="white", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.55, ec="none"))
        ax.set_xlabel(r"$z_{\rm spec}$")
        ax.set_xlim(z_lo, z_hi)
        ax.set_ylim(z_lo, z_hi)
        ax.set_aspect("equal")
    axes[0].set_ylabel(r"$z_{\rm phot}$")
    cbar = fig.colorbar(hb, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label("count (log)")
    fig.suptitle(rf"$z_{{\rm phot}}$ vs $z_{{\rm spec}}$ on the DR6 test set "
                 rf"($n_{{\rm train}} = {int(N):,}$)", y=1.02)
    out = FIG_DIR / out_name
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def fig_zphot_vs_zspec(z_test):
    _draw_zphot_vs_zspec(
        z_test,
        methods=[("TabPFN-2_5", "TabPFN 2.5"),
                 ("Flow-Spline", "Flow-Spline"),
                 ("FlexZBoost", "FlexZBoost")],
        out_name="zphot_vs_zspec.png",
    )
    _draw_zphot_vs_zspec(
        z_test,
        methods=[("TabPFN-2_5", "TabPFN 2.5"),
                 ("MDN2", "MDN-deep"),
                 ("GBM-Point", "GBM-Point")],
        out_name="zphot_vs_zspec_alt.png",
    )


def fig_weight_distribution():
    d = np.load(WEIGHTS_TUNED, allow_pickle=True)
    p_raw = d["p_labeled_raw"].astype(np.float64)
    p_raw = np.clip(p_raw, 0.01, 0.99)
    beta = (1.0 - p_raw) / p_raw
    n_test = beta.size
    alphas = [(0.36, r"tuned $\alpha = 0.36$ (ESS target $30\%$)", "C0"),
              (1.00, r"untransformed $\alpha = 1$", "C3")]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    bins = np.logspace(-3, 3, 80)
    for alpha, label, color in alphas:
        w = beta ** alpha
        w = w / w.sum() * n_test
        ess = (w.sum() ** 2) / (w ** 2).sum()
        ax.hist(w, bins=bins, histtype="step", lw=1.6, color=color,
                label=f"{label}\n  ESS = {ess:,.0f}  ({100 * ess / n_test:.1f}%)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"normalised importance weight $w_i \cdot n_{\rm test}$")
    ax.set_ylabel("number of test objects")
    ax.set_title("Distribution of recalibrated importance weights on the DR6 test set")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.grid(True, which="major", alpha=0.3)
    out = FIG_DIR / "weight_distribution.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def _draw_rmse_vs_zbin(z_test, methods, out_name):
    edges = np.arange(0.0, 4.51, 0.50)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_idx = np.digitize(z_test, edges) - 1
    n_bins = len(edges) - 1
    counts = np.array([np.sum(bin_idx == b) for b in range(n_bins)])
    keep = counts >= 30  # drop sparsely populated tail bins

    plt.rc("font", size=14)
    fig, ax1 = plt.subplots(figsize=(10.5, 5.2))

    # Match the canonical SE recipe in utils/io.py::aggregate_reps:
    #   1. average per-object squared-error component across reps
    #   2. bootstrap test objects with fixed (B, seed); transform each replicate
    BOOT_B = 100
    BOOT_SEED = 1729
    for mkey, mlabel, color, ls in methods:
        sq_reps = []
        for rep_dir in ALL_REPS:
            f = rep_dir / f"DR6-{N}_{mkey}_zpred.npy"
            if f.exists():
                sq_reps.append((np.load(f) - z_test) ** 2)
        sq_mean = np.mean(np.vstack(sq_reps), axis=0)  # avg squared error per object
        rmse_mean = np.full(n_bins, np.nan)
        rmse_se = np.full(n_bins, np.nan)
        for b in range(n_bins):
            mask = bin_idx == b
            n_b = int(mask.sum())
            if n_b < 5:
                continue
            sq_b = sq_mean[mask]
            rmse_mean[b] = np.sqrt(sq_b.mean())
            rng_b = np.random.default_rng(BOOT_SEED + b)
            idx = rng_b.integers(0, n_b, size=(BOOT_B, n_b))
            boot = np.sqrt(sq_b[idx].mean(axis=1))
            rmse_se[b] = float(np.std(boot, ddof=1))

        x = centers[keep]
        m = rmse_mean[keep]
        s = rmse_se[keep]
        ax1.plot(x, m, color=color, ls=ls, lw=1.6, marker="o", ms=3.5, label=mlabel)
        ax1.fill_between(x, m - s, m + s, color=color, alpha=0.18, lw=0)

    ax1.set_xlabel(r"$z_{\rm spec}$ bin centre", fontsize=15)
    ax1.set_ylabel("RMSE (per bin)", fontsize=15)
    ax1.set_title(rf"Per-redshift-bin RMSE on the DR6 test set "
                  rf"($n_{{\rm train}} = {int(N):,}$)", fontsize=15)
    ax1.tick_params(axis="both", labelsize=13)
    ax1.legend(ncol=3, fontsize=13, frameon=False, loc="upper left")
    ax1.grid(True, alpha=0.3)

    out = FIG_DIR / out_name
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def fig_rmse_vs_zbin(z_test):
    _draw_rmse_vs_zbin(
        z_test,
        methods=[
            ("TabPFN-2_5", "TabPFN 2.5", "C3", "-"),
            ("Flow-Spline", "Flow-Spline", "C2", "--"),
            ("FlexZBoost", "FlexZBoost", "C7", ":"),
        ],
        out_name="rmse_vs_zbin.png",
    )
    _draw_rmse_vs_zbin(
        z_test,
        methods=[
            ("TabPFN-2_5", "TabPFN 2.5", "C3", "-"),
            ("MDN2", "MDN-deep", "C0", "--"),
            ("GBM-Point", "GBM-Point", "C6", ":"),
        ],
        out_name="rmse_vs_zbin_alt.png",
    )


def main():
    os.chdir(REPO)
    _, _, _, z_test, _, _ = load_quasar_data_dr6()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_zphot_vs_zspec(z_test)
    fig_weight_distribution()
    fig_rmse_vs_zbin(z_test)


if __name__ == "__main__":
    main()
