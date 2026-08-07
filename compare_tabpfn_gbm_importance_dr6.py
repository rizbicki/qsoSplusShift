#!/usr/bin/env python3
"""Compare TabPFN SHAP ranks with TreeSHAP ranks from the DR6 GBM baseline.

The GBM setup matches the recorded best configuration for DR6-5000,
repetition 0.  TreeSHAP contributions are evaluated on exactly the same 100
test objects used by the saved TabPFN SHAP analysis.
"""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

TABPFN_ARCHIVE = (
    REPO
    / "results/dr6/xai/tabpfn_shap/"
    "tabpfn25_shapiq_DR6-5000_rep0_random_n100.npz.zip"
)
TABPFN_SUMMARY = TABPFN_ARCHIVE.with_name(
    "tabpfn25_shapiq_DR6-5000_rep0_random_n100_feature_summary.csv"
)
OUT_DIR = REPO / "results/dr6/xai/gbm_shap_comparison"
FIG_DIR = REPO / "paper/fig"
TABLE_DIR = REPO / "paper/tex/_generated"

N_TRAIN = 5000
TRAIN_SEED = 42
BOOTSTRAP_SEED = 20260807
N_BOOTSTRAP = 2000
TOP_K_VALUES = (5, 10, 15)

# Recorded in experiment_dr6.log for DR6-5000, repetition 1/5 (seed 42).
GBM_PARAMS = {
    "n_estimators": 800,
    "max_depth": 8,
    "learning_rate": 0.01,
    "subsample": 0.5,
    "random_state": TRAIN_SEED,
    "verbosity": 0,
    "n_jobs": -1,
}


def _rank_descending(values):
    """Rank large values first, retaining average ranks for exact ties."""
    return rankdata(-np.asarray(values, dtype=float), method="average")


def _top_set(values, feature_names, k):
    values = np.asarray(values, dtype=float)
    order = np.argsort(-values, kind="stable")[:k]
    return {str(feature_names[index]) for index in order}


def _bootstrap_rank_agreement(tabpfn_values, gbm_values, feature_names):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_objects = tabpfn_values.shape[0]
    rho = np.empty(N_BOOTSTRAP, dtype=float)
    overlaps = {k: np.empty(N_BOOTSTRAP, dtype=int) for k in TOP_K_VALUES}

    for bootstrap_index in range(N_BOOTSTRAP):
        rows = rng.integers(0, n_objects, size=n_objects)
        tab_importance = np.mean(np.abs(tabpfn_values[rows]), axis=0)
        gbm_importance = np.mean(np.abs(gbm_values[rows]), axis=0)
        rho[bootstrap_index] = spearmanr(
            _rank_descending(tab_importance),
            _rank_descending(gbm_importance),
        ).statistic
        for k in TOP_K_VALUES:
            overlaps[k][bootstrap_index] = len(
                _top_set(tab_importance, feature_names, k)
                & _top_set(gbm_importance, feature_names, k)
            )
    return rho, overlaps


def _feature_group(feature):
    if feature in {"W1", "W2"}:
        return "WISE"
    if feature in {"FUVmag", "NUVmag"}:
        return "GALEX"
    if feature.startswith("err_"):
        return "Photometric errors"
    if ".mag_psf_r" in feature:
        return "Colours relative to r"
    if feature.startswith("mag_psf_"):
        return "S-PLUS magnitudes"
    return "Other"


def _escape_latex_text(value):
    return str(value).replace("_", r"\_")


def _write_latex_table(comparison, results):
    tab_order = comparison.sort_values("tabpfn_rank").head(10)
    gbm_order = comparison.sort_values("gbm_rank").head(10)
    rows = []
    for rank in range(1, 11):
        tab_feature = tab_order.iloc[rank - 1]["feature"]
        gbm_feature = gbm_order.iloc[rank - 1]["feature"]
        rows.append(
            f"{rank} & \\texttt{{{_escape_latex_text(tab_feature)}}} & "
            f"\\texttt{{{_escape_latex_text(gbm_feature)}}} \\\\"
        )

    rho = results["spearman_rho"]
    rho_lo, rho_hi = results["spearman_rho_bootstrap_95_interval"]
    overlap = results["top_k_overlap"]["10"]
    contents = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Top-10 feature-importance rankings for TabPFN~2.5 and "
            r"the GBM-Point baseline. TabPFN~2.5 uses its 5,000-object internal "
            r"support subset, and GBM-Point is trained on "
            r"$n_{\mathrm{train}}=5\,000$. Both rankings use mean absolute SHAP "
            r"values over the same 100 held-out objects. The all-feature "
            + f"Spearman correlation is $\\rho={rho:.2f}$ "
            + f"(paired-bootstrap 95\\% interval: ${rho_lo:.2f}$--${rho_hi:.2f}$), "
            + f"and {overlap} of the top 10 features are shared.}}",
            r"\label{tab:shap_gbm_comparison}",
            r"\begin{tabular}{cll}",
            r"\toprule",
            r"Rank & TabPFN~2.5 & GBM-Point \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / "table_shap_gbm_comparison.tex"
    path.write_text(contents)
    return path


def _plot_rank_comparison(comparison, results):
    tab_top = set(comparison.nsmallest(10, "tabpfn_rank")["feature"])
    gbm_top = set(comparison.nsmallest(10, "gbm_rank")["feature"])
    display_features = sorted(
        tab_top | gbm_top,
        key=lambda feature: min(
            float(comparison.loc[comparison["feature"] == feature, "tabpfn_rank"].iloc[0]),
            float(comparison.loc[comparison["feature"] == feature, "gbm_rank"].iloc[0]),
        ),
        reverse=True,
    )
    display = comparison.set_index("feature").loc[display_features].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 4.5), gridspec_kw={"width_ratios": [1, 1.25]})

    ax = axes[0]
    ax.scatter(
        comparison["tabpfn_rank"],
        comparison["gbm_rank"],
        s=20,
        color="0.55",
        alpha=0.75,
        edgecolor="white",
        linewidth=0.35,
    )
    ax.plot([1, len(comparison)], [1, len(comparison)], color="0.25", linestyle=":", linewidth=1)
    for _, row in comparison.iterrows():
        if row["feature"] in {"W1", "W2", "NUVmag"}:
            ax.annotate(
                row["feature"],
                (row["tabpfn_rank"], row["gbm_rank"]),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=7,
            )
    ax.set_xlim(0, len(comparison) + 1)
    ax.set_ylim(0, len(comparison) + 1)
    ax.set_xlabel("TabPFN 2.5 importance rank", fontsize=8.5)
    ax.set_ylabel("GBM-Point importance rank", fontsize=8.5)
    ax.set_title("(a) All features", fontsize=9.5)
    ax.grid(linestyle=":", alpha=0.3)
    ax.tick_params(labelsize=7.5)
    rho = results["spearman_rho"]
    rho_lo, rho_hi = results["spearman_rho_bootstrap_95_interval"]
    ax.text(
        0.04,
        0.96,
        rf"$\rho={rho:.2f}$ [{rho_lo:.2f}, {rho_hi:.2f}]" + "\n"
        + rf"top-10 overlap $={results['top_k_overlap']['10']}/10$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        bbox=dict(facecolor="white", edgecolor="0.80", alpha=0.9, pad=2),
    )

    ax = axes[1]
    y = np.arange(len(display))
    for row_index, row in display.iterrows():
        ax.plot(
            [row["tabpfn_rank"], row["gbm_rank"]],
            [row_index, row_index],
            color="0.75",
            linewidth=1.0,
            zorder=1,
        )
    ax.scatter(
        display["tabpfn_rank"], y, color="#d62728", s=26, marker="o",
        label="TabPFN 2.5", zorder=2,
    )
    ax.scatter(
        display["gbm_rank"], y, color="#5f5f5f", s=27, marker="s",
        label="GBM-Point", zorder=2,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(display["feature"], fontsize=7.2)
    ax.set_xlim(0, len(comparison) + 1)
    ax.set_xlabel("Importance rank (1 = highest)", fontsize=8.5)
    ax.set_title("(b) Union of top-10 features", fontsize=9.5)
    ax.grid(axis="x", linestyle=":", alpha=0.3)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True)

    fig.suptitle(
        "TabPFN and GBM feature-importance consistency",
        fontsize=11,
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=1.2)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / "tabpfn_gbm_feature_rank_comparison.png"
    pdf_path = FIG_DIR / "tabpfn_gbm_feature_rank_comparison.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main():
    from data_loader_dr6 import load_quasar_data_dr6

    os.chdir(REPO)
    print("Loading DR6 data...", flush=True)
    x_train, z_train, x_test, _, feature_names, _ = load_quasar_data_dr6()
    feature_names = np.asarray(feature_names, dtype=str)

    with np.load(TABPFN_ARCHIVE, allow_pickle=False) as saved:
        tabpfn_values = np.asarray(saved["shap_values"], dtype=float)
        test_indices = np.asarray(saved["test_indices"], dtype=int)
        saved_feature_names = np.asarray(saved["feature_names"], dtype=str)
    if not np.array_equal(feature_names, saved_feature_names):
        raise ValueError("Saved TabPFN feature order does not match the DR6 loader")
    if tabpfn_values.shape != (len(test_indices), len(feature_names)):
        raise ValueError("Unexpected TabPFN SHAP array shape")

    rng = np.random.RandomState(TRAIN_SEED)
    train_indices = rng.choice(len(z_train), size=N_TRAIN, replace=False)
    x_train_sub = x_train[train_indices]
    z_train_sub = z_train[train_indices]
    scaler = StandardScaler().fit(x_train_sub)
    x_train_scaled = scaler.transform(x_train_sub)
    x_explain_scaled = scaler.transform(x_test[test_indices])

    print(f"Fitting GBM-Point on {N_TRAIN:,} training objects...", flush=True)
    regressor = xgb.XGBRegressor(**GBM_PARAMS)
    regressor.fit(x_train_scaled, z_train_sub)

    print("Computing TreeSHAP contributions for the saved 100 test objects...", flush=True)
    matrix = xgb.DMatrix(x_explain_scaled, feature_names=list(feature_names))
    contributions = regressor.get_booster().predict(matrix, pred_contribs=True)
    gbm_values = np.asarray(contributions[:, :-1], dtype=float)
    gbm_base_values = np.asarray(contributions[:, -1], dtype=float)
    if gbm_values.shape != tabpfn_values.shape:
        raise ValueError("GBM and TabPFN SHAP arrays do not align")

    tab_importance = np.mean(np.abs(tabpfn_values), axis=0)
    gbm_importance = np.mean(np.abs(gbm_values), axis=0)
    tab_rank = _rank_descending(tab_importance)
    gbm_rank = _rank_descending(gbm_importance)
    rho = float(spearmanr(tab_rank, gbm_rank).statistic)

    rho_bootstrap, overlap_bootstrap = _bootstrap_rank_agreement(
        tabpfn_values, gbm_values, feature_names
    )
    rho_interval = np.quantile(rho_bootstrap, [0.025, 0.975])
    top_k_overlap = {}
    top_k_intervals = {}
    for k in TOP_K_VALUES:
        top_k_overlap[str(k)] = len(
            _top_set(tab_importance, feature_names, k)
            & _top_set(gbm_importance, feature_names, k)
        )
        top_k_intervals[str(k)] = [
            float(value) for value in np.quantile(overlap_bootstrap[k], [0.025, 0.975])
        ]

    comparison = pd.DataFrame(
        {
            "feature": feature_names,
            "group": [_feature_group(feature) for feature in feature_names],
            "tabpfn_mean_abs_shap": tab_importance,
            "gbm_mean_abs_shap": gbm_importance,
            "tabpfn_rank": tab_rank,
            "gbm_rank": gbm_rank,
        }
    )
    comparison["rank_difference_gbm_minus_tabpfn"] = (
        comparison["gbm_rank"] - comparison["tabpfn_rank"]
    )
    comparison = comparison.sort_values("tabpfn_rank").reset_index(drop=True)

    group_comparison = (
        comparison.groupby("group", as_index=False)[
            ["tabpfn_mean_abs_shap", "gbm_mean_abs_shap"]
        ]
        .sum()
    )
    group_comparison["tabpfn_fraction"] = (
        group_comparison["tabpfn_mean_abs_shap"]
        / group_comparison["tabpfn_mean_abs_shap"].sum()
    )
    group_comparison["gbm_fraction"] = (
        group_comparison["gbm_mean_abs_shap"]
        / group_comparison["gbm_mean_abs_shap"].sum()
    )

    results = {
        "comparison": "TabPFN shapiq first-order SHAP versus XGBoost TreeSHAP",
        "n_features": int(len(feature_names)),
        "n_explained_objects": int(len(test_indices)),
        "same_test_objects": True,
        "gbm_n_train": N_TRAIN,
        "gbm_train_seed": TRAIN_SEED,
        "gbm_parameters": GBM_PARAMS,
        "spearman_rho": rho,
        "spearman_rho_bootstrap_95_interval": [float(value) for value in rho_interval],
        "bootstrap_repetitions": N_BOOTSTRAP,
        "top_k_overlap": top_k_overlap,
        "top_k_overlap_bootstrap_95_interval": top_k_intervals,
        "tabpfn_top_10": list(comparison.nsmallest(10, "tabpfn_rank")["feature"]),
        "gbm_top_10": list(comparison.nsmallest(10, "gbm_rank")["feature"]),
        "important_caveat": (
            "Feature-level ranks can differ when correlated magnitudes, colours, "
            "and uncertainties share predictive information."
        ),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison_path = OUT_DIR / "tabpfn_gbm_feature_comparison.csv"
    group_path = OUT_DIR / "tabpfn_gbm_group_comparison.csv"
    result_path = OUT_DIR / "tabpfn_gbm_rank_agreement.json"
    shap_path = OUT_DIR / "gbm_tree_shap_same_100_objects.npz"
    comparison.to_csv(comparison_path, index=False)
    group_comparison.to_csv(group_path, index=False)
    result_path.write_text(json.dumps(results, indent=2) + "\n")
    np.savez_compressed(
        shap_path,
        shap_values=gbm_values,
        base_values=gbm_base_values,
        test_indices=test_indices,
        feature_names=feature_names,
        train_indices=train_indices,
    )

    png_path, pdf_path = _plot_rank_comparison(comparison, results)
    table_path = _write_latex_table(comparison, results)

    print("\nRank agreement", flush=True)
    print(
        f"  Spearman rho = {rho:.3f} "
        f"(paired-bootstrap 95% interval {rho_interval[0]:.3f}, {rho_interval[1]:.3f})",
        flush=True,
    )
    for k in TOP_K_VALUES:
        interval = top_k_intervals[str(k)]
        print(
            f"  Top-{k} overlap = {top_k_overlap[str(k)]}/{k} "
            f"(bootstrap interval {interval[0]:.0f}, {interval[1]:.0f})",
            flush=True,
        )
    print("  Shared top-10:", sorted(set(results["tabpfn_top_10"]) & set(results["gbm_top_10"])))
    print("\nWrote:")
    for path in (
        comparison_path,
        group_path,
        result_path,
        shap_path,
        png_path,
        pdf_path,
        table_path,
    ):
        print(f"  {path}")


if __name__ == "__main__":
    main()
