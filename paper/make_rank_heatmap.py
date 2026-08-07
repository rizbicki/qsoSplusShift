#!/usr/bin/env python3
"""Create the full-sample metric-rank heatmap used in the paper appendix."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PAPER_DIR = Path(__file__).resolve().parent
REPO_DIR = PAPER_DIR.parent
AGG_PATH = REPO_DIR / "results/dr6/plots/partial/partial_results_aggregated.json"
WEIGHTS_RAW_PATH = REPO_DIR / "results/dr6/test_weights.npz"
WEIGHTS_TEMPERED_PATH = REPO_DIR / "results/dr6/test_weights_ess_0p3.npz"
OUT_DIR = PAPER_DIR / "fig"
FULL_SAMPLE = "DR6-121626"

METHODS = [
    "TabPFN-2.5",
    "RealTabPFN-2.5",
    "TabICL-Quantiles",
    "LinGauss-Homo-Ridge",
    "LinGauss-Hetero-Ridge",
    "FlexZBoost",
    "MDN",
    "MDN2",
    "Flow-Spline",
    "RF-Point",
    "GBM-Point",
]

DENSITY_METHODS = set(METHODS[:-2])

PRETTY = {
    "TabPFN-2.5": "TabPFN 2.5",
    "RealTabPFN-2.5": "RealTabPFN 2.5",
    "TabICL-Quantiles": "TabICL",
    "LinGauss-Homo-Ridge": "LinGauss (homo)",
    "LinGauss-Hetero-Ridge": "LinGauss (hetero)",
    "FlexZBoost": "FlexZBoost",
    "MDN": "MDN",
    "MDN2": "MDN (deep)",
    "Flow-Spline": "Flow-Spline",
    "RF-Point": "RF-Point",
    "GBM-Point": "GBM-Point",
}

# (JSON key, display label, ranking rule, density-only)
UNWEIGHTED_METRICS = [
    ("CDE_loss", "CDE", "lower", True),
    ("log_lik", "log-lik", "upper", True),
    ("CRPS", "CRPS", "lower", True),
    ("PIT_KS", "PIT-KS", "lower", True),
    ("coverage_90", r"Cov$_{90}$", "coverage", True),
    ("interval_width", r"Width$_{90}$", "lower", True),
    ("RMSE", "RMSE", "lower", False),
    ("bias", r"$|$bias$|$", "zero", False),
    ("NMAD", "NMAD", "lower", False),
    ("outlier_0.15", r"$\eta_{.15}$", "lower", False),
    ("outlier_0.30", r"$\eta_{.30}$", "lower", False),
]

# Weighted PIT-KS and NMAD are not present in the aggregated results table.
WEIGHTED_METRICS = [
    ("w_CDE_loss", "CDE", "lower", True),
    ("w_log_lik", "log-lik", "upper", True),
    ("w_CRPS", "CRPS", "lower", True),
    ("w_coverage_90", r"Cov$_{90}$", "coverage", True),
    ("w_interval_width", r"Width$_{90}$", "lower", True),
    ("w_RMSE", "RMSE", "lower", False),
    ("w_bias", r"$|$bias$|$", "zero", False),
    ("w_outlier_0.15", r"$\eta_{.15}$", "lower", False),
    ("w_outlier_0.30", r"$\eta_{.30}$", "lower", False),
]


def effective_sample_size(weights):
    weights = np.asarray(weights, dtype=float)
    return float(weights.sum() ** 2 / np.sum(weights**2))


def load_ess_values():
    with np.load(WEIGHTS_RAW_PATH) as raw_data:
        raw_weights = np.asarray(raw_data["weights"], dtype=float)
    with np.load(WEIGHTS_TEMPERED_PATH) as tempered_data:
        tempered_weights = np.asarray(tempered_data["weights"], dtype=float)
    n_test = len(raw_weights)
    return n_test, effective_sample_size(tempered_weights), effective_sample_size(raw_weights)


def ranking_score(value, rule):
    if rule == "upper":
        return -value
    if rule == "coverage":
        return abs(value - 0.90)
    if rule == "zero":
        return abs(value)
    return value


def rank_panel(source, metrics):
    ranks = np.full((len(METHODS), len(metrics)), np.nan)
    relative_ranks = np.full_like(ranks, np.nan)

    for column, (key, _, rule, density_only) in enumerate(metrics):
        candidates = []
        for row, method in enumerate(METHODS):
            if density_only and method not in DENSITY_METHODS:
                continue
            value = source.get(method, {}).get(key)
            if value is None or not np.isfinite(value):
                continue
            candidates.append((ranking_score(float(value), rule), row))

        candidates.sort(key=lambda item: (item[0], item[1]))
        n_valid = len(candidates)
        for rank, (_, row) in enumerate(candidates, start=1):
            ranks[row, column] = rank
            relative_ranks[row, column] = (
                (rank - 1) / (n_valid - 1) if n_valid > 1 else 0.0
            )

    return ranks, relative_ranks


def draw_panel(ax, source, metrics, title, show_method_labels):
    ranks, relative_ranks = rank_panel(source, metrics)
    cmap = matplotlib.colormaps["RdYlGn_r"].copy()
    cmap.set_bad("white")
    image = ax.imshow(
        np.ma.masked_invalid(relative_ranks),
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
        interpolation="none",
    )

    ax.set_title(title, fontsize=10.5, pad=6)
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels([metric[1] for metric in metrics], fontsize=8.0)
    ax.set_yticks(np.arange(len(METHODS)))
    if show_method_labels:
        ax.set_yticklabels([PRETTY[method] for method in METHODS], fontsize=8.2)
    else:
        ax.set_yticklabels([])

    ax.set_xticks(np.arange(-0.5, len(metrics), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(METHODS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.1)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", length=0)

    # Separate foundation, other density, and point-only methods.
    ax.axhline(2.5, color="0.30", linewidth=1.0)
    ax.axhline(8.5, color="0.30", linewidth=1.0)
    # Separate density and point metrics.
    n_density_metrics = sum(metric[3] for metric in metrics)
    ax.axvline(n_density_metrics - 0.5, color="0.30", linewidth=1.0)

    for row in range(len(METHODS)):
        for column in range(len(metrics)):
            rank = ranks[row, column]
            if np.isfinite(rank):
                normalized_rank = relative_ranks[row, column]
                color = "white" if normalized_rank < 0.08 or normalized_rank > 0.72 else "black"
                label = str(int(rank))
            else:
                color = "0.65"
                label = "--"
            ax.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                fontsize=7.5,
                color=color,
            )

    return image


def main():
    with AGG_PATH.open() as stream:
        aggregated = json.load(stream)

    n_test, tempered_ess, raw_ess = load_ess_values()
    panels = [
        (
            aggregated["noweights"][FULL_SAMPLE],
            UNWEIGHTED_METRICS,
            f"(a) Unweighted: ESS = {n_test:,} (100%)",
        ),
        (
            aggregated["weights"]["ess_0p3"][FULL_SAMPLE],
            WEIGHTED_METRICS,
            rf"(b) Tempered $\alpha\simeq0.36$: ESS = {tempered_ess:,.0f} (30%)",
        ),
        (
            aggregated["weights"]["default"][FULL_SAMPLE],
            WEIGHTED_METRICS,
            rf"(c) Raw $\alpha=1$: ESS = {raw_ess:,.0f} ({100 * raw_ess / n_test:.1f}%; high variance)",
        ),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(7.1, 9.2))
    images = []
    for index, (ax, (source, metrics, title)) in enumerate(zip(axes, panels)):
        images.append(draw_panel(ax, source, metrics, title, show_method_labels=True))

    fig.suptitle(
        "Method ranks across full-sample metrics and evaluation regimes",
        fontsize=12,
        y=0.985,
    )
    fig.text(
        0.505,
        0.018,
        "Cells show ranks of across-repetition means; rank 1 is best. "
        "Ranks do not encode uncertainty.",
        ha="center",
        va="bottom",
        fontsize=8.2,
    )
    fig.subplots_adjust(left=0.205, right=0.895, bottom=0.065, top=0.945, hspace=0.34)
    colorbar_ax = fig.add_axes([0.92, 0.35, 0.018, 0.30])
    colorbar = fig.colorbar(images[-1], cax=colorbar_ax)
    colorbar.set_ticks([0.0, 1.0])
    colorbar.set_ticklabels(["best", "worst"])
    colorbar.ax.tick_params(labelsize=7.5)
    colorbar.set_label("Within-column rank", fontsize=8.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / "metric_rank_heatmap_full.png"
    pdf_path = OUT_DIR / "metric_rank_heatmap_full.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
