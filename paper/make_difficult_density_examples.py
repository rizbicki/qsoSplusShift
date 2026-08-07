#!/usr/bin/env python3
"""Create three targeted difficult-case density panels for the paper."""

import os
import pickle
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


PAPER_DIR = Path(__file__).resolve().parent
REPO_DIR = PAPER_DIR.parent
CACHE_DIR = REPO_DIR / "results/dr6/cache/partial"
OUT_DIR = PAPER_DIR / "fig"
DATASET = "DR6-121626"
REPETITIONS = ("rep2_rs42", "rep3_rs42", "rep4_rs42")
RANDOM_SEED = 20260807
CATASTROPHIC_THRESHOLD = 0.15

sys.path.insert(0, str(REPO_DIR))

METHODS = (
    ("TabPFN-2.5", "TabPFN 2.5", "#d62728", "-"),
    ("FlexZBoost", "FlexZBoost", "#7f7f7f", "--"),
    ("Flow-Spline", "Flow-Spline", "#1f77b4", ":"),
)


def cache_key(method):
    return re.sub(r"[^a-zA-Z0-9_-]", "_", method)


def load_cached_runs():
    runs = {method: [] for method, _, _, _ in METHODS}
    for repetition in REPETITIONS:
        for method, _, _, _ in METHODS:
            path = (
                CACHE_DIR
                / repetition
                / f"{DATASET}_{cache_key(method)}_per_sample_metrics.pkl"
            )
            with path.open("rb") as stream:
                payload = pickle.load(stream)
            runs[method].append(
                {
                    "zgrid": np.asarray(payload["zgrid"], dtype=float),
                    "cdes": np.asarray(payload["cdes"], dtype=float),
                    "zpred": np.asarray(payload["zpred"], dtype=float),
                }
            )
    return runs


def select_cases(runs, z_spec, r_mag):
    catastrophic = {}
    noncatastrophic = {}
    for method, _, _, _ in METHODS:
        predictions = np.stack([run["zpred"] for run in runs[method]])
        errors = np.abs(predictions - z_spec[None, :]) / (1.0 + z_spec[None, :])
        catastrophic[method] = np.all(errors > CATASTROPHIC_THRESHOLD, axis=0)
        noncatastrophic[method] = np.all(
            errors <= CATASTROPHIC_THRESHOLD, axis=0
        )

    valid = (
        np.isfinite(z_spec)
        & np.isfinite(r_mag)
        & (r_mag < 90.0)
        & (z_spec < 5.0)
    )
    categories = (
        (
            "High-$z$ contrast",
            valid
            & (z_spec >= 3.5)
            & noncatastrophic["TabPFN-2.5"]
            & catastrophic["FlexZBoost"]
            & catastrophic["Flow-Spline"],
        ),
        (
            "Faint common failure",
            valid
            & (r_mag >= 21.3)
            & catastrophic["TabPFN-2.5"]
            & catastrophic["FlexZBoost"]
            & catastrophic["Flow-Spline"],
        ),
        (
            "TabPFN-specific failure",
            valid
            & catastrophic["TabPFN-2.5"]
            & noncatastrophic["FlexZBoost"]
            & noncatastrophic["Flow-Spline"],
        ),
    )

    rng = np.random.default_rng(RANDOM_SEED)
    selected = []
    for title, mask in categories:
        candidates = np.flatnonzero(mask)
        if candidates.size == 0:
            raise RuntimeError(f"No candidate objects for category {title!r}")
        selected.append((title, int(rng.choice(candidates)), len(candidates)))
    return selected


def summarize_method(runs, method, index, z_true):
    method_runs = runs[method]
    reference_grid = method_runs[0]["zgrid"]
    densities = []
    predictions = []
    errors = []
    for run in method_runs:
        if not np.allclose(run["zgrid"], reference_grid):
            raise ValueError(f"Inconsistent redshift grids for {method}")
        densities.append(run["cdes"][index])
        prediction = float(run["zpred"][index])
        predictions.append(prediction)
        errors.append(abs(prediction - z_true) / (1.0 + z_true))

    densities = np.stack(densities)
    return {
        "zgrid": reference_grid,
        "density_mean": densities.mean(axis=0),
        "density_sd": densities.std(axis=0, ddof=1),
        "prediction_mean": float(np.mean(predictions)),
        "error_mean": float(np.mean(errors)),
        "catastrophic_all": bool(
            np.all(np.asarray(errors) > CATASTROPHIC_THRESHOLD)
        ),
    }


def main():
    # data_loader_dr6 resolves its catalogue paths relative to the repository.
    os.chdir(REPO_DIR)
    from data_loader_dr6 import load_quasar_data_dr6

    _, _, x_test, z_spec, feature_names, test_ids = load_quasar_data_dr6()
    r_mag = x_test[:, feature_names.index("mag_psf_r")]
    runs = load_cached_runs()
    selected = select_cases(runs, z_spec, r_mag)

    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.85), sharex=True)
    panel_letters = ("a", "b", "c")

    for ax, panel_letter, (category, index, pool_size) in zip(
        axes, panel_letters, selected
    ):
        z_true = float(z_spec[index])
        summaries = {}
        ymax = 0.0
        for method, label, color, linestyle in METHODS:
            summary = summarize_method(runs, method, index, z_true)
            summaries[method] = summary
            grid = summary["zgrid"]
            mean_density = summary["density_mean"]
            density_sd = summary["density_sd"]
            ax.fill_between(
                grid,
                np.maximum(0.0, mean_density - density_sd),
                mean_density + density_sd,
                color=color,
                alpha=0.10,
                linewidth=0,
            )
            ax.plot(
                grid,
                mean_density,
                color=color,
                linestyle=linestyle,
                linewidth=1.45,
                label=label,
            )
            ymax = max(ymax, float(np.nanmax(mean_density + density_sd)))

        ax.axvline(z_true, color="0.12", linewidth=1.0, zorder=4)
        if not np.isfinite(ymax) or ymax <= 0.0:
            ymax = 1.0
        marker_y = 0.025 * ymax
        ax.plot(z_true, marker_y, marker="^", color="0.12", markersize=4.0, zorder=6)
        for method, _, color, _ in METHODS:
            prediction = summaries[method]["prediction_mean"]
            ax.plot(
                prediction,
                marker_y,
                marker="v",
                color=color,
                markersize=4.0,
                markeredgecolor="white",
                markeredgewidth=0.35,
                zorder=6,
            )

        ax.set_xlim(0.0, 5.0)
        ax.set_ylim(0.0, 1.13 * ymax)
        ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.35)
        ax.tick_params(labelsize=7.0, length=2.5)
        ax.set_xlabel(r"$z_{\rm phot}$", fontsize=8.0)
        ax.set_title(
            rf"({panel_letter}) {category}" + "\n"
            + rf"{test_ids[index]}; $z_{{\rm spec}}={z_true:.3f}$, $r={r_mag[index]:.2f}$",
            fontsize=7.5,
            pad=4,
        )

        error_lines = []
        for method, label, color, _ in METHODS:
            error = summaries[method]["error_mean"]
            catastrophic_all = summaries[method]["catastrophic_all"]
            error_lines.append((label, error, catastrophic_all, color))
        for line_number, (label, error, is_catastrophic, color) in enumerate(error_lines):
            ax.text(
                0.975,
                0.94 - 0.095 * line_number,
                rf"{label}: $\Delta_z={error:.3f}$"
                + ("*" if is_catastrophic else ""),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=6.15,
                color=color,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.4),
            )

        print(
            f"({panel_letter}) {category}: index={index}, id={test_ids[index]}, "
            f"z_spec={z_true:.6f}, r={r_mag[index]:.6f}, pool={pool_size}"
        )
        for method, label, _, _ in METHODS:
            summary = summaries[method]
            print(
                f"    {label}: mean_zpred={summary['prediction_mean']:.6f}, "
                f"mean_delta_z={summary['error_mean']:.6f}"
            )

    axes[0].set_ylabel(r"$p(z_{\rm phot}\mid\mathbf{x})$", fontsize=8.0)
    legend_handles = [
        Line2D([0], [0], color=color, linestyle=linestyle, linewidth=1.6, label=label)
        for _, label, color, linestyle in METHODS
    ]
    legend_handles.extend(
        [
            Line2D([0], [0], color="0.12", marker="^", linestyle="-", markersize=4,
                   label=r"$z_{\rm spec}$"),
            Line2D([0], [0], color="0.35", marker="v", linestyle="none", markersize=4,
                   label=r"mean $\hat z$"),
        ]
    )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=5,
        fontsize=6.7,
        frameon=True,
        handlelength=2.0,
        columnspacing=1.15,
    )
    fig.text(
        0.5,
        0.09,
        rf"Curves: mean $\pm1$ SD over three repetitions; "
        rf"$*=\Delta_z>{CATASTROPHIC_THRESHOLD:.2f}$ in every repetition.",
        ha="center",
        va="bottom",
        fontsize=6.8,
    )
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 1.0), w_pad=1.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / "difficult_density_examples.png"
    pdf_path = OUT_DIR / "difficult_density_examples.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
