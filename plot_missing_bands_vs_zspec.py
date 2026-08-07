#!/usr/bin/env python3
"""Plot the number of missing photometric bands versus spectroscopic redshift."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


REPO = Path(__file__).resolve().parent
DATA_DIR = REPO / "data" / "dr6"
OUT_DIR = REPO / "results" / "dr6" / "plots"


def load_spectroscopic_sample(columns):
    """Load the full spectroscopic sample, with a split-file fallback."""
    full_path = DATA_DIR / "spec_full.csv"
    if full_path.exists():
        return pd.read_csv(full_path, usecols=columns)

    return pd.concat(
        [
            pd.read_csv(DATA_DIR / "spec_train.csv", usecols=columns),
            pd.read_csv(DATA_DIR / "spec_test.csv", usecols=columns),
        ],
        ignore_index=True,
    )


def main():
    with (DATA_DIR / "metadata.json").open() as handle:
        metadata = json.load(handle)

    splus_bands = [
        name
        for name in metadata["feature_columns"]
        if name.startswith("mag_psf_") and "." not in name
    ]
    ancillary_bands = ["W1", "W2", "FUVmag", "NUVmag"]
    bands = splus_bands + ancillary_bands
    sentinel = metadata["missing_sentinel"]

    data = load_spectroscopic_sample(["z", *bands])
    finite_z = np.isfinite(data["z"].to_numpy())
    data = data.loc[finite_z].reset_index(drop=True)

    values = data[bands]
    missing = values.isna() | values.eq(sentinel)
    n_missing = missing.sum(axis=1).to_numpy()
    z_spec = data["z"].to_numpy()

    # Fixed-width redshift bins; each heatmap column is normalized separately.
    z_edges = np.arange(0.0, 7.0 + 0.1, 0.1)
    missing_edges = np.arange(-0.5, len(bands) + 1.5, 1.0)
    counts, _, _ = np.histogram2d(z_spec, n_missing, bins=[z_edges, missing_edges])
    objects_per_bin = counts.sum(axis=1)
    fractions = np.divide(
        counts,
        objects_per_bin[:, None],
        out=np.full_like(counts, np.nan),
        where=objects_per_bin[:, None] > 0,
    )

    z_centers = (z_edges[:-1] + z_edges[1:]) / 2
    missing_values = np.arange(len(bands) + 1)
    mean_missing = np.divide(
        counts @ missing_values,
        objects_per_bin,
        out=np.full_like(objects_per_bin, np.nan, dtype=float),
        where=objects_per_bin > 0,
    )

    populated = fractions[np.isfinite(fractions) & (fractions > 0)]
    color_max = np.quantile(populated, 0.98) if populated.size else 1.0

    fig, ax = plt.subplots(figsize=(10.2, 5.8), constrained_layout=True)
    mesh = ax.pcolormesh(
        z_edges,
        missing_edges,
        fractions.T * 100,
        cmap="viridis",
        norm=Normalize(vmin=0, vmax=color_max * 100),
        shading="flat",
        rasterized=True,
    )

    sufficiently_populated = objects_per_bin >= 20
    ax.plot(
        z_centers[sufficiently_populated],
        mean_missing[sufficiently_populated],
        color="white",
        linewidth=3.4,
        zorder=3,
    )
    ax.plot(
        z_centers[sufficiently_populated],
        mean_missing[sufficiently_populated],
        color="#d62728",
        linewidth=1.8,
        label=r"Mean per bin ($N \geq 20$)",
        zorder=4,
    )

    colorbar = fig.colorbar(mesh, ax=ax, pad=0.02, extend="max")
    colorbar.set_label("Objects in redshift bin (%)", fontsize=11)

    ax.set(
        xlim=(z_edges[0], z_edges[-1]),
        ylim=(missing_edges[0], missing_edges[-1]),
        xlabel=r"Spectroscopic redshift, $z_{\rm spec}$",
        ylabel="Number of missing bands",
        title="Missing photometric bands versus spectroscopic redshift",
    )
    ax.set_yticks(np.arange(0, len(bands) + 1, 2))
    ax.grid(axis="x", color="white", alpha=0.18, linewidth=0.6)
    ax.legend(loc="upper right", frameon=True)
    ax.text(
        0.012,
        0.025,
        f"N = {len(data):,}  |  16 bands: 12 S-PLUS + W1, W2, FUV, and NUV",
        transform=ax.transAxes,
        fontsize=9.5,
        color="white",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "black", "alpha": 0.65, "edgecolor": "none"},
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / "missing_bands_vs_zspec.png"
    pdf_path = OUT_DIR / "missing_bands_vs_zspec.pdf"
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()
