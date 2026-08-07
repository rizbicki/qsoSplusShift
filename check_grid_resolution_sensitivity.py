"""Post-hoc grid-coarsening check for the DR6 paper.

This script uses the retained 200-point conditional-density caches from the
full-training experiment.  It linearly resamples each density onto a coarser
grid over the same support, then recomputes the unweighted metrics.  This is a
discretization/downsampling check; it does not rerun native model inference and
cannot detect structure narrower than the retained grid.

Run from the repository root:

    ./venv/bin/python check_grid_resolution_sensitivity.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

from data_loader_dr6 import load_quasar_data_dr6
from evaluation.metrics import compute_all_metrics
from utils.io import load_per_sample_metrics_pkl_file


METHODS = [
    "LinGauss-Homo-Ridge",
    "LinGauss-Hetero-Ridge",
    "FlexZBoost",
    "MDN",
    "MDN2",
    "Flow-Spline",
    "TabPFN-2.5",
    "RealTabPFN-2.5",
    "TabICL-Quantiles",
]

METRICS = [
    "CDE_loss",
    "log_lik",
    "CRPS",
    "PIT_KS",
    "coverage_90",
    "RMSE",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Coarsen retained DR6 densities and recompute paper metrics."
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("results/dr6/cache/partial"))
    parser.add_argument("--sample-size", type=int, default=121626)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--coarse-grid", type=int, default=100)
    return parser.parse_args()


def load_run(cache_dir, rep, random_state, dataset_name, method):
    rep_dir = cache_dir / f"rep{rep}_rs{random_state}"
    cached = load_per_sample_metrics_pkl_file(rep_dir, dataset_name, method)
    if cached is None:
        return None
    cdes, z_grid, _, _ = cached
    if cdes is None or z_grid is None:
        return None
    return np.asarray(cdes), np.asarray(z_grid)


def common_repetitions(cache_dir, random_state, dataset_name):
    repetitions = []
    for rep_dir in sorted(cache_dir.glob(f"rep*_rs{random_state}")):
        rep_text = rep_dir.name.split("_", 1)[0]
        try:
            rep = int(rep_text.removeprefix("rep"))
        except ValueError:
            continue
        if all(
            load_run(cache_dir, rep, random_state, dataset_name, method) is not None
            for method in METHODS
        ):
            repetitions.append(rep)
    return repetitions


def coarsen(cdes, z_grid, n_grid):
    if n_grid < 2 or n_grid >= len(z_grid):
        raise ValueError(
            f"--coarse-grid must be between 2 and {len(z_grid) - 1}; got {n_grid}"
        )
    coarse_grid = np.linspace(z_grid[0], z_grid[-1], n_grid)
    interpolate = interp1d(
        z_grid,
        cdes,
        axis=1,
        kind="linear",
        bounds_error=False,
        fill_value=0.0,
        assume_sorted=True,
    )
    return np.asarray(interpolate(coarse_grid)), coarse_grid


def main():
    args = parse_args()
    dataset_name = f"DR6-{args.sample_size}"
    repetitions = common_repetitions(
        args.cache_dir, args.random_state, dataset_name
    )
    if not repetitions:
        raise FileNotFoundError(
            "No repetitions contain retained density caches for every paper method."
        )

    _, _, _, z_test, _, _ = load_quasar_data_dr6()
    results = {}
    fine_size = None

    print(f"Dataset: {dataset_name}")
    print(f"Common retained repetitions: {repetitions}")

    for method in METHODS:
        per_grid = {"fine": [], "coarse": []}
        for rep in repetitions:
            cdes, z_grid = load_run(
                args.cache_dir, rep, args.random_state, dataset_name, method
            )
            if fine_size is None:
                fine_size = len(z_grid)
            elif len(z_grid) != fine_size:
                raise ValueError(
                    f"Inconsistent retained grid length for {method}, repetition {rep}"
                )

            coarse_cdes, coarse_grid = coarsen(cdes, z_grid, args.coarse_grid)
            per_grid["fine"].append(compute_all_metrics(cdes, z_grid, z_test))
            per_grid["coarse"].append(
                compute_all_metrics(coarse_cdes, coarse_grid, z_test)
            )

        results[method] = {
            grid: {
                metric: float(np.mean([run[metric] for run in runs]))
                for metric in METRICS
            }
            for grid, runs in per_grid.items()
        }

    print(f"Comparison: retained {fine_size}-point grid -> {args.coarse_grid}-point grid")
    print()
    print("Method\t" + "\t".join(f"delta_{metric}" for metric in METRICS))
    for method in METHODS:
        deltas = [
            results[method]["coarse"][metric] - results[method]["fine"][metric]
            for metric in METRICS
        ]
        print(method + "\t" + "\t".join(f"{delta:+.8g}" for delta in deltas))

    print()
    print("Maximum absolute change in the across-repetition mean:")
    for metric in METRICS:
        changes = {
            method: abs(
                results[method]["coarse"][metric]
                - results[method]["fine"][metric]
            )
            for method in METHODS
        }
        method = max(changes, key=changes.get)
        print(f"  {metric}: {changes[method]:.8g} ({method})")

    for grid, label in [("fine", fine_size), ("coarse", args.coarse_grid)]:
        ranking = sorted(METHODS, key=lambda method: results[method][grid]["CDE_loss"])
        print(f"CDE-loss ranking on {label}-point grid: {', '.join(ranking)}")


if __name__ == "__main__":
    main()
