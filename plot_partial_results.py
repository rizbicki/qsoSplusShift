#!/usr/bin/env python3
"""
Generate performance-vs-n plots and scatter plots from partial checkpoint metrics.

Scans results/cache/partial/rep*/Quasar-*_metrics.json, aggregates repetitions,
and writes plots under results/plots/partial/.

Plot types:
  - Per-metric performance vs sample size (unweighted, under noweights/)
  - Per-metric performance vs sample size (weighted, one folder per weight file)
  - Combined multi-panel figures (unweighted and weighted)
  - Scatter plots: observed vs predicted z, one panel per method, per sample size
  - Redshift heatmaps: observed vs predicted z, one panel per method, per sample size
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
except ModuleNotFoundError as exc:
    missing = exc.name or "a plotting dependency"
    raise SystemExit(
        f"Missing plotting dependency `{missing}`. "
        "Run `venv/bin/python -m pip install -r requirements.txt` and retry."
    ) from exc

from utils.io import (
    EXCLUDED_SUMMARY_METHODS,
    PER_SAMPLE_METRICS_KEY,
    aggregate_reps,
    load_per_sample_metrics_file,
    load_partial_metrics_file,
    save_per_sample_metrics_file,
)
from evaluation import compute_density_metric_components, compute_point_metric_components
from evaluation.metrics import compute_point_metrics


# ── Metric definitions ──────────────────────────────────────────────────────

METRICS_UNWEIGHTED = [
    {"key": "CDE_loss", "label": "CDE Loss", "lower_is_better": True},
    {"key": "CRPS", "label": "CRPS", "lower_is_better": True},
    {"key": "log_lik", "label": "Log-Likelihood", "lower_is_better": False},
    {"key": "PIT_KS", "label": "PIT KS Statistic", "lower_is_better": True},
    {
        "key": "coverage_90",
        "label": "Coverage (90%)",
        "lower_is_better": False,
        "hint": " (target 0.90)",
    },
    {"key": "interval_width", "label": "Interval Width (90%)", "lower_is_better": True},
    {"key": "RMSE", "label": "RMSE", "lower_is_better": True},
    {"key": "bias", "label": "Bias", "lower_is_better": True, "hint": " (target 0)"},
    {"key": "NMAD", "label": "NMAD", "lower_is_better": True},
    {"key": "outlier_0.15", "label": "Outlier Rate (0.15)", "lower_is_better": True},
    {"key": "outlier_0.30", "label": "Outlier Rate (0.30)", "lower_is_better": True},
    {"key": "fit_time", "label": "Total Runtime (s)", "lower_is_better": True},
]

METRICS_WEIGHTED = [
    {"key": "w_CDE_loss", "label": "Weighted CDE Loss", "lower_is_better": True},
    {"key": "w_CRPS", "label": "Weighted CRPS", "lower_is_better": True},
    {"key": "w_log_lik", "label": "Weighted Log-Likelihood", "lower_is_better": False},
    {
        "key": "w_coverage_90",
        "label": "Weighted Coverage (90%)",
        "lower_is_better": False,
        "hint": " (target 0.90)",
    },
    {"key": "w_interval_width", "label": "Weighted Interval Width (90%)", "lower_is_better": True},
    {"key": "w_RMSE", "label": "Weighted RMSE", "lower_is_better": True},
    {"key": "w_bias", "label": "Weighted Bias", "lower_is_better": True, "hint": " (target 0)"},
    {"key": "w_outlier_0.15", "label": "Weighted Outlier Rate (0.15)", "lower_is_better": True},
    {"key": "w_outlier_0.30", "label": "Weighted Outlier Rate (0.30)", "lower_is_better": True},
]


# ── Style configuration ─────────────────────────────────────────────────────

FOUNDATIONAL = {
    "TabPFN-2.5", "RealTabPFN-2.5", "TabICL-Quantiles",
    "TabPFN-2.5-NA", "RealTabPFN-2.5-NA", "TabICL-Quantiles-NA",
}
PARAMETRIC = {"LinGauss-Homo-Ridge", "LinGauss-Hetero-Ridge"}
NONPARAMETRIC = {"MDN", "MDN2", "Flow-Spline", "FlexCode-RF", "FlexZBoost", "CatMLP"}
POINT_ESTIMATORS = {"RF-Point", "GBM-Point"}

C_PARAM = "#1b9e77"
C_NONPAR = "#377eb8"
C_FOUND = "#e67e22"
C_POINT = "#7f7f7f"

METHOD_ORDER = [
    "LinGauss-Homo-Ridge", "LinGauss-Hetero-Ridge",
    "TabPFN-2.5", "RealTabPFN-2.5", "TabICL-Quantiles",
    "TabPFN-2.5-NA", "RealTabPFN-2.5-NA", "TabICL-Quantiles-NA",
    "MDN", "MDN2", "Flow-Spline", "FlexCode-RF", "FlexZBoost", "CatMLP",
    "RF-Point", "GBM-Point",
]

METHOD_STYLES = {
    "LinGauss-Homo-Ridge": {"color": C_PARAM, "ls": "-.", "marker": "^", "lw": 2.1, "alpha": 0.9},
    "LinGauss-Hetero-Ridge": {"color": C_PARAM, "ls": ":", "marker": "D", "lw": 2.1, "alpha": 0.9},
    "TabPFN-2.5": {"color": C_FOUND, "ls": "-", "marker": "o", "lw": 3.0, "alpha": 0.95},
    "RealTabPFN-2.5": {"color": C_FOUND, "ls": "-.", "marker": "^", "lw": 3.0, "alpha": 0.95},
    "TabICL-Quantiles": {"color": C_FOUND, "ls": ":", "marker": "D", "lw": 3.0, "alpha": 0.95},
    "TabPFN-2.5-NA": {"color": C_FOUND, "ls": (0, (6, 2)), "marker": "o", "lw": 3.0, "alpha": 0.95},
    "RealTabPFN-2.5-NA": {"color": C_FOUND, "ls": (0, (4, 2, 1, 2)), "marker": "^", "lw": 3.0, "alpha": 0.95},
    "TabICL-Quantiles-NA": {"color": C_FOUND, "ls": (0, (1, 1)), "marker": "D", "lw": 3.0, "alpha": 0.95},
    "MDN": {"color": C_NONPAR, "ls": "--", "marker": "s", "lw": 2.0, "alpha": 0.9},
    "MDN2": {"color": C_NONPAR, "ls": (0, (6, 2)), "marker": "h", "lw": 2.0, "alpha": 0.9},
    "Flow-Spline": {"color": C_NONPAR, "ls": "-.", "marker": "^", "lw": 2.0, "alpha": 0.9},
    "FlexCode-RF": {"color": C_NONPAR, "ls": ":", "marker": "D", "lw": 2.0, "alpha": 0.9},
    "FlexZBoost": {"color": C_NONPAR, "ls": (0, (3, 1, 1, 1)), "marker": "P", "lw": 2.0, "alpha": 0.9},
    "CatMLP": {"color": C_NONPAR, "ls": (0, (5, 2)), "marker": "X", "lw": 2.0, "alpha": 0.9},
    "RF-Point": {"color": C_POINT, "ls": (0, (4, 2)), "marker": "v", "lw": 1.8, "alpha": 0.85},
    "GBM-Point": {"color": C_POINT, "ls": (0, (1, 1)), "marker": "^", "lw": 1.8, "alpha": 0.85},
}

DISPLAY = {
    "TabPFN-2.5": "TabPFN 2.5",
    "RealTabPFN-2.5": "RealTabPFN 2.5",
    "TabICL-Quantiles": "TabICL Quantiles",
    "TabPFN-2.5-NA": "TabPFN 2.5 (NA)",
    "RealTabPFN-2.5-NA": "RealTabPFN 2.5 (NA)",
    "TabICL-Quantiles-NA": "TabICL Quantiles (NA)",
}


def disp(method: str) -> str:
    return DISPLAY.get(method, method)


def _key(name):
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def parse_n(dataset_name: str) -> int:
    return int(dataset_name.rsplit("-", 1)[1])


def canonical_dataset_name(dataset_name: str, full_n: int | None = None) -> str:
    if full_n is None:
        return dataset_name
    prefix, _ = dataset_name.rsplit("-", 1)
    return f"{prefix}-{min(parse_n(dataset_name), full_n)}"


def _dataset_alias_priority(dataset_name: str, canonical_name: str) -> tuple[int, int]:
    return (0 if dataset_name == canonical_name else 1, parse_n(dataset_name))


# ── Data loading ─────────────────────────────────────────────────────────────

def _filter_payload_to_selected_methods(metadata: dict, payload: dict) -> dict:
    selected_methods = metadata.get("selected_methods")
    if not isinstance(selected_methods, list):
        return payload
    return {
        method: payload[method]
        for method in selected_methods
        if method in payload
    }


def _load_or_build_per_sample_metrics(
    rep_dir: Path, dataset_name: str, method: str, z_test: np.ndarray | None
) -> dict | None:
    per_sample = load_per_sample_metrics_file(rep_dir, dataset_name, method)
    if per_sample is not None or z_test is None:
        return per_sample

    cdes_file = rep_dir / f"{dataset_name}_{_key(method)}_cdes.npy"
    zgrid_file = rep_dir / f"{dataset_name}_{_key(method)}_zgrid.npy"
    zpred_file = rep_dir / f"{dataset_name}_{_key(method)}_zpred.npy"
    if cdes_file.exists() and zgrid_file.exists():
        per_sample = compute_density_metric_components(
            np.load(cdes_file), np.load(zgrid_file), z_test
        )
    elif zpred_file.exists():
        per_sample = compute_point_metric_components(z_test, np.load(zpred_file))
    else:
        return None

    save_per_sample_metrics_file(rep_dir, dataset_name, method, per_sample)
    return per_sample


def _attach_per_sample_metrics(
    payload: dict, rep_dir: Path, dataset_name: str, z_test: np.ndarray | None
) -> dict:
    attached = {}
    for method, metrics in payload.items():
        method_metrics = dict(metrics)
        if not method_metrics.get("OOM"):
            per_sample = _load_or_build_per_sample_metrics(
                rep_dir, dataset_name, method, z_test
            )
            if per_sample is not None:
                method_metrics[PER_SAMPLE_METRICS_KEY] = per_sample
        attached[method] = method_metrics
    return attached


def _choose_active_signature(records, requested_signature="auto"):
    signature_stats = {}
    for record in records:
        signature = record["metadata"].get("run_signature")
        if not signature:
            continue
        stats = signature_stats.setdefault(
            signature, {"count": 0, "latest_mtime": 0.0}
        )
        stats["count"] += 1
        stats["latest_mtime"] = max(stats["latest_mtime"], record["mtime"])

    if requested_signature not in (None, "auto"):
        if requested_signature not in signature_stats:
            raise ValueError(
                f"Run signature {requested_signature} was not found under the partial directory"
            )
        return requested_signature, signature_stats

    if not signature_stats:
        return None, signature_stats

    chosen_signature = max(
        signature_stats.items(),
        key=lambda item: (item[1]["latest_mtime"], item[1]["count"]),
    )[0]
    return chosen_signature, signature_stats

def load_partial_results(
    partial_dir: Path, full_n: int | None = None, run_signature: str = "auto",
    test_weights: np.ndarray | None = None,
    z_test: np.ndarray | None = None,
) -> tuple[dict, int, dict[str, list[str]], dict, dict[str, list[dict]]]:
    per_dataset = defaultdict(list)
    dataset_aliases = defaultdict(set)
    scatter_sources = defaultdict(list)
    records = []

    for rep_dir in sorted(partial_dir.glob("rep*")):
        if not rep_dir.is_dir():
            continue
        for metrics_file in sorted(rep_dir.glob("*_metrics.json")):
            raw_dataset_name = metrics_file.name[: -len("_metrics.json")]
            dataset_name = canonical_dataset_name(raw_dataset_name, full_n)
            metadata, payload = load_partial_metrics_file(metrics_file)
            payload = _filter_payload_to_selected_methods(metadata, payload)
            records.append({
                "rep_dir": rep_dir.name,
                "rep_path": rep_dir,
                "path": metrics_file,
                "raw_dataset_name": raw_dataset_name,
                "dataset_name": dataset_name,
                "metadata": metadata,
                "payload": payload,
                "mtime": metrics_file.stat().st_mtime,
            })

    selected_signature, signature_stats = _choose_active_signature(
        records, requested_signature=run_signature
    )
    if selected_signature is None:
        selected_records = records
        ignored_records = []
    else:
        selected_records = [
            record for record in records
            if record["metadata"].get("run_signature") == selected_signature
        ]
        ignored_records = [
            record for record in records
            if record["metadata"].get("run_signature") != selected_signature
        ]

    for record in selected_records:
        record["payload"] = _attach_per_sample_metrics(
            record["payload"], record["rep_path"], record["raw_dataset_name"], z_test
        )

    selection_info = {
        "selected_signature": selected_signature,
        "signature_stats": signature_stats,
        "total_files": len(records),
        "used_files": len(selected_records),
        "ignored_files": len(ignored_records),
        "ignored_legacy_files": sum(
            1 for record in ignored_records
            if not record["metadata"].get("run_signature")
        ),
    }

    for rep_dir_name in sorted({record["rep_dir"] for record in selected_records}):
        rep_results = {}
        rep_records = [
            record for record in selected_records
            if record["rep_dir"] == rep_dir_name
        ]
        for record in rep_records:
            raw_dataset_name = record["raw_dataset_name"]
            dataset_name = record["dataset_name"]
            payload = record["payload"]
            dataset_aliases[dataset_name].add(raw_dataset_name)
            existing = rep_results.get(dataset_name)
            if existing is None:
                rep_results[dataset_name] = record
            else:
                chosen_name = existing["raw_dataset_name"]
                if _dataset_alias_priority(
                    raw_dataset_name, dataset_name
                ) < _dataset_alias_priority(chosen_name, dataset_name):
                    rep_results[dataset_name] = record
        for dataset_name, chosen_record in rep_results.items():
            per_dataset[dataset_name].append(chosen_record["payload"])
            scatter_sources[dataset_name].append(chosen_record)

    aggregated = {}
    for dataset_name, per_rep_results in per_dataset.items():
        agg = aggregate_reps(per_rep_results, test_weights=test_weights)
        if agg:
            aggregated[dataset_name] = agg

    ordered = dict(sorted(aggregated.items(), key=lambda item: parse_n(item[0])))
    ordered_aliases = {
        dataset_name: sorted(dataset_aliases[dataset_name], key=parse_n)
        for dataset_name in ordered
    }
    ordered_scatter_sources = {
        dataset_name: scatter_sources.get(dataset_name, [])
        for dataset_name in ordered
    }
    return (
        ordered,
        len(selected_records),
        ordered_aliases,
        selection_info,
        ordered_scatter_sources,
    )


def get_series(method: str, metric_key: str, datasets: list[str], results: dict):
    vals, ses, ns = [], [], []
    for dataset_name in datasets:
        dataset_metrics = results.get(dataset_name, {})
        method_metrics = dataset_metrics.get(method)
        if not method_metrics or method_metrics.get("OOM"):
            continue
        value = method_metrics.get(metric_key)
        if value is None:
            continue
        vals.append(float(value))
        ses.append(float(method_metrics.get(f"{metric_key}_se") or 0.0))
        ns.append(parse_n(dataset_name))
    return ns, vals, ses


def available_methods(metric_key: str, datasets: list[str], results: dict) -> list[str]:
    return [
        method for method in METHOD_ORDER
        if method not in EXCLUDED_SUMMARY_METHODS
        and get_series(method, metric_key, datasets, results)[0]
    ]


def fmt_n(value: int) -> str:
    if value >= 1_000_000 and value % 1_000_000 == 0:
        return f"{value // 1_000_000}M"
    if value >= 1_000 and value % 1_000 == 0:
        return f"{value // 1_000}K"
    return str(value)


def place_labels(ax, series, label_x, fontsize, min_gap, *, stack_down=False):
    if not series:
        return
    series = sorted(series, key=lambda item: item[0], reverse=stack_down)
    placed = []
    for y_raw, x_src, label, color in series:
        y = y_raw
        for _ in range(len(placed) + 1):
            for prev_y in placed:
                if abs(y - prev_y) < min_gap:
                    if stack_down:
                        y = prev_y - min_gap
                    else:
                        y = prev_y - min_gap if y < prev_y else prev_y + min_gap
        placed.append(y)
        needs_arrow = abs(y - y_raw) > min_gap * 0.08 or x_src < label_x * 0.92
        ax.annotate(
            label, xy=(x_src, y_raw), xytext=(label_x, y),
            fontsize=fontsize, color=color, va="center", ha="left",
            fontweight="bold", clip_on=False,
            arrowprops=(
                dict(arrowstyle="-", color=color, lw=0.6, alpha=0.55,
                     connectionstyle="arc3,rad=0.0")
                if needs_arrow else None
            ),
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=color,
                      lw=0.7, alpha=0.9),
            annotation_clip=False,
        )


# ── Performance-vs-n panel ───────────────────────────────────────────────────

def draw_panel(
    ax, metric_key, metric_label, lower_is_better,
    datasets, all_ns, results, *,
    title_prefix, fs_tick=18, fs_axis=22, fs_label=14, fs_legend=16,
    show_xlabel=True, show_legend=True, panel_tag=None,
    label_gap_factor=1.0, xtick_rotation=0, metric_hint=None,
):
    plotted_values = []
    label_series = []
    max_n = max(all_ns)
    min_n = min(all_ns)
    x_label = max_n * 1.08

    methods_used = available_methods(metric_key, datasets, results)
    for method in methods_used:
        ns, vals, ses = get_series(method, metric_key, datasets, results)
        style = METHOD_STYLES.get(method, {"color": "black", "ls": "-", "marker": "o", "lw": 2.0, "alpha": 0.9})
        plotted_values.extend(vals)
        arr_v = np.array(vals, dtype=float)
        arr_se = np.array(ses, dtype=float)
        ax.fill_between(ns, arr_v - arr_se, arr_v + arr_se,
                        color=style["color"], alpha=0.10, zorder=4)
        ax.plot(ns, vals, color=style["color"], lw=style["lw"],
                ls=style["ls"], marker=style["marker"], ms=5.8,
                zorder=7 if method in FOUNDATIONAL else 5,
                alpha=style["alpha"])
        if ns[-1] < max_n:
            ax.plot(ns[-1], vals[-1], "x", color=style["color"],
                    ms=8, mew=2.0, zorder=9)
        label_series.append((vals[-1], ns[-1], disp(method), style["color"]))

    ax.set_xscale("log")
    ax.set_xticks(all_ns)
    ax.set_xticklabels([fmt_n(n) for n in all_ns], fontsize=fs_tick,
                       rotation=xtick_rotation,
                       ha="right" if xtick_rotation else "center")
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    if show_xlabel:
        ax.set_xlabel("Sample size (n)", fontsize=fs_axis)
    if metric_hint is not None:
        direction_hint = metric_hint
    else:
        direction_hint = " (lower better)" if lower_is_better else " (higher better)"
    ax.set_ylabel(metric_label + direction_hint, fontsize=fs_axis)
    ax.tick_params(labelsize=fs_tick)
    ax.grid(alpha=0.25, linewidth=0.8)

    if not plotted_values:
        return

    y_min, y_max = min(plotted_values), max(plotted_values)
    y_pad = 0.18 * (y_max - y_min + 1e-9)
    y_lo, y_hi = y_min - y_pad, y_max + y_pad
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlim(left=max(100, min_n / 1.5), right=max_n * 2.9)

    y_range = abs(y_hi - y_lo)
    min_gap = y_range * 0.05 * label_gap_factor
    place_labels(ax, label_series, label_x=x_label, fontsize=fs_label,
                 min_gap=min_gap, stack_down=not lower_is_better)

    if show_legend:
        legend_handles = []
        has_incomplete = any(
            get_series(m, metric_key, datasets, results)[0][-1] < max_n
            for m in methods_used
        ) if methods_used else False
        for method in methods_used:
            style = METHOD_STYLES.get(method, {"color": "black", "ls": "-",
                                               "marker": "o", "lw": 2.0, "alpha": 0.9})
            legend_handles.append(
                Line2D([0], [0], color=style["color"], lw=style["lw"],
                       ls=style["ls"], marker=style["marker"], ms=5,
                       label=disp(method)))
        if has_incomplete:
            legend_handles.append(
                Line2D([0], [0], color="gray", lw=0, marker="x",
                       ms=8, mew=2.0, label="last available n"))
        ax.legend(handles=legend_handles, loc="center left",
                  bbox_to_anchor=(1.01, 0.5), fontsize=fs_legend,
                  framealpha=0.93, borderpad=0.7, handlelength=2.4)

    if panel_tag is not None:
        ax.text(0.02, 0.97, panel_tag, transform=ax.transAxes,
                fontsize=fs_label + 2, fontweight="bold", va="top")

    ax.set_title(f"{title_prefix}: {metric_label}",
                 fontsize=21, fontweight="bold", pad=12)


# ── Individual metric plots ──────────────────────────────────────────────────

def make_plot(metric_cfg, datasets, results, output_dir, title_prefix, suffix=""):
    fig, ax = plt.subplots(figsize=(13, 9))
    draw_panel(ax, metric_cfg["key"], metric_cfg["label"],
               metric_cfg["lower_is_better"], datasets,
               [parse_n(d) for d in datasets], results,
               title_prefix=title_prefix,
               metric_hint=metric_cfg.get("hint"))
    fig.tight_layout()
    stem = f"perf_vs_n_{metric_cfg['key'].lower()}{suffix}"
    fig.savefig(output_dir / f"{stem}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# ── Combined multi-panel figure ──────────────────────────────────────────────

def make_combined_figure(metrics_list, datasets, results, output_dir,
                         title_prefix, filename, suptitle_suffix=""):
    n_metrics = len(metrics_list)
    n_cols = 3
    n_rows = (n_metrics + n_cols - 1) // n_cols
    all_ns = [parse_n(d) for d in datasets]

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13 * n_cols, 9 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes_flat = [axes]
    elif n_rows == 1 or n_cols == 1:
        axes_flat = list(axes)
    else:
        axes_flat = axes.flatten()

    tags = [f"({chr(ord('a') + i)})" for i in range(n_metrics)]
    for i, (ax, metric_cfg, tag) in enumerate(zip(axes_flat, metrics_list, tags)):
        last_row_start = (n_rows - 1) * n_cols
        draw_panel(
            ax, metric_cfg["key"], metric_cfg["label"],
            metric_cfg["lower_is_better"], datasets, all_ns, results,
            title_prefix=title_prefix,
            fs_tick=16, fs_axis=18, fs_label=12, fs_legend=14,
            show_xlabel=i >= last_row_start,
            show_legend=i == 0,
            panel_tag=tag, label_gap_factor=0.9, xtick_rotation=30,
            metric_hint=metric_cfg.get("hint"),
        )

    for ax in axes_flat[n_metrics:]:
        ax.set_visible(False)

    fig.suptitle(f"{title_prefix} — All Metrics vs Sample Size{suptitle_suffix}",
                 fontsize=26, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Scatter plots: observed vs predicted ─────────────────────────────────────

def _find_zpred_files(dataset_sources: list[dict]):
    """Find z_pred files referenced by the selected partial-metrics sources."""
    method_files = defaultdict(list)
    for source in sorted(dataset_sources, key=lambda item: item["rep_dir"]):
        dataset_name = source["raw_dataset_name"]
        rep_dir = source["rep_path"]
        for method_name in source["payload"]:
            method_key = _key(method_name)
            zpred_path = rep_dir / f"{dataset_name}_{method_key}_zpred.npy"
            if zpred_path.exists():
                method_files[method_key].append(zpred_path)
    return method_files


def _method_key_to_name(method_key: str) -> str:
    """Reverse the _key() transform as best we can."""
    # Known mappings
    key_map = {_key(m): m for m in METHOD_ORDER}
    return key_map.get(method_key, method_key)


def _redshift_axis_limit(z_test: np.ndarray) -> float:
    z_true = np.asarray(z_test, dtype=float).ravel()
    z_true = z_true[np.isfinite(z_true)]
    if z_true.size == 0:
        return 5.0
    return max(float(z_true.max()), 5.0)


def _load_redshift_pair(
    z_test: np.ndarray,
    zpred_path: Path,
    dataset_name: str,
    method_name: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    z_true = np.asarray(z_test, dtype=float).ravel()
    z_pred = np.asarray(np.load(zpred_path), dtype=float).ravel()
    if z_true.shape != z_pred.shape:
        print(
            f"  [warn] Skipping {dataset_name}/{method_name}: "
            f"z_test has {z_true.size} rows but {zpred_path.name} has {z_pred.size}"
        )
        return None

    finite = np.isfinite(z_true) & np.isfinite(z_pred)
    if not np.any(finite):
        print(f"  [warn] Skipping {dataset_name}/{method_name}: no finite predictions")
        return None
    return z_true[finite], z_pred[finite]


def _redshift_metric_text(z_true: np.ndarray, z_pred: np.ndarray) -> str:
    metrics = compute_point_metrics(z_true, z_pred)
    return (
        f"RMSE = {metrics['RMSE']:.4f}\n"
        f"NMAD = {metrics['NMAD']:.4f}\n"
        f"bias = {metrics['bias']:.4f}\n"
        f"out0.15 = {metrics['outlier_0.15'] * 100:.1f}%\n"
        f"out0.30 = {metrics['outlier_0.30'] * 100:.1f}%"
    )


def make_scatter_plots(datasets: list[str],
                       scatter_sources: dict[str, list[dict]], output_dir: Path,
                       title_prefix: str, z_test: np.ndarray | None):
    """Create observed-vs-predicted scatter plots for each dataset (sample size).

    For each dataset, creates a figure with one panel per method.
    Uses the first available repetition's z_pred.
    """
    if z_test is None:
        print("  [warn] Could not load z_test for scatter plots; skipping")
        return

    for dataset_name in datasets:
        method_files = _find_zpred_files(scatter_sources.get(dataset_name, []))
        if not method_files:
            continue

        # Order methods
        methods_ordered = []
        for m in METHOD_ORDER:
            mk = _key(m)
            if mk in method_files:
                methods_ordered.append((m, mk))

        n_methods = len(methods_ordered)
        if n_methods == 0:
            continue

        n_cols = min(4, n_methods)
        n_rows = (n_methods + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(5.5 * n_cols, 5 * n_rows),
                                 squeeze=False)

        n_train = parse_n(dataset_name)
        z_max = _redshift_axis_limit(z_test)

        for idx, (method_name, method_key) in enumerate(methods_ordered):
            row, col = divmod(idx, n_cols)
            ax = axes[row][col]

            # Load first rep's z_pred
            zpred_path = method_files[method_key][0]
            redshift_pair = _load_redshift_pair(
                z_test, zpred_path, dataset_name, method_name
            )
            if redshift_pair is None:
                ax.set_axis_off()
                ax.set_title(disp(method_name), fontsize=12, fontweight="bold")
                ax.text(0.5, 0.5, "No valid z_pred", transform=ax.transAxes,
                        ha="center", va="center", fontsize=10)
                continue
            z_true, z_pred = redshift_pair

            style = METHOD_STYLES.get(method_name, {"color": "black"})
            ax.scatter(z_true, z_pred, s=1.5, alpha=0.3,
                       color=style["color"], rasterized=True)
            ax.plot([0, z_max], [0, z_max], 'k--', lw=0.8, alpha=0.5)
            ax.set_xlim(0, z_max)
            ax.set_ylim(0, z_max)
            ax.set_aspect('equal')
            ax.set_title(disp(method_name), fontsize=12, fontweight="bold")
            ax.tick_params(labelsize=9)
            if row == n_rows - 1:
                ax.set_xlabel("Observed z", fontsize=11)
            if col == 0:
                ax.set_ylabel("Predicted z", fontsize=11)
            ax.grid(alpha=0.2)

        # Hide unused axes
        for idx in range(n_methods, n_rows * n_cols):
            row, col = divmod(idx, n_cols)
            axes[row][col].set_visible(False)

        fig.suptitle(
            f"{title_prefix}: Observed vs Predicted (n_train={fmt_n(n_train)})",
            fontsize=16, fontweight="bold")
        fig.tight_layout()
        fig.savefig(output_dir / f"scatter_{dataset_name}.png",
                    dpi=180, bbox_inches="tight")
        plt.close(fig)


def make_redshift_heatmap_plots(datasets: list[str],
                                scatter_sources: dict[str, list[dict]],
                                output_dir: Path, title_prefix: str,
                                z_test: np.ndarray | None):
    """Create log-count hexbin heatmaps of observed vs predicted redshift."""
    if z_test is None:
        print("  [warn] Could not load z_test for redshift heatmaps; skipping")
        return

    for dataset_name in datasets:
        method_files = _find_zpred_files(scatter_sources.get(dataset_name, []))
        if not method_files:
            continue

        methods_ordered = []
        for m in METHOD_ORDER:
            mk = _key(m)
            if mk in method_files:
                methods_ordered.append((m, mk))

        n_methods = len(methods_ordered)
        if n_methods == 0:
            continue

        n_cols = min(4, n_methods)
        n_rows = (n_methods + n_cols - 1) // n_cols
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(5.8 * n_cols, 5.2 * n_rows),
            squeeze=False,
            constrained_layout=True,
        )

        n_train = parse_n(dataset_name)
        z_max = _redshift_axis_limit(z_test)
        hexbins = []
        used_axes = []

        for idx, (method_name, method_key) in enumerate(methods_ordered):
            row, col = divmod(idx, n_cols)
            ax = axes[row][col]

            zpred_path = method_files[method_key][0]
            redshift_pair = _load_redshift_pair(
                z_test, zpred_path, dataset_name, method_name
            )
            if redshift_pair is None:
                ax.set_axis_off()
                ax.set_title(disp(method_name), fontsize=12, fontweight="bold")
                ax.text(0.5, 0.5, "No valid z_pred", transform=ax.transAxes,
                        ha="center", va="center", fontsize=10)
                continue
            z_true, z_pred = redshift_pair

            hb = ax.hexbin(
                z_true, z_pred,
                gridsize=80,
                extent=(0, z_max, 0, z_max),
                cmap="inferno",
                mincnt=1,
                norm=LogNorm(vmin=1),
                rasterized=True,
            )
            hexbins.append(hb)
            used_axes.append(ax)

            ax.plot([0, z_max], [0, z_max], "w--", lw=0.9, alpha=0.85)
            ax.set_xlim(0, z_max)
            ax.set_ylim(0, z_max)
            ax.set_aspect("equal")
            ax.set_title(disp(method_name), fontsize=12, fontweight="bold")
            ax.tick_params(labelsize=9)
            if row == n_rows - 1:
                ax.set_xlabel("Observed z", fontsize=11)
            if col == 0:
                ax.set_ylabel("Estimated z", fontsize=11)
            ax.text(
                0.04, 0.96, _redshift_metric_text(z_true, z_pred),
                transform=ax.transAxes,
                fontsize=8,
                va="top",
                color="white",
                bbox=dict(boxstyle="round,pad=0.25", fc="black",
                          ec="none", alpha=0.62),
            )

        for idx in range(n_methods, n_rows * n_cols):
            row, col = divmod(idx, n_cols)
            axes[row][col].set_visible(False)

        if not hexbins:
            plt.close(fig)
            continue

        count_arrays = [
            np.asarray(hb.get_array(), dtype=float)
            for hb in hexbins
            if hb.get_array().size
        ]
        if not count_arrays:
            plt.close(fig)
            continue
        max_count = max(float(np.nanmax(counts)) for counts in count_arrays)
        common_norm = LogNorm(vmin=1, vmax=max_count if max_count > 1 else 1.01)
        for hb in hexbins:
            hb.set_norm(common_norm)
        cbar = fig.colorbar(hexbins[-1], ax=used_axes, shrink=0.84, pad=0.01)
        cbar.set_label("Count", fontsize=11)
        cbar.ax.tick_params(labelsize=9)

        fig.suptitle(
            f"{title_prefix}: Observed vs Estimated Redshift Heatmap "
            f"(n_train={fmt_n(n_train)})",
            fontsize=16,
            fontweight="bold",
        )
        fig.savefig(output_dir / f"redshift_heatmap_{dataset_name}.png",
                    dpi=180, bbox_inches="tight")
        plt.close(fig)


def _safe_slug(raw: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw)).strip("_")
    return slug or "default"


def _weight_scheme_slug(weights_file: Path) -> str:
    name = Path(weights_file).name
    stem = name[:-4] if name.endswith(".npz") else Path(name).stem
    if stem == "test_weights":
        return "default"
    if stem.startswith("test_weights_"):
        return _safe_slug(stem[len("test_weights_"):])
    return _safe_slug(stem)


def _unique_name(base: str, used: set[str]) -> str:
    name = base
    i = 2
    while name in used:
        name = f"{base}_{i}"
        i += 1
    used.add(name)
    return name


def _discover_weight_files(benchmark_output_dir: Path,
                           weights_file_arg: str | None) -> list[Path]:
    """Return weight files to plot.

    The default ``auto`` mode plots every computed ``test_weights*.npz`` scheme.
    Passing ``none`` disables weighted plots, and passing a path or comma-
    separated paths limits plotting to those files.
    """
    if weights_file_arg in (None, "auto"):
        return sorted(
            path for path in Path(benchmark_output_dir).glob("test_weights*.npz")
            if path.exists()
        )

    raw = str(weights_file_arg).strip()
    if raw.lower() in {"none", "no", "false", "off"}:
        return []

    return [Path(part.strip()) for part in raw.split(",") if part.strip()]


def _load_weights_payload(weights_file: Path) -> dict[str, np.ndarray]:
    """Load arrays from either a normal .npz archive or an unpacked .npz dir."""
    weights_file = Path(weights_file)
    if weights_file.is_dir():
        files = sorted(weights_file.glob("*.npy"))
        if not files:
            raise ValueError(f"{weights_file} is a directory with no .npy arrays")
        return {
            path.stem: np.load(path, allow_pickle=False)
            for path in files
        }

    with np.load(weights_file, allow_pickle=True) as data:
        return {
            key: np.asarray(data[key])
            for key in data.files
        }


def _align_array_by_test_ids(values: np.ndarray, saved_ids: np.ndarray,
                             target_ids: np.ndarray, label: str
                             ) -> tuple[np.ndarray, bool]:
    values = np.asarray(values, dtype=np.float64)
    saved_ids = np.asarray(saved_ids, dtype=str)
    target_ids = np.asarray(target_ids, dtype=str)

    if len(values) != len(saved_ids):
        raise ValueError(
            f"{label} stores {len(values)} values but {len(saved_ids)} test IDs"
        )
    if len(np.unique(saved_ids)) != len(saved_ids):
        raise ValueError(f"{label} contains duplicate saved test IDs")
    if len(np.unique(target_ids)) != len(target_ids):
        raise ValueError("Current test split contains duplicate test IDs")

    saved_index = {obj_id: i for i, obj_id in enumerate(saved_ids)}
    target_id_set = set(target_ids.tolist())
    missing = [obj_id for obj_id in target_ids if obj_id not in saved_index]
    extras = [obj_id for obj_id in saved_ids if obj_id not in target_id_set]
    if missing or extras:
        raise ValueError(
            f"{label} test IDs do not match the current test split "
            f"(missing={len(missing)}, extra={len(extras)})"
        )

    aligned = values[[saved_index[obj_id] for obj_id in target_ids]]
    return aligned, not np.array_equal(saved_ids, target_ids)


def _load_test_weights_for_plots(weights_file: Path, test_ids: np.ndarray
                                 ) -> tuple[np.ndarray, bool]:
    """Load and align normalized weights for plotting.

    This mirrors utils.load_test_weights, with one extra convenience: it can
    also read an accidentally unpacked .npz directory containing .npy members.
    """
    payload = _load_weights_payload(weights_file)
    if "weights_norm" in payload:
        weights = np.asarray(payload["weights_norm"], dtype=np.float64)
    elif "weights" in payload:
        weights = np.asarray(payload["weights"], dtype=np.float64)
    else:
        raise ValueError(
            f"Weights file {weights_file} must contain `weights_norm` or `weights`"
        )

    saved_ids = (
        np.asarray(payload["test_ids"], dtype=str)
        if "test_ids" in payload else None
    )
    if saved_ids is None:
        if len(weights) != len(test_ids):
            raise ValueError(
                f"Weight length {len(weights)} != test set {len(test_ids)}"
            )
        reordered = False
    else:
        weights, reordered = _align_array_by_test_ids(
            weights, saved_ids, test_ids, str(weights_file)
        )

    if not np.all(np.isfinite(weights)):
        raise ValueError(f"Weights file {weights_file} contains non-finite values")
    if np.any(weights < 0):
        raise ValueError(f"Weights file {weights_file} contains negative weights")
    weight_sum = float(weights.sum())
    if weight_sum <= 0:
        raise ValueError(f"Weights file {weights_file} sums to zero")

    return weights / weight_sum, reordered


def _strip_weighted_metrics(results: dict) -> dict:
    """Remove cached weighted scalars from the no-weight aggregate view."""
    stripped = {}
    for dataset_name, dataset_metrics in results.items():
        stripped[dataset_name] = {}
        for method, metrics in dataset_metrics.items():
            if not isinstance(metrics, dict):
                stripped[dataset_name][method] = metrics
                continue
            stripped[dataset_name][method] = {
                key: value
                for key, value in metrics.items()
                if not key.startswith("w_")
            }
    return stripped


def _has_any_metric(results: dict, metric_keys: list[str]) -> bool:
    for ds_data in results.values():
        for m_data in ds_data.values():
            if m_data.get("OOM"):
                continue
            if any(m_data.get(key) is not None for key in metric_keys):
                return True
    return False


def make_weights_histogram(weights_file: Path, output_dir: Path,
                           title_prefix: str) -> bool:
    """Create a histogram of the saved normalized importance weights."""
    if not weights_file.exists():
        print(f"  No weights file found at {weights_file}; skipping weight histogram")
        return False

    try:
        weight_data = _load_weights_payload(weights_file)
    except Exception as exc:
        print(f"  [warn] Could not load {weights_file}; skipping histogram ({exc})")
        return False

    raw_weights = (
        np.asarray(weight_data["weights"], dtype=float)
        if "weights" in weight_data else None
    )
    weights_norm = (
        np.asarray(weight_data["weights_norm"], dtype=float)
        if "weights_norm" in weight_data else None
    )
    if raw_weights is None and weights_norm is None:
        print(
            f"  Weights file {weights_file} does not contain `weights` "
            "or `weights_norm`; skipping weight histogram"
        )
        return False

    weights = weights_norm if weights_norm is not None else raw_weights

    finite_mask = np.isfinite(weights)
    weights = weights[finite_mask]
    if raw_weights is not None:
        raw_weights = raw_weights[finite_mask]
    if weights_norm is not None:
        weights_norm = weights_norm[finite_mask]
    if weights.size == 0:
        print(f"  Weights file {weights_file} has no finite entries; skipping histogram")
        return False

    if weights_norm is None:
        weight_sum = float(weights.sum())
        if weight_sum <= 0:
            print(f"  Weights file {weights_file} has non-positive total weight; skipping histogram")
            return False
        weights = weights / weight_sum
        weights_norm = weights
    else:
        weights = weights_norm

    n_bins = min(45, max(15, int(np.sqrt(weights.size))))
    positive_weights = np.all(weights > 0)
    if positive_weights and weights.min() < weights.max():
        bins = np.geomspace(weights.min(), weights.max(), n_bins)
    else:
        bins = n_bins

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.hist(
        weights,
        bins=bins,
        color=C_NONPAR,
        alpha=0.82,
        edgecolor="white",
        linewidth=0.8,
    )

    mean_w = float(np.mean(weights))
    median_w = float(np.median(weights))
    ess = float((weights.sum() ** 2) / np.sum(weights ** 2))
    ax.axvline(mean_w, color=C_FOUND, ls="--", lw=2.2,
               label=f"mean = {mean_w:.3g}")
    ax.axvline(median_w, color=C_PARAM, ls="-.", lw=2.2,
               label=f"median = {median_w:.3g}")

    ax.set_xlabel(
        "Normalized importance weight $w_i = \\beta(x_i) / \\sum_j \\beta(x_j)$",
        fontsize=16,
    )
    ax.set_ylabel("Number of test quasars", fontsize=16)
    ax.set_title(
        f"{title_prefix}: Normalized Test-Set Importance Weights",
        fontsize=18,
        fontweight="bold",
        pad=12,
    )
    ax.grid(alpha=0.22, linewidth=0.8)
    ax.tick_params(labelsize=13)
    ax.legend(framealpha=0.92, fontsize=12)
    if positive_weights and weights.min() < weights.max():
        ax.set_xscale("log")

    stats_lines = [
        f"n = {weights.size}",
        f"n_eff = {ess:.1f}",
        f"n_eff / n = {ess / weights.size:.3f}",
        f"min = {weights.min():.3g}",
        f"max = {weights.max():.3g}",
    ]
    if weights_norm is not None:
        stats_lines.append(f"sum(weights_norm) = {weights_norm.sum():.3f}")
    ax.text(
        0.98, 0.97, "\n".join(stats_lines),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", alpha=0.9),
    )

    fig.tight_layout()
    fig.savefig(output_dir / "weights_histogram.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Plot performance curves and scatter plots from partial checkpoints.")
    parser.add_argument("--partial-dir", default=None,
                        help="Partial metrics directory (auto-detected if None)")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory for plots (auto-detected if None)")
    parser.add_argument(
        "--weights-file",
        default="auto",
        help=(
            "Weights file path, comma-separated paths, 'none', or 'auto' to "
            "plot every results/dr6/test_weights*.npz scheme."
        ),
    )
    parser.add_argument(
        "--run-signature",
        default="auto",
        help=(
            "Specific run signature to plot, or 'auto' to select the most "
            "recent signed run and ignore incompatible checkpoints."
        ),
    )
    parser.add_argument("--title-prefix", default="S-PLUS TabShift")
    args = parser.parse_args()

    # Auto-detect paths based on dataset
    if args.partial_dir is None:
        args.partial_dir = "results/dr6/cache/partial"
    if args.output_dir is None:
        args.output_dir = "results/dr6/plots/partial"

    partial_dir = Path(args.partial_dir)
    output_dir = Path(args.output_dir)
    benchmark_output_dir = (
        partial_dir.parent.parent
        if len(partial_dir.parents) >= 2
        else partial_dir.parent
    )
    weights_files = _discover_weight_files(benchmark_output_dir, args.weights_file)

    output_dir.mkdir(parents=True, exist_ok=True)
    noweights_dir = output_dir / "noweights"
    noweights_dir.mkdir(parents=True, exist_ok=True)

    if not partial_dir.exists():
        raise SystemExit(f"Partial directory not found: {partial_dir}")

    full_n_train = None
    z_test = None
    test_ids = None
    try:
        from data_loader_dr6 import load_quasar_data_dr6
        _, z_train_full, _, z_test, _, test_ids = load_quasar_data_dr6()
        full_n_train = len(z_train_full)
    except Exception as exc:
        print(
            "  [warn] Could not load data for true sample-size capping; "
            f"oversized cached labels will be left as-is ({exc})"
        )

    results_raw, metrics_files, dataset_aliases, selection_info, scatter_sources = load_partial_results(
        partial_dir, full_n=full_n_train, run_signature=args.run_signature,
        test_weights=None, z_test=z_test,
    )
    if not results_raw:
        raise SystemExit(f"No partial metrics found under {partial_dir}")

    results = _strip_weighted_metrics(results_raw)
    datasets = list(results.keys())

    # ── Unweighted metric plots ──
    for metric_cfg in METRICS_UNWEIGHTED:
        make_plot(metric_cfg, datasets, results, noweights_dir, args.title_prefix)
    make_combined_figure(METRICS_UNWEIGHTED, datasets, results, noweights_dir,
                         args.title_prefix, "combined_unweighted.png")

    # ── Scatter plots ──
    make_scatter_plots(
        datasets, scatter_sources, noweights_dir,
        args.title_prefix, z_test
    )
    make_redshift_heatmap_plots(
        datasets, scatter_sources, noweights_dir,
        args.title_prefix, z_test
    )

    used_plot_dirs = {"noweights"}
    used_scheme_keys = set()
    weight_results = {}
    weight_metadata = {}
    weighted_metric_keys = [metric_cfg["key"] for metric_cfg in METRICS_WEIGHTED]
    for weights_file in weights_files:
        scheme_key = _unique_name(_weight_scheme_slug(weights_file), used_scheme_keys)
        plot_dir_name = _unique_name(f"weights_{scheme_key}", used_plot_dirs)
        weights_output_dir = output_dir / plot_dir_name
        weights_output_dir.mkdir(parents=True, exist_ok=True)

        metadata = {
            "weights_file": str(weights_file),
            "plot_dir": plot_dir_name,
        }
        weight_metadata[scheme_key] = metadata
        make_weights_histogram(weights_file, weights_output_dir, args.title_prefix)

        if test_ids is None:
            metadata["error"] = "Could not load current test IDs"
            print(
                f"  [warn] Could not aggregate weighted metrics for "
                f"{weights_file}: current test IDs are unavailable"
            )
            continue

        try:
            test_weights, weights_reordered = _load_test_weights_for_plots(
                weights_file, test_ids
            )
        except Exception as exc:
            metadata["error"] = str(exc)
            print(f"  [warn] Could not load weights from {weights_file}: {exc}")
            continue

        metadata["weights_reordered"] = bool(weights_reordered)
        reorder_msg = " (reordered to current test IDs)" if weights_reordered else ""
        print(f"Loaded bootstrap weights from {weights_file}{reorder_msg}")

        weighted_results, _, _, _, _ = load_partial_results(
            partial_dir, full_n=full_n_train, run_signature=args.run_signature,
            test_weights=test_weights, z_test=z_test,
        )
        if not weighted_results:
            metadata["error"] = "No partial metrics found for this weighting scheme"
            continue

        weight_results[scheme_key] = weighted_results
        if _has_any_metric(weighted_results, weighted_metric_keys):
            for metric_cfg in METRICS_WEIGHTED:
                make_plot(metric_cfg, list(weighted_results.keys()),
                          weighted_results, weights_output_dir,
                          args.title_prefix, suffix="_weighted")
            make_combined_figure(
                METRICS_WEIGHTED, list(weighted_results.keys()),
                weighted_results, weights_output_dir,
                args.title_prefix, "combined_weighted.png",
                suptitle_suffix=f" ({scheme_key} Weights)",
            )
        else:
            print(
                f"  No weighted metrics found for {weights_file}; "
                "skipping weighted plots"
            )

    aggregated_json = output_dir / "partial_results_aggregated.json"
    aggregate_payload = {
        "_metadata": {
            "schema_version": 2,
            "partial_dir": str(partial_dir),
            "plot_dir": str(output_dir),
            "noweights_plot_dir": "noweights",
            "run_signature": args.run_signature,
            "selected_signature": selection_info.get("selected_signature"),
            "metrics_files": metrics_files,
            "weight_schemes": weight_metadata,
        },
        "noweights": results,
        "weights": weight_results,
    }
    with open(aggregated_json, "w") as f:
        json.dump(aggregate_payload, f, indent=2)

    selected_signature = selection_info.get("selected_signature")
    if selected_signature is not None:
        print(f"Using run signature: {selected_signature}")
        if selection_info.get("ignored_files"):
            print(
                "Ignored incompatible partial files: "
                f"{selection_info['ignored_files']} "
                f"(including {selection_info['ignored_legacy_files']} legacy/unsigned file(s))"
            )
    elif selection_info.get("total_files"):
        print("No signed partial checkpoints found; using all legacy-compatible files")

    print(f"Loaded {metrics_files} partial metric file(s) from {partial_dir}")
    print(f"Aggregated {len(datasets)} dataset(s)")
    print(f"Wrote aggregate metrics to {aggregated_json}")
    print(f"Saved plots to {output_dir}")


if __name__ == "__main__":
    main()
