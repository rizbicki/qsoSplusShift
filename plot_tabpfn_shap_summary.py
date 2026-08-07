#!/usr/bin/env python3
"""
Plot saved DR6 SHAP outputs.

Example:
  python plot_tabpfn_shap_summary.py \
    results/dr6/xai/tabpfn_shap/tabpfn25_shapiq_DR6-5000_rep0_random_n100.npz
  python plot_tabpfn_shap_summary.py \
    results/dr6/xai/tabicl_shap/tabicl_quantiles_shap_DR6-full_rep0_random_n100.npz
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import shap
except ModuleNotFoundError as exc:
    missing = exc.name or "a plotting dependency"
    raise SystemExit(
        f"Missing plotting dependency `{missing}`. "
        "Run `venv/bin/python -m pip install -r requirements.txt` and retry."
    ) from exc


DEFAULT_SHAP = Path(
    "results/dr6/xai/tabpfn_shap/"
    "tabpfn25_shapiq_DR6-5000_rep0_random_n100.npz"
)


@dataclass(frozen=True)
class ShapBundle:
    values: np.ndarray
    feature_values: np.ndarray
    feature_names: list[str]
    base_values: np.ndarray | None
    predictions: np.ndarray | None
    z_test: np.ndarray | None
    test_indices: np.ndarray | None


def _source_stem(source: Path) -> str:
    suffix = "_feature_summary.csv"
    if source.name.endswith(suffix):
        return source.name[: -len(suffix)]
    return source.stem


def _metadata_path(source: Path) -> Path:
    return source.with_name(_source_stem(source) + ".json")


def _summary_path(source: Path) -> Path:
    return source.with_name(_source_stem(source) + "_feature_summary.csv")


def _shap_path(source: Path) -> Path:
    return source.with_name(_source_stem(source) + ".npz")


def _load_metadata(source: Path) -> dict:
    path = _metadata_path(source)
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def _default_output(source: Path, top_n: int, style: str, waterfall_row: int = 0) -> Path:
    if style == "bar":
        return source.with_name(f"{_source_stem(source)}_shap_bar_top{top_n}.png")
    if style == "legacy-bar":
        return source.with_name(f"{_source_stem(source)}_mean_abs_shap_top{top_n}.png")
    if style == "waterfall":
        return source.with_name(
            f"{_source_stem(source)}_shap_waterfall_row{waterfall_row}_top{top_n}.png"
        )
    return source.with_name(f"{_source_stem(source)}_shap_beeswarm_top{top_n}.png")


def _metadata_details(metadata: dict) -> str:
    details = []
    if metadata.get("n_train") is not None:
        details.append(f"n_train={metadata['n_train']:,}")
    if metadata.get("n_explain") is not None:
        details.append(f"n_explain={metadata['n_explain']:,}")
    if metadata.get("selection"):
        details.append(f"selection={metadata['selection']}")
    return ", ".join(details)


def _method_label(metadata: dict) -> str:
    return metadata.get("method") or "TabPFN-2.5"


def _validate_summary(df: pd.DataFrame, summary_csv: Path) -> pd.DataFrame:
    required = {"feature", "mean_abs_shap", "mean_shap", "std_shap"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{summary_csv} is missing required columns: {', '.join(missing)}")

    df = df.copy()
    for column in ["mean_abs_shap", "mean_shap", "std_shap"]:
        df[column] = pd.to_numeric(df[column], errors="raise")
    return df.sort_values("mean_abs_shap", ascending=False)


def _optional_array(data: np.lib.npyio.NpzFile, name: str) -> np.ndarray | None:
    if name not in data.files:
        return None
    return np.asarray(data[name])


def _validate_vector(values: np.ndarray | None, name: str, n_rows: int) -> np.ndarray | None:
    if values is None:
        return None
    values = np.asarray(values)
    if values.ndim == 0:
        return np.repeat(values.reshape(1), n_rows)
    values = np.squeeze(values)
    if values.ndim != 1 or len(values) != n_rows:
        raise ValueError(f"Expected {name} to have {n_rows} values, got shape {values.shape}")
    return values


def _load_shap_npz(shap_npz: Path) -> ShapBundle:
    with np.load(shap_npz, allow_pickle=False) as data:
        required = {"shap_values", "explained_data", "feature_names"}
        missing = sorted(required - set(data.files))
        if missing:
            raise ValueError(f"{shap_npz} is missing required arrays: {', '.join(missing)}")
        shap_values = np.asarray(data["shap_values"], dtype=np.float64)
        feature_values = np.asarray(data["explained_data"], dtype=np.float64)
        feature_names = [str(name) for name in data["feature_names"]]
        base_values = _optional_array(data, "base_values")
        predictions = _optional_array(data, "predictions")
        z_test = _optional_array(data, "z_test")
        test_indices = _optional_array(data, "test_indices")

    if shap_values.ndim != 2:
        raise ValueError(f"Expected 2D SHAP values, got shape {shap_values.shape}")
    if feature_values.shape != shap_values.shape:
        raise ValueError(
            "Expected explained_data to have the same shape as shap_values, "
            f"got {feature_values.shape} and {shap_values.shape}"
        )
    if len(feature_names) != shap_values.shape[1]:
        raise ValueError(
            f"Expected {shap_values.shape[1]} feature names, got {len(feature_names)}"
        )

    n_rows = shap_values.shape[0]
    return ShapBundle(
        values=shap_values,
        feature_values=feature_values,
        feature_names=feature_names,
        base_values=_validate_vector(base_values, "base_values", n_rows),
        predictions=_validate_vector(predictions, "predictions", n_rows),
        z_test=_validate_vector(z_test, "z_test", n_rows),
        test_indices=_validate_vector(test_indices, "test_indices", n_rows),
    )


def _make_explanation(bundle: ShapBundle) -> shap.Explanation:
    return shap.Explanation(
        values=bundle.values,
        base_values=bundle.base_values,
        data=bundle.feature_values,
        feature_names=bundle.feature_names,
    )


def _plot_title(metadata: dict, suffix: str) -> str:
    title = f"{_method_label(metadata)} SHAP {suffix}"
    details = _metadata_details(metadata)
    if details:
        title = f"{title}\n{details}"
    return title


def _main_axis() -> plt.Axes:
    fig = plt.gcf()
    if not fig.axes:
        return plt.gca()
    return fig.axes[0]


def plot_bar_summary(summary_csv: Path, output: Path, top_n: int, dpi: int) -> None:
    df = _validate_summary(pd.read_csv(summary_csv), summary_csv)
    top = df.head(top_n).sort_values("mean_abs_shap", ascending=True)
    metadata = _load_metadata(summary_csv)

    colors = ["#0072B2" if value >= 0 else "#D55E00" for value in top["mean_shap"]]
    height = max(5.0, 0.36 * len(top) + 1.8)
    fig, ax = plt.subplots(figsize=(9.5, height), constrained_layout=True)

    ax.barh(top["feature"], top["mean_abs_shap"], color=colors, alpha=0.88)
    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_ylabel("")
    title = f"{_method_label(metadata)} SHAP Feature Importance"
    details = _metadata_details(metadata)
    if details:
        title = f"{title}\n{details}"
    ax.set_title(title, pad=12)

    ax.grid(axis="x", color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    positive = plt.Line2D([0], [0], color="#0072B2", lw=7, label="mean SHAP >= 0")
    negative = plt.Line2D([0], [0], color="#D55E00", lw=7, label="mean SHAP < 0")
    ax.legend(handles=[positive, negative], loc="lower right", frameon=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


def plot_beeswarm(shap_npz: Path, output: Path, top_n: int, dpi: int) -> None:
    bundle = _load_shap_npz(shap_npz)
    metadata = _load_metadata(shap_npz)
    explanation = _make_explanation(bundle)

    height = max(5.0, 0.35 * min(top_n, len(bundle.feature_names)) + 1.5)
    plt.figure(figsize=(9.5, height))
    shap.plots.beeswarm(
        explanation,
        max_display=top_n,
        show=False,
        plot_size=None,
    )

    ax = _main_axis()
    ax.set_title(_plot_title(metadata, "Beeswarm"), pad=12)
    ax.set_xlabel("SHAP value (impact on model output)")

    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close()


def plot_bar(shap_npz: Path, output: Path, top_n: int, dpi: int) -> None:
    bundle = _load_shap_npz(shap_npz)
    metadata = _load_metadata(shap_npz)
    explanation = _make_explanation(bundle)

    height = max(4.5, 0.32 * min(top_n, len(bundle.feature_names)) + 1.8)
    plt.figure(figsize=(9.5, height))
    shap.plots.bar(explanation, max_display=top_n, show=False)

    ax = _main_axis()
    ax.set_title(_plot_title(metadata, "Feature Importance"), pad=12)

    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close()


def _normalize_row_index(row_index: int, n_rows: int) -> int:
    if row_index < 0:
        row_index += n_rows
    if row_index < 0 or row_index >= n_rows:
        raise ValueError(f"--waterfall-row must be between 0 and {n_rows - 1}")
    return row_index


def _waterfall_title(bundle: ShapBundle, metadata: dict, row_index: int) -> str:
    details = [f"explained_row={row_index}"]
    if bundle.test_indices is not None:
        details.append(f"test_index={int(bundle.test_indices[row_index])}")
    if bundle.predictions is not None:
        details.append(f"prediction={float(bundle.predictions[row_index]):.4g}")
    if bundle.z_test is not None:
        details.append(f"z_spec={float(bundle.z_test[row_index]):.4g}")

    title = f"{_method_label(metadata)} SHAP Waterfall\n" + ", ".join(details)
    metadata_details = _metadata_details(metadata)
    if metadata_details:
        title = f"{title}\n{metadata_details}"
    return title


def plot_waterfall(
    shap_npz: Path,
    output: Path,
    top_n: int,
    dpi: int,
    waterfall_row: int,
) -> None:
    bundle = _load_shap_npz(shap_npz)
    if bundle.base_values is None:
        raise ValueError(
            f"{shap_npz} does not include base_values, which are required for a waterfall plot"
        )

    row_index = _normalize_row_index(waterfall_row, bundle.values.shape[0])
    metadata = _load_metadata(shap_npz)
    explanation = _make_explanation(bundle)

    height = max(4.5, 0.32 * min(top_n, len(bundle.feature_names)) + 2.2)
    plt.figure(figsize=(9.5, height))
    shap.plots.waterfall(explanation[row_index], max_display=top_n, show=False)

    fig = plt.gcf()
    fig.set_size_inches(9.5, height)
    fig.suptitle(_waterfall_title(bundle, metadata, row_index), y=1.02)

    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_requested_styles(
    shap_npz: Path,
    output: Path | None,
    top_n: int,
    dpi: int,
    style: str,
    waterfall_row: int,
) -> list[Path]:
    styles = ["beeswarm", "waterfall"] if style == "all" else [style]
    outputs = []
    for plot_style in styles:
        plot_output = output or _default_output(shap_npz, top_n, plot_style, waterfall_row)
        if output is not None and len(styles) > 1:
            plot_output = output.with_name(
                f"{output.stem}_{plot_style}{output.suffix or '.png'}"
            )
        if plot_style == "beeswarm":
            plot_beeswarm(shap_npz, plot_output, top_n, dpi)
        elif plot_style == "waterfall":
            plot_waterfall(shap_npz, plot_output, top_n, dpi, waterfall_row)
        elif plot_style == "bar":
            plot_bar(shap_npz, plot_output, top_n, dpi)
        else:
            raise ValueError(f"Unknown plot style: {plot_style}")
        outputs.append(plot_output)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot saved DR6 SHAP outputs as beeswarm, waterfall, or bar charts."
    )
    parser.add_argument(
        "source",
        nargs="?",
        type=Path,
        default=DEFAULT_SHAP,
        help="SHAP .npz file, or feature-summary CSV for --style legacy-bar",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument(
        "--waterfall-row",
        type=int,
        default=0,
        help="Zero-based row within the explained sample to use for the waterfall plot",
    )
    parser.add_argument(
        "--style",
        choices=["all", "beeswarm", "waterfall", "bar", "legacy-bar"],
        default="all",
        help="Plot style; all saves the article-style beeswarm and waterfall plots",
    )
    args = parser.parse_args()

    if args.top_n < 1:
        raise SystemExit("--top-n must be at least 1")

    source = _summary_path(args.source) if args.style == "legacy-bar" else _shap_path(args.source)
    if not source.exists():
        kind = "Summary CSV" if args.style == "legacy-bar" else "SHAP NPZ"
        raise SystemExit(f"{kind} not found: {source}")

    if args.style == "legacy-bar":
        output = args.output or _default_output(source, args.top_n, args.style)
        plot_bar_summary(source, output, args.top_n, args.dpi)
        outputs = [output]
    else:
        outputs = _plot_requested_styles(
            shap_npz=source,
            output=args.output,
            top_n=args.top_n,
            dpi=args.dpi,
            style=args.style,
            waterfall_row=args.waterfall_row,
        )
    for output in outputs:
        print(f"Saved SHAP feature plot to {output}")


if __name__ == "__main__":
    main()
