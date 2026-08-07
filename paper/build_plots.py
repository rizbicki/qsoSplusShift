#!/usr/bin/env python3
"""Generate cleaner publication plots for the paper.

We produce publication PNGs in paper/fig/, including:
  - cde_vs_n_unweighted.png
  - cde_vs_n_weighted_largest_alpha.png
  - rmse_vs_n_unweighted.png
  - rmse_vs_n_weighted_largest_alpha.png
  - rmse_vs_zbin_alt.png
  - mag_r_performance_top3.png
  - mag_r_performance_top3_outlier15.png
  - density_examples_pfn2_flexzboost_spline.png
  - pit_hist_top3_full.png
  - pit_pp_top3_full.png
  - pit_pp_weight_comparison_full.png
"""
import json
import os
import pickle
import re
import sys
from pathlib import Path

# Allow importing project-level modules from the repo root
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

JSON_PATH = REPO / 'results/dr6/plots/partial/partial_results_aggregated.json'
OUT = REPO / 'paper/fig'
OUT.mkdir(exist_ok=True, parents=True)
CACHE = REPO / 'results/dr6/cache/partial'

FONT_SCALE = 1.18
AXIS_LABEL_FONTSIZE = 13 * FONT_SCALE
TICK_LABEL_FONTSIZE = 11 * FONT_SCALE
LEGEND_FONTSIZE = 10 * FONT_SCALE
WEIGHT_KEY = 'ess_0p3'
WEIGHT_TITLE = 'Importance-weighted {metric} ($\\alpha \\simeq 0.36$, ESS target $30\\%$)'

SAMPLE_SIZES = ['DR6-500', 'DR6-1000', 'DR6-5000', 'DR6-50000', 'DR6-121626']
N_VALUES = [500, 1000, 5000, 50000, 121626]
FULL_SAMPLE = SAMPLE_SIZES[-1]

_FULL_BENCHMARK_HINT = (
    "The publication figures require the complete benchmark on the real DR6\n"
    "data; the synthetic smoke test cannot produce them. See "
    "DATA_AVAILABILITY.md."
)


def _load_aggregate():
    """Load the aggregate, failing legibly when it is absent or incomplete."""
    if not JSON_PATH.exists():
        raise SystemExit(
            f"Aggregate not found: {JSON_PATH}\n"
            "Run the benchmark and aggregation first:\n"
            "  python run_experiment_dr6.py --sample-sizes 500,1000,5000,50000,full "
            "--n-reps 5 --device cuda\n"
            "  python plot_partial_results.py\n"
            f"{_FULL_BENCHMARK_HINT}"
        )

    with open(JSON_PATH) as fh:
        agg = json.load(fh)

    missing_top = [key for key in ('noweights', 'weights') if key not in agg]
    if missing_top:
        raise SystemExit(
            f"{JSON_PATH} is missing top-level key(s): {', '.join(missing_top)}.\n"
            "Regenerate it with: python plot_partial_results.py"
        )

    missing_sizes = [key for key in SAMPLE_SIZES if key not in agg['noweights']]
    if missing_sizes:
        raise SystemExit(
            f"{JSON_PATH} lacks the paper training size(s): "
            f"{', '.join(missing_sizes)}\n"
            f"(found: {', '.join(sorted(agg['noweights'])) or 'none'})\n"
            "Run the full benchmark, then re-aggregate:\n"
            "  python run_experiment_dr6.py --sample-sizes 500,1000,5000,50000,full "
            "--n-reps 5 --device cuda\n"
            "  python plot_partial_results.py\n"
            f"{_FULL_BENCHMARK_HINT}"
        )

    if WEIGHT_KEY not in agg['weights']:
        raise SystemExit(
            f"{JSON_PATH} has no '{WEIGHT_KEY}' weighting scheme "
            f"(found: {', '.join(sorted(agg['weights'])) or 'none'}).\n"
            "Compute the ESS-target weights, then re-aggregate:\n"
            "  python compute_weights_dr6.py --ess-target-frac 0.30 --device cuda\n"
            "  python plot_partial_results.py"
        )

    return agg


AGG = _load_aggregate()

# Pretty labels
PRETTY = {
    'LinGauss-Homo-Ridge': 'LinGauss (homo)',
    'LinGauss-Hetero-Ridge': 'LinGauss (hetero)',
    'FlexZBoost': 'FlexZBoost',
    'MDN': 'MDN',
    'MDN2': 'MDN (deep)',
    'Flow-Spline': 'Flow-Spline',
    'TabPFN-2.5': 'TabPFN 2.5',
    'RealTabPFN-2.5': 'RealTabPFN 2.5',
    'TabICL-Quantiles': 'TabICL',
    'RF-Point': 'RF-Point',
    'GBM-Point': 'GBM-Point',
}

# Group methods into families and colour them
FAMILY = {
    'LinGauss-Homo-Ridge': 'linear',
    'LinGauss-Hetero-Ridge': 'linear',
    'FlexZBoost': 'tree',
    'RF-Point': 'tree',
    'GBM-Point': 'tree',
    'MDN': 'neural',
    'MDN2': 'neural',
    'Flow-Spline': 'neural',
    'TabPFN-2.5': 'foundation',
    'RealTabPFN-2.5': 'foundation',
    'TabICL-Quantiles': 'foundation',
}

COLOR = {
    'linear':      '#2ca02c',
    'tree':        '#7f7f7f',
    'neural':      '#1f77b4',
    'foundation':  '#d62728',
}

LINESTYLE = {
    'LinGauss-Homo-Ridge':   ':',
    'LinGauss-Hetero-Ridge': '--',
    'FlexZBoost':            '-',
    'RF-Point':              '--',
    'GBM-Point':             ':',
    'MDN':                   '-',
    'MDN2':                  '--',
    'Flow-Spline':           ':',
    'TabPFN-2.5':            '-',
    'RealTabPFN-2.5':        '--',
    'TabICL-Quantiles':      ':',
}

MARKER = {
    'LinGauss-Homo-Ridge':   's',
    'LinGauss-Hetero-Ridge': 'D',
    'FlexZBoost':            'o',
    'RF-Point':              '^',
    'GBM-Point':             'v',
    'MDN':                   'o',
    'MDN2':                  's',
    'Flow-Spline':           'D',
    'TabPFN-2.5':            'o',
    'RealTabPFN-2.5':        's',
    'TabICL-Quantiles':      'D',
}


def get_curve(method, metric, source, n_keys=SAMPLE_SIZES):
    vals, ses = [], []
    for nk in n_keys:
        node = source[nk].get(method, {})
        v = node.get(metric)
        s = node.get(metric + '_se')
        vals.append(v)
        ses.append(s if s is not None else 0.0)
    return vals, ses


def cache_key(method):
    return re.sub(r"[^a-zA-Z0-9_-]", "_", method)


def plot_metric(metric, source, methods, ylabel, outfile, title=None,
                lower_better=True):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for m in methods:
        vals, ses = get_curve(m, metric, source)
        # Skip if all None
        xs, ys, eys = [], [], []
        for x, v, s in zip(N_VALUES, vals, ses):
            if v is None:
                continue
            xs.append(x); ys.append(v); eys.append(s if s else 0.0)
        if not xs:
            continue
        family = FAMILY[m]
        ax.errorbar(
            xs, ys, yerr=eys,
            label=PRETTY[m],
            color=COLOR[family],
            linestyle=LINESTYLE[m],
            marker=MARKER[m],
            markersize=6,
            linewidth=1.8,
            alpha=0.95,
            capsize=2,
        )
    ax.set_xscale('log')
    ax.set_xticks(N_VALUES)
    ax.set_xticklabels(['500', '1K', '5K', '50K', '122K'])
    ax.minorticks_off()
    ax.set_xlabel('Training-set size $n_{\\mathrm{train}}$', fontsize=AXIS_LABEL_FONTSIZE)
    arrow = '(lower better)' if lower_better else '(higher better)'
    ax.set_ylabel(f'{ylabel} {arrow}', fontsize=AXIS_LABEL_FONTSIZE)
    if title:
        ax.set_title(title, fontsize=AXIS_LABEL_FONTSIZE)
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
    # Legend grouped by family
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc='center left',
              bbox_to_anchor=(1.02, 0.5),
              fontsize=LEGEND_FONTSIZE, frameon=True, ncol=1)
    fig.tight_layout()
    fig.savefig(outfile, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Wrote', outfile)


def rank_full_sample_density_methods(metric='CDE_loss'):
    """Return density methods ranked by full-sample unweighted performance."""
    rows = []
    for method, values in AGG['noweights'][FULL_SAMPLE].items():
        val = values.get(metric)
        if val is None:
            continue
        rows.append((float(val), method))
    return [method for _, method in sorted(rows)]


def load_pit_reps(method, z_test, dataset_name=FULL_SAMPLE):
    """Load PIT values for all available reps of a method.

    Prefer a saved PIT array if future caches contain one; otherwise reconstruct
    it from the cached density sidecar used by the benchmark resume path.
    Returns ``(rep_name, pit_values)`` pairs.
    """
    import numpy as np
    from evaluation.metrics import eval_pit

    pit_reps = []
    method_key = cache_key(method)
    for rep_dir in sorted(CACHE.glob('rep*_rs42')):
        npz_path = rep_dir / f'{dataset_name}_{method_key}_per_sample_metrics.npz'
        if npz_path.exists():
            pit_vals = None
            with np.load(npz_path, allow_pickle=False) as data:
                for pit_key in ('PIT', 'pit', 'pit_values'):
                    if pit_key in data.files:
                        pit_vals = np.asarray(data[pit_key], dtype=float)
                        break
            if pit_vals is not None and len(pit_vals) == len(z_test):
                pit_reps.append((rep_dir.name, pit_vals))
                continue
            if pit_vals is not None:
                print(
                    f'  [warn] Ignoring PIT cache with length {len(pit_vals)} '
                    f'for {method} in {rep_dir.name}; expected {len(z_test)}'
                )

        pkl_path = rep_dir / f'{dataset_name}_{method_key}_per_sample_metrics.pkl'
        if not pkl_path.exists():
            continue
        try:
            with pkl_path.open('rb') as f:
                payload = pickle.load(f)
            cdes = payload.get('cdes')
            zgrid = payload.get('zgrid')
            if cdes is None or zgrid is None:
                continue
            pit_reps.append((rep_dir.name, eval_pit(cdes, zgrid, z_test)))
        except Exception as exc:
            print(f'  [warn] Could not compute PIT for {method} in {rep_dir.name}: {exc}')

    return pit_reps


def load_cached_run(rep_dir, dataset_name, method):
    """Load cached densities/predictions for one method, with zpred fallback."""
    method_key = cache_key(method)
    pkl_path = rep_dir / f'{dataset_name}_{method_key}_per_sample_metrics.pkl'
    if pkl_path.exists():
        try:
            with pkl_path.open('rb') as f:
                payload = pickle.load(f)
            if isinstance(payload, dict):
                return {
                    'cdes': payload.get('cdes'),
                    'zgrid': payload.get('zgrid'),
                    'zpred': payload.get('zpred'),
                }
        except Exception as exc:
            print(f'  [warn] Could not read cached run for {method} in {rep_dir.name}: {exc}')

    zpred_path = rep_dir / f'{dataset_name}_{method_key}_zpred.npy'
    if zpred_path.exists():
        import numpy as np
        return {'cdes': None, 'zgrid': None, 'zpred': np.load(zpred_path)}
    return None


def common_cached_run_rep(method_requirements, dataset_name=FULL_SAMPLE):
    """Return the first rep with all requested cached method outputs."""
    for rep_dir in sorted(CACHE.glob('rep*_rs42')):
        cached = {}
        ok = True
        for method, needs_density in method_requirements:
            run = load_cached_run(rep_dir, dataset_name, method)
            if run is None or run.get('zpred') is None:
                ok = False
                break
            if needs_density and (run.get('cdes') is None or run.get('zgrid') is None):
                ok = False
                break
            cached[method] = run
        if ok:
            return rep_dir, cached
    return None, {}


def select_pit_top3_full(z_test):
    """Select the three best full-sample density methods with PIT inputs."""
    ranked_methods = rank_full_sample_density_methods()
    selected = []
    skipped = []
    for method in ranked_methods:
        pit_reps = load_pit_reps(method, z_test)
        if not pit_reps:
            skipped.append(method)
            continue
        selected.append((method, pit_reps))
        if len(selected) == 3:
            break

    if skipped:
        print(
            '  [warn] Missing raw PIT inputs for '
            + ', '.join(PRETTY.get(m, m) for m in skipped)
            + '; used the next ranked cached method(s).'
        )
    if len(selected) < 3:
        print('  [warn] Fewer than three methods have cached PIT values')
    return selected


def common_pit_rep(selected):
    """Return one repetition name available for every selected PIT method."""
    common = None
    for _, pit_reps in selected:
        rep_names = {rep_name for rep_name, _ in pit_reps}
        common = rep_names if common is None else common & rep_names
    if not common:
        return None
    return sorted(common)[0]


def select_pit_hist_methods_full(z_test):
    """Select PIT histogram methods in the paper-facing order."""
    method_order = ['TabPFN-2.5', 'Flow-Spline', 'FlexZBoost', 'MDN2']
    selected = []
    missing = []
    for method in method_order:
        pit_reps = load_pit_reps(method, z_test)
        if pit_reps:
            selected.append((method, pit_reps))
        else:
            missing.append(method)
    if missing:
        print(
            '  [warn] Missing raw PIT inputs for '
            + ', '.join(PRETTY.get(m, m) for m in missing)
        )
    return selected


def plot_pit_hist_top3_full():
    """PIT histograms for selected full-sample density methods."""
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from data_loader_dr6 import load_quasar_data_dr6
    from evaluation.metrics import eval_pit_ks

    os.chdir(REPO)  # data_loader_dr6 uses relative paths from repo root
    _, _, _, z_test, _, _ = load_quasar_data_dr6()

    selected = select_pit_hist_methods_full(z_test)
    if len(selected) < 4:
        print('  [warn] Skipping PIT histogram')
        return
    rep_name = common_pit_rep(selected)
    if rep_name is None:
        print('  [warn] No common PIT repetition across selected methods; skipping PIT histogram')
        return

    bins = np.linspace(0.0, 1.0, 31)
    centers = 0.5 * (bins[:-1] + bins[1:])
    bin_width = bins[1] - bins[0]
    width = (bins[1] - bins[0]) * 0.90

    panel_data = []
    for method, pit_reps in selected:
        pit = dict(pit_reps)[rep_name]
        counts = np.histogram(pit, bins=bins)[0]
        n_pit = len(pit)
        prop = counts / n_pit
        hist = prop / bin_width
        hist_se = np.sqrt(prop * (1.0 - prop) / n_pit) / bin_width
        pit_ks = AGG['noweights'][FULL_SAMPLE][method].get('PIT_KS')
        if pit_ks is None:
            pit_ks = float(eval_pit_ks(pit))
        cde = AGG['noweights'][FULL_SAMPLE][method].get('CDE_loss')
        panel_data.append({
            'method': method,
            'hist': hist,
            'hist_se': hist_se,
            'n_pit': n_pit,
            'pit_ks': float(pit_ks),
            'cde': cde,
        })
    # Order panels by calibration quality: best PIT-KS first
    panel_data.sort(key=lambda d: d['pit_ks'])

    # 95% pointwise binomial envelope around uniform density: under
    # PIT ~ Uniform(0,1), each bin has expected proportion = bin_width and
    # SE sqrt(p(1-p)/n) / bin_width on the density scale.
    n_pit = panel_data[0]['n_pit']
    p_uniform = bin_width
    se_uniform = np.sqrt(p_uniform * (1.0 - p_uniform) / n_pit) / bin_width
    band_lo = 1.0 - 1.96 * se_uniform
    band_hi = 1.0 + 1.96 * se_uniform

    max_height = float(max(
        np.nanmax(d['hist'] + d['hist_se']) for d in panel_data
    ))
    max_height = max(max_height, band_hi)

    FS = 1.525  # 22% larger than the previous local font scale
    title_fs   = AXIS_LABEL_FONTSIZE * 1.2 * FS
    label_fs   = AXIS_LABEL_FONTSIZE * FS
    subtitle_fs = LEGEND_FONTSIZE * FS
    tick_fs    = TICK_LABEL_FONTSIZE * FS
    legend_fs  = LEGEND_FONTSIZE * FS

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.2), sharex=True, sharey=True)
    axes = axes.ravel()
    for idx, (ax, d) in enumerate(zip(axes, panel_data)):
        method = d['method']
        color = COLOR[FAMILY[method]]
        ax.axhspan(band_lo, band_hi, color='0.85', alpha=0.7, lw=0, zorder=0)
        ax.bar(
            centers, d['hist'], width=width,
            color=color, alpha=0.78, edgecolor='white', linewidth=0.7,
            zorder=2,
        )
        ax.errorbar(
            centers, d['hist'], yerr=d['hist_se'], fmt='none',
            ecolor='0.25', elinewidth=0.7, capsize=1.0, zorder=3,
        )
        ax.axhline(1.0, color='black', lw=1.2, ls=':', zorder=4)

        title = PRETTY.get(method, method)
        ax.set_title(title, fontsize=label_fs, pad=30)
        ax.text(
            0.5, 1.035,
            f"CDE {d['cde']:.3f}  |  PIT-KS {d['pit_ks']:.3f}",
            transform=ax.transAxes, ha='center', va='bottom',
            fontsize=subtitle_fs,
            clip_on=False,
        )
        if idx >= 2:
            ax.set_xlabel('PIT value', fontsize=label_fs)
        if idx % 2 == 0:
            ax.set_ylabel('Density', fontsize=label_fs)
        ax.set_xlim(0.0, 1.0)
        ax.grid(True, axis='y', alpha=0.3, linestyle=':')
        ax.tick_params(labelsize=tick_fs)

    axes[0].set_ylim(0, max_height * 1.18)

    legend_handles = [
        Line2D([0], [0], color='black', lw=1.2, ls=':', label='Uniform density (= 1)'),
        Patch(facecolor='0.85', edgecolor='none', alpha=0.7,
              label=r'95% pointwise band under $\mathrm{Uniform}(0,1)$'),
        Line2D([0], [0], marker='|', color='0.25', lw=0, markersize=8,
               markeredgewidth=0.9, label=r'$\pm 1$ SE per bin'),
    ]
    fig.legend(
        handles=legend_handles, loc='upper center',
        bbox_to_anchor=(0.5, 0.965), ncol=3,
        fontsize=legend_fs, frameon=False,
        handlelength=2.2, columnspacing=1.6,
    )
    fig.suptitle(
        'PIT histograms',
        fontsize=title_fs,
        y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])

    out = OUT / 'pit_hist_top3_full.png'
    fig.savefig(out, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Wrote', out)


def plot_pit_pp_top3_full():
    """P-P plot comparing PIT empirical CDFs against Uniform(0, 1)."""
    import numpy as np
    from data_loader_dr6 import load_quasar_data_dr6

    os.chdir(REPO)  # data_loader_dr6 uses relative paths from repo root
    _, _, _, z_test, _, _ = load_quasar_data_dr6()

    selected = select_pit_top3_full(z_test)
    if len(selected) < 3:
        print('  [warn] Skipping PIT P-P plot')
        return

    grid = np.linspace(0.0, 1.0, 401)
    fig, ax = plt.subplots(figsize=(6.2, 5.8))
    ax.plot(
        grid, grid,
        color='black', ls=':', lw=1.8,
        label='Uniform',
        zorder=1,
    )

    for method, pit_reps in selected:
        ecdf_reps = []
        for _, pit in pit_reps:
            pit_sorted = np.sort(pit)
            ecdf_reps.append(
                np.searchsorted(pit_sorted, grid, side='right') / len(pit_sorted)
            )
        ecdf_mean = np.vstack(ecdf_reps).mean(axis=0)
        pit_ks = AGG['noweights'][FULL_SAMPLE][method].get('PIT_KS')
        pit_ks_label = f'{pit_ks:.3f}' if pit_ks is not None else 'NA'
        ax.plot(
            grid, ecdf_mean,
            color=COLOR[FAMILY[method]],
            ls=LINESTYLE[method],
            lw=2.6,
            label=f'{PRETTY.get(method, method)} (KS {pit_ks_label})',
            zorder=2,
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('Uniform CDF', fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel('Empirical PIT CDF', fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_title(
        'PIT P-P plot',
        fontsize=AXIS_LABEL_FONTSIZE,
    )
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
    ax.legend(fontsize=LEGEND_FONTSIZE, frameon=True, loc='lower right')
    fig.tight_layout()

    out = OUT / 'pit_pp_top3_full.png'
    fig.savefig(out, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Wrote', out)


def _weighted_pit_ecdf(pit, weights, grid):
    """Evaluate the weighted empirical CDF of PIT values on ``grid``."""
    import numpy as np

    pit = np.asarray(pit, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if pit.ndim != 1 or weights.ndim != 1 or len(pit) != len(weights):
        raise ValueError('PIT values and weights must be one-dimensional and aligned')
    if not np.all(np.isfinite(pit)) or not np.all(np.isfinite(weights)):
        raise ValueError('PIT values and weights must be finite')
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError('PIT weights must be non-negative with positive sum')

    order = np.argsort(pit)
    pit_sorted = pit[order]
    weight_sorted = weights[order] / weights.sum()
    cumulative = np.cumsum(weight_sorted)
    positions = np.searchsorted(pit_sorted, grid, side='right') - 1
    ecdf = np.zeros_like(grid, dtype=float)
    keep = positions >= 0
    ecdf[keep] = cumulative[positions[keep]]
    return ecdf


def _weighted_pit_ks(pit, weights):
    """Two-sided KS distance between a weighted PIT ECDF and Uniform(0, 1)."""
    import numpy as np

    pit = np.asarray(pit, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(pit)
    pit_sorted = pit[order]
    weight_sorted = weights[order] / weights.sum()
    cumulative = np.cumsum(weight_sorted)
    d_plus = np.max(cumulative - pit_sorted)
    d_minus = np.max(pit_sorted - (cumulative - weight_sorted))
    return float(max(d_plus, d_minus))


def plot_pit_weight_comparison_full():
    """Compare PIT calibration before and after importance weighting.

    The comparison uses only repetitions for which retained density arrays are
    available for every displayed method.  It diagnoses sensitivity to shifts
    in observed covariates; it does not test the covariate-shift assumption.
    """
    import numpy as np
    from data_loader_dr6 import load_quasar_data_dr6
    from utils.io import load_test_weights

    os.chdir(REPO)  # data_loader_dr6 uses relative paths from repo root
    _, _, _, z_test, _, test_ids = load_quasar_data_dr6()

    methods = [
        'TabPFN-2.5', 'RealTabPFN-2.5', 'TabICL-Quantiles',
        'FlexZBoost', 'MDN2', 'Flow-Spline',
    ]
    pit_by_method = {
        method: dict(load_pit_reps(method, z_test))
        for method in methods
    }
    common_reps = set.intersection(*(
        set(rep_values) for rep_values in pit_by_method.values()
    ))
    if not common_reps:
        print('  [warn] No common retained repetitions for weighted PIT comparison')
        return
    common_reps = sorted(common_reps)

    tempered_path = REPO / 'results/dr6/test_weights_ess_0p3.npz'
    raw_path = REPO / 'results/dr6/test_weights.npz'
    tempered_weights, _ = load_test_weights(tempered_path, test_ids)
    raw_weights, _ = load_test_weights(raw_path, test_ids)
    schemes = [
        ('Unweighted', np.ones(len(z_test)), '#333333', '-'),
        (r'Tempered ($\alpha\simeq0.36$)', tempered_weights, '#0072B2', '--'),
        (r'Raw ($\alpha=1$)', raw_weights, '#D55E00', '-.'),
    ]

    grid = np.linspace(0.0, 1.0, 401)
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.4), sharex=True, sharey=True)
    axes = axes.ravel()

    for panel_index, (ax, method) in enumerate(zip(axes, methods)):
        ks_summary = []
        for label, weights, color, linestyle in schemes:
            rep_ecdfs = []
            rep_ks = []
            for rep_name in common_reps:
                pit = pit_by_method[method][rep_name]
                rep_ecdfs.append(_weighted_pit_ecdf(pit, weights, grid))
                rep_ks.append(_weighted_pit_ks(pit, weights))
            rep_ecdfs = np.vstack(rep_ecdfs)
            ecdf_mean = rep_ecdfs.mean(axis=0)
            ecdf_sd = rep_ecdfs.std(axis=0, ddof=1) if len(rep_ecdfs) > 1 else None
            ax.plot(
                grid, ecdf_mean, color=color, ls=linestyle, lw=2.2,
                label=label, zorder=3,
            )
            if ecdf_sd is not None:
                ax.fill_between(
                    grid,
                    np.maximum(0.0, ecdf_mean - ecdf_sd),
                    np.minimum(1.0, ecdf_mean + ecdf_sd),
                    color=color, alpha=0.08, lw=0, zorder=2,
                )
            ks_summary.append(float(np.mean(rep_ks)))

        ax.plot(grid, grid, color='0.65', ls=':', lw=1.4, zorder=1)
        ax.set_title(PRETTY[method], fontsize=AXIS_LABEL_FONTSIZE)
        ax.text(
            0.03, 0.97,
            'PIT--KS: ' + ' / '.join(f'{value:.3f}' for value in ks_summary),
            transform=ax.transAxes, ha='left', va='top',
            fontsize=TICK_LABEL_FONTSIZE * 0.87,
            bbox=dict(facecolor='white', edgecolor='0.85', alpha=0.88, pad=2.5),
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.22, linestyle=':')
        ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
        if panel_index >= 3:
            ax.set_xlabel('Uniform CDF', fontsize=AXIS_LABEL_FONTSIZE)
        if panel_index % 3 == 0:
            ax.set_ylabel('Weighted empirical PIT CDF', fontsize=AXIS_LABEL_FONTSIZE)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.955),
        ncol=3, fontsize=LEGEND_FONTSIZE, frameon=False,
    )
    fig.suptitle(
        'PIT calibration before and after importance weighting',
        fontsize=AXIS_LABEL_FONTSIZE * 1.12, y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])

    out = OUT / 'pit_pp_weight_comparison_full.png'
    fig.savefig(out, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Wrote', out)


def plot_rmse_vs_zbin_alt():
    """Per-redshift-bin RMSE and eta_0.15 for the top point methods."""
    import numpy as np
    from data_loader_dr6 import load_quasar_data_dr6

    os.chdir(REPO)  # data_loader_dr6 uses relative paths from repo root
    _, _, _, z_test, _, _ = load_quasar_data_dr6()

    CACHE = REPO / 'results/dr6/cache/partial'
    ALL_REPS = sorted(CACHE.glob('rep*_rs42'))
    N = '121626'

    methods = [
        ('TabPFN-2_5', 'TabPFN 2.5', '#d62728', '-',  'o'),
        ('MDN2',       'MDN-deep',   '#1f77b4', '--', 's'),
        ('GBM-Point',  'GBM-Point',  '#9467bd', ':',  'v'),
    ]

    edges = np.arange(0.0, 4.51, 0.50)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_idx = np.digitize(z_test, edges) - 1
    n_bins = len(edges) - 1
    valid = np.isfinite(z_test)
    min_count = 30
    outlier_threshold = 0.15
    threshold_label = f'{outlier_threshold:.2f}'

    def summarize(metric_reps):
        arr = np.asarray(metric_reps, dtype=float)
        center = np.full(arr.shape[1], np.nan)
        spread = np.full(arr.shape[1], np.nan)
        for col in range(arr.shape[1]):
            vals = arr[:, col]
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            center[col] = np.median(vals)
            spread[col] = np.std(vals, ddof=1) if vals.size > 1 else 0.0
        return center, spread

    FS = 1.15  # match plot_mag_r_performance_top3 visual scale
    label_fs  = AXIS_LABEL_FONTSIZE * FS
    tick_fs   = TICK_LABEL_FONTSIZE * FS
    legend_fs = LEGEND_FONTSIZE * FS
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 8.8), sharex=True)
    plotted_centers = []

    for mkey, mlabel, color, ls, marker in methods:
        rmse_reps = []
        eta_reps = []
        for rep_dir in ALL_REPS:
            f = rep_dir / f'DR6-{N}_{mkey}_zpred.npy'
            if not f.exists():
                continue
            z_pred = np.load(f)
            if len(z_pred) != len(z_test):
                print(
                    f'  [warn] {f.name} has length {len(z_pred)}, '
                    f'expected {len(z_test)}; skipping {rep_dir.name}'
                )
                continue
            rmse_vals = np.full(n_bins, np.nan)
            eta_vals = np.full(n_bins, np.nan)
            pred_valid = valid & np.isfinite(z_pred)
            for b in range(n_bins):
                mask = pred_valid & (bin_idx == b)
                if int(mask.sum()) < min_count:
                    continue
                dz = z_pred[mask] - z_test[mask]
                rmse_vals[b] = np.sqrt(np.mean(dz ** 2))
                eta_vals[b] = np.mean(
                    np.abs(dz) / (1.0 + z_test[mask]) > outlier_threshold
                )
            rmse_reps.append(rmse_vals)
            eta_reps.append(eta_vals)

        if not rmse_reps:
            print(f'  [warn] Missing zpred caches for {mlabel}; skipping redshift-bin plot line')
            continue

        rmse_med, rmse_std = summarize(rmse_reps)
        eta_med, eta_std = summarize(eta_reps)
        keep_rmse = np.isfinite(rmse_med)
        keep_eta = np.isfinite(eta_med)
        plotted_centers.extend(centers[keep_rmse].tolist())
        plotted_centers.extend(centers[keep_eta].tolist())

        axes[0].plot(
            centers[keep_rmse], rmse_med[keep_rmse],
            color=color, ls=ls, marker=marker, ms=5.5, lw=2.0, label=mlabel,
        )
        axes[0].fill_between(
            centers[keep_rmse],
            rmse_med[keep_rmse] - rmse_std[keep_rmse],
            rmse_med[keep_rmse] + rmse_std[keep_rmse],
            color=color, alpha=0.20, lw=0,
        )
        axes[1].plot(
            centers[keep_eta], eta_med[keep_eta],
            color=color, ls=ls, marker=marker, ms=5.5, lw=2.0, label=mlabel,
        )
        axes[1].fill_between(
            centers[keep_eta],
            np.maximum(0.0, eta_med[keep_eta] - eta_std[keep_eta]),
            eta_med[keep_eta] + eta_std[keep_eta],
            color=color, alpha=0.20, lw=0,
        )

    axes[0].set_title('RMSE', fontsize=label_fs)
    axes[1].set_title(rf'$\eta_{{{threshold_label}}}$', fontsize=label_fs)
    axes[0].set_ylabel('RMSE per redshift bin', fontsize=label_fs)
    axes[1].set_ylabel(
        rf'$\eta_{{{threshold_label}}}$ per redshift bin',
        fontsize=label_fs,
    )
    for ax in axes:
        if plotted_centers:
            bin_width = edges[1] - edges[0]
            x_lo = max(edges[0], min(plotted_centers) - 0.5 * bin_width)
            x_hi = min(edges[-1], max(plotted_centers) + 0.5 * bin_width)
            ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(bottom=0.0)
        ax.tick_params(labelsize=tick_fs)
        ax.legend(loc='upper left', fontsize=legend_fs, frameon=True)
        ax.grid(True, alpha=0.3, linestyle=':')
    axes[-1].set_xlabel(r'$z_{\rm spec}$ bin centre', fontsize=label_fs)
    fig.suptitle(
        r'Performance versus spectroscopic redshift',
        fontsize=label_fs * 1.10,
        y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])

    out = OUT / 'rmse_vs_zbin_alt.png'
    fig.savefig(out, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Wrote', out)


def plot_density_examples_pfn2_flexzboost_spline():
    """Example photo-z densities for TabPFN 2.5, FlexZBoost, and Flow-Spline.

    One object is drawn uniformly at random from each (r, z_spec) bin using
    a fixed seed so the figure is reproducible.
    """
    import numpy as np
    from matplotlib.lines import Line2D
    from data_loader_dr6 import load_quasar_data_dr6

    os.chdir(REPO)  # data_loader_dr6 uses relative paths from repo root
    _, _, X_test, z_test, feature_names, test_ids = load_quasar_data_dr6()
    r_mag = X_test[:, feature_names.index('mag_psf_r')]

    method_requirements = [
        ('TabPFN-2.5', True),
        ('FlexZBoost', True),
        ('Flow-Spline', True),
    ]
    rep_dir, cached = common_cached_run_rep(method_requirements)
    if rep_dir is None:
        print('  [warn] Missing common cached densities for density example plot; skipping')
        return

    # Use the global family color scheme for consistency with all other figures.
    density_methods = [
        ('TabPFN-2.5', 'TabPFN 2.5', COLOR['foundation'], LINESTYLE['TabPFN-2.5']),
        ('FlexZBoost', 'FlexZBoost', COLOR['tree'],        '--'),
        ('Flow-Spline', 'Flow-Spline', COLOR['neural'],    LINESTYLE['Flow-Spline']),
    ]

    n_test = len(z_test)
    for method, _, _, _ in density_methods:
        run = cached[method]
        if len(run['cdes']) != n_test or len(run['zpred']) != n_test:
            print(
                f'  [warn] Cached {method} length does not match test set; '
                'skipping density example plot'
            )
            return

    z_bins = [
        (None, 0.5, r'$z_{\rm spec} < 0.5$'),
        (0.5, 3.5, r'$0.5 \leq z_{\rm spec} < 3.5$'),
        (3.5, 5.0, r'$3.5 \leq z_{\rm spec} < 5$'),
    ]
    r_bins = [
        (None, 20.0, r'$r < 20$'),
        (20.0, 21.3, r'$20 \leq r < 21.3$'),
        (21.3, None, r'$r \geq 21.3$'),
    ]

    def _in_half_open(values, lo, hi):
        mask = np.ones_like(values, dtype=bool)
        if lo is not None:
            mask &= values >= lo
        if hi is not None:
            mask &= values < hi
        return mask

    rng = np.random.default_rng(20260426)
    valid = np.isfinite(z_test) & np.isfinite(r_mag) & (r_mag < 90.0)
    panel_indices = []
    for r_lo, r_hi, _ in r_bins:
        row_indices = []
        for z_lo, z_hi, _ in z_bins:
            mask = (
                valid
                & _in_half_open(r_mag, r_lo, r_hi)
                & _in_half_open(z_test, z_lo, z_hi)
            )
            candidates = np.flatnonzero(mask)
            if candidates.size == 0:
                row_indices.append(None)
                continue
            row_indices.append(int(rng.choice(candidates)))
        panel_indices.append(row_indices)

    font_scale = 0.94  # 25% smaller than the previous 1.25 local scale
    line_scale = 1.35  # slightly heavier than the previous line scale
    label_fs  = AXIS_LABEL_FONTSIZE * font_scale
    tick_fs   = TICK_LABEL_FONTSIZE * font_scale
    legend_fs = LEGEND_FONTSIZE * font_scale
    lw_curve  = 1.8 * line_scale
    lw_vline  = 1.1 * line_scale
    lw_legend = 2.0 * line_scale
    marker_ms = 5.0 * line_scale

    fig, axes = plt.subplots(3, 3, figsize=(11.4, 6.8), sharex=True)
    x_min, x_max = 0.0, 5.0

    for row, row_indices in enumerate(panel_indices):
        for col, idx in enumerate(row_indices):
            ax = axes[row, col]
            if idx is None:
                ax.text(0.5, 0.5, 'No test object', transform=ax.transAxes,
                        ha='center', va='center', fontsize=legend_fs)
                ax.set_axis_off()
                continue

            ymax = 0.0
            for method, label, color, ls in density_methods:
                run = cached[method]
                zgrid = np.asarray(run['zgrid'], dtype=float)
                density = np.asarray(run['cdes'][idx], dtype=float)
                ax.plot(zgrid, density, color=color, ls=ls, lw=lw_curve, label=label)
                visible = (zgrid >= x_min) & (zgrid <= x_max)
                if np.any(visible):
                    ymax = max(ymax, float(np.nanmax(density[visible])))

            z_true = float(z_test[idx])
            ax.axvline(z_true, color='0.12', ls='-', lw=lw_vline, alpha=0.85)
            ax.plot([z_true], [0.0], marker='^', color='0.12', ms=marker_ms, clip_on=False)

            if not np.isfinite(ymax) or ymax <= 0.0:
                ymax = 1.0
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(0.0, ymax * 1.16)
            ax.grid(True, axis='y', alpha=0.28, linestyle=':')
            ax.tick_params(labelsize=tick_fs)
            ax.minorticks_on()

            obj_id = str(test_ids[idx])
            ax.text(
                0.98, 0.94, obj_id,
                transform=ax.transAxes, ha='right', va='top',
                fontsize=legend_fs * 0.78,
                bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='0.80', alpha=0.88),
            )

            if row == 0:
                ax.set_title(z_bins[col][2], fontsize=label_fs, pad=6)
            if row == 2:
                ax.set_xlabel(r'$z_{\rm phot}$', fontsize=label_fs)
            if col == 0:
                ax.set_ylabel(r'$p(z_{\rm phot}\mid x)$', fontsize=label_fs)

    for row, (_, _, row_label) in enumerate(r_bins):
        axes[row, -1].text(
            1.04, 0.5, row_label,
            transform=axes[row, -1].transAxes,
            rotation=-90, ha='left', va='center',
            fontsize=label_fs,
        )

    legend_handles = [
        Line2D([0], [0], color=COLOR['foundation'], lw=lw_legend, ls=LINESTYLE['TabPFN-2.5'],
               label='TabPFN 2.5'),
        Line2D([0], [0], color=COLOR['tree'],        lw=lw_legend, ls='--', label='FlexZBoost'),
        Line2D([0], [0], color=COLOR['neural'],      lw=lw_legend, ls=LINESTYLE['Flow-Spline'],
               label='Flow-Spline'),
        Line2D([0], [0], color='0.12', lw=lw_vline, ls='-', marker='^', label=r'$z_{\rm spec}$'),
    ]
    fig.legend(
        handles=legend_handles, loc='lower center',
        bbox_to_anchor=(0.5, 0.0), ncol=4,
        fontsize=legend_fs, frameon=True,
    )
    fig.suptitle(
        r'Example photo-$z$ densities',
        fontsize=label_fs * 1.15,
        y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.07, 1.0, 0.95])

    out = OUT / 'density_examples_pfn2_flexzboost_spline.png'
    fig.savefig(out, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out} using {rep_dir.name}')


def plot_density_examples_pfn2_mdn_gbm():
    """Example photo-z densities/predictions for the top-3 RMSE methods.

    Shows TabPFN 2.5 and MDN-deep predictive densities together with the
    GBM-Point point prediction (vertical line). Within each (r, z_spec)
    panel, the test object is drawn uniformly at random from the bin
    using a fixed seed for reproducibility.
    """
    import numpy as np
    from matplotlib.lines import Line2D
    from data_loader_dr6 import load_quasar_data_dr6

    os.chdir(REPO)  # data_loader_dr6 uses relative paths from repo root
    _, _, X_test, z_test, feature_names, test_ids = load_quasar_data_dr6()
    r_mag = X_test[:, feature_names.index('mag_psf_r')]

    method_requirements = [
        ('TabPFN-2.5', True),
        ('MDN2',       True),
        ('GBM-Point',  False),  # point estimator: zpred only
    ]
    rep_dir, cached = common_cached_run_rep(method_requirements)
    if rep_dir is None:
        print('  [warn] Missing common cached outputs for density example '
              '(top-3 RMSE) plot; skipping')
        return

    # Same palette as plot_mag_r_performance_top3 / plot_rmse_vs_zbin_alt.
    density_methods = [
        ('TabPFN-2.5', 'TabPFN 2.5 density', '#d62728', '-'),
        ('MDN2',       'MDN-deep density',   '#1f77b4', '--'),
    ]
    point_method = ('GBM-Point', 'GBM-Point prediction', '#9467bd', ':')

    n_test = len(z_test)
    for method, _, _, _ in density_methods:
        run = cached[method]
        if len(run['cdes']) != n_test or len(run['zpred']) != n_test:
            print(
                f'  [warn] Cached {method} length does not match test set; '
                'skipping density example (top-3 RMSE) plot'
            )
            return

    z_bins = [
        (None, 0.5, r'$z_{\rm spec} < 0.5$'),
        (0.5, 3.5, r'$0.5 \leq z_{\rm spec} < 3.5$'),
        (3.5, 5.0, r'$3.5 \leq z_{\rm spec} < 5$'),
    ]
    r_bins = [
        (None, 20.0, r'$r < 20$'),
        (20.0, 21.3, r'$20 \leq r < 21.3$'),
        (21.3, None, r'$r \geq 21.3$'),
    ]

    def _in_half_open(values, lo, hi):
        mask = np.ones_like(values, dtype=bool)
        if lo is not None:
            mask &= values >= lo
        if hi is not None:
            mask &= values < hi
        return mask

    rng = np.random.default_rng(20260426)
    valid = np.isfinite(z_test) & np.isfinite(r_mag) & (r_mag < 90.0)
    panel_indices = []
    for r_lo, r_hi, _ in r_bins:
        row_indices = []
        for z_lo, z_hi, _ in z_bins:
            mask = (
                valid
                & _in_half_open(r_mag, r_lo, r_hi)
                & _in_half_open(z_test, z_lo, z_hi)
            )
            candidates = np.flatnonzero(mask)
            if candidates.size == 0:
                row_indices.append(None)
                continue
            row_indices.append(int(rng.choice(candidates)))
        panel_indices.append(row_indices)

    fig, axes = plt.subplots(3, 3, figsize=(11.4, 6.8), sharex=True)
    x_min, x_max = 0.0, 5.0

    for row, row_indices in enumerate(panel_indices):
        for col, idx in enumerate(row_indices):
            ax = axes[row, col]
            if idx is None:
                ax.text(0.5, 0.5, 'No test object', transform=ax.transAxes,
                        ha='center', va='center', fontsize=LEGEND_FONTSIZE)
                ax.set_axis_off()
                continue

            ymax = 0.0
            for method, label, color, ls in density_methods:
                run = cached[method]
                zgrid = np.asarray(run['zgrid'], dtype=float)
                density = np.asarray(run['cdes'][idx], dtype=float)
                ax.plot(zgrid, density, color=color, ls=ls, lw=1.8, label=label)
                visible = (zgrid >= x_min) & (zgrid <= x_max)
                if np.any(visible):
                    ymax = max(ymax, float(np.nanmax(density[visible])))

            # GBM-Point: vertical line at the predicted z (no density).
            gbm_method, _, gbm_color, gbm_ls = point_method
            z_gbm = float(cached[gbm_method]['zpred'][idx])
            ax.axvline(z_gbm, color=gbm_color, ls=gbm_ls, lw=1.8, alpha=0.95)

            z_true = float(z_test[idx])
            ax.axvline(z_true, color='0.12', ls='-', lw=1.1, alpha=0.85)
            ax.plot([z_true], [0.0], marker='^', color='0.12', ms=5.0, clip_on=False)

            if not np.isfinite(ymax) or ymax <= 0.0:
                ymax = 1.0
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(0.0, ymax * 1.16)
            ax.grid(True, axis='y', alpha=0.28, linestyle=':')
            ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
            ax.minorticks_on()

            obj_id = str(test_ids[idx])
            ax.text(
                0.98, 0.94, obj_id,
                transform=ax.transAxes, ha='right', va='top',
                fontsize=LEGEND_FONTSIZE * 0.78,
                bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='0.80', alpha=0.88),
            )

            if row == 0:
                ax.set_title(z_bins[col][2], fontsize=AXIS_LABEL_FONTSIZE, pad=6)
            if row == 2:
                ax.set_xlabel(r'$z_{\rm phot}$', fontsize=AXIS_LABEL_FONTSIZE)
            if col == 0:
                ax.set_ylabel(r'$p(z_{\rm phot}\mid x)$', fontsize=AXIS_LABEL_FONTSIZE)

    for row, (_, _, row_label) in enumerate(r_bins):
        axes[row, -1].text(
            1.04, 0.5, row_label,
            transform=axes[row, -1].transAxes,
            rotation=-90, ha='left', va='center',
            fontsize=AXIS_LABEL_FONTSIZE,
        )

    legend_handles = [
        Line2D([0], [0], color='#d62728', lw=2.0, ls='-',  label='TabPFN 2.5 density'),
        Line2D([0], [0], color='#1f77b4', lw=2.0, ls='--', label='MDN-deep density'),
        Line2D([0], [0], color='#9467bd', lw=2.0, ls=':',  label='GBM-Point prediction'),
        Line2D([0], [0], color='0.12',    lw=1.1, ls='-',  marker='^', label=r'$z_{\rm spec}$'),
    ]
    fig.legend(
        handles=legend_handles, loc='lower center',
        bbox_to_anchor=(0.5, 0.0), ncol=4,
        fontsize=LEGEND_FONTSIZE, frameon=True,
    )
    fig.suptitle(
        'Example photo-z densities and point predictions',
        fontsize=AXIS_LABEL_FONTSIZE * 1.15,
        y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.07, 1.0, 0.95])

    out = OUT / 'density_examples_pfn2_mdn_gbm.png'
    fig.savefig(out, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out} using {rep_dir.name}')


def plot_mag_r_performance_top3(outlier_threshold=0.30, outfile=None):
    """Plot RMSE and eta_threshold as a function of S-PLUS r magnitude."""
    import numpy as np
    from data_loader_dr6 import load_quasar_data_dr6

    threshold_label = f'{outlier_threshold:.2f}'
    threshold_tag = f'{int(round(outlier_threshold * 100)):02d}'
    if outfile is None:
        if np.isclose(outlier_threshold, 0.30):
            outfile = OUT / 'mag_r_performance_top3.png'
        else:
            outfile = OUT / f'mag_r_performance_top3_outlier{threshold_tag}.png'

    os.chdir(REPO)  # data_loader_dr6 uses relative paths from repo root
    _, _, X_test, z_test, feature_names, _ = load_quasar_data_dr6()

    r_mag = X_test[:, feature_names.index('mag_psf_r')]
    valid = np.isfinite(r_mag) & np.isfinite(z_test) & (r_mag < 90.0)

    methods = [
        ('TabPFN-2_5', 'TabPFN 2.5', '#d62728', '-',  'o'),
        ('MDN2',       'MDN-deep',   '#1f77b4', '--', 's'),
        ('GBM-Point',  'GBM-Point',  '#9467bd', ':',  'v'),
    ]
    n = '121626'
    all_reps = sorted(CACHE.glob('rep*_rs42'))
    bin_width = 0.25
    r_valid = r_mag[valid]
    r_min = np.floor(np.nanmin(r_valid) / bin_width) * bin_width
    r_max = np.ceil(np.nanmax(r_valid) / bin_width) * bin_width
    edges = np.arange(r_min, r_max + 0.5 * bin_width, bin_width)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_idx = np.digitize(r_mag, edges) - 1
    n_bins = len(edges) - 1
    min_count = 30

    def summarize(metric_reps):
        arr = np.asarray(metric_reps, dtype=float)
        center = np.full(arr.shape[1], np.nan)
        spread = np.full(arr.shape[1], np.nan)
        for col in range(arr.shape[1]):
            vals = arr[:, col]
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            center[col] = np.median(vals)
            spread[col] = np.std(vals, ddof=1) if vals.size > 1 else 0.0
        return center, spread

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 8.8), sharex=True)
    plotted_centers = []
    for mkey, label, color, ls, marker in methods:
        rmse_reps = []
        eta_reps = []
        for rep_dir in all_reps:
            pred_file = rep_dir / f'DR6-{n}_{mkey}_zpred.npy'
            if not pred_file.exists():
                continue
            z_pred = np.load(pred_file)
            if len(z_pred) != len(z_test):
                print(
                    f'  [warn] {pred_file.name} has length {len(z_pred)}, '
                    f'expected {len(z_test)}; skipping {rep_dir.name}'
                )
                continue
            rmse_vals = np.full(n_bins, np.nan)
            eta_vals = np.full(n_bins, np.nan)
            pred_valid = valid & np.isfinite(z_pred)
            for b in range(n_bins):
                mask = pred_valid & (bin_idx == b)
                if int(mask.sum()) < min_count:
                    continue
                dz = z_pred[mask] - z_test[mask]
                rmse_vals[b] = np.sqrt(np.mean(dz ** 2))
                eta_vals[b] = np.mean(
                    np.abs(dz) / (1.0 + z_test[mask]) > outlier_threshold
                )
            rmse_reps.append(rmse_vals)
            eta_reps.append(eta_vals)

        if not rmse_reps:
            print(f'  [warn] Missing zpred caches for {label}; skipping r-magnitude plot line')
            continue

        rmse_med, rmse_std = summarize(rmse_reps)
        eta_med, eta_std = summarize(eta_reps)
        keep_rmse = np.isfinite(rmse_med)
        keep_eta = np.isfinite(eta_med)
        plotted_centers.extend(centers[keep_rmse].tolist())
        plotted_centers.extend(centers[keep_eta].tolist())

        axes[0].plot(
            centers[keep_rmse], rmse_med[keep_rmse],
            color=color, ls=ls, marker=marker, ms=5.5, lw=2.0, label=label,
        )
        axes[0].fill_between(
            centers[keep_rmse],
            rmse_med[keep_rmse] - rmse_std[keep_rmse],
            rmse_med[keep_rmse] + rmse_std[keep_rmse],
            color=color, alpha=0.20, lw=0,
        )
        axes[1].plot(
            centers[keep_eta], eta_med[keep_eta],
            color=color, ls=ls, marker=marker, ms=5.5, lw=2.0, label=label,
        )
        axes[1].fill_between(
            centers[keep_eta],
            np.maximum(0.0, eta_med[keep_eta] - eta_std[keep_eta]),
            eta_med[keep_eta] + eta_std[keep_eta],
            color=color, alpha=0.20, lw=0,
        )

    FS = 1.15  # local 15% font-size boost for this figure
    label_fs  = AXIS_LABEL_FONTSIZE * FS
    tick_fs   = TICK_LABEL_FONTSIZE * FS
    legend_fs = LEGEND_FONTSIZE * FS

    axes[0].set_title('RMSE', fontsize=label_fs)
    axes[1].set_title(rf'$\eta_{{{threshold_label}}}$', fontsize=label_fs)
    axes[0].set_ylabel(r'RMSE per $r$-magnitude bin', fontsize=label_fs)
    axes[1].set_ylabel(
        rf'$\eta_{{{threshold_label}}}$ per $r$-magnitude bin',
        fontsize=label_fs,
    )
    axes[0].set_ylim(bottom=0.0)
    axes[1].set_ylim(bottom=0.0)
    for ax in axes:
        if plotted_centers:
            x_lo = max(edges[0], min(plotted_centers) - 0.5 * bin_width)
            x_hi = min(edges[-1], max(plotted_centers) + 0.5 * bin_width)
            ax.set_xlim(x_lo, x_hi)
        ax.grid(True, alpha=0.3, linestyle=':')
        ax.tick_params(labelsize=tick_fs)
        ax.legend(loc='upper left', fontsize=legend_fs, frameon=True)
    axes[-1].set_xlabel(r'S-PLUS $r$ magnitude', fontsize=label_fs)
    fig.suptitle(
        r'Performance versus S-PLUS $r$ magnitude',
        fontsize=label_fs * 1.10,
        y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])

    fig.savefig(outfile, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Wrote', outfile)


def main():
    # CDE loss vs n -- unweighted
    density_methods = [
        'LinGauss-Homo-Ridge', 'LinGauss-Hetero-Ridge',
        'FlexZBoost', 'MDN', 'MDN2', 'Flow-Spline',
        'TabPFN-2.5', 'RealTabPFN-2.5', 'TabICL-Quantiles',
    ]
    point_methods = density_methods + ['RF-Point', 'GBM-Point']

    # Unweighted CDE
    plot_metric(
        'CDE_loss', AGG['noweights'], density_methods,
        ylabel='CDE loss',
        outfile=OUT / 'cde_vs_n_unweighted.png',
        title='Unweighted CDE loss',
        lower_better=True,
    )
    # Weighted CDE (ESS target 30%)
    plot_metric(
        'w_CDE_loss', AGG['weights'][WEIGHT_KEY], density_methods,
        ylabel='Weighted CDE loss',
        outfile=OUT / 'cde_vs_n_weighted_largest_alpha.png',
        title=WEIGHT_TITLE.format(metric='CDE loss'),
        lower_better=True,
    )
    # Unweighted RMSE
    plot_metric(
        'RMSE', AGG['noweights'], point_methods,
        ylabel='RMSE',
        outfile=OUT / 'rmse_vs_n_unweighted.png',
        title='Unweighted RMSE',
        lower_better=True,
    )
    # Weighted RMSE (ESS target 30%)
    plot_metric(
        'w_RMSE', AGG['weights'][WEIGHT_KEY], point_methods,
        ylabel='Weighted RMSE',
        outfile=OUT / 'rmse_vs_n_weighted_largest_alpha.png',
        title=WEIGHT_TITLE.format(metric='RMSE'),
        lower_better=True,
    )


    plot_rmse_vs_zbin_alt()
    plot_mag_r_performance_top3()
    plot_mag_r_performance_top3(outlier_threshold=0.15)
    plot_density_examples_pfn2_flexzboost_spline()
    plot_pit_hist_top3_full()
    plot_pit_pp_top3_full()
    plot_pit_weight_comparison_full()


if __name__ == '__main__':
    main()
