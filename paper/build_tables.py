#!/usr/bin/env python3
"""Generate LaTeX tables for the results section of the paper.

For each weight estimator this emits a density table and a point table, each
with three panels: (a) unweighted, (b) importance-weighted with alpha tuned to
an effective sample size of 30%, and (c) importance-weighted at alpha = 1. The
default 'tabicl' estimator writes the main-text tables (table_density.tex,
table_point.tex); the 'gbm' estimator writes the appendix weight-estimator
sensitivity tables (table_density_gbm.tex, table_point_gbm.tex) from
HistGradientBoosting importance weights. Estimators whose weighting schemes are
absent from the aggregated JSON are skipped.
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
JSON_PATH = REPO / 'results/dr6/plots/partial/partial_results_aggregated.json'
N_KEY = 'DR6-121626'

# Weight-estimator configurations. Each maps to a pair of aggregated-JSON
# weighting-scheme keys (alpha = 1 and the ESS-30% target), plus the .npz whose
# stored weight_alpha is shown in the caption/panel headers.
ESTIMATORS = {
    'tabicl': {
        'default_key': 'default',      # alpha = 1 (raw beta), TabICL weights
        'ess_key': 'ess_0p3',          # alpha tuned to keep ESS/n_test >= 0.30
        'ess_npz': REPO / 'results/dr6/test_weights_ess_0p3.npz',
        'file_suffix': '',             # -> table_density.tex, table_point.tex
        'label_suffix': '',            # -> \label{tab:density_combined}
        'is_sensitivity': False,
    },
    'gbm': {
        'default_key': 'gbm_nan_missing',
        'ess_key': 'gbm_ess_0p3_nan_missing',
        'ess_npz': REPO / 'results/dr6/test_weights_gbm_ess_0p3_nan_missing.npz',
        'file_suffix': '_gbm',         # -> table_density_gbm.tex, table_point_gbm.tex
        'label_suffix': '_gbm',        # -> \label{tab:density_combined_gbm}
        'is_sensitivity': True,
    },
}

with open(JSON_PATH) as f:
    AGG = json.load(f)


def _read_ess_alpha(npz_path):
    """Read the stored ESS-target alpha from a weights .npz (None if absent)."""
    try:
        with np.load(npz_path, allow_pickle=True) as d:
            return float(d['weight_alpha'])
    except Exception:
        return None


def _alpha_txt(alpha):
    """Render the ESS-target alpha for a caption/panel header."""
    if alpha is None:
        return '$\\alpha$ tuned to $\\mathrm{ESS}/n = 30\\%$'
    return f'$\\alpha \\simeq {alpha:.2f}$'


def _weighted_intro(cfg, kind):
    """Leading caption sentence for the appendix sensitivity tables."""
    if not cfg.get('is_sensitivity'):
        return ''
    return (
        'Weight-estimator sensitivity analysis. Importance weights are here '
        'estimated with a gradient-boosted decision-tree classifier '
        '(scikit-learn \\textsc{HistGradientBoosting}, with native '
        'missing-value handling) of spectroscopic versus photometric objects, '
        'in place of the TabICL classifier used in '
        f'Table~\\ref{{tab:{kind}_combined}}; all other choices are identical. '
        'This isolates the effect of the weight-estimator choice on the '
        'importance-weighted metrics. '
    )


def fmt(val, se=None, bold=False, digits=3, signed=False):
    if val is None:
        return '--'
    fstr = f'{{:+.{digits}f}}' if signed else f'{{:.{digits}f}}'
    txt = fstr.format(val)
    if se is not None:
        txt = txt + f' $\\pm$ {se:.{digits}f}'
    if bold:
        txt = '\\textbf{' + txt + '}'
    return txt


def select_best(rows, lower_better=True):
    """Bold the best method plus all within one combined SE of it.

    lower_better=True  → smallest value wins.
    lower_better=False → largest value wins.
    """
    valid = [(i, r['val'], r['se']) for i, r in enumerate(rows)
             if r['val'] is not None]
    if not valid:
        return set()
    key = (lambda t: t[1]) if lower_better else (lambda t: -t[1])
    valid.sort(key=key)
    best_i, best_v, best_se = valid[0]
    bold = {best_i}
    for i, v, se in valid[1:]:
        diff = abs(v - best_v)
        threshold = 0.0
        if best_se is not None and se is not None:
            threshold = (best_se ** 2 + se ** 2) ** 0.5
        elif best_se is not None:
            threshold = best_se
        elif se is not None:
            threshold = se
        if diff <= threshold:
            bold.add(i)
    return bold


def select_closest_to_zero(rows):
    """Bold the method with smallest |bias| plus all within one combined SE."""
    valid = [(i, r['val'], r['se']) for i, r in enumerate(rows)
             if r['val'] is not None]
    if not valid:
        return set()
    valid.sort(key=lambda t: abs(t[1]))
    best_i, best_v, best_se = valid[0]
    bold = {best_i}
    for i, v, se in valid[1:]:
        diff = abs(abs(v) - abs(best_v))
        threshold = 0.0
        if best_se is not None and se is not None:
            threshold = (best_se ** 2 + se ** 2) ** 0.5
        elif best_se is not None:
            threshold = best_se
        elif se is not None:
            threshold = se
        if diff <= threshold:
            bold.add(i)
    return bold


def select_coverage(rows, nominal=0.9):
    """Bold all methods whose [val - SE, val + SE] interval contains nominal."""
    bold = set()
    for i, r in enumerate(rows):
        val, se = r['val'], r['se']
        if val is None:
            continue
        if se is not None and abs(val - nominal) <= se:
            bold.add(i)
        elif se is None and abs(val - nominal) < 1e-9:
            bold.add(i)
    # If nothing qualifies, fall back to the method closest to nominal
    if not bold:
        valid = [(abs(r['val'] - nominal), i) for i, r in enumerate(rows)
                 if r['val'] is not None]
        if valid:
            bold.add(min(valid)[1])
    return bold


# Method ordering: foundation models first, point-estimators last
METHOD_ORDER_DENSITY = [
    'TabPFN-2.5',
    'RealTabPFN-2.5',
    'TabICL-Quantiles',
    'LinGauss-Homo-Ridge',
    'LinGauss-Hetero-Ridge',
    'FlexZBoost',
    'MDN',
    'MDN2',
    'Flow-Spline',
]
METHOD_ORDER_POINT = [
    'TabPFN-2.5',
    'RealTabPFN-2.5',
    'TabICL-Quantiles',
    'LinGauss-Homo-Ridge',
    'LinGauss-Hetero-Ridge',
    'FlexZBoost',
    'MDN',
    'MDN2',
    'Flow-Spline',
    'RF-Point',
    'GBM-Point',
]

FOUNDATION_MODELS = {'TabPFN-2.5', 'RealTabPFN-2.5', 'TabICL-Quantiles'}

PRETTY = {
    'LinGauss-Homo-Ridge': 'LinGauss (homo)',
    'LinGauss-Hetero-Ridge': 'LinGauss (hetero)',
    'FlexZBoost': 'FlexZBoost',
    'MDN': 'MDN',
    'MDN2': 'MDN (deep)',
    'Flow-Spline': 'Flow-Spline',
    'TabPFN-2.5': 'TabPFN~2.5',
    'RealTabPFN-2.5': 'RealTabPFN~2.5',
    'TabICL-Quantiles': 'TabICL',
    'RF-Point': 'RF-Point',
    'GBM-Point': 'GBM-Point',
}


def get_setting_data(setting, cfg):
    """Return dict method -> metric dict for a given setting and estimator."""
    if setting == 'noweights':
        return AGG['noweights'][N_KEY]
    if setting == 'alpha1':
        return AGG['weights'][cfg['default_key']][N_KEY]
    if setting == 'ess_0p3':
        return AGG['weights'][cfg['ess_key']][N_KEY]
    raise KeyError(setting)


def build_cde_panel(setting, methods, cfg):
    """Return list of formatted row strings (LaTeX table body) for one panel."""
    data = get_setting_data(setting, cfg)
    if setting == 'noweights':
        # (col, se_col, selector, digits, signed)
        # selector: 'lower', 'upper', 'coverage', 'zero'
        cols = [
            ('CDE_loss',       'CDE_loss_se',       'lower',    3, False),
            ('log_lik',        'log_lik_se',         'upper',    3, False),
            ('CRPS',           'CRPS_se',            'lower',    3, False),
            ('PIT_KS',         'PIT_KS_se',          'lower',    3, False),
            ('coverage_90',    'coverage_90_se',     'coverage', 3, False),
            ('interval_width', 'interval_width_se',  'lower',    3, False),
        ]
    else:
        cols = [
            ('w_CDE_loss',       'w_CDE_loss_se',       'lower',    3, False),
            ('w_log_lik',        'w_log_lik_se',         'upper',    3, False),
            ('w_CRPS',           'w_CRPS_se',            'lower',    3, False),
            (None,               None,                   None,       3, False),  # no w_PIT_KS
            ('w_coverage_90',    'w_coverage_90_se',     'coverage', 3, False),
            ('w_interval_width', 'w_interval_width_se',  'lower',    3, False),
        ]
    # Build per-column rows
    col_rows = []
    for col, sec, sel, digits, signed in cols:
        if col is None:
            col_rows.append([{'val': None, 'se': None}] * len(methods))
            continue
        col_rows.append([
            {'val': data[m].get(col), 'se': data[m].get(sec)} for m in methods
        ])
    # Determine bold per column
    bolds = []
    for cidx, (col, sec, sel, digits, signed) in enumerate(cols):
        if col is None:
            bolds.append(set())
            continue
        if sel == 'coverage':
            bolds.append(select_coverage(col_rows[cidx]))
        elif sel == 'zero':
            bolds.append(select_closest_to_zero(col_rows[cidx]))
        else:
            bolds.append(select_best(col_rows[cidx], lower_better=(sel == 'lower')))
    # Indented sub-headers for method type (subordinate to the panel header).
    out = []
    baseline_sep_inserted = False
    ncols = len(cols) + 1
    out.append(f'\\multicolumn{{{ncols}}}{{l}}{{\\quad\\textit{{\\small Foundation models}}}} \\\\')
    for mi, m in enumerate(methods):
        if m not in FOUNDATION_MODELS and not baseline_sep_inserted:
            out.append('\\addlinespace[1pt]')
            out.append(f'\\multicolumn{{{ncols}}}{{l}}{{\\quad\\textit{{\\small Other methods}}}} \\\\')
            baseline_sep_inserted = True
        cells = ['\\quad ' + PRETTY[m]]
        for cidx, (col, sec, sel, digits, signed) in enumerate(cols):
            r = col_rows[cidx][mi]
            cells.append(fmt(r['val'], r['se'], bold=(mi in bolds[cidx]), digits=digits, signed=signed))
        out.append(' & '.join(cells) + ' \\\\')
    return out


POINT_ONLY = {'RF-Point', 'GBM-Point'}

def build_point_panel(setting, methods, cfg):
    data = get_setting_data(setting, cfg)
    if setting == 'noweights':
        cols = [
            ('RMSE',         'RMSE_se',         'lower', 4, False),
            ('bias',         'bias_se',          'zero',  4, True),
            ('NMAD',         'NMAD_se',          'lower', 4, False),
            ('outlier_0.15', 'outlier_0.15_se',  'lower', 4, False),
            ('outlier_0.30', 'outlier_0.30_se',  'lower', 4, False),
        ]
    else:
        cols = [
            ('w_RMSE',         'w_RMSE_se',         'lower', 4, False),
            ('w_bias',         'w_bias_se',          'zero',  4, True),
            (None,             None,                 None,    4, False),  # no w_NMAD
            ('w_outlier_0.15', 'w_outlier_0.15_se',  'lower', 4, False),
            ('w_outlier_0.30', 'w_outlier_0.30_se',  'lower', 4, False),
        ]
    col_rows = []
    for col, sec, sel, digits, signed in cols:
        if col is None:
            col_rows.append([{'val': None, 'se': None}] * len(methods))
            continue
        col_rows.append([
            {'val': data[m].get(col), 'se': data[m].get(sec)} for m in methods
        ])
    bolds = []
    for cidx, (col, sec, sel, digits, signed) in enumerate(cols):
        if col is None:
            bolds.append(set())
            continue
        if sel == 'zero':
            bolds.append(select_closest_to_zero(col_rows[cidx]))
        else:
            bolds.append(select_best(col_rows[cidx], lower_better=(sel == 'lower')))
    out = []
    baseline_sep_inserted = False
    point_sep_inserted = False
    ncols = len(cols) + 1
    out.append(f'\\multicolumn{{{ncols}}}{{l}}{{\\quad\\textit{{\\small Foundation models}}}} \\\\')
    for mi, m in enumerate(methods):
        if m not in FOUNDATION_MODELS and m not in POINT_ONLY and not baseline_sep_inserted:
            out.append('\\addlinespace[1pt]')
            out.append(f'\\multicolumn{{{ncols}}}{{l}}{{\\quad\\textit{{\\small Other density methods}}}} \\\\')
            baseline_sep_inserted = True
        if m in POINT_ONLY and not point_sep_inserted:
            out.append('\\addlinespace[1pt]')
            out.append(f'\\multicolumn{{{ncols}}}{{l}}{{\\quad\\textit{{\\small Point estimators only}}}} \\\\')
            point_sep_inserted = True
        cells = ['\\quad ' + PRETTY[m]]
        for cidx, (col, sec, sel, digits, signed) in enumerate(cols):
            r = col_rows[cidx][mi]
            cells.append(fmt(r['val'], r['se'], bold=(mi in bolds[cidx]), digits=digits, signed=signed))
        out.append(' & '.join(cells) + ' \\\\')
    return out


def build_density_table(cfg):
    methods = METHOD_ORDER_DENSITY
    alpha_txt = _alpha_txt(_read_ess_alpha(cfg['ess_npz']))
    # 7 columns: Method + 6 metrics
    header = (
        'Method & CDE loss & log-lik & CRPS & PIT KS & Cov$_{90}$ & Width$_{90}$ \\\\'
    )
    parts = []
    parts.append('\\begin{table*}[t]')
    parts.append('\\centering')
    parts.append('\\caption{' + _weighted_intro(cfg, 'density') +
                 'Density-estimation metrics on the DR6 test set at the largest training-set size '
                 '($n_{\\mathrm{train}} = 121\\,626$), reported as mean $\\pm$ standard error over five repetitions. '
                 'The three panels correspond to three evaluation settings, and \\emph{rankings should be compared only within each panel}: '
                 '(a) unweighted metrics; '
                 '(b) importance-weighted metrics with recalibrated weights $\\hat{\\beta}(\\mathbf{x})^{\\alpha}$ '
                 'chosen to target an effective sample size of $30\\%$ (' + alpha_txt + '); '
                 '(c) importance-weighted metrics at $\\alpha = 1$ (untransformed weights). '
                 'For each metric the best method is shown in bold, together with all methods whose value lies within one combined standard error of the best.}')
    parts.append('\\label{tab:density_combined' + cfg['label_suffix'] + '}')
    parts.append('\\begin{tabular}{lcccccc}')
    parts.append('\\toprule')
    parts.append(header)
    parts.append('\\midrule')
    parts.append('\\multicolumn{7}{l}{\\textbf{(a)~No weights (unweighted metrics)}} \\\\')
    parts.append('\\cmidrule(lr){1-7}')
    parts.extend(build_cde_panel('noweights', methods, cfg))
    parts.append('\\addlinespace[6pt]')
    parts.append('\\multicolumn{7}{l}{\\textbf{(b)~Importance-weighted, ESS target $30\\%$ (' + alpha_txt + ')}} \\\\')
    parts.append('\\cmidrule(lr){1-7}')
    parts.extend(build_cde_panel('ess_0p3', methods, cfg))
    parts.append('\\addlinespace[6pt]')
    parts.append('\\multicolumn{7}{l}{\\textbf{(c)~Importance-weighted, $\\alpha = 1$ (untransformed weights)}} \\\\')
    parts.append('\\cmidrule(lr){1-7}')
    parts.extend(build_cde_panel('alpha1', methods, cfg))
    parts.append('\\bottomrule')
    parts.append('\\end{tabular}')
    parts.append('\\end{table*}')
    return '\n'.join(parts)


def build_point_table(cfg):
    methods = METHOD_ORDER_POINT
    alpha_txt = _alpha_txt(_read_ess_alpha(cfg['ess_npz']))
    header = (
        'Method & RMSE & Bias & NMAD & Out$_{0.15}$ & Out$_{0.30}$ \\\\'
    )
    parts = []
    parts.append('\\begin{table*}[t]')
    parts.append('\\centering')
    parts.append('\\caption{' + _weighted_intro(cfg, 'point') +
                 'Point-prediction metrics on the DR6 test set at the largest training-set size '
                 '($n_{\\mathrm{train}} = 121\\,626$), reported as mean $\\pm$ standard error over five repetitions. '
                 'The three panels correspond to three evaluation settings, and \\emph{rankings should be compared only within each panel}: '
                 '(a) unweighted metrics; '
                 '(b) importance-weighted metrics with recalibrated weights $\\hat{\\beta}(\\mathbf{x})^{\\alpha}$ '
                 'chosen to target an effective sample size of $30\\%$ (' + alpha_txt + '); '
                 '(c) importance-weighted metrics at $\\alpha = 1$ (untransformed weights). '
                 'NMAD is not reported for weighted panels (no weighted definition is used here). '
                 'For each metric the best method is shown in bold, together with all methods within one combined standard error of the best.}')
    parts.append('\\label{tab:point_combined' + cfg['label_suffix'] + '}')
    parts.append('\\begin{tabular}{lccccc}')
    parts.append('\\toprule')
    parts.append(header)
    parts.append('\\midrule')
    parts.append('\\multicolumn{6}{l}{\\textbf{(a)~No weights (unweighted metrics)}} \\\\')
    parts.append('\\cmidrule(lr){1-6}')
    parts.extend(build_point_panel('noweights', methods, cfg))
    parts.append('\\addlinespace[6pt]')
    parts.append('\\multicolumn{6}{l}{\\textbf{(b)~Importance-weighted, ESS target $30\\%$ (' + alpha_txt + ')}} \\\\')
    parts.append('\\cmidrule(lr){1-6}')
    parts.extend(build_point_panel('ess_0p3', methods, cfg))
    parts.append('\\addlinespace[6pt]')
    parts.append('\\multicolumn{6}{l}{\\textbf{(c)~Importance-weighted, $\\alpha = 1$ (untransformed weights)}} \\\\')
    parts.append('\\cmidrule(lr){1-6}')
    parts.extend(build_point_panel('alpha1', methods, cfg))
    parts.append('\\bottomrule')
    parts.append('\\end{tabular}')
    parts.append('\\end{table*}')
    return '\n'.join(parts)


if __name__ == '__main__':
    out_dir = REPO / 'paper/tex/_generated'
    out_dir.mkdir(exist_ok=True, parents=True)
    written = []
    for est_name, cfg in ESTIMATORS.items():
        # Skip estimators whose weighting schemes are not yet in the aggregated
        # JSON (e.g. gbm before its weights are computed and re-aggregated).
        missing = [cfg[k] for k in ('default_key', 'ess_key')
                   if cfg[k] not in AGG.get('weights', {})]
        if missing:
            print(f'[skip] estimator {est_name!r}: weighting scheme(s) '
                  f'{missing} not found in aggregated JSON')
            continue
        density_path = out_dir / f"table_density{cfg['file_suffix']}.tex"
        point_path = out_dir / f"table_point{cfg['file_suffix']}.tex"
        density_tex = build_density_table(cfg)
        point_tex = build_point_table(cfg)
        density_path.write_text(density_tex)
        point_path.write_text(point_tex)
        written += [density_path, point_path]
        print(f'\n--- {est_name} DENSITY TABLE ({density_path.name}) ---')
        print(density_tex)
        print(f'\n--- {est_name} POINT TABLE ({point_path.name}) ---')
        print(point_tex)
    print('\nWrote:', [p.name for p in written])
