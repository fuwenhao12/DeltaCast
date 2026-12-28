"""Compute evaluation cuts across events, seasons, terrain, lead times, and stations.
Inputs: split files, Stage-1 pools, checkpoints, station data, and reference JSON.
Outputs: JSON, CSV, and Markdown report; supplies the Appendix eight-cuts table."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
import warnings
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_k, '12')
import numpy as np
import torch
import torch.nn as nn
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train'))
import common as cc
SEEDS = [1701, 2701, 3701]
RK = 12
CIN = 47
H = W = 121
CELLS = H * W
N_PIXELS = CELLS
VAR_NAMES = list(cc.CHANNELS)
VAR_UNITS = ['K', 'm/s', 'm/s', 'g/kg', 'm2/s2', 'm2/s2']
VAR_SCALE = np.asarray([1.0, 1.0, 1.0, 1000.0, 1.0, 1.0], dtype=np.float64)
EVENTS = ['t850_warm_P95', 't850_cold_P5', 'q850_wet_P90', 'wind850_P90']
EVENT_INDEX = {e: i for i, e in enumerate(EVENTS)}
MODELS = ['pangu_backbone', 'stage1_only', 'cascade_seed1701', 'cascade_seed2701', 'cascade_seed3701', 'cascade_ens_field', 'linear_anchor', 'ridge_val', 'blend_linear_cascade']
MI = {m: i for i, m in enumerate(MODELS)}
PRIMARY_MODELS = ['linear_anchor', 'ridge_val', 'cascade_seed1701', 'cascade_ens_field', 'blend_linear_cascade']
DIFF_MODELS = ['linear_anchor', 'cascade_seed1701', 'cascade_ens_field', 'blend_linear_cascade']
STATION_MODELS = ['pangu_backbone', 'linear_anchor', 'ridge_val', 'cascade_seed1701', 'cascade_ens_field', 'blend_linear_cascade']
P0_BY_CHANNEL = {'t850': 850.0, 'u850': 850.0, 'v850': 850.0, 'q850': 850.0, 'z500': 500.0, 'z1000': 1000.0}
WIND_CLASSES = ['West_weak', 'West_strong', 'East_weak', 'East_strong', 'South_weak', 'South_strong', 'North_weak', 'North_strong']
SEASON_ORDER = ['DJF', 'MAM', 'JJA', 'SON']
HOUR_ORDER = ['00', '06', '12', '18']
MAIN_CUT_KEYS = ['main_01_t850_warm_P95', 'main_02_t850_cold_P5', 'main_03_q850_wet_P90', 'main_04_wind850_P90', 'main_05_terrain_high', 'main_06_aboveground_pooled', 'main_07_lead_30_72h', 'main_08_station_pooled']
ap = argparse.ArgumentParser(description='Compute evaluation cuts across events, seasons, terrain, lead times, and stations.')
ap.add_argument('--out-dir', default='/data/deltacast/ridge_cuts', help='output directory')
ap.add_argument('--ref-json', default='/data/deltacast/southwest_china/eval_main.json', help='reference JSON file')
ap.add_argument('--ref-aboveground', default='/data/deltacast/southwest_china/eval_aboveground.json', help='above-ground reference JSON')
ap.add_argument('--ref-script', default='eval/eval_main.py', help='reference main evaluation script')
ap.add_argument('--ref-aboveground-script', default='eval/eval_aboveground.py', help='above-ground reference script')
ap.add_argument('--preflight', action='store_true', help='run preflight checks only')
ap.add_argument('--self-test', action='store_true', help='run built-in self-test')
ap.add_argument('--render-from-json', default='', help='render report from existing JSON')
A = ap.parse_args()
torch.set_num_threads(max(1, min(12, os.cpu_count() or 1)))

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj

def atomic_write_text(text, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(text)
    os.replace(tmp, path)

def idx_to_counts(idx_mat, n):
    B = idx_mat.shape[0]
    out = np.zeros((B, n), dtype=np.float64)
    rows = np.repeat(np.arange(B), idx_mat.shape[1])
    np.add.at(out, (rows, idx_mat.ravel().astype(np.int64)), 1.0)
    return out

def _safe_ci(x):
    x = x[np.isfinite(x)]
    if x.size == 0:
        return (None, None, None, None)
    lo, hi = np.percentile(x, [2.5, 97.5])
    return (float(lo), float(hi), float(x.mean()), float(np.median(x)))

def boot_cut_family(S, C, model_names, idx_mat, metric):
    n, ncuts, nmod = S.shape
    B = idx_mat.shape[0]
    counts = idx_to_counts(idx_mat, n)
    S_tot = S.sum(axis=0)
    C_tot = C.sum(axis=0)
    assert np.all(C_tot > 0), f'cut with zero total count: {np.where(C_tot <= 0)[0].tolist()}'
    if metric == 'rmse':
        point = np.sqrt(S_tot / C_tot[:, None])
    elif metric == 'mae':
        point = S_tot / C_tot[:, None]
    else:
        raise ValueError(metric)
    point_red = (1.0 - point / point[:, 0:1]) * 100.0
    red_boot = np.empty((B, ncuts, nmod), dtype=np.float64)
    Sflat = np.ascontiguousarray(S.reshape(n, ncuts * nmod))
    chunk = 100
    for b0 in range(0, B, chunk):
        b1 = min(B, b0 + chunk)
        cm = counts[b0:b1]
        Ssum = cm @ Sflat
        Ssum = Ssum.reshape(b1 - b0, ncuts, nmod)
        Csum = cm @ C
        with np.errstate(divide='ignore', invalid='ignore'):
            if metric == 'rmse':
                M = np.sqrt(Ssum / Csum[:, :, None])
            else:
                M = Ssum / Csum[:, :, None]
            red = (1.0 - M / M[:, :, 0:1]) * 100.0
        red[Csum <= 0] = np.nan
        red_boot[b0:b1] = red
    valid_reps = np.isfinite(red_boot[:, :, 0]).sum(axis=0)
    ci_lo = np.full((ncuts, nmod), np.nan)
    ci_hi = np.full((ncuts, nmod), np.nan)
    boot_mean = np.full((ncuts, nmod), np.nan)
    boot_med = np.full((ncuts, nmod), np.nan)
    for ci_idx in range(ncuts):
        sub = red_boot[:, ci_idx, :]
        for mi in range(nmod):
            x = sub[np.isfinite(sub[:, mi]), mi]
            if x.size:
                ci_lo[ci_idx, mi], ci_hi[ci_idx, mi] = np.percentile(x, [2.5, 97.5])
                boot_mean[ci_idx, mi] = float(x.mean())
                boot_med[ci_idx, mi] = float(np.median(x))
    return {'point_metric': point, 'point_red': point_red, 'ci_lo': ci_lo, 'ci_hi': ci_hi, 'boot_mean': boot_mean, 'boot_med': boot_med, 'valid_reps': valid_reps, 'red_boot': red_boot, 'model_names': list(model_names), 'metric': metric}

def _diff_stats(red_boot, point_red, ci_idx, mi, mi_ref):
    d = red_boot[:, ci_idx, mi] - red_boot[:, ci_idx, mi_ref]
    p = float(point_red[ci_idx, mi] - point_red[ci_idx, mi_ref])
    lo, hi, mean_d, med_d = _safe_ci(d)
    if lo is None:
        return {'point_diff_pp': p, 'ci95': [None, None], 'boot_mean_pp': None, 'boot_median_pp': None}
    return {'point_diff_pp': p, 'ci95': [lo, hi], 'boot_mean_pp': mean_d, 'boot_median_pp': med_d}

def _num_fmt(x):
    x = float(x)
    if abs(x - round(x)) < 1e-09:
        return int(round(x))
    return x

def _fmt_red(cut, model):
    return f"{cut['models'][model]['reduction_pct']:+.2f}%"

def _fmt_diff(cut, model):
    c = cut.get('comparisons_vs_ridge', {}).get(model)
    if c is None or c.get('point_diff_pp') is None:
        return 'NA'
    p = c['point_diff_pp']
    ci = c.get('ci95')
    if not ci or ci[0] is None or ci[1] is None:
        return f'{p:+.2f} [NA]'
    return f'{p:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]'

def _cut_flag(cut):
    return 'n<30' if cut.get('lt30') else ''

def _main_verdict(cut):
    c = cut.get('comparisons_vs_ridge', {}).get('cascade_ens_field')
    if not c or c.get('point_diff_pp') is None:
        return 'no valid CI'
    ci = c.get('ci95')
    if not ci or ci[0] is None or ci[1] is None:
        return 'no valid CI'
    p = float(c['point_diff_pp'])
    lo, hi = (float(ci[0]), float(ci[1]))
    if p >= 0.5 and lo > 0:
        return 'favors ensemble (>=0.5 and lower >0)'
    if p <= -0.5 and hi < 0:
        return 'reverse significant (ridge higher >=0.5 and lower >0)'
    return 'not met (diff <0.5 or CI includes 0)'

def _cut_header(with_verdict=False):
    last = 'verdict' if with_verdict else 'flag'
    return '| Cut | Metric | n slots | Count | Linear red. | Ridge red. | Single red. | Ensemble red. | Blend red. | Ensemble-ridge pp [95%CI] | Single-ridge pp [95%CI] | Blend-ridge pp [95%CI] | ' + last + ' |'

def _cut_row(cut, with_verdict=False):
    vals = [cut['title'], cut['metric'], str(int(cut['sample_n_slots'])), str(_num_fmt(cut['cell_or_weight_count'])), _fmt_red(cut, 'linear_anchor'), _fmt_red(cut, 'ridge_val'), _fmt_red(cut, 'cascade_seed1701'), _fmt_red(cut, 'cascade_ens_field'), _fmt_red(cut, 'blend_linear_cascade'), _fmt_diff(cut, 'cascade_ens_field'), _fmt_diff(cut, 'cascade_seed1701'), _fmt_diff(cut, 'blend_linear_cascade'), _main_verdict(cut) if with_verdict else _cut_flag(cut)]
    return '| ' + ' | '.join(vals) + ' |'

def _fmt_gate_val(x, unit):
    if x is None:
        return 'NA'
    if unit == 'int':
        return str(int(round(float(x))))
    if unit == 'bool':
        return 'True' if bool(x) else 'False'
    if unit == 'pp':
        return f'{float(x):+.6f}'
    return f'{float(x):.6f}'

def write_markdown(res, path):
    L = []
    add = L.append
    add('# Ridge and linear baselines versus the two-stage cascade across pre-registered cuts')
    add('')
    add(f"- generated_at: {res['generated_at']}; elapsed_sec: {res['elapsed_sec']:.1f} s; device: {res['device']}; threads: {res['threads']}; torch: {res['torch']}")
    add(f"- Lineage: southwest China (`{res['normalization']['file']}`, 1024/428/519, norm sha256={res['normalization']['sha256']})")
    add(f"- Reference evaluation: `{res['gate']['reference_file']}` (sha256={res['gate']['reference_sha256']}); reference above-ground: `{res['gate']['reference_above_file']}`")
    add('- Reduction definition: `(1 - model metric / pangu_backbone metric) x 100`; compared within the same metric, mask, and sample set;units are percentage points (pp) or percent.')
    add('- CIs: all non-station cuts use the same paired 7-day moving-block bootstrap as the paper (B=1000, rng=20261219, block7d); station cuts use a paired-slot bootstrap (B=1000, rng=20261219).')
    add('')
    mj = res['main_judgment']
    add('## 0. Pre-registered criterion (no selection, no added cuts)')
    add('')
    add(f"- Rule: {mj['rule']}")
    add(f"- Result: among the 8 main cuts, those with ensemble minus ridge >=0.5 pp and CI lower >0: **{mj['n_favors_ensemble']}** cuts; reverse-significant (ridge minus ensemble >=0.5 pp and CI lower >0): **{mj['n_reverse_significant']}** cuts.")
    add(f"- Verdict: **{('supports ensemble gain' if mj['supports_ensemble_gain'] else 'does not support ensemble gain (report as pre-registered, no added cuts)')}** (supports_ensemble_gain={mj['supports_ensemble_gain']})")
    add('')
    add('## 1. Main cut table (8 main cuts; pooled over leads except stations)')
    add('')
    add(_cut_header(with_verdict=True))
    add('|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|')
    for k in res['main_cut_keys']:
        add(_cut_row(res['cuts'][k], with_verdict=True))
    add('')
    add('Note: extreme-event cuts are conditional RMSE in physical units (t850: K; q850: g/kg; wind: m/s); terrain thirds, above-ground,and 30-72h cuts are normalized-domain RMSE; station is GHCN TAVG MAE. Reductions are relative to pangu_backbone.')
    add('')
    add('## 2. Reproduction gate (required to pass)')
    add('')
    add(f"- Reference JSON: `{res['gate']['reference_file']}` (sha256={res['gate']['reference_sha256']})")
    add(f"- required all passed: {res['gate']['required_all_passed']}; additional all passed: {res['gate']['additional_all_passed']}")
    for bucket, title in (('required_checks', '### 2.1 Required checks'), ('additional_checks', '### 2.2 Additional checks')):
        add(title)
        add('| Check | Reference | Computed | Diff (computed-reference) | Tolerance | Pass | Unit |')
        add('|---|---:|---:|---:|---:|---|---|')
        for ch in res['gate'].get(bucket, []):
            add(f"| {ch['name']} | {_fmt_gate_val(ch['reference'], ch['unit'])} | {_fmt_gate_val(ch['computed'], ch['unit'])} | {_fmt_gate_val(ch['diff'], ch['unit'])} | {ch['tol']:g} | {('PASS' if ch['passed'] else 'FAIL')} | {ch['unit']} |")
        add('')
    add('## 3. Table A: per-lead (all cuts, 12 leads)')
    add('')
    add(_cut_header(with_verdict=False))
    add('|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|')
    for k in res['table_groups'].get('all_lead', []):
        add(_cut_row(res['cuts'][k]))
    add('')
    add('## 4. Table B: per-station GHCN-Daily TAVG MAE and skill vs Pangu')
    add('')
    add('### 4.1 Per-station and pooled MAE (15 stations; 93,420 pairs)')
    add('')
    add('| Station | ID | Pairs | Pangu MAE | Linear MAE | Ridge MAE | Single MAE | Ensemble MAE | Blend MAE |')
    add('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    station_meta = res.get('station_cut_meta', [])
    for sm in station_meta:
        cut = res['cuts'][sm['key']]
        vals = [sm['name'], sm['sid'] if sm['sid'] else 'ALL', str(int(cut['cell_or_weight_count']))]
        for m in STATION_MODELS:
            vals.append(f"{cut['models'][m]['point_metric']:.4f}")
        add('| ' + ' | '.join(vals) + ' |')
    add('')
    add('### 4.2 Per-station and pooled skill vs Pangu (MAE reduction %) and paired differences')
    add('')
    add('| Station | ID | Linear skill% | Ridge skill% | Single skill% | Ensemble skill% | Blend skill% | Ensemble-ridge pp [95%CI] | Single-ridge pp [95%CI] | Blend-ridge pp [95%CI] |')
    add('|---|---|---:|---:|---:|---:|---:|---|---|---|')
    for sm in station_meta:
        cut = res['cuts'][sm['key']]
        vals = [sm['name'], sm['sid'] if sm['sid'] else 'ALL']
        for m in PRIMARY_MODELS:
            vals.append(f"{cut['models'][m]['reduction_pct']:+.2f}")
        vals += [_fmt_diff(cut, 'cascade_ens_field'), _fmt_diff(cut, 'cascade_seed1701'), _fmt_diff(cut, 'blend_linear_cascade')]
        add('| ' + ' | '.join(vals) + ' |')
    add('')
    st_res = res.get('station_tavg', {})
    if st_res:
        add('Macro-mean station skill (15-station average, %) and pooled skill (%):')
        add('')
        add('| Model | Macro skill% | Pooled skill% | Pooled MAE | Positive stations/15 |')
        add('|---|---:|---:|---:|---:|')
        for m in STATION_MODELS:
            row = st_res['models'][m]
            add(f"| {m} | {row['macro_mean_skill_15st_pct']:+.3f} | {row['pooled_skill_pct']:+.3f} | {row['pooled_mae']:.4f} | {row['positive_stations']}/15 |")
        add('')
    add('## 5. Secondary cut tables (all cuts, with per-class counts; n<30 flagged)')
    add('')
    sec_groups = [('secondary_season_pooled', '5.1 By season (pooled over leads)'), ('secondary_season_lead', '5.1b By season x lead'), ('secondary_hour_pooled', '5.2 By initialization hour (pooled over leads)'), ('secondary_hour_lead', '5.2b By initialization hour x lead'), ('secondary_wind_pooled', '5.3 Low-level wind direction/speed classes (8 classes, pooled over leads)'), ('secondary_wind_lead', '5.3b Low-level wind direction/speed classes (8 classes) x lead'), ('secondary_tail_lead', '5.4 Four extreme events by lead'), ('secondary_terrain_lead', '5.5 Terrain thirds by lead'), ('secondary_aboveground_var', '5.6 Above-ground by variable (pooled over leads)')]
    for g, title in sec_groups:
        keys = res['table_groups'].get(g, [])
        add(f'### {title} ({len(keys)} rows)')
        add('')
        if not keys:
            add('(none)')
            add('')
            continue
        add(_cut_header(with_verdict=False))
        add('|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|')
        for k in keys:
            add(_cut_row(res['cuts'][k]))
        add('')
    add('### 5.7 Per-case win/loss ratios (519 test slots; lower error wins)')
    add('')
    pc = res['per_case_win_loss']
    add(f"- Definition: {pc['definition']}")
    add('')
    add('| Range | Ensemble vs ridge W/L/T (win%) | Single vs ridge | Blend vs ridge | Linear vs ridge | Ensemble vs Pangu |')
    add('|---|---|---|---|---|---|')

    def _wr(rec):
        if rec is None:
            return 'NA'
        n = rec['n_valid']
        return f"{rec['wins']}/{rec['losses']}/{rec['ties']} ({100.0 * rec['wins'] / max(n, 1):.1f}%)"
    ov = pc['overall']
    add(f"| All 519 slots | {_wr(ov.get('cascade_ens_field_vs_ridge_val'))} | {_wr(ov.get('cascade_seed1701_vs_ridge_val'))} | {_wr(ov.get('blend_linear_cascade_vs_ridge_val'))} | {_wr(ov.get('linear_anchor_vs_ridge_val'))} | {_wr(ov.get('cascade_ens_field_vs_pangu_backbone'))} |")
    for k in res['main_cut_keys']:
        recs = pc['by_main_cut'].get(k, {})
        add(f"| {res['cuts'][k]['title']} | {_wr(recs.get('cascade_ens_field_vs_ridge_val'))} | {_wr(recs.get('cascade_seed1701_vs_ridge_val'))} | {_wr(recs.get('blend_linear_cascade_vs_ridge_val'))} | {_wr(recs.get('linear_anchor_vs_ridge_val'))} | {_wr(recs.get('cascade_ens_field_vs_pangu_backbone'))} |")
    add('')
    add('## 6. Metrics, thresholds, masks, and class definitions')
    add('')
    add('- Normalized domain: `norm_southwest_china.json`; normalized MSE/RMSE is computed with equal weight per pixel over 6 channels and the 121x121 grid.')
    add('- All-cuts metric: `sqrt(mean_l mean_slots e_l)`, identical to `pooled_primary` in `eval_main.py`.')
    add('- Extreme events: thresholds are quantiles of all 519x12x121x121 truth field values; physical-unit conditional RMSE,equal-weight pooled over masked pixels (matches reference JSON `physical_metrics.extreme_tails`).')
    th = res['thresholds']
    add('')
    add('| Event | Variable/Units | Quantile | Threshold | Rule | Pooled pixels |')
    add('|---|---|---:|---:|---|---:|')
    for ev in EVENTS:
        x = th[ev]
        add(f"| {ev} | {x['units']} | {x['quantile']:.2f} | {x['threshold']:.6f} | {x['rule']} | {th['tail_counts_pooled'][ev]} |")
    add('')
    add(f"- Terrain thirds: static DEM proxy from the 1024 training-slot z1000 climatology (`build_static_terrain`),high/low each {res['masks']['terrain']['high_pixels']} pixels; high-third threshold {res['masks']['terrain']['dem_high_min']:.5f}, low-third threshold {res['masks']['terrain']['dem_low_max']:.5f}.")
    add('- Above-ground mask: `dem < h(p0)`, where `h(p0)=(1-(p0/1013.25)^(1/5.25588))/2.25577e-5`,same as `eval_aboveground.py`; t850/u850/v850/q850 use 850 hPa, z500 uses 500 hPa, z1000 uses 1000 hPa.')
    add('')
    add('| Variable | p0 (hPa) | Height threshold (m) | Above-ground pixels |')
    add('|---|---:|---:|---:|')
    for var in VAR_NAMES:
        x = res['masks']['aboveground']['masks'][var]
        add(f"| {var} | {x['p0_hpa']:.1f} | {x['h_threshold_m']:.3f} | {x['n_pixels']} |")
    add('')
    add('- Above-ground pooled cut: normalized MSE is computed per variable over its own above-ground mask, then averaged equally over 6 variables;per-variable cuts are normalized RMSE within each mask.')
    add('- Season: calendar month of initialization into DJF/MAM/JJA/SON; initialization hour: 00/06/12/18 UTC.Each season/hour class includes all 12 leads (per-lead tables) or pooled over leads.')
    add(f"- Low-level wind: area mean of u850/v850 over the 121x121 window from the initialization analysis `all_data_five_year.npy`;dominant component: zonal when `|u|>=|v|` (u>=0 west, u<0 east), otherwise meridional (v>=0 south, v<0 north);then split at the median speed over 519 slots {res['wind_regime']['median_speed']:.6f} m/s into weak (<= median) and strong (> median).")
    add('')
    add('| Wind class | Count | n<30 |')
    add('|---|---:|---|')
    for cls in WIND_CLASSES:
        n = res['wind_regime']['counts'][cls]
        add(f"| {cls} | {n} | {('yes' if n < 30 else 'no')} |")
    add('')
    add(f"- Season counts: {json.dumps(res['classes']['season_counts'], ensure_ascii=False)}")
    add(f"- Initialization-hour counts: {json.dumps(res['classes']['hour_counts'], ensure_ascii=False)}")
    add(f'- 30-72 h: leads 4-11 (30,36,...,72 h), 8 leads; other cuts pool all 12 leads.')
    add('- Stations: 15 GHCN stations, GHCN-Daily TAVG (tenths degC / 10, 2019/2020);t850 bilinearly interpolated to stations, with MOS coefficients from `/data/deltacast/stations.json`;519x12x15=93,420 pairs; station skill = 1 - MAE/MAE_pangu.')
    add('')
    lt30 = [k for k, c in res['cuts'].items() if c.get('lt30')]
    add(f'- Cuts with fewer than 30 samples ({len(lt30)} total): ' + (', '.join((f'`{k}`' for k in lt30)) if lt30 else 'none'))
    add('')
    add('## 7. Reproduction and code provenance')
    add('')
    cp = res['code_provenance']
    add(f"- Script: `{cp['script']}` sha256={cp['script_sha256']}")
    add(f"- Base evaluation: `{cp['base_eval_script']['path']}` sha256={cp['base_eval_script']['sha256']}")
    add(f"- Above-ground reference: `{cp['base_aboveground_script']['path']}` sha256={cp['base_aboveground_script']['sha256']}")
    add(f"- Common module: `{cp['common']['path']}` sha256={cp['common']['sha256']}")
    add('- Reused verbatim (functions/blocks): ' + ', '.join(cp['reused_verbatim']))
    add('- New or generalized: ' + '; '.join(cp['new_or_generalized']))
    add('')
    add('## 8. Runtime and notes')
    add('')
    add(f"- host: {res['host']}; numpy={res['numpy']}; torch={res['torch']}; thread cap 12; no model training.")
    add('- Read-only inputs: southwest China weights/precompute/norm, ERA5 analyses, Pangu backgrounds, GHCN stations, and reference evaluation JSON; earlier lineage weights and tables were not used.')
    add('- All numbers can be reproduced by `eval_ridge_cuts.py` in the same directory; `ridge_cuts.json` contains full cut definitions, per-model metrics, bootstrap metadata, and gate comparisons.')
    add('')
    atomic_write_text('\n'.join(L) + '\n', path)

def run_self_test():
    rng = np.random.default_rng(0)
    for metric in ('rmse', 'mae'):
        n, nc, nm, B = (20, 4, 5, 30)
        S = rng.random((n, nc, nm)) + 0.1
        C = np.ones((n, nc))
        C[:, 3] = 0.0
        C[:5, 3] = 1.0
        idx = rng.integers(0, n, size=(B, n), dtype=np.int32)
        res = boot_cut_family(S, C, [f'm{i}' for i in range(nm)], idx, metric)
        assert res['point_metric'].shape == (nc, nm)
        assert res['point_red'].shape == (nc, nm)
        assert res['red_boot'].shape == (B, nc, nm)
        assert res['valid_reps'][3] > 0
        assert np.isfinite(res['point_metric']).all()
    print('SELF-TEST OK')
if A.self_test:
    run_self_test()
    sys.exit(0)
if A.render_from_json:
    with open(A.render_from_json, 'r', encoding='utf-8') as f:
        _res = json.load(f)
    _out = os.path.join(A.out_dir, 'ridge_cuts_tables.md')
    os.makedirs(A.out_dir, exist_ok=True)
    write_markdown(_res, _out)
    log(f'rendered markdown from {A.render_from_json} -> {_out}')
    sys.exit(0)
t_start_all = time.time()
os.makedirs(A.out_dir, exist_ok=True)
log(f'eval_ridge_cuts start pid={os.getpid()} host={os.uname().nodename} threads={torch.get_num_threads()} torch={torch.__version__} numpy={np.__version__} out_dir={A.out_dir}')
splits = cc.validate_splits()
meta = splits['meta']
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
train_slots = splits['train']
val_slots = splits['val']
test_slots = splits['test']
n_test = len(test_slots)
assert len(train_slots) == 1024 and len(val_slots) == 428 and (n_test == 519)
norm = cc.ensure_norm()
assert os.path.abspath(cc.NORM_FILE).endswith('southwest_china/norm_southwest_china.json')
norm_sha = cc.sha256_file(cc.NORM_FILE)
CH = np.load(cc.ALL_DATA, mmap_mode='r')
mu32 = np.asarray(norm['mu'], dtype=np.float32).reshape(6, 1, 1)
sd32 = np.asarray(norm['sd'], dtype=np.float32).reshape(6, 1, 1)
mu64 = np.asarray(norm['mu'], dtype=np.float64).reshape(6, 1, 1)
sd64 = np.asarray(norm['sd'], dtype=np.float64).reshape(6, 1, 1)
mu32b = mu32[None]
sd32b = sd32[None]
mu64b = mu64[None]
sd64b = sd64[None]
log(f"splits PASS train=1024 val=428 test=519 overlaps=0 strict_order=True; norm={cc.NORM_FILE} scope={norm.get('scope')} sha256={norm_sha[:16]}...")
GH_DIR = '/data/deltacast/ghcnd_yunnan'
STATION_JSON = '/data/deltacast/stations.json'
STATIONS = {'CHM00056444': ('Deqin', 28.45, 98.883, 3318.0), 'CHM00056651': ('Lijiang', 26.833, 100.467, 2394.0), 'CHM00056739': ('Tengchong', 25.117, 98.483, 1650.0), 'CHM00056768': ('Chuxiong', 25.017, 101.517, 1775.0), 'CHM00056778': ('Kunming', 25.017, 102.683, 1892.0), 'CHM00056951': ('Lincang', 23.95, 100.217, 1503.0), 'CHM00056954': ('Lancang', 22.567, 99.933, 1055.0), 'CHM00056964': ("Pu'er", 22.767, 100.983, 1302.0), 'CHM00056985': ('Mengzi', 23.383, 103.383, 1301.0), 'CHM00056492': ('Yibin', 28.8, 104.6, 342.0), 'CHM00056671': ('Huili', 26.65, 102.25, 1788.0), 'CHM00057516': ('Chongqing', 29.583, 106.467, 416.0), 'CHM00057707': ('Bijie', 27.3, 105.233, 1511.0), 'CHM00057902': ('Xingren', 25.433, 105.183, 1379.0), 'CHM00059211': ('Baise', 23.9, 106.6, 177.0)}
SID_LIST = list(STATIONS.keys())
STATION_NAMES = [STATIONS[sid][0] for sid in SID_LIST]

def load_ghcn_tavg():
    tgt = {}
    for sid in STATIONS:
        with open(f'{GH_DIR}/{sid}.csv', newline='') as fh:
            for row in csv.DictReader(fh):
                d = row.get('DATE', '')
                if not d.startswith(('2019', '2020')):
                    continue
                v = row.get('TAVG', '')
                try:
                    x = float(v) / 10.0
                except (TypeError, ValueError):
                    continue
                if -60.0 <= x <= 60.0:
                    tgt[sid, d] = x
    return tgt
GHCN_TGT = load_ghcn_tavg()
with open(STATION_JSON, 'r', encoding='utf-8') as _f:
    _station = json.load(_f)
MOS_COEF = {sid: (float(_station['mos']['coef'][sid]['b']), float(_station['mos']['coef'][sid]['a'])) for sid in SID_LIST}
assert len(MOS_COEF) == 15 and _station.get('pairs') == 93420, 'station MOS protocol mismatch'
STATION_BIL = []
for sid in SID_LIST:
    name, lat, lon, elev = STATIONS[sid]
    i_f = (40.0 - lat) / 0.25
    j_f = (lon - 90.0) / 0.25
    i0 = min(max(int(math.floor(i_f)), 0), 119)
    j0 = min(max(int(math.floor(j_f)), 0), 119)
    di = min(max(i_f - i0, 0.0), 1.0)
    dj = min(max(j_f - j0, 0.0), 1.0)
    STATION_BIL.append((i0, j0, di, dj))
_st_i0 = np.asarray([x[0] for x in STATION_BIL], dtype=np.int64)
_st_j0 = np.asarray([x[1] for x in STATION_BIL], dtype=np.int64)
_st_di = np.asarray([x[2] for x in STATION_BIL], dtype=np.float64)
_st_dj = np.asarray([x[3] for x in STATION_BIL], dtype=np.float64)
STATION_Y = np.empty((n_test, RK, 15), dtype=np.float64)
for _i, _k in enumerate(test_slots):
    for _l in range(RK):
        _date = cc.slot_datetime(int(_k) + 1 + _l, meta).date().isoformat()
        for _si, _sid in enumerate(SID_LIST):
            _y = GHCN_TGT.get((_sid, _date))
            assert _y is not None, f'missing GHCN TAVG {_sid} {_date}'
            STATION_Y[_i, _l, _si] = _y
STATION_PRED = {m: np.empty((n_test, RK, 15), dtype=np.float64) for m in STATION_MODELS}
assert STATION_Y.size == 93420
log(f'station TAVG protocol ready: 15 stations x {n_test} slots x {RK} leads = {STATION_Y.size} pairs; MOS coefficients loaded verbatim from {STATION_JSON}')
static_np, static_hash = cc.build_static_terrain(train_slots, meta, CH)
dem_flat = static_np[0].astype(np.float64).ravel()
dem_order = np.argsort(dem_flat, kind='mergesort')
n_third = N_PIXELS // 3
mask_low_flat = np.zeros(N_PIXELS, dtype=bool)
mask_high_flat = np.zeros(N_PIXELS, dtype=bool)
mask_low_flat[dem_order[:n_third]] = True
mask_high_flat[dem_order[-n_third:]] = True
mask_low = mask_low_flat.reshape(H, W)
mask_high = mask_high_flat.reshape(H, W)
terrain_ctx = {'static_source': 'common.build_static_terrain (1024 train slots only, z1000 proxy)', 'static_hash': static_hash, 'n_grid_points': N_PIXELS, 'high_elevation_definition': 'top 1/3 static DEM grid points (highest values)', 'low_elevation_definition': 'bottom 1/3 static DEM grid points (lowest values, basin proxy)', 'high_pixels': int(n_third), 'low_pixels': int(n_third), 'excluded_middle_pixels': int(N_PIXELS - 2 * n_third), 'dem_high_min': float(dem_flat[dem_order[-n_third]]), 'dem_low_max': float(dem_flat[dem_order[n_third - 1]]), 'metric': 'normalized-domain MSE over all 519 slots x 12 leads x 6 channels x mask pixels; reduction% vs pangu_backbone'}
log(f"terrain masks: high top-{n_third} DEM>={terrain_ctx['dem_high_min']:.4f}, low bottom-{n_third} DEM<={terrain_ctx['dem_low_max']:.4f}, middle excluded={N_PIXELS - 2 * n_third}")
DEM_PATH = '/data/deltacast/southwest_china/ablation/dem_121.npy'
assert os.path.isfile(DEM_PATH), f'missing DEM: {DEM_PATH}'
_dem_raw = np.load(DEM_PATH)
assert _dem_raw.shape == (H, W), f'unexpected DEM shape: {_dem_raw.shape}'
dem = _dem_raw.astype(np.float64)
assert np.isfinite(dem).all(), 'non-finite DEM values'
dem_sha = cc.sha256_file(DEM_PATH)

def pressure_hpa(h_m):
    return 1013.25 * (1.0 - 2.25577e-05 * np.asarray(h_m, dtype=np.float64)) ** 5.25588

def height_m(p0_hpa):
    return float((1.0 - (float(p0_hpa) / 1013.25) ** (1.0 / 5.25588)) / 2.25577e-05)
AG_MASKS = []
AG_NPIX = []
ag_masks_json = {}
for ci, var in enumerate(VAR_NAMES):
    p0 = P0_BY_CHANNEL[var]
    h_thr = height_m(p0)
    m = dem < h_thr
    n_pix = int(m.sum())
    assert n_pix > 0, f'empty above-ground mask for {var}'
    AG_MASKS.append(m)
    AG_NPIX.append(n_pix)
    ag_masks_json[var] = {'p0_hpa': float(p0), 'h_threshold_m': float(h_thr), 'n_pixels': n_pix, 'frac_above_ground': float(n_pix / float(H * W)), 'n_pixels_below_ground': int(H * W - n_pix)}
    log(f'aboveground mask {var:5s} p0={p0:6.1f} hPa h_thr={h_thr:8.3f} m n_above={n_pix:5d}/{H * W} frac={n_pix / float(H * W):.6f}')
ag_mask_def = {'pressure_height_formula': 'p(h) = 1013.25 * (1 - 2.25577e-5 * h) ** 5.25588  [hPa]', 'threshold_height_formula': 'h(p0) = (1 - (p0/1013.25) ** (1/5.25588)) / 2.25577e-5  [m]', 'mask_rule': 'above_ground = dem_m < h(p0); pixel is included only when true', 'channel_p0_hpa': {v: float(P0_BY_CHANNEL[v]) for v in VAR_NAMES}, 'note': 't850,u850,v850,q850 share p0=850 hPa; z500 p0=500 hPa; z1000 p0=1000 hPa'}
_dates = [cc.slot_datetime(int(k), meta) for k in test_slots]
u_bar = np.empty(n_test, dtype=np.float64)
v_bar = np.empty(n_test, dtype=np.float64)
for i, k in enumerate(test_slots):
    d, p = divmod(int(k), 4)
    a = np.asarray(CH[d, :, p], dtype=np.float64)
    assert np.isfinite(a).all(), f'non-finite init analysis at slot {k}'
    u_bar[i] = float(a[1].mean())
    v_bar[i] = float(a[2].mean())
speed = np.sqrt(u_bar * u_bar + v_bar * v_bar)
wind_median = float(np.median(speed))
wind_dir = []
for i in range(n_test):
    if abs(u_bar[i]) >= abs(v_bar[i]):
        wind_dir.append('West' if u_bar[i] >= 0 else 'East')
    else:
        wind_dir.append('South' if v_bar[i] >= 0 else 'North')
wind_cls = [f"{wind_dir[i]}_{('weak' if speed[i] <= wind_median else 'strong')}" for i in range(n_test)]
wind_counts = {c: int(sum((1 for x in wind_cls if x == c))) for c in WIND_CLASSES}
seasons = []
for t in _dates:
    mon = t.month
    seasons.append('DJF' if mon in (12, 1, 2) else 'MAM' if mon in (3, 4, 5) else 'JJA' if mon in (6, 7, 8) else 'SON')
init_hours = [f'{t.hour:02d}' for t in _dates]
season_counts = {s: int(sum((1 for x in seasons if x == s))) for s in SEASON_ORDER}
hour_counts = {h: int(sum((1 for x in init_hours if x == h))) for h in HOUR_ORDER}
assert sum(season_counts.values()) == n_test and sum(hour_counts.values()) == n_test
assert sum(wind_counts.values()) == n_test
log(f'wind regime median_speed={wind_median:.6f} counts={wind_counts}; seasons={season_counts}; init_hours={hour_counts}')
if A.preflight:
    print('PREFLIGHT OK')
    print('dem_sha', dem_sha, 'terrain', terrain_ctx['high_pixels'], terrain_ctx['dem_high_min'], terrain_ctx['dem_low_max'])
    print('aboveground_pixels', {v: ag_masks_json[v]['n_pixels'] for v in VAR_NAMES})
    print('wind_counts', wind_counts, 'wind_median', wind_median)
    print('season_counts', season_counts, 'hour_counts', hour_counts)
    print('station_pairs', STATION_Y.size, 'stations', len(SID_LIST))
    sys.exit(0)
assert os.path.exists(A.ref_json), f'missing reference JSON: {A.ref_json}'
with open(A.ref_json, 'r', encoding='utf-8') as _f:
    REF = json.load(_f)
REF_SHA = cc.sha256_file(A.ref_json)
assert REF.get('slots') == [int(k) for k in test_slots], 'reference slots differ from test slots'
assert REF['normalization']['sha256'] == norm_sha, 'reference norm sha mismatch'
assert REF['splits']['sizes'] == {'train': 1024, 'val': 428, 'test': 519}
assert os.path.exists(A.ref_aboveground), f'missing aboveground reference JSON: {A.ref_aboveground}'
with open(A.ref_aboveground, 'r', encoding='utf-8') as _f:
    REF_ABOVE = json.load(_f)
REF_ABOVE_SHA = cc.sha256_file(A.ref_aboveground)
for _p in (A.ref_script, A.ref_aboveground_script, cc.__file__):
    assert os.path.exists(_p), f'missing reference script: {_p}'
log(f'reference lineage OK: ref_json={A.ref_json} sha={REF_SHA[:16]}...; ref_above={A.ref_aboveground} sha={REF_ABOVE_SHA[:16]}...')
LVARS = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
LAND_MM = {y: [np.load(f'{cc.LAND}/{v}_{y}.npy', mmap_mode='r') for v in LVARS] for y in range(2016, 2021)}

def truth_raw_at(kl, dtype=np.float32):
    kl = int(kl)
    assert 0 <= kl < T, f'slot out of range: {kl}'
    d, p = divmod(kl, 4)
    d = min(d, N - 1)
    assert str(mask[d]) == '1', f'truth mask missing at kl={kl}'
    a = np.asarray(CH[d, :, p], dtype=dtype)
    assert np.isfinite(a).all(), f'non-finite truth at kl={kl}'
    return a

def land_at(ds, hh):
    y = int(ds[:4])
    doy = (dt.date(y, int(ds[4:6]), int(ds[6:8])) - dt.date(y, 1, 1)).days
    idx = doy * 4 + int(hh) // 6
    ms = LAND_MM.get(y)
    blocks = [np.array(m[idx], 'float32') if ms and idx < m.shape[0] else np.full((121, 121), np.nan, 'float32') for m in ms or []]
    b = np.stack(blocks)
    return (b, np.isfinite(b).all(axis=0).astype('float32'))

class Head(nn.Module):

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))

    def forward(self, x):
        return self.net(x)

def check_stage1_lineage():
    assert os.path.exists(cc.STAGE1_CKPT), f'missing Stage-1 checkpoint: {cc.STAGE1_CKPT}'
    sha = cc.sha256_file(cc.STAGE1_CKPT)
    ck = torch.load(cc.STAGE1_CKPT, map_location='cpu', weights_only=False)
    assert ck.get('init') == 'random_from_scratch', f"Stage-1 init={ck.get('init')}"
    assert ck.get('window_bottleneck') is True and ck.get('train_window_bottleneck') is True
    assert ck.get('precompute_window_bottleneck') is True
    assert os.path.abspath(str(ck.get('norm_file', ''))) == os.path.abspath(cc.NORM_FILE)
    if ck.get('norm_sha256'):
        assert str(ck['norm_sha256']) == norm_sha, 'Stage-1 norm sha mismatch'
    assert int(ck.get('n_train_slots_used', -1)) == 1024 and int(ck.get('train_limit', 0)) == 0
    assert os.path.exists(COVERAGE_FILE), f'missing precompute coverage: {COVERAGE_FILE}'
    with open(COVERAGE_FILE, 'r', encoding='utf-8') as f:
        cov = json.load(f)
    assert cov.get('checkpoint_sha256') == sha, 'precompute coverage checkpoint sha mismatch'
    assert cov.get('norm_sha256') == norm_sha, 'precompute coverage norm sha mismatch'
    assert cov.get('window_bottleneck') is True and cov.get('init') == 'random_from_scratch'
    assert int(cov.get('candidates_history_valid', -1)) == 1971 and int(cov.get('files_ok', -1)) == 1971
    assert cov.get('split_sizes') == {'train': 1024, 'val': 428, 'test': 519}
    return {'checkpoint': cc.STAGE1_CKPT, 'checkpoint_sha256': sha, 'init': ck.get('init'), 'window_bottleneck': True, 'norm_file': ck.get('norm_file'), 'best_val': ck.get('best_val'), 'best_step': ck.get('best_step'), 'static_hash': ck.get('static_hash'), 'coverage_file': COVERAGE_FILE, 'coverage_sha256': cc.sha256_file(COVERAGE_FILE), 'coverage_files_ok': int(cov['files_ok']), 'coverage_candidates': int(cov['candidates_history_valid'])}

def load_heads():
    heads, stats, head_info = ({}, {}, {})
    for s in SEEDS:
        p = f'{cc.CKPT_ROOT}/head_seed{s}/checkpoint.pt'
        assert os.path.exists(p), f'missing head checkpoint: {p}'
        ck = torch.load(p, map_location='cpu', weights_only=False)
        assert int(ck.get('seed', -1)) == s, f"head seed mismatch {p}: {ck.get('seed')}"
        assert int(ck.get('cin', -1)) == CIN and 'best_state' in ck and ('head' in ck)
        assert os.path.abspath(str(ck.get('train_slots_file', ''))) == os.path.abspath(cc.TRAIN_SLOTS_FILE)
        assert os.path.abspath(str(ck.get('val_slots_file', ''))) == os.path.abspath(cc.VAL_SLOTS_FILE)
        assert int(ck.get('n_train_slots_used', -1)) == 1024 and int(ck.get('train_limit', 0)) == 0
        assert int(ck.get('n_val_slots_used', -1)) == 428
        assert os.path.abspath(str(ck.get('norm_file', ''))) == os.path.abspath(cc.NORM_FILE)
        if ck.get('norm_sha256'):
            assert str(ck['norm_sha256']) == norm_sha, f'head norm sha mismatch {p}'
        assert ck.get('test_slots_used') is False, 'head checkpoint says test slots were used'
        h = Head(CIN).to('cpu')
        h.load_state_dict(ck['head'])
        h.eval()
        heads[s] = h
        profiles_mean = np.asarray(ck['profiles_mean'], dtype=np.float32).reshape(26, 1, 1)
        profiles_std = np.asarray(ck['profiles_std'], dtype=np.float32).reshape(26, 1, 1)
        lm = np.asarray(ck['land_mean'], dtype=np.float32).reshape(8, 1, 1)
        ls = np.asarray(ck['land_std'], dtype=np.float32).reshape(8, 1, 1)
        for arr in (profiles_mean, profiles_std, lm, ls):
            assert np.isfinite(arr).all()
        assert (profiles_std > 0).all() and (ls > 0).all()
        stats[s] = {'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': lm, 'land_std': ls}
        head_info[str(s)] = {'checkpoint': p, 'sha256': cc.sha256_file(p), 'best_val': ck.get('best_val'), 'best_ep': ck.get('best_ep'), 'cin': CIN}
        log(f"head s{s} lineage OK: {p} best_val={ck.get('best_val')} best_ep={ck.get('best_ep')}")
    return (heads, stats, head_info)

def fit__anchor(train_slots, verbose=True):
    S = len(train_slots)
    F = 13
    t0 = time.time()
    B = np.empty((RK, S, 6, N_PIXELS), dtype=np.float64)
    for s, k in enumerate(train_slots):
        bp = cc.background_path(k, meta)
        assert os.path.exists(bp), f'missing bg for anchor fit: {bp}'
        raw = np.load(bp).astype(np.float64)
        bn = (raw - mu64b) / sd64b
        B[:, s] = bn.reshape(RK, 6, N_PIXELS)
        if (s + 1) % 256 == 0 or s + 1 == S:
            log(f'anchor fit: bg preload {s + 1}/{S} ({time.time() - t0:.0f}s)')
    b0 = B[0]
    XtX = np.empty((RK, N_PIXELS, F, F), dtype=np.float64)
    Xty = np.empty((RK, N_PIXELS, F, 6), dtype=np.float64)
    ntr = np.zeros(RK, dtype=np.int64)
    for l in range(RK):
        valid_s, valid_k, valid_tr = ([], [], [])
        for s, k in enumerate(train_slots):
            kl = int(k) + 1 + l
            if kl >= T:
                continue
            d, p = divmod(kl, 4)
            d = min(d, N - 1)
            if str(mask[d]) != '1':
                continue
            tr = np.asarray(CH[d, :, p], dtype=np.float64)
            if not np.isfinite(tr).all():
                continue
            valid_s.append(s)
            valid_k.append(k)
            valid_tr.append(tr)
        Sv = len(valid_s)
        ntr[l] = Sv
        s_idx = np.asarray(valid_s, dtype=np.int64)
        bl = np.ascontiguousarray(B[l, s_idx])
        blT = np.ascontiguousarray(bl.transpose(0, 2, 1))
        b0T = np.ascontiguousarray(b0[s_idx].transpose(0, 2, 1))
        Fmat = np.empty((Sv, N_PIXELS, F), dtype=np.float64)
        Fmat[:, :, :6] = blT
        Fmat[:, :, 6:12] = blT - b0T
        Fmat[:, :, 12] = 1.0
        Dmat = np.empty((Sv, 6, N_PIXELS), dtype=np.float64)
        for vi, tr in enumerate(valid_tr):
            trn = (tr - mu64) / sd64
            Dmat[vi] = trn.reshape(6, N_PIXELS) - bl[vi]
        X = np.ascontiguousarray(Fmat.transpose(1, 0, 2))
        Xt = np.ascontiguousarray(X.transpose(0, 2, 1))
        Dt = np.ascontiguousarray(Dmat.transpose(2, 0, 1))
        XtX[l] = np.matmul(Xt, X)
        Xty[l] = np.matmul(Xt, Dt)
        if verbose:
            log(f'anchor fit: lead {l} valid={Sv} XtX/Xty done ({time.time() - t0:.0f}s)')
        del bl, blT, b0T, Fmat, Dmat, X, Xt, Dt, valid_tr
    lam = 0.001 * float(np.trace(XtX, axis1=-2, axis2=-1).mean()) / F
    A_ = XtX + lam * np.eye(F)[None, None]
    W = np.linalg.solve(A_, Xty)
    W32 = W.reshape(RK, 121, 121, F, 6).astype(np.float32)
    assert np.isfinite(W32).all()
    meta_fit = {'fit_slots_file': cc.TRAIN_SLOTS_FILE, 'n_train_slots': S, 'n_valid_per_lead': [int(x) for x in ntr.tolist()], 'lam': float(lam), 'W_shape': list(W32.shape), 'W_dtype': 'float32', 'W_sha256': hashlib.sha256(W32.tobytes()).hexdigest(), 'fit_norm': cc.NORM_FILE, 'fit_norm_sha256': norm_sha, 'fit_dtype': 'float64', 'ridge_rule': 'lambda = 1e-3 * mean(trace(XtX)) / 13', 'features': 'f13=[b_norm(6), b_norm-b0_norm(6), 1]', 'target': 'truth_norm - b_norm', 'prediction': 'L = b_norm + f13 @ W[l]', 'elapsed_sec': round(time.time() - t0, 1)}
    expected = [1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1023, 1000, 999, 977]
    assert meta_fit['n_valid_per_lead'] == expected, meta_fit['n_valid_per_lead']
    del B, b0, A_, W
    return (W32, meta_fit, XtX, Xty, float(lam))

def val_ridge_search(XtX_tr, Xty_tr, lam_base, val_slots, verbose=True):
    S = len(val_slots)
    F = 13
    NP = N_PIXELS
    ONES = np.ones((1, NP), dtype=np.float64)
    XtXv = np.zeros((RK, NP, F, F), dtype=np.float64)
    Xtyv = np.zeros((RK, NP, F, 6), dtype=np.float64)
    d2v = np.zeros(RK, dtype=np.float64)
    nval = np.zeros(RK, dtype=np.int64)
    t0 = time.time()
    for s, k in enumerate(val_slots):
        k = int(k)
        bp = cc.background_path(k, meta)
        assert os.path.exists(bp), f'missing bg for val ridge search: {bp}'
        raw = np.load(bp).astype(np.float64)
        bn = ((raw - mu64b) / sd64b).reshape(RK, 6, NP)
        b0 = bn[0]
        for l in range(RK):
            kl = k + 1 + l
            if kl >= T:
                continue
            d, p = divmod(kl, 4)
            d = min(d, N - 1)
            if str(mask[d]) != '1':
                continue
            tr = np.asarray(CH[d, :, p], dtype=np.float64)
            if not np.isfinite(tr).all():
                continue
            trn = (tr - mu64) / sd64
            D = trn.reshape(6, NP) - bn[l]
            features_13 = np.concatenate([bn[l], bn[l] - b0, ONES], axis=0)
            XtXv[l] += np.einsum('fn,gn->nfg', features_13, features_13, optimize=True)
            Xtyv[l] += np.einsum('fn,cn->nfc', features_13, D, optimize=True)
            d2v[l] += float(np.dot(D.ravel(), D.ravel()))
            nval[l] += 1
        if (s + 1) % 100 == 0 or s + 1 == S:
            log(f'val ridge search: accum {s + 1}/{S} ({time.time() - t0:.0f}s) nval={nval.tolist()}')
    assert (nval > 0).all(), f'val lead without valid pairs: {nval.tolist()}'
    mults = [1, 3, 10, 30, 100, 300, 1000, 3000]
    grid = []
    W_best = None
    best = None
    for mult in mults:
        lam = float(mult) * float(lam_base)
        A_ = XtX_tr + lam * np.eye(F)[None, None]
        W = np.linalg.solve(A_, Xty_tr)
        assert np.isfinite(W).all()
        mse_l = np.empty(RK, dtype=np.float64)
        for l in range(RK):
            Wl = W[l]
            tmp = np.einsum('nfg,ngc->nfc', XtXv[l], Wl, optimize=True)
            quad = float(np.sum(tmp * Wl))
            lin = float(np.sum(Wl * Xtyv[l]))
            sse = quad - 2.0 * lin + d2v[l]
            mse_l[l] = sse / (float(nval[l]) * NP * 6.0)
        rmse_l = np.sqrt(np.maximum(mse_l, 0.0))
        pooled = float(np.sqrt(np.mean(mse_l)))
        grid.append({'mult': int(mult), 'lam': lam, 'val_pooled_rmse': pooled, 'val_per_lead_rmse': [float(x) for x in rmse_l]})
        log(f'val ridge grid mult={mult:5d} lam={lam:.9g} val_pooled_rmse={pooled:.6f}')
        if best is None or pooled < best[0]:
            best = (pooled, mult, lam, W.reshape(RK, 121, 121, F, 6).astype(np.float32))
    best_val, best_mult, best_lam, W_best32 = best
    meta_v = {'scope': 'val 428 slots ONLY for lambda selection; test 519 never read', 'val_slots_file': cc.VAL_SLOTS_FILE, 'n_val_slots': S, 'n_valid_per_lead': [int(x) for x in nval.tolist()], 'lam_base': float(lam_base), 'mult_grid': mults, 'best_mult': int(best_mult), 'best_lam': float(best_lam), 'best_val_pooled_rmse': float(best_val), 'grid': grid, 'elapsed_sec': round(time.time() - t0, 1)}
    del XtXv, Xtyv, d2v
    return (W_best32, meta_v)
COVERAGE_FILE = f'{cc.DATA_ROOT}/precompute_coverage.json'
total_cells = n_test * RK * CELLS
buf_t = np.empty(total_cells, dtype=np.float32)
buf_q = np.empty(total_cells, dtype=np.float32)
buf_w = np.empty(total_cells, dtype=np.float32)
pos = 0
t_thr = time.time()
for si, k in enumerate(test_slots):
    for l in range(RK):
        raw = truth_raw_at(int(k) + 1 + l, np.float32)
        buf_t[pos:pos + CELLS] = raw[0].ravel()
        buf_q[pos:pos + CELLS] = raw[3].ravel()
        u = raw[1]
        v = raw[2]
        buf_w[pos:pos + CELLS] = np.sqrt(u * u + v * v).ravel()
        pos += CELLS
    if (si + 1) % 100 == 0:
        log(f'tail-threshold truth prepass {si + 1}/{n_test} ({time.time() - t_thr:.0f}s)')
assert pos == total_cells
THR_T_P95 = float(np.quantile(buf_t, 0.95))
THR_T_P5 = float(np.quantile(buf_t, 0.05))
THR_Q_P90 = float(np.quantile(buf_q, 0.9))
THR_W_P90 = float(np.quantile(buf_w, 0.9))
del buf_t, buf_q, buf_w
tail_ctx = {'scope': 'thresholds from ALL evaluation-period physical truth values: 519 slots x 12 leads x 121 x 121 pixels', 't850_warm_P95': {'units': 'K', 'quantile': 0.95, 'threshold': THR_T_P95, 'rule': 'truth t850 > P95'}, 't850_cold_P5': {'units': 'K', 'quantile': 0.05, 'threshold': THR_T_P5, 'rule': 'truth t850 < P5'}, 'q850_wet_P90': {'units': 'g/kg', 'quantile': 0.9, 'threshold': THR_Q_P90 * 1000.0, 'rule': 'truth q850 > P90'}, 'wind850_P90': {'units': 'm/s', 'quantile': 0.9, 'threshold': THR_W_P90, 'rule': 'truth sqrt(u850^2+v850^2) > P90'}, 'pooling': 'same-weight mask pooling over all masked (slot, lead, pixel) cells; no additional weighting'}
log(f'tail thresholds: t850 P95={THR_T_P95:.3f}K P5={THR_T_P5:.3f}K | q850 P90={THR_Q_P90 * 1000:.4f}g/kg | wind850 P90={THR_W_P90:.3f}m/s')
log('refit linear_anchor on 1024 train slots (norm_southwest_china) ...')
W32, fit_info, XtX_tr, Xty_tr, lam_base = fit__anchor(train_slots, verbose=True)
W64 = W32.astype(np.float64)
W_sha256 = hashlib.sha256(W32.tobytes()).hexdigest()
log(f"linear_anchor refit DONE n_valid={fit_info['n_valid_per_lead']} lam={fit_info['lam']:.12f} W_sha={W_sha256[:16]}... elapsed={fit_info['elapsed_sec']}s")
log('val-428 RidgeCV search for ridge_val (val only; test 519 untouched) ...')
W_ridge32, ridge_val_info = val_ridge_search(XtX_tr, Xty_tr, lam_base, val_slots, verbose=True)
W_ridge64 = W_ridge32.astype(np.float64)
W_ridge_sha256 = hashlib.sha256(W_ridge32.tobytes()).hexdigest()
del XtX_tr, Xty_tr
log(f"ridge_val selected mult={ridge_val_info['best_mult']} lam={ridge_val_info['best_lam']:.9g} val_pooled_rmse={ridge_val_info['best_val_pooled_rmse']:.6f} W_sha={W_ridge_sha256[:16]}...")
assert ridge_val_info['best_mult'] == REF['anchor']['ridge_val_selection']['best_mult'], 'ridge best_mult differs from reference'
assert abs(ridge_val_info['best_val_pooled_rmse'] - REF['anchor']['ridge_val_selection']['best_val_pooled_rmse']) < 1e-09, 'ridge val rmse differs from reference'
assert fit_info['n_valid_per_lead'] == REF['anchor']['linear_anchor']['n_valid_per_lead']
log(f"anchor/ridge lineage vs reference: W_sha_match={W_sha256 == REF['anchor']['linear_anchor']['W_sha256']} ridge_W_sha_match={W_ridge_sha256 == REF['anchor']['ridge_val_W_sha256']} lam_diff={fit_info['lam'] - REF['anchor']['linear_anchor']['lam']:+.3e}")
stage1_info = check_stage1_lineage()
heads, head_stats, head_info = load_heads()
log(f"Stage-1 lineage OK: sha={stage1_info['checkpoint_sha256'][:16]}... init={stage1_info['init']} window_bottleneck=True coverage={stage1_info['coverage_files_ok']}/1971")
S_all_lead = np.zeros((n_test, RK, len(MODELS)), dtype=np.float64)
S_tail_lead = np.zeros((n_test, RK, len(EVENTS), len(MODELS)), dtype=np.float64)
C_tail_lead = np.zeros((n_test, RK, len(EVENTS)), dtype=np.int64)
S_terr_lead = np.zeros((n_test, RK, 2, len(MODELS)), dtype=np.float64)
S_ag_lead = np.zeros((n_test, RK, 6, len(MODELS)), dtype=np.float64)
ones13 = np.ones((1, H, W), dtype=np.float64)
t_loop = time.time()
with torch.inference_mode():
    for i, k in enumerate(test_slots):
        k = int(k)
        d, p = divmod(k, 4)
        ds = days[d]
        hh = f'{int(hours[p]):02d}'
        zpath = os.path.join(cc.STAGE1_POOL, f'slot_{k}.npz')
        assert os.path.exists(zpath), f'missing stage1 slot: {zpath}'
        z = np.load(zpath)
        assert tuple(z['d1'].shape) == (RK, 6, H, W) and tuple(z['bg6'].shape) == (RK, 6, H, W)
        d1 = z['d1'].astype(np.float32)
        background_forecast = z['bg6'].astype(np.float32)
        assert np.isfinite(d1).all() and np.isfinite(background_forecast).all(), f'non-finite stage1 pool slot {k}'
        stage1_pred = (background_forecast + d1).astype(np.float32)
        tr_raw = np.stack([truth_raw_at(k + 1 + l, np.float32) for l in range(RK)], axis=0)
        tn32 = ((tr_raw - mu32b) / sd32b).astype(np.float32)
        truth64 = tn32.astype(np.float64)
        truth_wind = np.sqrt(tr_raw[:, 1] * tr_raw[:, 1] + tr_raw[:, 2] * tr_raw[:, 2]).astype(np.float32)
        ev_masks = {'t850_warm_P95': tr_raw[:, 0] > THR_T_P95, 't850_cold_P5': tr_raw[:, 0] < THR_T_P5, 'q850_wet_P90': tr_raw[:, 3] > THR_Q_P90, 'wind850_P90': truth_wind > THR_W_P90}
        for ev in EVENTS:
            C_tail_lead[i, :, EVENT_INDEX[ev]] = ev_masks[ev].sum(axis=(1, 2), dtype=np.int64)
        preds = {'pangu_backbone': background_forecast.astype(np.float32), 'stage1_only': stage1_pred}
        profiles_raw = np.load(cc.profiles_path(k, meta)).astype(np.float32).reshape(26, H, W)
        b_raw, valid_land = land_at(ds, hh)
        d1_t = torch.from_numpy(d1)
        background_tensor = torch.from_numpy(background_forecast)
        for s in SEEDS:
            st = head_stats[s]
            profiles_normalized = ((profiles_raw - st['profiles_mean']) / st['profiles_std']).astype(np.float32)
            bn = np.nan_to_num((np.nan_to_num(b_raw) - st['land_mean']) / st['land_std'], nan=0.0).astype(np.float32)
            land_in = np.concatenate([bn, valid_land[None]], axis=0).astype(np.float32)
            profiles_tensor = torch.from_numpy(profiles_normalized)[None].expand(RK, 26, H, W)
            land_t = torch.from_numpy(land_in)[None].expand(RK, 9, H, W)
            x = torch.cat([d1_t, background_tensor, profiles_tensor, land_t], dim=1)
            assert tuple(x.shape) == (RK, CIN, H, W), tuple(x.shape)
            out = heads[s](x)
            assert tuple(out.shape) == (RK, 6, H, W) and bool(torch.isfinite(out).all())
            preds[f'cascade_seed{s}'] = (stage1_pred + out.numpy()).astype(np.float32)
        ens = ((preds['cascade_seed1701'] + preds['cascade_seed2701'] + preds['cascade_seed3701']) / 3.0).astype(np.float32)
        preds['cascade_ens_field'] = ens
        b64 = background_forecast.astype(np.float64)
        b0_64 = b64[0]
        L64 = np.empty((RK, 6, H, W), dtype=np.float64)
        for l in range(RK):
            features_13 = np.concatenate([b64[l], b64[l] - b0_64, ones13], axis=0)
            L64[l] = b64[l] + np.einsum('fhw,hwfc->chw', features_13, W64[l], optimize=True)
        preds['linear_anchor'] = L64.astype(np.float32)
        R64 = np.empty((RK, 6, H, W), dtype=np.float64)
        for l in range(RK):
            features_13 = np.concatenate([b64[l], b64[l] - b0_64, ones13], axis=0)
            R64[l] = b64[l] + np.einsum('fhw,hwfc->chw', features_13, W_ridge64[l], optimize=True)
        preds['ridge_val'] = R64.astype(np.float32)
        preds['blend_linear_cascade'] = (0.5 * L64 + 0.5 * ens.astype(np.float64)).astype(np.float32)
        for name in MODELS:
            mi = MI[name]
            pred = preds[name]
            pred64 = pred.astype(np.float64)
            dn64 = pred64 - truth64
            sqdn = dn64 * dn64
            S_all_lead[i, :, mi] = sqdn.sum(axis=(1, 2, 3))
            S_terr_lead[i, :, 0, mi] = sqdn[:, :, mask_high].sum(axis=(1, 2))
            S_terr_lead[i, :, 1, mi] = sqdn[:, :, mask_low].sum(axis=(1, 2))
            for ci in range(6):
                S_ag_lead[i, :, ci, mi] = sqdn[:, ci][:, AG_MASKS[ci]].sum(axis=1)
            pred_phys = (pred * sd32b + mu32b).astype(np.float32)
            d_t = pred_phys[:, 0] - tr_raw[:, 0]
            d_q = (pred_phys[:, 3] - tr_raw[:, 3]) * np.float32(1000.0)
            pred_wind = np.sqrt(pred_phys[:, 1] * pred_phys[:, 1] + pred_phys[:, 2] * pred_phys[:, 2]).astype(np.float32)
            d_w = pred_wind - truth_wind
            for ev, d_ev in (('t850_warm_P95', d_t), ('t850_cold_P5', d_t), ('q850_wet_P90', d_q), ('wind850_P90', d_w)):
                ei = EVENT_INDEX[ev]
                for l in range(RK):
                    ml = ev_masks[ev][l]
                    if ml.any():
                        v = d_ev[l][ml].astype(np.float64)
                        S_tail_lead[i, l, ei, mi] = float(np.dot(v, v))
            if name in STATION_MODELS:
                _t850 = pred64[:, 0] * float(sd64[0, 0, 0]) + float(mu64[0, 0, 0])
                _v = _t850[:, _st_i0, _st_j0] * (1.0 - _st_di) * (1.0 - _st_dj) + _t850[:, _st_i0 + 1, _st_j0] * _st_di * (1.0 - _st_dj) + _t850[:, _st_i0, _st_j0 + 1] * (1.0 - _st_di) * _st_dj + _t850[:, _st_i0 + 1, _st_j0 + 1] * _st_di * _st_dj
                STATION_PRED[name][i] = _v
        if (i + 1) % 25 == 0 or i + 1 == n_test:
            el = time.time() - t_loop
            log(f'test eval {i + 1}/{n_test} ({el:.0f}s, eta {(n_test - i - 1) * el / (i + 1):.0f}s)')
        del z, d1, background_forecast, tr_raw, tn32, truth64, truth_wind, ev_masks
assert np.isfinite(S_all_lead).all() and np.isfinite(S_tail_lead).all()
assert np.isfinite(S_terr_lead).all() and np.isfinite(S_ag_lead).all()
assert all((np.isfinite(STATION_PRED[m]).all() for m in STATION_MODELS))
log(f'test loop done elapsed={time.time() - t_loop:.0f}s')
STATION_RES = {'models': {}, 'pairs': int(STATION_Y.size), 'n_stations': 15}
_ERR_BY_MODEL = {}
for _m in STATION_MODELS:
    _t850 = STATION_PRED[_m]
    _err_by_st = {}
    for _si, _sid in enumerate(SID_LIST):
        _b, _a = MOS_COEF[_sid]
        _pt = _b * (_t850[:, :, _si] - 273.15) + _a
        _err_by_st[_sid] = np.abs(_pt - STATION_Y[:, :, _si])
    _ERR_BY_MODEL[_m] = _err_by_st
_pg_mae_st = {sid: float(_ERR_BY_MODEL['pangu_backbone'][sid].mean()) for sid in SID_LIST}
STATION_RES['pangu_pooled_mae'] = float(np.concatenate([_ERR_BY_MODEL['pangu_backbone'][sid].ravel() for sid in SID_LIST]).mean())
STATION_RES['pangu_per_station_mae'] = {STATIONS[sid][0]: _pg_mae_st[sid] for sid in SID_LIST}
for _m in STATION_MODELS:
    _err_by_st = _ERR_BY_MODEL[_m]
    _per_st = {}
    _skills = []
    for _sid in SID_LIST:
        _nm = STATIONS[_sid][0]
        _mae = float(_err_by_st[_sid].mean())
        _sk = float(1.0 - _mae / max(_pg_mae_st[_sid], 1e-12))
        _per_st[_nm] = {'station_id': _sid, 'mae': _mae, 'skill': _sk, 'skill_pct': _sk * 100.0}
        _skills.append(_sk)
    _pool_mae = float(np.concatenate([_err_by_st[sid].ravel() for sid in SID_LIST]).mean())
    _pool_skill = float(1.0 - _pool_mae / max(STATION_RES['pangu_pooled_mae'], 1e-12))
    STATION_RES['models'][_m] = {'per_station': _per_st, 'pooled_mae': _pool_mae, 'pooled_skill': _pool_skill if _m != 'pangu_backbone' else 0.0, 'pooled_skill_pct': (_pool_skill if _m != 'pangu_backbone' else 0.0) * 100.0, 'macro_mean_skill_15st': float(np.mean(_skills)) if _m != 'pangu_backbone' else 0.0, 'macro_mean_skill_15st_pct': (float(np.mean(_skills)) if _m != 'pangu_backbone' else 0.0) * 100.0, 'positive_stations': int(sum((1 for x in _skills if x > 0))) if _m != 'pangu_backbone' else 0, 'positive_stations_of': 15}
STATION_RES['protocol'] = {'stations': {sid: {'name': v[0], 'lat': v[1], 'lon': v[2], 'elev': v[3]} for sid, v in STATIONS.items()}, 'mos_coef_source': STATION_JSON + ' (mos.coef verbatim; same training-period linear t850->TAVG fit as station)', 'target': 'GHCN-Daily TAVG (tenths degC / 10), dates 2019/2020', 'pairs': int(STATION_Y.size), 'pair_rule': '15 stations x 519 slots x 12 leads = 93,420 pairs; same target-date rule as station_stations.py', 'skill_definition': '1 - MAE_model/MAE_pangu_backbone per station; macro mean over 15 stations; pooled also reported', 'predict_and_truth': 'prediction t850 bilinearly interpolated to station (verbatim station bil), MOS linear mapping, vs day TAVG'}
log('station TAVG done: 93420 pairs; ' + ' | '.join((f"{m} macro15={STATION_RES['models'][m]['macro_mean_skill_15st_pct']:+.2f}% pooled={STATION_RES['models'][m].get('pooled_skill_pct', 0.0):+.2f}%" for m in STATION_MODELS)))
E = {m: S_all_lead[:, :, MI[m]] / float(6 * N_PIXELS) for m in MODELS}

def core_summary(e):
    assert e.shape == (n_test, RK) and np.isfinite(e).all()
    per = np.sqrt(np.mean(e, axis=0))
    pooled_primary = float(np.sqrt(np.mean(per ** 2)))
    pooled_sum_l = float(np.sqrt(np.sum(per ** 2)))
    return {'per_lead_rmse': per, 'pooled_primary': pooled_primary, 'pooled_sum_l': pooled_sum_l, 'per_slot_total_rmse': np.sqrt(np.sum(e, axis=1))}
base_sum = {m: core_summary(E[m]) for m in MODELS}
PG = base_sum['pangu_backbone']
for m in MODELS:
    s = base_sum[m]
    s['pooled_red_pct'] = (1.0 - s['pooled_primary'] / PG['pooled_primary']) * 100.0
    s['per_lead_red_pct'] = (1.0 - s['per_lead_rmse'] / PG['per_lead_rmse']) * 100.0

def summarize_seedmean():
    per = np.mean([base_sum[f'cascade_seed{s}']['per_lead_rmse'] for s in SEEDS], axis=0)
    prim = float(np.mean([base_sum[f'cascade_seed{s}']['pooled_primary'] for s in SEEDS]))
    leg = float(np.mean([base_sum[f'cascade_seed{s}']['pooled_sum_l'] for s in SEEDS]))
    red = (1.0 - prim / PG['pooled_primary']) * 100.0
    per_red = (1.0 - per / PG['per_lead_rmse']) * 100.0
    return {'per_lead_rmse': per, 'pooled_primary': prim, 'pooled_sum_l': leg, 'pooled_red_pct': red, 'per_lead_red_pct': per_red, 'per_slot_total_rmse': None, 'kind': 'scalar_seed_mean_not_a_field'}
SEEDMEAN_SUM = summarize_seedmean()
ALL_ROWS = {m: base_sum[m] for m in MODELS}
ALL_ROWS['cascade_seedmean'] = SEEDMEAN_SUM

def make_boot_indices():
    B = 1000
    rng_slot = np.random.default_rng(20261219)
    idx_slot = rng_slot.integers(0, n_test, size=(B, n_test), dtype=np.int32)
    dates = [cc.slot_datetime(k, meta).date() for k in test_slots]
    dmin, dmax = (min(dates), max(dates))
    windows = []
    day = dmin
    last_start = dmax - dt.timedelta(days=6)
    if last_start < dmin:
        last_start = dmin
    while day <= last_start:
        idxs = np.asarray([j for j, dd in enumerate(dates) if day <= dd < day + dt.timedelta(days=7)], dtype=np.int32)
        if len(idxs) > 0:
            windows.append(idxs)
        day += dt.timedelta(days=1)
    assert len(windows) > 0
    rng_blk = np.random.default_rng(20261219)
    idx_blk = np.empty((B, n_test), dtype=np.int32)
    for b in range(B):
        chunks = []
        total = 0
        while total < n_test:
            w = windows[int(rng_blk.integers(0, len(windows)))]
            chunks.append(w)
            total += len(w)
        idx_blk[b] = np.concatenate(chunks)[:n_test]
    sizes = np.asarray([len(w) for w in windows])
    block_meta = {'B': B, 'rng_seed': 20261219, 'n_test_slots': n_test, 'method': 'moving block bootstrap over overlapping 7-calendar-day windows [day, day+7) starting on every calendar day inside the test span; each of B replicates draws windows with replacement until >=519 slots, then trims to 519', 'n_windows': len(windows), 'slots_per_window_min': int(sizes.min()), 'slots_per_window_mean': float(sizes.mean()), 'slots_per_window_max': int(sizes.max()), 'date_min': str(dmin), 'date_max': str(dmax)}
    return (idx_slot, idx_blk, block_meta)

def boot_protocol(idx_mat):
    B = idx_mat.shape[0]
    pg_lead = E['pangu_backbone'][idx_mat].mean(axis=1)
    pg_prim = np.sqrt(np.mean(pg_lead, axis=1))
    pg_leg = np.sqrt(np.sum(pg_lead, axis=1))
    prim_by = {}
    summary = {}
    for m in MODELS:
        lead = E[m][idx_mat].mean(axis=1)
        prim = np.sqrt(np.mean(lead, axis=1))
        leg = np.sqrt(np.sum(lead, axis=1))
        red = (1.0 - prim / pg_prim) * 100.0
        diff = prim - pg_prim
        prim_by[m] = prim
        point_red = float(ALL_ROWS[m]['pooled_red_pct'])
        summary[m] = {'pooled_rmse_ci95': [float(x) for x in np.percentile(prim, [2.5, 97.5])], 'pooled_red_pct_ci95': [float(x) for x in np.percentile(red, [2.5, 97.5])], 'point_pooled_red_pct': point_red, 'boot_mean_red_pct': float(red.mean()), 'boot_median_red_pct': float(np.median(red)), 'boot_ratio_mean_red_pct': float((1.0 - prim.mean() / pg_prim.mean()) * 100.0), 'boot_ratio_median_red_pct': float((1.0 - np.median(prim) / np.median(pg_prim)) * 100.0), 'paired_rmse_diff_vs_pangu_mean': float(diff.mean()), 'paired_rmse_diff_vs_pangu_ci95': [float(x) for x in np.percentile(diff, [2.5, 97.5])], 'significant_better_than_pangu': bool(np.percentile(diff, 97.5) < 0.0), 'sum_l_pooled_rmse_ci95': [float(x) for x in np.percentile(leg, [2.5, 97.5])]}
    seed_prim = np.stack([prim_by[f'cascade_seed{s}'] for s in SEEDS], axis=1)
    prim_sm = seed_prim.mean(axis=1)
    red_sm = (1.0 - prim_sm / pg_prim) * 100.0
    diff_sm = prim_sm - pg_prim
    prim_by['cascade_seedmean'] = prim_sm
    point_red_sm = float(ALL_ROWS['cascade_seedmean']['pooled_red_pct'])
    summary['cascade_seedmean'] = {'pooled_rmse_ci95': [float(x) for x in np.percentile(prim_sm, [2.5, 97.5])], 'pooled_red_pct_ci95': [float(x) for x in np.percentile(red_sm, [2.5, 97.5])], 'point_pooled_red_pct': point_red_sm, 'boot_mean_red_pct': float(red_sm.mean()), 'boot_median_red_pct': float(np.median(red_sm)), 'boot_ratio_mean_red_pct': float((1.0 - prim_sm.mean() / pg_prim.mean()) * 100.0), 'boot_ratio_median_red_pct': float((1.0 - np.median(prim_sm) / np.median(pg_prim)) * 100.0), 'paired_rmse_diff_vs_pangu_mean': float(diff_sm.mean()), 'paired_rmse_diff_vs_pangu_ci95': [float(x) for x in np.percentile(diff_sm, [2.5, 97.5])], 'significant_better_than_pangu': bool(np.percentile(diff_sm, 97.5) < 0.0), 'sum_l_pooled_rmse_ci95': None}
    paired = {}
    for a, b in (('blend_linear_cascade', 'cascade_ens_field'), ('blend_linear_cascade', 'linear_anchor'), ('cascade_ens_field', 'linear_anchor'), ('ridge_val', 'cascade_ens_field'), ('ridge_val', 'linear_anchor'), ('blend_linear_cascade', 'ridge_val')):
        d_rmse = prim_by[a] - prim_by[b]
        d_red_pp = (prim_by[b] - prim_by[a]) / pg_prim * 100.0
        paired[f'{a}_vs_{b}'] = {'paired_pooled_rmse_diff_mean': float(d_rmse.mean()), 'paired_pooled_rmse_diff_ci95': [float(x) for x in np.percentile(d_rmse, [2.5, 97.5])], 'paired_reduction_diff_pp_mean': float(d_red_pp.mean()), 'paired_reduction_diff_pp_ci95': [float(x) for x in np.percentile(d_red_pp, [2.5, 97.5])], 'a_better_significant': bool(np.percentile(d_rmse, 97.5) < 0.0)}
    return (summary, paired)
idx_slot, idx_blk, block_meta = make_boot_indices()
boot_slot_models, paired_slot = boot_protocol(idx_slot)
boot_blk_models, paired_blk = boot_protocol(idx_blk)
BOOT_POINT_DEV = {}
for _proto, _summ in (('slot', boot_slot_models), ('block7d', boot_blk_models)):
    devs = {}
    for _m, _s in _summ.items():
        _p = _s['point_pooled_red_pct']
        d_mean = abs(_s['boot_mean_red_pct'] - _p)
        d_med = abs(_s['boot_median_red_pct'] - _p)
        devs[_m] = {'mean_abs_diff_pp': float(d_mean), 'median_abs_diff_pp': float(d_med)}
        assert d_mean < 0.35, f'bootstrap consistency FAIL [{_proto}] {_m}: {d_mean}'
        assert d_med < 0.35, f'bootstrap consistency FAIL [{_proto}] {_m}: {d_med}'
    BOOT_POINT_DEV[_proto] = devs
log(f"bootstraps done: paired slot B=1000 seed=20261219; block7d windows={block_meta['n_windows']} mean_slots={block_meta['slots_per_window_mean']:.2f} B=1000 seed=20261219; max mean dev={max((v['mean_abs_diff_pp'] for p in BOOT_POINT_DEV.values() for v in p.values())):.4f}pp")
GATE_REQUIRED = []
GATE_SECONDARY = []

def _add_check(bucket, name, ref, comp, tol, unit='abs', note=''):
    ref_f = float(ref)
    comp_f = float(comp)
    diff = comp_f - ref_f
    passed = abs(diff) <= float(tol)
    bucket.append({'name': name, 'reference': ref_f, 'computed': comp_f, 'diff': diff, 'tol': float(tol), 'unit': unit, 'passed': bool(passed), 'note': note})
for m in ('s1701',):
    pass
for m in ['cascade_seed1701', 'cascade_ens_field', 'linear_anchor', 'ridge_val', 'blend_linear_cascade']:
    _add_check(GATE_REQUIRED, f'all_reduction_pct[{m}]', REF['models'][m]['pooled_red_pct_precise'], ALL_ROWS[m]['pooled_red_pct'], 0.005, 'pp')
_add_check(GATE_REQUIRED, 'all_pangu_pooled_rmse', REF['models']['pangu_backbone']['pooled_rmse_precise'], ALL_ROWS['pangu_backbone']['pooled_primary'], 1e-05, 'abs')
_add_check(GATE_REQUIRED, 'all_pangu_reduction_pct_zero', REF['models']['pangu_backbone']['pooled_red_pct_precise'], ALL_ROWS['pangu_backbone']['pooled_red_pct'], 1e-09, 'pp')
for m in ['stage1_only', 'cascade_seed2701', 'cascade_seed3701']:
    _add_check(GATE_SECONDARY, f'all_reduction_pct[{m}]', REF['models'][m]['pooled_red_pct_precise'], ALL_ROWS[m]['pooled_red_pct'], 0.005, 'pp', note='reference full-model table additional')
tail_comp = {}
for ev in EVENTS:
    ei = EVENT_INDEX[ev]
    c_tot = int(C_tail_lead[:, :, ei].sum())
    _add_check(GATE_REQUIRED, f'tail_count_pooled[{ev}]', REF['physical_metrics_context']['tail_counts_pooled'][ev], c_tot, 0, 'int')
    tail_comp[ev] = {}
    for m in MODELS:
        s_tot = float(S_tail_lead[:, :, ei, MI[m]].sum())
        rmse = float(np.sqrt(s_tot / c_tot)) if c_tot > 0 else None
        tail_comp[ev][m] = rmse
        _add_check(GATE_REQUIRED if m in ['pangu_backbone', 'linear_anchor', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade'] else GATE_SECONDARY, f'tail_pooled_rmse[{ev}][{m}]', REF['physical_metrics']['models'][m]['extreme_tails'][ev]['rmse_pooled'], rmse, 0.0001, 'abs')
for ev in EVENTS:
    key = ev
    _add_check(GATE_REQUIRED, f'tail_threshold[{ev}]', REF['physical_metrics_context']['extreme_tails'][key]['threshold'], tail_ctx[key]['threshold'], 0.0001, 'abs')
terr_comp = {}
for ti, tname in ((0, 'high_elevation'), (1, 'low_elevation')):
    c_tot = n_test * RK * 6 * n_third
    rmse_by_m = {}
    for m in MODELS:
        s_tot = float(S_terr_lead[:, :, ti, MI[m]].sum())
        rmse_by_m[m] = float(np.sqrt(s_tot / c_tot))
    pg_rmse = rmse_by_m['pangu_backbone']
    terr_comp[tname] = {}
    for m in MODELS:
        red = float((1.0 - rmse_by_m[m] / pg_rmse) * 100.0)
        terr_comp[tname][m] = {'rmse': rmse_by_m[m], 'red_pct': red}
        _add_check(GATE_REQUIRED if m in ['pangu_backbone', 'linear_anchor', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade'] else GATE_SECONDARY, f'terrain_red_pct[{tname}][{m}]', REF['physical_metrics']['models'][m]['terrain'][tname]['red_pct_vs_pangu'], red, 0.005, 'pp')
for m in ['pangu_backbone', 'linear_anchor', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade']:
    _add_check(GATE_REQUIRED, f'station_pooled_mae[{m}]', REF['station_tavg']['models'][m]['pooled_mae'], STATION_RES['models'][m]['pooled_mae'], 0.0001, 'abs')
for m in ['linear_anchor', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade']:
    _add_check(GATE_SECONDARY, f'station_pooled_skill_pct[{m}]', REF['station_tavg']['models'][m]['pooled_skill_pct'], STATION_RES['models'][m]['pooled_skill_pct'], 0.005, 'pp')
AG_COMP = {}
for m in ['pangu_backbone', 'stage1_only', 'cascade_seed1701', 'cascade_seed2701', 'cascade_seed3701', 'cascade_ens_field']:
    mi = MI[m]
    e_mask = np.zeros((n_test, RK), dtype=np.float64)
    for ci in range(6):
        e_mask += S_ag_lead[:, :, ci, mi] / float(AG_NPIX[ci])
    e_mask = e_mask / 6.0
    mask_pooled = float(np.sqrt(np.mean(e_mask)))
    allgrid_pooled = float(ALL_ROWS[m]['pooled_primary'])
    AG_COMP[m] = {'masked_pooled_rmse': mask_pooled, 'allgrid_pooled_rmse': allgrid_pooled}
    _add_check(GATE_SECONDARY, f'aboveground_masked_pooled_rmse[{m}]', REF_ABOVE['models'][m]['masked_pooled_rmse'], mask_pooled, 0.0001, 'abs')
    _add_check(GATE_SECONDARY, f'aboveground_allgrid_pooled_rmse[{m}]', REF_ABOVE['models'][m]['allgrid_pooled_rmse'], allgrid_pooled, 0.0001, 'abs')
    _add_check(GATE_SECONDARY, f'aboveground_masked_red_pct[{m}]', REF_ABOVE['models'][m]['masked_pooled_red_pct'], (1.0 - mask_pooled / AG_COMP['pangu_backbone']['masked_pooled_rmse']) * 100.0, 0.005, 'pp')
for var in VAR_NAMES:
    _add_check(GATE_SECONDARY, f'aboveground_mask_pixels[{var}]', REF_ABOVE['masks'][var]['n_pixels'], AG_NPIX[VAR_NAMES.index(var)], 0, 'int')
for m in MODELS:
    ref_ci = REF['models'][m]['boot_block7d']['pooled_red_pct_ci95']
    our_ci = boot_blk_models[m]['pooled_red_pct_ci95']
    _add_check(GATE_SECONDARY, f'block7d_ci_low[{m}]', ref_ci[0], our_ci[0], 0.02, 'pp')
    _add_check(GATE_SECONDARY, f'block7d_ci_high[{m}]', ref_ci[1], our_ci[1], 0.02, 'pp')
_add_check(GATE_SECONDARY, 'anchor_lam', REF['anchor']['linear_anchor']['lam'], fit_info['lam'], 1e-09, 'abs')
_add_check(GATE_SECONDARY, 'anchor_W_sha_match', 1.0 if W_sha256 == REF['anchor']['linear_anchor']['W_sha256'] else 0.0, 1.0, 0, 'int', note='1=match')
_add_check(GATE_SECONDARY, 'ridge_W_sha_match', 1.0 if W_ridge_sha256 == REF['anchor']['ridge_val_W_sha256'] else 0.0, 1.0, 0, 'int', note='1=match')
_add_check(GATE_SECONDARY, 'ridge_best_mult', REF['anchor']['ridge_val_selection']['best_mult'], ridge_val_info['best_mult'], 0, 'int')
_add_check(GATE_SECONDARY, 'ridge_best_val_rmse', REF['anchor']['ridge_val_selection']['best_val_pooled_rmse'], ridge_val_info['best_val_pooled_rmse'], 1e-09, 'abs')
req_ok = all((c['passed'] for c in GATE_REQUIRED))
additional_fail = [c for c in GATE_SECONDARY if not c['passed']]
critical_names_prefix = ('aboveground_', 'block7d_ci_')
critical_ok = all((c['passed'] for c in GATE_SECONDARY if c['name'].startswith(critical_names_prefix)))
gate = {'reference_file': A.ref_json, 'reference_sha256': REF_SHA, 'reference_above_file': A.ref_aboveground, 'reference_above_sha256': REF_ABOVE_SHA, 'required_checks': GATE_REQUIRED, 'additional_checks': GATE_SECONDARY, 'required_all_passed': bool(req_ok), 'additional_all_passed': bool(len(additional_fail) == 0), 'critical_additional_all_passed': bool(critical_ok), 'proceed': bool(req_ok and critical_ok), 'tolerance_note': 'task gate tolerance 0.005 pp for percentage points; RMSE abs 1e-4; MAE abs 1e-4; counts exact'}
log(f"GATE required_pass={req_ok} additional_pass={gate['additional_all_passed']} critical_additional_pass={critical_ok} required={len(GATE_REQUIRED)} additional={len(GATE_SECONDARY)}")
for c in GATE_REQUIRED:
    if not c['passed']:
        log(f"GATE-REQUIRED-FAIL {c['name']} ref={c['reference']} comp={c['computed']} diff={c['diff']}")
for c in GATE_SECONDARY:
    if not c['passed']:
        log(f"GATE-ADDITIONAL-FAIL {c['name']} ref={c['reference']} comp={c['computed']} diff={c['diff']}")
thresholds_out = dict(tail_ctx)
thresholds_out['tail_counts_pooled'] = {ev: int(C_tail_lead[:, :, EVENT_INDEX[ev]].sum()) for ev in EVENTS}
thresholds_out['tail_counts_by_lead'] = {ev: [int(x) for x in C_tail_lead[:, :, EVENT_INDEX[ev]].sum(axis=0).tolist()] for ev in EVENTS}
if not gate['proceed']:
    fail_obj = {'task': 'ridge_cuts_gate_failed', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start_all, 1), 'gate': gate, 'anchor': {'linear_anchor': fit_info, 'ridge_val_selection': ridge_val_info, 'W_sha256': W_sha256, 'ridge_W_sha256': W_ridge_sha256}, 'thresholds': thresholds_out, 'masks': {'terrain': terrain_ctx, 'aboveground': {'masks': ag_masks_json, 'dem': DEM_PATH, 'dem_sha256': dem_sha}}}
    fp = os.path.join(A.out_dir, 'ridge_cuts_gate_failed.json')
    atomic_write_text(json.dumps(to_jsonable(fail_obj), indent=1, ensure_ascii=False), fp)
    log(f'GATE FAILED -> wrote {fp}; stopping before cuts/tables')
    sys.exit(1)

class CutBuilder:

    def __init__(self):
        self.keys = []
        self.groups = {}
        self.meta = {}

    def add(self, key, title, group, metric, S, C, class_label=None, lead=None, description='', boot='block7d'):
        assert key not in self.meta, f'duplicate cut key {key}'
        S = np.asarray(S, dtype=np.float64)
        C = np.asarray(C, dtype=np.float64)
        assert S.ndim == 2 and C.ndim == 1 and (S.shape[0] == n_test) and (C.shape[0] == n_test)
        assert np.isfinite(S).all() and np.isfinite(C).all() and (C >= 0).all()
        idx = len(self.keys)
        self.keys.append(key)
        self.groups.setdefault(group, []).append(key)
        self.meta[key] = {'index': idx, 'key': key, 'title': title, 'group': group, 'metric': metric, 'class': class_label, 'lead': lead, 'description': description, 'boot': boot, 'S': S, 'C': C}
        return idx
cb_ns = CutBuilder()
cb_st = CutBuilder()
C_ALL_LEAD = float(RK * 6 * N_PIXELS)
C_TERR_LEAD = float(6 * n_third)
C_ALL_FULL = np.full(n_test, C_ALL_LEAD, dtype=np.float64)
for i_ev, ev in enumerate(EVENTS):
    S = S_tail_lead[:, :, i_ev, :].sum(axis=1)
    C = C_tail_lead[:, :, i_ev].sum(axis=1).astype(np.float64)
    cb_ns.add(MAIN_CUT_KEYS[i_ev], f'main{i_ev + 1}: {ev} (pooled leads)', 'main', 'rmse', S, C, class_label=ev, description=f'physical-unit conditional RMSE on truth {ev} mask, pooled over 12 leads')
cb_ns.add(MAIN_CUT_KEYS[4], 'main5: top terrain third (pooled leads)', 'main', 'rmse', S_terr_lead[:, :, 0, :].sum(axis=1), np.full(n_test, RK * 6 * n_third, dtype=np.float64), class_label='high_elevation', description='normalized-domain RMSE over top-1/3 DEM pixels, pooled over 12 leads')
S_ag_pool = np.zeros((n_test, len(MODELS)), dtype=np.float64)
for ci in range(6):
    S_ag_pool += S_ag_lead[:, :, ci, :].sum(axis=1) / float(AG_NPIX[ci])
cb_ns.add(MAIN_CUT_KEYS[5], 'main6: above-ground pooled over variables (pooled leads)', 'main', 'rmse', S_ag_pool, np.full(n_test, RK * 6, dtype=np.float64), class_label='aboveground_pooled', description='mean over 6 variables of masked normalized MSE (each variable over its own above-ground mask), pooled over 12 leads')
cb_ns.add(MAIN_CUT_KEYS[6], 'main7: 30-72 h leads', 'main', 'rmse', S_all_lead[:, 4:12, :].sum(axis=1), np.full(n_test, 8 * 6 * N_PIXELS, dtype=np.float64), class_label='lead_30_72h', description='normalized-domain RMSE pooled over leads 4-11 (30..72 h)')
cb_ns.add('all_pooled', 'all (pooled 12 leads)', 'all_pooled', 'rmse', S_all_lead.sum(axis=1), C_ALL_FULL, class_label='all', description='normalized-domain RMSE over all 12 leads, 6 channels, 121x121 pixels')
for l in range(RK):
    cb_ns.add(f'all_lead_{l + 1:02d}', f'all lead {l + 1:02d} ({6 * (l + 1)}h)', 'all_lead', 'rmse', S_all_lead[:, l, :], np.full(n_test, 6 * N_PIXELS, dtype=np.float64), lead=l + 1, description='normalized-domain RMSE at this lead')
for ev in EVENTS:
    ei = EVENT_INDEX[ev]
    for l in range(RK):
        cb_ns.add(f'tail_{ev}_lead_{l + 1:02d}', f'{ev} lead {l + 1:02d} ({6 * (l + 1)}h)', 'secondary_tail_lead', 'rmse', S_tail_lead[:, l, ei, :], C_tail_lead[:, l, ei].astype(np.float64), class_label=ev, lead=l + 1, description=f'physical conditional RMSE on {ev} mask at this lead')
for ti, tname in ((0, 'high'), (1, 'low')):
    for l in range(RK):
        cb_ns.add(f'terrain_{tname}_lead_{l + 1:02d}', f'terrain_{tname} lead {l + 1:02d} ({6 * (l + 1)}h)', 'secondary_terrain_lead', 'rmse', S_terr_lead[:, l, ti, :], np.full(n_test, 6 * n_third, dtype=np.float64), class_label=tname, lead=l + 1, description=f'normalized-domain RMSE over {tname} elevation third at this lead')
for ci, var in enumerate(VAR_NAMES):
    cb_ns.add(f'aboveground_{var}', f'above-ground {var}', 'secondary_aboveground_var', 'rmse', S_ag_lead[:, :, ci, :].sum(axis=1), np.full(n_test, RK * AG_NPIX[ci], dtype=np.float64), class_label=var, description=f'normalized-domain RMSE over above-ground mask for {var}, pooled over 12 leads')
season_masks = {s: np.asarray([x == s for x in seasons], dtype=bool) for s in SEASON_ORDER}
for s in SEASON_ORDER:
    msk = season_masks[s].astype(np.float64)
    cb_ns.add(f'season_{s}', f'season {s} (pooled leads)', 'secondary_season_pooled', 'rmse', S_all_lead.sum(axis=1) * msk[:, None], C_ALL_FULL * msk, class_label=s, description=f'normalized-domain RMSE for init-season {s}, pooled over 12 leads')
    for l in range(RK):
        cb_ns.add(f'season_{s}_lead_{l + 1:02d}', f'season {s} lead {l + 1:02d} ({6 * (l + 1)}h)', 'secondary_season_lead', 'rmse', S_all_lead[:, l, :] * msk[:, None], np.full(n_test, 6 * N_PIXELS, dtype=np.float64) * msk, class_label=s, lead=l + 1, description=f'normalized-domain RMSE for init-season {s} at this lead')
hour_masks = {h: np.asarray([x == h for x in init_hours], dtype=bool) for h in HOUR_ORDER}
for h in HOUR_ORDER:
    msk = hour_masks[h].astype(np.float64)
    cb_ns.add(f'hour_{h}', f'init {h} UTC (pooled leads)', 'secondary_hour_pooled', 'rmse', S_all_lead.sum(axis=1) * msk[:, None], C_ALL_FULL * msk, class_label=h, description=f'normalized-domain RMSE for init hour {h} UTC, pooled over 12 leads')
    for l in range(RK):
        cb_ns.add(f'hour_{h}_lead_{l + 1:02d}', f'init {h} UTC lead {l + 1:02d} ({6 * (l + 1)}h)', 'secondary_hour_lead', 'rmse', S_all_lead[:, l, :] * msk[:, None], np.full(n_test, 6 * N_PIXELS, dtype=np.float64) * msk, class_label=h, lead=l + 1, description=f'normalized-domain RMSE for init hour {h} UTC at this lead')
for cls in WIND_CLASSES:
    msk = np.asarray([x == cls for x in wind_cls], dtype=bool).astype(np.float64)
    cb_ns.add(f'wind_{cls}', f'low-level wind {cls} (pooled leads)', 'secondary_wind_pooled', 'rmse', S_all_lead.sum(axis=1) * msk[:, None], C_ALL_FULL * msk, class_label=cls, description=f'normalized-domain RMSE for low-level wind regime {cls}, pooled over 12 leads')
    for l in range(RK):
        cb_ns.add(f'wind_{cls}_lead_{l + 1:02d}', f'low-level wind {cls} lead {l + 1:02d} ({6 * (l + 1)}h)', 'secondary_wind_lead', 'rmse', S_all_lead[:, l, :] * msk[:, None], np.full(n_test, 6 * N_PIXELS, dtype=np.float64) * msk, class_label=cls, lead=l + 1, description=f'normalized-domain RMSE for low-level wind regime {cls} at this lead')
S_station = np.zeros((n_test, 15 + 1, len(STATION_MODELS)), dtype=np.float64)
C_station = np.zeros((n_test, 15 + 1), dtype=np.float64)
for si, sid in enumerate(SID_LIST):
    for mi, m in enumerate(STATION_MODELS):
        S_station[:, si, mi] = _ERR_BY_MODEL[m][sid].sum(axis=1)
    C_station[:, si] = float(RK)
for mi, m in enumerate(STATION_MODELS):
    S_station[:, 15, mi] = sum((_ERR_BY_MODEL[m][sid].sum(axis=1) for sid in SID_LIST))
C_station[:, 15] = float(RK * 15)
for si, sid in enumerate(SID_LIST):
    nm = STATIONS[sid][0]
    cb_st.add(f'station_{sid}', f'{nm} ({sid})', 'station', 'mae', S_station[:, si, :], C_station[:, si], class_label=sid, description='GHCN TAVG MAE at this station, pooled over 12 leads', boot='slot')
cb_st.add(MAIN_CUT_KEYS[7], 'main8: 15-station GHCN TAVG MAE (pooled leads)', 'main', 'mae', S_station[:, 15, :], C_station[:, 15], class_label='station_pooled', description='pooled GHCN TAVG MAE over 15 stations x 12 leads', boot='slot')
assert len(set(cb_ns.keys)) == len(cb_ns.keys)
assert len(set(cb_st.keys)) == len(cb_st.keys)
assert set(cb_ns.keys).isdisjoint(set(cb_st.keys))
log(f'cuts built: nonstation={len(cb_ns.keys)} station={len(cb_st.keys)}')
S_ns = np.stack([cb_ns.meta[k]['S'] for k in cb_ns.keys], axis=1)
C_ns = np.stack([cb_ns.meta[k]['C'] for k in cb_ns.keys], axis=1)
S_st = np.stack([cb_st.meta[k]['S'] for k in cb_st.keys], axis=1)
C_st = np.stack([cb_st.meta[k]['C'] for k in cb_st.keys], axis=1)
t_boot = time.time()
boot_ns = boot_cut_family(S_ns, C_ns, MODELS, idx_blk, 'rmse')
boot_st = boot_cut_family(S_st, C_st, STATION_MODELS, idx_slot, 'mae')
log(f'cut-family bootstraps done elapsed={time.time() - t_boot:.1f}s ns={S_ns.shape} st={S_st.shape}')

def build_cut_objects(cb, boot_res):
    model_names = boot_res['model_names']
    mi_map = {m: i for i, m in enumerate(model_names)}
    mi_ridge = mi_map['ridge_val']
    out = {}
    for key in cb.keys:
        meta = cb.meta[key]
        ci_idx = meta['index']
        S = meta['S']
        C = meta['C']
        c_tot = float(C.sum())
        n_slots = int((C > 0).sum())
        models_json = {}
        for m in model_names:
            mi = mi_map[m]
            lo = boot_res['ci_lo'][ci_idx, mi]
            hi = boot_res['ci_hi'][ci_idx, mi]
            bm = boot_res['boot_mean'][ci_idx, mi]
            bmed = boot_res['boot_med'][ci_idx, mi]
            models_json[m] = {'point_metric': float(boot_res['point_metric'][ci_idx, mi]), 'reduction_pct': float(boot_res['point_red'][ci_idx, mi]), 'reduction_ci95': [None if not np.isfinite(lo) else float(lo), None if not np.isfinite(hi) else float(hi)], 'reduction_boot_mean_pct': None if not np.isfinite(bm) else float(bm), 'reduction_boot_median_pct': None if not np.isfinite(bmed) else float(bmed)}
        comps = {}
        for m in DIFF_MODELS:
            if m not in mi_map:
                continue
            comps[m] = _diff_stats(boot_res['red_boot'], boot_res['point_red'], ci_idx, mi_map[m], mi_ridge)
        out[key] = {'key': key, 'title': meta['title'], 'group': meta['group'], 'metric': meta['metric'], 'class': meta['class'], 'lead': meta['lead'], 'description': meta['description'], 'bootstrap_protocol': meta['boot'], 'sample_n_slots': n_slots, 'cell_or_weight_count': _num_fmt(c_tot), 'lt30': bool(n_slots < 30), 'boot_valid_reps': int(boot_res['valid_reps'][ci_idx]), 'models': models_json, 'comparisons_vs_ridge': comps}
    return out
cuts_ns_json = build_cut_objects(cb_ns, boot_ns)
cuts_st_json = build_cut_objects(cb_st, boot_st)
cuts_json = {}
cuts_json.update(cuts_ns_json)
cuts_json.update(cuts_st_json)
assert len(cuts_json) == len(cb_ns.keys) + len(cb_st.keys)
table_groups = {}
for g, keys in cb_ns.groups.items():
    table_groups[g] = list(keys)
for g, keys in cb_st.groups.items():
    table_groups.setdefault(g, []).extend(keys)
station_cut_keys = [f'station_{sid}' for sid in SID_LIST] + [MAIN_CUT_KEYS[7]]
station_cut_meta = [{'key': f'station_{sid}', 'sid': sid, 'name': STATIONS[sid][0]} for sid in SID_LIST]
station_cut_meta.append({'key': MAIN_CUT_KEYS[7], 'sid': None, 'name': '15-station pooled'})
for k in MAIN_CUT_KEYS:
    assert k in cuts_json, f'missing main cut {k}'
mj_per_cut = {}
n_favors = 0
n_reverse = 0
for k in MAIN_CUT_KEYS:
    cut = cuts_json[k]
    comp = cut['comparisons_vs_ridge']['cascade_ens_field']
    p = comp['point_diff_pp']
    ci = comp['ci95']
    favors = bool(p is not None and ci[0] is not None and (p >= 0.5) and (ci[0] > 0))
    reverse = bool(p is not None and ci[0] is not None and (p <= -0.5) and (ci[1] < 0))
    ridge_minus_ens = None if p is None else -p
    ridge_minus_ens_ci = None if ci[0] is None else [-ci[1], -ci[0]]
    if favors:
        n_favors += 1
    if reverse:
        n_reverse += 1
    mj_per_cut[k] = {'title': cut['title'], 'metric': cut['metric'], 'ens_minus_ridge_pp': p, 'ci95': ci, 'ridge_minus_ens_pp': ridge_minus_ens, 'ridge_minus_ens_ci95': ridge_minus_ens_ci, 'favors_ensemble': favors, 'reverse_significant': reverse}
supports_ensemble_gain = bool(n_favors >= 5 and n_reverse == 0)
main_judgment = {'rule': 'Among the 8 main cuts, if at least 5 show ensemble minus ridge >=0.5 pp with CI lower >0 and no main cut shows ridge minus ensemble >=0.5 pp with CI lower >0, the pre-registered criterion is supported; otherwise report actual results as-is without selecting or adding cuts.', 'main_cut_keys': MAIN_CUT_KEYS, 'per_cut': mj_per_cut, 'n_favors_ensemble': int(n_favors), 'n_reverse_significant': int(n_reverse), 'supports_ensemble_gain': supports_ensemble_gain, 'conclusion': 'supports_ensemble_gain' if supports_ensemble_gain else 'does_not_support_ensemble_gain'}
log(f'MAIN JUDGMENT favors={n_favors} reverse={n_reverse} supports_ensemble_gain={supports_ensemble_gain}')

def _win_rec(model_err, ref_err, valid_mask):
    a = model_err[valid_mask]
    b = ref_err[valid_mask]
    wins = int((a < b).sum())
    losses = int((a > b).sum())
    ties = int((a == b).sum())
    return {'n_valid': int(valid_mask.sum()), 'wins': wins, 'losses': losses, 'ties': ties, 'win_rate_model': float(wins / max(len(a), 1)), 'win_rate_ref': float(losses / max(len(a), 1))}
per_case = {'definition': 'For each test slot, a scalar error is computed on the cut (all: pooled 12-lead RMSE; main cuts: pooled 12 leads per cut definition; station: MAE); lower error wins; ties are counted separately. Paired comparisons use the same slots; wins+losses+ties = n_valid.', 'overall': {}, 'by_main_cut': {}}
slot_err_overall = {m: np.sqrt(np.mean(E[m], axis=1)) for m in MODELS}
pairs = [('cascade_ens_field', 'ridge_val'), ('cascade_seed1701', 'ridge_val'), ('blend_linear_cascade', 'ridge_val'), ('linear_anchor', 'ridge_val'), ('cascade_ens_field', 'pangu_backbone'), ('cascade_seed1701', 'pangu_backbone'), ('blend_linear_cascade', 'pangu_backbone'), ('linear_anchor', 'pangu_backbone')]
valid_all = np.ones(n_test, dtype=bool)
for a, b in pairs:
    per_case['overall'][f'{a}_vs_{b}'] = _win_rec(slot_err_overall[a], slot_err_overall[b], valid_all)
for k in MAIN_CUT_KEYS:
    cut = cuts_json[k]
    is_station = k == MAIN_CUT_KEYS[7]
    if is_station:
        cb = cb_st
        meta = cb.meta[k]
        S = meta['S']
        C = meta['C']
        mets = {m: S[:, STATION_MODELS.index(m)] / C for m in STATION_MODELS}
    else:
        cb = cb_ns
        meta = cb.meta[k]
        S = meta['S']
        C = meta['C']
        with np.errstate(divide='ignore', invalid='ignore'):
            M = np.sqrt(S / C[:, None])
        mets = {m: M[:, MI[m]] for m in MODELS}
    valid = C > 0
    pc = {}
    for a, b in pairs:
        if a in mets and b in mets:
            pc[f'{a}_vs_{b}'] = _win_rec(mets[a], mets[b], valid)
    per_case['by_main_cut'][k] = pc
REF_W_SHA = REF['anchor']['linear_anchor']['W_sha256']
REF_WR_SHA = REF['anchor']['ridge_val_W_sha256']
script_sha = cc.sha256_file(__file__)
code_provenance = {'script': os.path.abspath(__file__), 'script_sha256': script_sha, 'base_eval_script': {'path': A.ref_script, 'sha256': cc.sha256_file(A.ref_script)}, 'base_aboveground_script': {'path': A.ref_aboveground_script, 'sha256': cc.sha256_file(A.ref_aboveground_script)}, 'common': {'path': os.path.abspath(cc.__file__), 'sha256': cc.sha256_file(cc.__file__)}, 'reused_verbatim': ['eval_main.py: log/to_jsonable/atomic_write_text L59-82', 'eval_main.py: Head L85-96', 'eval_main.py: truth_raw_at L126-134', 'eval_main.py: land_at + LAND_MM L137-150', 'eval_main.py: check_stage1_lineage L153-179', 'eval_main.py: load_heads L182-215', 'eval_main.py: fit__anchor L218-295', 'eval_main.py: val_ridge_search L298-378', 'eval_main.py: terrain masks + terrain_ctx L443-465', 'eval_main.py: 15-station protocol L488-566 (load_ghcn_tavg L514-530, STATIONS, MOS, bilinear stencil, STATION_Y; STATION_MODELS extended with cascade_seed1701)', 'eval_main.py: tail threshold prepass + tail_ctx L568-603', 'eval_main.py: prediction construction per slot L665-737 (all 9 models, exact casts/order)', 'eval_main.py: station prediction formula L748-754', 'eval_main.py: core_summary L784-792, summarize_seedmean L803-812, ALL_ROWS L815-816', 'eval_main.py: make_boot_indices L819-856', 'eval_main.py: boot_protocol L859-928 (verbatim; used for all-cut bootstrap)', 'eval_main.py: bootstrap point consistency L934-956', 'eval_main.py: station result computation L1077-1124 (loop extended to 6 station models)', 'eval_aboveground.py: pressure_hpa/height_m L71-78, above-ground masks L132-167, mask_definition L593-599', 'common.py: validate_splits/ensure_norm/build_static_terrain/slot_datetime/background_path/profile_path (imported)'], 'new_or_generalized': ['per-slot SSE/count accumulators S_all_lead/S_tail_lead/S_terr_lead/S_ag_lead and station prediction storage (new)', 'CutBuilder and all cut definitions (8 main + all per-lead + seasons 4x12 + init hours 4x12 + wind 8x12 + tail 4x12 + terrain 2x12 + aboveground 7 + 15 stations + pooled) (new)', 'boot_cut_family + _diff_stats: generalized paired bootstrap over per-slot S/C arrays; algebra mirrors boot_protocol; block7d for non-station cuts, paired slot for station cuts (new)', 'gate comparison tables, main judgment, per-case win/loss, markdown writer (new)', 'station result extended to cascade_seed1701 and station cut arrays (modified from reference station loop)']}
res = {'task': 'eval_ridge_cuts', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start_all, 1), 'device': 'cpu', 'host': os.uname().nodename, 'threads': torch.get_num_threads(), 'torch': torch.__version__, 'numpy': np.__version__, 'splits': {'train_slots_file': splits['train_file'], 'val_slots_file': splits['val_file'], 'test_slots_file': splits['test_file'], 'sizes': splits['sizes'], 'overlaps': splits['overlaps'], 'first_dt': splits['first_dt'], 'last_dt': splits['last_dt'], 'test_slots': [int(k) for k in test_slots]}, 'normalization': {'file': cc.NORM_FILE, 'scope': norm.get('scope'), 'n_slots': norm.get('n_slots'), 'sha256': norm_sha, 'only_norm_used': 'norm_southwest_china.json'}, 'anchor': {'linear_anchor': {**fit_info, 'W_sha256': W_sha256}, 'ridge_val_selection': ridge_val_info, 'ridge_val_W_sha256': W_ridge_sha256, 'reference_W_sha_match': bool(W_sha256 == REF_W_SHA), 'reference_ridge_W_sha_match': bool(W_ridge_sha256 == REF_WR_SHA), 'note': '/data/deltacast/linear/linear_anchor.npz was NOT read or used; closed-form refit on 1024 train slots with norm_southwest_china; ridge multiplier selected on val 428 only'}, 'stage1': stage1_info, 'heads': head_info, 'thresholds': thresholds_out, 'masks': {'terrain': terrain_ctx, 'aboveground': {'dem_path': DEM_PATH, 'dem_sha256': dem_sha, 'dem_min_m': float(dem.min()), 'dem_max_m': float(dem.max()), 'masks': ag_masks_json, 'mask_definition': ag_mask_def, 'method_note': 'mask definition verbatim from eval_aboveground.py; masked error accumulation replicated per-slot'}}, 'wind_regime': {'source': '/data/deltacast/era5_archive/all_data_five_year.npy channels u850,v850; area mean over 121x121 at init slot', 'mean_u_range': [float(u_bar.min()), float(u_bar.max())], 'mean_v_range': [float(v_bar.min()), float(v_bar.max())], 'speed_range': [float(speed.min()), float(speed.max())], 'median_speed': wind_median, 'direction_rule': 'if |u|>=|v|: West (u>=0) else East (u<0); else South (v>=0) else North (v<0)', 'strength_rule': 'weak if speed<=median else strong; median over 519 test slots', 'counts': wind_counts}, 'classes': {'season_rule': 'calendar month of init time: DJF=12,1,2 MAM=3,4,5 JJA=6,7,8 SON=9,10,11', 'season_counts': season_counts, 'hour_rule': 'init hour UTC from meta hours', 'hour_counts': hour_counts, 'wind_counts': wind_counts}, 'bootstrap': {'B': 1000, 'rng_seed': 20261219, 'moving_block_7d': block_meta, 'station_protocol': 'paired slot bootstrap: resample the 519 test slots with replacement, identical indices for all models; metric=MAE sum/count; B=1000, rng=20261219', 'nonstation_protocol': 'paired moving-block bootstrap over 519 test slots (block_meta); per replicate metric=sqrt(sum SSE / sum count) for each cut; reduction=(1-model/pangu)*100; paired diff model-ridge from same resampled slots', 'note': 'all-cut boot_protocol verbatim from reference; generalized cut bootstrap mirrors same algebra'}, 'gate': gate, 'all_models_pooled': {m: {'pooled_rmse': float(ALL_ROWS[m]['pooled_primary']), 'pooled_red_pct': float(ALL_ROWS[m]['pooled_red_pct']), 'per_lead_rmse': [float(x) for x in ALL_ROWS[m]['per_lead_rmse']], 'per_lead_red_pct': [float(x) for x in ALL_ROWS[m]['per_lead_red_pct']]} for m in list(ALL_ROWS)}, 'main_cut_keys': MAIN_CUT_KEYS, 'station_cut_keys': station_cut_keys, 'station_cut_meta': station_cut_meta, 'table_groups': table_groups, 'cuts': cuts_json, 'main_judgment': main_judgment, 'per_case_win_loss': per_case, 'station_tavg': STATION_RES, 'bootstrap_point_consistency': BOOT_POINT_DEV, 'cut_metric_definitions': {'all/season/hour/wind/lead_window': 'normalized-domain RMSE = sqrt(sum over included slots,leads,6ch,pixels of (pred_norm-truth_norm)^2 / count), reduction vs pangu', 'extreme_events': 'physical-unit conditional RMSE on truth-quantile mask; t850 K, q850 g/kg (x1000), wind m/s; mask pooling equal per masked cell', 'terrain': 'normalized-domain RMSE over top/bottom 1/3 static DEM pixels (4880 pixels), all 6 channels', 'aboveground_var': "normalized-domain RMSE over each variable's above-ground mask (dem < h(p0)); pooled all 6 vars = equal-weight mean of 6 variable masked MSEs", 'aboveground_pooled': 'normalized-domain MSE_eff = mean over slots/leads of (1/6)*sum_c (masked MSE_c); represented as S=sum_c sum_leads sum_pixels sq / n_pix_c, count=12*6 per slot', 'station': 'GHCN-Daily TAVG MAE after t850 bilinear interpolation + MOS linear mapping; per-station pooled over 12 leads; pooled over 15 stations x 12 leads; skill=1-MAE/MAE_pangu', 'main_comparison': 'percentage-point difference in reduction vs pangu: (red_model - red_ridge); point estimate uses pooled totals; 95% CI paired bootstrap'}, 'code_provenance': code_provenance, 'notes': {'outputs_only_under_out_dir': True, 'no_reference_pool_used': True, 'no_training': True, 'gate_failed_behavior': 'script exits nonzero and writes ridge_cuts_gate_failed.json before cuts/tables'}}
res = to_jsonable(res)

def all_finite_nested(obj):
    if isinstance(obj, dict):
        return all((all_finite_nested(v) for v in obj.values()))
    if isinstance(obj, (list, tuple)):
        return all((all_finite_nested(v) for v in obj))
    if isinstance(obj, float):
        return math.isfinite(obj)
    return True
assert all_finite_nested(res), 'non-finite value in result JSON'
json_path = os.path.join(A.out_dir, 'ridge_cuts.json')
atomic_write_text(json.dumps(res, indent=1, ensure_ascii=False, allow_nan=False), json_path)
log(f'wrote {json_path}')
md_path = os.path.join(A.out_dir, 'ridge_cuts_tables.md')
write_markdown(res, md_path)
log(f'wrote {md_path}')
log(f"EVAL-RIDGE-CUTS-DONE elapsed={res['elapsed_sec']}s supports_ensemble_gain={supports_ensemble_gain} favors={n_favors} reverse={n_reverse} gate_required={req_ok} gate_additional={gate['additional_all_passed']}")
