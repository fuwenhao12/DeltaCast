"""Draw Figure 3 with cross-backbone stability and boundary-trim panels.
Inputs: main, AIFS, December 2020, and boundary-trim evaluation JSON files.
Outputs: Figure 3 image files."""
import json
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
BASE = Path('/data/deltacast')
ARTIFACTS = BASE / 'artifacts'
OUT = BASE / 'figs'
SCRIPTS = BASE / 'fig_scripts'
FIGDATA = BASE / 'figure_data'
OUT.mkdir(parents=True, exist_ok=True)
SCRIPTS.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.weight': 'normal', 'axes.labelweight': 'normal', 'font.size': 7.5, 'axes.labelsize': 7.2, 'xtick.labelsize': 6.7, 'ytick.labelsize': 6.7, 'axes.linewidth': 0.75, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.pad': 1.6, 'ytick.major.pad': 1.6, 'axes.labelpad': 2.0, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False, 'legend.frameon': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300})
TEXT = '#272727'
GRAY_REF = '#6C7A89'
MAIN = {'line': '#008970', 'fill': '#B8E4DB'}
BLUE = {'line': '#2B5B84', 'fill': '#C8DDF0'}
BLUE_LIGHT = {'line': '#5B8DB8', 'fill': '#E3EFF9'}
NEUTRAL = {'line': '#6C7A89', 'fill': '#E2E7EC'}
NEGATIVE = {'line': '#D55E00', 'fill': '#F8D5C8'}
S = 183.0 / 25.4 / 6.75
FS_LETTER = 9.5 * S
FS_TITLE = 8.5 * S
FS_GROUP = 8.0 * S
FS_AXIS = 7.2 * S
FS_TICK = 6.7 * S
FS_VAL = 7.0 * S
boundary_trim = json.loads((ARTIFACTS / 'ridge_boundary_trim' / 'ridge_boundary_trim.json').read_text(encoding='utf-8'))
main_eval = json.loads((ARTIFACTS / 'southwest_china' / 'eval_main.json').read_text(encoding='utf-8'))
december_2020_eval = json.loads((ARTIFACTS / 'december_2020_2x2' / 'eval_december_2020.json').read_text(encoding='utf-8'))
full_eval = json.loads((ARTIFACTS / 'aifs_2020' / 'eval_full_year_2020.json').read_text(encoding='utf-8'))
assert boundary_trim['selfcheck']['all_models_finite'] is True
assert boundary_trim['selfcheck']['ridge_val_selected_on_val_only'] is True
assert main_eval['selfcheck']['overall_pass'] is True
assert december_2020_eval['self_check']['pass'] is True
assert full_eval['self_check']['pass'] is True
dec_models = boundary_trim['december_2020']['test60']['slot']['models']
row_specs = [('Frozen Pangu–AIFS avg.', 'raw_avg_pangu_aifs', NEGATIVE), ('Ridge', 'ridge_val_aifs_dec2020', NEUTRAL), ('DeltaCast × AIFS, fine-tuned', 'deltacast_aifs_stage1', BLUE_LIGHT), ('Raw avg. (best weights)', 'oracle_avg_weights', NEUTRAL), ('DeltaCast Pangu–AIFS avg., head refit', 'avg_pangu_aifs', BLUE), ('DeltaCast Pangu–AIFS avg., fine-tuned', 'avg_pangu_aifs_stage1', MAIN)]
row_names = [spec[0] for spec in row_specs]
vals_a = np.array([float(dec_models[key]['point_redA_pct']) for _, key, _ in row_specs], dtype=float)
ci_a = np.array([[float(v) for v in dec_models[key]['redA_pct_ci95']] for _, key, _ in row_specs], dtype=float)
np.testing.assert_allclose(vals_a, [-0.5823, 1.387137, 1.880618, 2.602272, 3.588871, 3.778008], atol=1e-05)
np.testing.assert_allclose(ci_a, [[-1.353051, 0.197479], [1.209519, 1.567874], [1.571888, 2.183768], [2.201663, 3.011795], [2.909946, 4.277345], [3.075325, 4.481327]], atol=1e-05)
assert np.all((ci_a[:, 0] <= vals_a) & (vals_a <= ci_a[:, 1]))
assert [round(float(v), 2) for v in vals_a] == [-0.58, 1.39, 1.88, 2.6, 3.59, 3.78]
for key in ('deltacast_aifs_stage1', 'avg_pangu_aifs', 'avg_pangu_aifs_stage1'):
    np.testing.assert_allclose(float(dec_models[key]['point_redA_pct']), float(december_2020_eval['models'][key]['red_vs_aifs_pct']), atol=0.001)
sw_full_ens = float(main_eval['models']['cascade_ens_field']['pooled_red_pct_precise'])
sw_full_ridge = float(main_eval['models']['ridge_val']['pooled_red_pct_precise'])
trim72 = main_eval['trim72_sensitivity']
assert trim72['gt72']['n_slots'] == 512
assert trim72['drop_first_8']['n_slots'] == 511
sw_512_ens = float(trim72['gt72']['models']['cascade_ens_field']['pooled_red_pct'])
sw_512_ridge = float(trim72['gt72']['models']['ridge_val']['pooled_red_pct'])
sw_511_ens = float(trim72['drop_first_8']['models']['cascade_ens_field']['pooled_red_pct'])
sw_511_ridge = float(trim72['drop_first_8']['models']['ridge_val']['pooled_red_pct'])
np.testing.assert_allclose([sw_full_ens, sw_512_ens, sw_511_ens], [6.986737, 6.97542, 6.974154], atol=1e-05)
np.testing.assert_allclose([sw_full_ridge, sw_512_ridge, sw_511_ridge], [6.027242, 6.014884, 6.012981], atol=1e-05)
assert [f'{v:.2f}' for v in (sw_full_ens, sw_512_ens, sw_511_ens)] == ['6.99', '6.98', '6.97']
assert [f'{v:.2f}' for v in (sw_full_ridge, sw_512_ridge, sw_511_ridge)] == ['6.03', '6.01', '6.01']
import datetime as _dt
aifs_full = json.loads((FIGDATA / 'eval_aifs_full_year_2020.json').read_text(encoding='utf-8'))
_ps = aifs_full['per_slot']['total']
_tt = aifs_full['split']['test_times']
_cut = _dt.datetime.fromisoformat(aifs_full['split']['val_range'][1]) + _dt.timedelta(hours=72)
_keep57 = [i for i, t in enumerate(_tt) if _dt.datetime.fromisoformat(t) > _cut]
assert len(_tt) == 60 and len(_keep57) == 57 and (_keep57 == list(range(3, 60)))

def _aifs_red(key, idx=None):
    ids = list(range(60)) if idx is None else idx
    a = np.sqrt(np.mean(np.square([_ps[key][i] for i in ids])))
    b = np.sqrt(np.mean(np.square([_ps['aifs_backbone'][i] for i in ids])))
    return float((1.0 - a / b) * 100.0)
aifs_full_ens = _aifs_red('deltacast_aifs_cascade')
aifs_57_ens = _aifs_red('deltacast_aifs_cascade', _keep57)
aifs_full_linear = _aifs_red('linear_aifs')
aifs_57_linear = _aifs_red('linear_aifs', _keep57)
np.testing.assert_allclose([aifs_full_ens, aifs_57_ens, aifs_full_linear, aifs_57_linear], [5.6427, 5.6975, -1.294, -1.2161], atol=0.005)
deltas = np.array([sw_512_ens - sw_full_ens, sw_511_ens - sw_full_ens, sw_512_ridge - sw_full_ridge, sw_511_ridge - sw_full_ridge, aifs_57_ens - aifs_full_ens, aifs_57_linear - aifs_full_linear])
max_delta = float(np.max(np.abs(deltas)))
assert 0.07 < max_delta <= 0.08
delta_label = f'Δ ≤ {math.ceil(max_delta * 100.0 - 1e-09) / 100.0:.2f} pp'
W, H = (6.75 * S, 2.2 * S)
LEFT_IN, RIGHT_IN = (2.1 * S, 0.07 * S)
BOTTOM_IN, TOP_IN = (0.47 * S, 1.78 * S)
GAP_IN = 0.55 * S
usable = W - LEFT_IN - RIGHT_IN
plot_total = usable - GAP_IN
mean_w = plot_total / 2.0
wspace = GAP_IN / mean_w
fig = plt.figure(figsize=(183.0 / 25.4, 2.2 * S), dpi=300, facecolor='white')
gs = fig.add_gridspec(1, 2, left=LEFT_IN / W, right=1.0 - RIGHT_IN / W, bottom=BOTTOM_IN / H, top=TOP_IN / H, wspace=wspace)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_a.set_gid('a')
ax_b.set_gid('b')

def add_panel_header(ax, letter, title, dx=0.065):
    ax.text(-0.03, 1.07, letter, transform=ax.transAxes, fontsize=FS_LETTER, fontweight='bold', color='black', ha='left', va='bottom')
    ax.text(dx, 1.07, title, transform=ax.transAxes, fontsize=FS_TITLE, fontweight='normal', color=TEXT, ha='left', va='bottom', linespacing=1.12)

def style_axis(ax, xlabel=None, ylabel=None, xticks=None, xticklabels=None, yticks=None, yticklabels=None, ytick_marks=True):
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(0.75)
        ax.spines[side].set_color(TEXT)
    ax.tick_params(axis='both', which='major', direction='out', length=2.2, width=0.6, pad=1.6, colors=TEXT, labelsize=FS_TICK)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=FS_AXIS, color=TEXT, labelpad=2.0)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=FS_AXIS, color=TEXT, labelpad=2.0)
    if xticks is not None:
        ax.set_xticks(xticks)
        if xticklabels is not None:
            ax.set_xticklabels(xticklabels)
    if yticks is not None:
        ax.set_yticks(yticks)
        if yticklabels is not None:
            ax.set_yticklabels(yticklabels)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontsize(FS_TICK)
        lab.set_color(TEXT)
        lab.set_fontweight('normal')
        lab.set_fontfamily('sans-serif')
    if not ytick_marks:
        ax.tick_params(axis='y', length=0.0, pad=3.0)
ys_a = np.arange(len(row_specs), dtype=float)
ax_a.axvline(0.0, color=GRAY_REF, linewidth=0.75, alpha=0.85, zorder=2)
for yy, val, (lo, hi), (_label, _key, spec) in zip(ys_a, vals_a, ci_a, row_specs):
    ax_a.hlines(yy, 0.0, val, color=spec['line'], linewidth=1.2, alpha=0.45, zorder=2)
    ax_a.errorbar(val, yy, xerr=[[val - lo], [hi - val]], fmt='o', color=spec['line'], ecolor=spec['line'], elinewidth=0.9, capsize=1.8, capthick=0.85, markersize=4.2, markerfacecolor=spec['fill'], markeredgecolor=spec['line'], markeredgewidth=0.95, zorder=4)
ax_a.set_xlim(-2.0, 6.2)
ax_a.set_ylim(-0.62, 5.62)
style_axis(ax_a, xlabel='RMSE reduction vs. AIFS (%)', xticks=[-2, 0, 2, 4, 6], xticklabels=['−2', '0', '2', '4', '6'], yticks=ys_a, yticklabels=row_names, ytick_marks=False)
add_panel_header(ax_a, '(a)', 'Multi-model ensemble:\nraw vs. corrected (vs. AIFS)')
x_sw = [0.0, 1.0, 2.0]
x_aifs = [3.6, 4.6]
ax_b.plot(x_sw, [sw_full_ens, sw_512_ens, sw_511_ens], '-o', color=MAIN['line'], linewidth=1.5, markersize=3.8, markerfacecolor=MAIN['fill'], markeredgecolor=MAIN['line'], markeredgewidth=0.95, zorder=5)
ax_b.plot(x_sw, [sw_full_ridge, sw_512_ridge, sw_511_ridge], '-o', color=BLUE['line'], linewidth=1.35, markersize=3.6, markerfacecolor=BLUE['fill'], markeredgecolor=BLUE['line'], markeredgewidth=0.95, zorder=4)
ax_b.plot(x_aifs, [aifs_full_ens, aifs_57_ens], '--s', color=MAIN['line'], linewidth=1.35, markersize=3.5, markerfacecolor=MAIN['fill'], markeredgecolor=MAIN['line'], markeredgewidth=0.95, zorder=5)
ax_b.plot(x_aifs, [aifs_full_linear, aifs_57_linear], '--s', color=BLUE['line'], linewidth=1.25, markersize=3.4, markerfacecolor=BLUE['fill'], markeredgecolor=BLUE['line'], markeredgewidth=0.95, zorder=4)
GROUP_COLOR = '#333333'
texts_b = [ax_b.text(1.13, 9.3, 'SW China (vs. Pangu)', fontsize=FS_GROUP, color=GROUP_COLOR, ha='center', va='center', zorder=6), ax_b.text(4.1, 8.25, 'AIFS (vs. AIFS)', fontsize=FS_GROUP, color=GROUP_COLOR, ha='center', va='center', zorder=6), ax_b.text(1.0, 7.55, 'DeltaCast', fontsize=FS_VAL, color=MAIN['line'], ha='center', va='bottom', zorder=6), ax_b.text(1.0, 5.15, 'Ridge', fontsize=FS_VAL, color=BLUE['line'], ha='center', va='top', zorder=6), ax_b.text(4.1, 6.55, 'DeltaCast', fontsize=FS_VAL, color=MAIN['line'], ha='center', va='bottom', zorder=6), ax_b.text(4.1, -1.8, 'Linear', fontsize=FS_VAL, color=BLUE['line'], ha='center', va='top', zorder=6)]
ax_b.set_xlim(-0.55, 5.25)
ax_b.set_ylim(-2.8, 10.0)
style_axis(ax_b, xlabel='Evaluation split (cases)', ylabel='RMSE reduction (%)', xticks=[0.0, 1.0, 2.0, 3.6, 4.6], xticklabels=['Full\n519', '>72h\n512', '>72h\n511', 'Full\n60', '>72h\n57'], yticks=[-2, 0, 2, 4, 6, 8], yticklabels=['−2', '0', '2', '4', '6', '8'])
add_panel_header(ax_b, '(b)', '72-hour boundary-trim stability')
fig.canvas.draw()
_lines_b = [(np.array([0.0, 1.0, 2.0]), np.array([sw_full_ens, sw_512_ens, sw_511_ens])), (np.array([0.0, 1.0, 2.0]), np.array([sw_full_ridge, sw_512_ridge, sw_511_ridge])), (np.array([3.6, 4.6]), np.array([aifs_full_ens, aifs_57_ens])), (np.array([3.6, 4.6]), np.array([aifs_full_linear, aifs_57_linear]))]

def _dense_line(px, py, n=120):
    chunks = []
    for i in range(len(px) - 1):
        t = np.linspace(0.0, 1.0, n)
        chunks.append(np.column_stack([px[i] + t * (px[i + 1] - px[i]), py[i] + t * (py[i + 1] - py[i])]))
    return np.vstack(chunks)
_renderer = fig.canvas.get_renderer()
_pt_per_px = 72.0 / fig.dpi
_min_gap_pt = float('inf')
_bad = []
for _txt in texts_b:
    _bb = _txt.get_window_extent(_renderer)
    for _k, (_px, _py) in enumerate(_lines_b):
        _pts = ax_b.transData.transform(_dense_line(_px, _py))
        _dx = np.maximum(np.maximum(_bb.x0 - _pts[:, 0], 0.0), _pts[:, 0] - _bb.x1)
        _dy = np.maximum(np.maximum(_bb.y0 - _pts[:, 1], 0.0), _pts[:, 1] - _bb.y1)
        _gap_pt = float(np.hypot(_dx, _dy).min() * _pt_per_px)
        _min_gap_pt = min(_min_gap_pt, _gap_pt)
        if _gap_pt < 2.0:
            _bad.append((_txt.get_text(), _k, round(_gap_pt, 2)))
print(f'panel b label clearance: min={_min_gap_pt:.2f} pt')
if _bad:
    print('FAIL: panel b label(s) within 2 pt of a plotted line:', _bad)
    raise SystemExit(1)
out_svg = OUT / 'figA3_transfer_stability.svg'
out_pdf = OUT / 'figA3_transfer_stability.pdf'
out_png = OUT / 'figA3_transfer_stability.png'
out_tiff = OUT / 'figA3_transfer_stability.tiff'
preview_png = SCRIPTS / 'figA3_transfer_stability_preview.png'
fig.savefig(out_svg, format='svg', facecolor='white')
fig.savefig(out_pdf, format='pdf', facecolor='white')
fig.savefig(out_png, format='png', dpi=300, facecolor='white')
fig.savefig(out_tiff, format='tiff', dpi=600, facecolor='white')
fig.savefig(preview_png, format='png', dpi=300, facecolor='white')
for ax, name in ((ax_a, 'a'), (ax_b, 'b')):
    pos = ax.get_position()
    print(f'panel {name}: x0={pos.x0 * W:.3f} x1={pos.x1 * W:.3f} y0={pos.y0 * H:.3f} y1={pos.y1 * H:.3f} w={(pos.x1 - pos.x0) * W:.3f} h={(pos.y1 - pos.y0) * H:.3f} in')
plt.close(fig)
print('saved:', out_svg)
print('saved:', out_pdf)
print('saved:', out_png)
print('saved:', out_tiff)
print('saved:', preview_png)
print('(a) rows:', row_names)
print('(a) values:', np.round(vals_a, 4).tolist())
print('(a) ci:', np.round(ci_a, 4).tolist())
print('(b) SW ens:', [round(v, 5) for v in (sw_full_ens, sw_512_ens, sw_511_ens)])
print('(b) SW ridge:', [round(v, 5) for v in (sw_full_ridge, sw_512_ridge, sw_511_ridge)])
print('(b) AIFS ens:', [round(v, 5) for v in (aifs_full_ens, aifs_57_ens)])
print('(b) AIFS linear:', [round(v, 5) for v in (aifs_full_linear, aifs_57_linear)])
print('(b) deltas:', [round(float(d), 5) for d in deltas])
print('(b) max |delta|:', round(max_delta, 5), '| anchor:', delta_label)
