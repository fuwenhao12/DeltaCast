"""Draw Figure 2 with sample-scaling and cross-backbone transfer panels.
Inputs: budget curve JSON and evaluation JSON files.
Outputs: Figure 2 image files."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
BASE = Path('/data/deltacast')
DATA = BASE / 'figure_data'
OUT = BASE / 'figs'
SCRIPTS = BASE / 'fig_scripts'
OUT.mkdir(parents=True, exist_ok=True)
SCRIPTS.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans'], 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.size': 7.5, 'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': 0.75, 'legend.frameon': False})
EDGE_LW = 0.95
TEXT = '#272727'
GRAY_REF = '#6C7A89'
MAIN = {'line': '#008970', 'fill': '#B8E4DB'}
ADAPT = {'line': '#2B5B84', 'fill': '#C8DDF0'}
ADAPT_LIGHT = {'line': '#5B8DB8', 'fill': '#E3EFF9'}
NEUTRAL = {'line': '#6C7A89', 'fill': '#E2E7EC'}
NEGATIVE = {'line': '#D55E00', 'fill': '#F8D5C8'}
GOLD = '#E69F00'
C_SW = '#2B5B84'
C_AIFS = '#008970'
C_ROCKY = '#E69F00'
S = 183.0 / 25.4 / 6.75
FS_LETTER = 9.5 * S
FS_TITLE = 8.5 * S
FS_AXIS = 7.2 * S
FS_TICK = 6.7 * S
FS_VAL = 7.0 * S
curve = json.loads((DATA / 'budget_curve.json').read_text(encoding='utf-8'))
single_stage_eval = json.loads((DATA / 'eval_single_stage.json').read_text(encoding='utf-8'))
main_eval = json.loads((DATA / 'eval_main.json').read_text(encoding='utf-8'))
full = json.loads((DATA / 'eval_aifs_full_year_2020.json').read_text(encoding='utf-8'))
rep = json.loads((DATA / 'eval_rockies.json').read_text(encoding='utf-8'))
rows = sorted(curve['rows'], key=lambda r: r['budget_pct'])
budget_rows = [r for r in rows if r['budget_pct'] > 0]
cases = [int(r['train_slots']) for r in budget_rows]
test_rows = [r['sets']['test'] for r in budget_rows]
y_a = np.array([t['red_primary_pct'] for t in test_rows], dtype=float)
ci_a = np.array([t['boot_block7d']['red_primary_pct_ci95'] for t in test_rows], dtype=float)
single_stage_ref = float(single_stage_eval['models']['single_stage_47ch']['pooled_red_pct'])
f_full = full['models']
cascade_aifs = float(f_full['deltacast_aifs_cascade']['red_vs_aifs_pct'])
stage1_aifs = float(f_full['deltacast_aifs_stage1']['red_vs_aifs_pct'])
linear_aifs = float(f_full['linear_aifs']['red_vs_aifs_pct'])
aifs_base = float(f_full['aifs_backbone']['red_vs_aifs_pct'])
leads = np.arange(6, 73, 6)
sw_red = np.array(main_eval['models']['cascade_ens_field']['per_lead_red_pct'], dtype=float)
aifs_pl = np.array(f_full['aifs_backbone']['per_lead_rmse'], dtype=float)
cascade_pl = np.array(f_full['deltacast_aifs_cascade']['per_lead_rmse'], dtype=float)
aifs_red = (aifs_pl - cascade_pl) / aifs_pl * 100.0
rep_red = np.array(rep['models']['cascade_ens_field']['per_lead_red_pct'], dtype=float)
W, H = (6.75 * S, 2.25 * S)
LEFT_IN, RIGHT_IN = (0.33 * S, 0.04 * S)
BOTTOM_IN, TOP_IN = (0.4 * S, 1.86 * S)
GAP_IN = 1.07 * S
RATIOS = (1.0, 1.0, 1.3)
usable = W - LEFT_IN - RIGHT_IN
plot_total = usable - 2.0 * GAP_IN
mean_w = plot_total / 3.0
wspace = GAP_IN / mean_w
fig = plt.figure(figsize=(183.0 / 25.4, 2.25 * S), dpi=300, facecolor='white')
gs = fig.add_gridspec(1, 3, width_ratios=list(RATIOS), left=LEFT_IN / W, right=1.0 - RIGHT_IN / W, bottom=BOTTOM_IN / H, top=TOP_IN / H, wspace=wspace)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[0, 2])
ax_a.set_gid('a')
ax_b.set_gid('b')
ax_c.set_gid('c')

def add_panel_header(ax, letter, title, dx=0.075, y=1.06):
    ax.text(-0.075, y, letter, transform=ax.transAxes, fontsize=FS_LETTER, fontweight='bold', color='black', ha='left', va='bottom')
    ax.text(dx, y, title, transform=ax.transAxes, fontsize=FS_TITLE, fontweight='normal', color=TEXT, ha='left', va='bottom', linespacing=1.35)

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
        lab.set_linespacing(1.32)
    if not ytick_marks:
        ax.tick_params(axis='y', length=0.0, pad=2.0)
x_a = np.arange(len(cases), dtype=float)
lo_a = y_a - ci_a[:, 0]
hi_a = ci_a[:, 1] - y_a
ax_a.axhline(0.0, color=GRAY_REF, linewidth=0.5, linestyle=(0, (2.0, 2.0)), alpha=0.55, zorder=1)
ax_a.axhline(single_stage_ref, color=GRAY_REF, linewidth=0.7, linestyle=(0, (3.2, 2.0)), zorder=1)
ax_a.errorbar(x_a, y_a, yerr=[lo_a, hi_a], fmt='-o', color=MAIN['line'], ecolor=MAIN['line'], linewidth=1.4, markersize=4.0, markerfacecolor=MAIN['line'], markeredgecolor=MAIN['line'], markeredgewidth=0.0, elinewidth=0.9, capsize=1.8, capthick=0.9, zorder=3)
ax_a.set_xlim(-0.28, 4.85)
ax_a.set_ylim(-1.15, 7.15)
style_axis(ax_a, xlabel='Training cases', ylabel='RMSE reduction vs. Pangu (%)', xticks=x_a, xticklabels=[f'{c:,}' if c >= 1000 else str(c) for c in cases], yticks=[0, 1, 2, 3, 4, 5, 6])
add_panel_header(ax_a, '(a)', 'Chronological data scaling')
bar_specs = [('DeltaCast × AIFS,\nhead refit', cascade_aifs, MAIN), ('DeltaCast × AIFS,\nfine-tuned', stage1_aifs, ADAPT), ('Linear (train-fit)', linear_aifs, NEGATIVE), ('AIFS backbone', aifs_base, NEUTRAL)]
ypos_b = np.arange(len(bar_specs))[::-1]
labels_b = [spec[0] for spec in bar_specs]
for gx in (2, 4):
    ax_b.axvline(gx, color=GRAY_REF, alpha=0.22, linewidth=0.5, zorder=0)
ax_b.axvline(0.0, color=GRAY_REF, linewidth=0.75, zorder=2)
for yy, (_lab, val, spec) in zip(ypos_b, bar_specs):
    ax_b.barh(yy, val, height=0.58, color=spec['fill'], edgecolor=spec['line'], linewidth=EDGE_LW, zorder=3)
ax_b.set_xlim(-2.0, 7.4)
ax_b.set_ylim(-0.62, 3.62)
style_axis(ax_b, xlabel='RMSE reduction vs. AIFS (%)', xticks=[-2, 0, 2, 4, 6], xticklabels=['−2', '0', '2', '4', '6'], yticks=ypos_b, yticklabels=labels_b, ytick_marks=False)
add_panel_header(ax_b, '(b)', 'AIFS adaptation:\nreduction vs. AIFS')
ax_c.axhline(0.0, color=GRAY_REF, linewidth=0.6, linestyle=(0, (3.0, 2.2)), zorder=1)
h_sw, = ax_c.plot(leads, sw_red, '-o', color=C_SW, linewidth=1.4, markersize=3.4, markerfacecolor=C_SW, markeredgecolor=C_SW, markeredgewidth=0.0, label='SW China', zorder=4)
h_aifs, = ax_c.plot(leads, aifs_red, '-s', color=C_AIFS, linewidth=1.35, markersize=3.2, markerfacecolor=C_AIFS, markeredgecolor=C_AIFS, markeredgewidth=0.0, label='AIFS', zorder=3)
h_rep, = ax_c.plot(leads, rep_red, '-^', color=C_ROCKY, linewidth=1.4, markersize=3.6, markerfacecolor=C_ROCKY, markeredgecolor=C_ROCKY, markeredgewidth=0.0, label='Rocky Mts.', zorder=5)
ax_c.set_xlim(2.5, 75.5)
ax_c.set_ylim(-4.8, 9.8)
style_axis(ax_c, xlabel='Lead time (h)', ylabel='RMSE reduction (%)', xticks=[12, 24, 36, 48, 60, 72], xticklabels=['12', '24', '36', '48', '60', '72'], yticks=[-4, -2, 0, 2, 4, 6, 8], yticklabels=['−4', '−2', '0', '2', '4', '6', '8'])
leg = ax_c.legend(handles=[h_sw, h_aifs, h_rep], loc='lower right', bbox_to_anchor=(0.985, 0.015), ncol=1, fontsize=FS_TICK, handlelength=1.2, handletextpad=0.35, labelspacing=0.28, borderaxespad=0.0, borderpad=0.0)
leg.set_zorder(8)
title_c = 'Per-lead RMSE reduction across regions'
add_panel_header(ax_c, '(c)', title_c.replace(' across ', '\nacross '), y=1.03)
fig.canvas.draw()
_leg_box = leg.get_window_extent(fig.canvas.get_renderer())
_series_c = {'SW China': sw_red, 'AIFS': aifs_red, 'Rocky Mts.': rep_red}
_collide = False
for _name, _vals in _series_c.items():
    _pts = ax_c.transData.transform(np.column_stack([leads, _vals]))
    _inside = [(_x, _y) for _x, _y in _pts if _leg_box.x0 <= _x <= _leg_box.x1 and _leg_box.y0 <= _y <= _leg_box.y1]
    if _inside:
        _collide = True
        print(f'FAIL: panel c legend contains {len(_inside)} data point(s) of {_name}: {[(round(x, 2), round(y, 2)) for x, y in _inside]}')
if _collide:
    print('FAIL: panel c legend overlaps plotted data points')
    raise SystemExit(1)
print(f'panel c legend check: PASS (bbox px x0={_leg_box.x0:.2f} x1={_leg_box.x1:.2f} y0={_leg_box.y0:.2f} y1={_leg_box.y1:.2f})')
out_svg = OUT / 'fig2_chronological_main.svg'
out_pdf = OUT / 'fig2_chronological_main.pdf'
out_png = OUT / 'fig2_chronological_main.png'
out_tiff = OUT / 'fig2_chronological_main.tiff'
preview_png = SCRIPTS / 'fig2_chronological_main_preview.png'
fig.savefig(out_svg, format='svg', facecolor='white')
fig.savefig(out_pdf, format='pdf', facecolor='white')
fig.savefig(out_png, format='png', dpi=300, facecolor='white')
fig.savefig(out_tiff, format='tiff', dpi=600, facecolor='white')
fig.savefig(preview_png, format='png', dpi=300, facecolor='white')
for ax, name in ((ax_a, 'a'), (ax_b, 'b'), (ax_c, 'c')):
    pos = ax.get_position()
    print(f'panel {name}: x0={pos.x0 * W:.3f} x1={pos.x1 * W:.3f} y0={pos.y0 * H:.3f} y1={pos.y1 * H:.3f} w={(pos.x1 - pos.x0) * W:.3f} h={(pos.y1 - pos.y0) * H:.3f} in')
plt.close(fig)
print('saved:', out_svg)
print('saved:', out_pdf)
print('saved:', out_png)
print('saved:', out_tiff)
print('saved:', preview_png)
print('(a) cases:', cases)
print('(a) y:', np.round(y_a, 3).tolist())
print('(a) CI:', np.round(ci_a, 3).tolist())
print('(a) single_stage_ref:', round(single_stage_ref, 3))
print('(b) values:', {'cascade': round(cascade_aifs, 3), 'stage1': round(stage1_aifs, 3), 'linear': round(linear_aifs, 3), 'aifs': round(aifs_base, 3)})
print('(c) aifs_red:', np.round(aifs_red, 3).tolist())
print('(c) rep_red:', np.round(rep_red, 3).tolist())
print('(c) sw_red:', np.round(sw_red, 3).tolist())
