"""Draw Figure A1 with head sample-budget scaling curves.
Inputs: budget curve JSON and split metadata.
Outputs: Figure A1 image files."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
BASE = Path('/data/deltacast')
ARTIFACTS = BASE / 'artifacts'
OUT = BASE / 'figs'
SCRIPTS = BASE / 'fig_scripts'
OUT.mkdir(parents=True, exist_ok=True)
SCRIPTS.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.weight': 'normal', 'axes.labelweight': 'normal', 'font.size': 7.5, 'axes.labelsize': 7.2, 'xtick.labelsize': 6.7, 'ytick.labelsize': 6.7, 'axes.linewidth': 0.75, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.pad': 1.6, 'ytick.major.pad': 1.6, 'axes.labelpad': 2.0, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False, 'legend.frameon': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300})
TEXT = '#272727'
GRAY_REF = '#6C7A89'
MAIN = {'line': '#008970', 'fill': '#B8E4DB'}
ADAPT = {'line': '#2B5B84', 'fill': '#C8DDF0'}
ACCENT_BLUE = '#2B5B84'
FS_LETTER = 9.5
FS_TITLE = 8.5
FS_AXIS = 7.2
FS_TICK = 6.7
FS_VAL = 7.0
curve = json.loads((ARTIFACTS / 'southwest_china' / 'budget' / 'budget_curve.json').read_text(encoding='utf-8'))
single_stage_eval = json.loads((ARTIFACTS / 'southwest_china' / 'single_stage_direct' / 'eval_single_stage.json').read_text(encoding='utf-8'))
assert curve['selfcheck']['overall_pass'] is True
rows = sorted(curve['rows'], key=lambda r: int(r['budget_pct']))
budgets = [int(r['budget_pct']) for r in rows]
train_slots = np.array([int(r['train_slots']) for r in rows], dtype=float)
assert budgets == [0, 10, 25, 50, 75, 100]
assert train_slots.tolist() == [0.0, 102.0, 256.0, 512.0, 768.0, 1024.0]
assert rows[0]['model_key'] == 'stage1_only'
assert rows[-1]['model_key'] == 'budget_100_reused'
test_set = [r['sets']['test'] for r in rows]
val_set = [r['sets']['val'] for r in rows]
y_a = np.array([float(t['red_primary_pct']) for t in test_set], dtype=float)
y_b = np.array([float(v['red_primary_pct']) for v in val_set], dtype=float)
ci_a = np.array([[float(x) for x in t['boot_block7d']['red_primary_pct_ci95']] for t in test_set], dtype=float)
ci_b = np.array([[float(x) for x in v['boot_block7d']['red_primary_pct_ci95']] for v in val_set], dtype=float)
single_stage_ref = float(single_stage_eval['models']['single_stage_47ch']['pooled_red_pct'])
np.testing.assert_allclose(y_a, [-0.283, -0.239, 1.696, 3.15, 4.562, 5.604], atol=0.0005)
np.testing.assert_allclose(y_b, [0.62, 2.22, 3.988, 5.579, 6.629, 7.605], atol=0.0005)
np.testing.assert_allclose(ci_a[:, 0], [-0.558982, -0.756977, 1.221219, 2.441845, 3.710925, 4.919541], atol=1e-05)
np.testing.assert_allclose(ci_a[:, 1], [-0.006093, 0.274231, 2.162434, 3.804268, 5.221798, 6.195407], atol=1e-05)
np.testing.assert_allclose(ci_b[:, 0], [0.435989, 1.648798, 3.662493, 5.151408, 6.257932, 7.182843], atol=1e-05)
np.testing.assert_allclose(ci_b[:, 1], [0.942306, 2.976648, 4.613388, 6.264019, 7.266492, 8.306123], atol=1e-05)
assert np.all((ci_a[:, 0] <= y_a) & (y_a <= ci_a[:, 1]))
assert np.all((ci_b[:, 0] <= y_b) & (y_b <= ci_b[:, 1]))
assert round(float(y_a[0]), 2) == -0.28 and round(float(y_a[-1]), 2) == 5.6
assert round(float(y_b[0]), 2) == 0.62 and round(float(y_b[-1]), 2) == 7.61
assert abs(single_stage_ref - 1.532) < 1e-09
assert abs(y_a[0] - float(single_stage_eval['models']['stage1_only']['pooled_red_pct'])) < 1e-09
assert abs(y_a[-1] - float(single_stage_eval['models']['cascade_seed1701']['pooled_red_pct'])) < 1e-09
W, H = (6.75, 2.2)
LEFT_IN, RIGHT_IN = (0.42, 0.07)
BOTTOM_IN, TOP_IN = (0.41, 1.79)
GAP_IN = 0.62
usable = W - LEFT_IN - RIGHT_IN
plot_total = usable - GAP_IN
mean_w = plot_total / 2.0
wspace = GAP_IN / mean_w
fig = plt.figure(figsize=(6.75, 2.2), dpi=300, facecolor='white')
gs = fig.add_gridspec(1, 2, left=LEFT_IN / W, right=1.0 - RIGHT_IN / W, bottom=BOTTOM_IN / H, top=TOP_IN / H, wspace=wspace)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_a.set_gid('a')
ax_b.set_gid('b')

def add_panel_header(ax, letter, title, dx=0.065):
    ax.text(-0.03, 1.06, letter, transform=ax.transAxes, fontsize=FS_LETTER, fontweight='bold', color='black', ha='left', va='bottom')
    ax.text(dx, 1.06, title, transform=ax.transAxes, fontsize=FS_TITLE, fontweight='normal', color=TEXT, ha='left', va='bottom')

def style_axis(ax, xlabel=None, ylabel=None, xticks=None, xticklabels=None, yticks=None, yticklabels=None):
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
X_TICKS = [0, 256, 512, 768, 1024]
X_LABELS = ['0', '256', '512', '768', '1,024']
x_a = train_slots
lo_a = y_a - ci_a[:, 0]
hi_a = ci_a[:, 1] - y_a
ax_a.axhline(0.0, color=GRAY_REF, linewidth=0.5, linestyle=(0, (2.0, 2.0)), alpha=0.55, zorder=1)
ax_a.axhline(single_stage_ref, color=ACCENT_BLUE, linewidth=0.75, linestyle=(0, (3.2, 2.0)), zorder=1)
ax_a.errorbar(x_a, y_a, yerr=[lo_a, hi_a], fmt='none', ecolor=MAIN['line'], elinewidth=0.85, capsize=1.8, capthick=0.85, zorder=3)
ax_a.plot(x_a, y_a, '-o', color=MAIN['line'], linewidth=1.4, markersize=4.0, markerfacecolor=MAIN['fill'], markeredgecolor=MAIN['line'], markeredgewidth=0.95, zorder=4)
ref_handle = Line2D([0], [0], color=ACCENT_BLUE, linewidth=0.8, linestyle=(0, (3.2, 2.0)), label='Single-stage 47-ch')
leg_a = ax_a.legend(handles=[ref_handle], loc='upper left', bbox_to_anchor=(0.015, 0.985), fontsize=FS_TICK, handlelength=1.5, handletextpad=0.4, borderaxespad=0.0, borderpad=0.0)
leg_a.set_zorder(8)
ax_a.set_xlim(-55.0, 1120.0)
ax_a.set_ylim(-1.15, 7.45)
style_axis(ax_a, xlabel='Training cases', ylabel='RMSE reduction vs. Pangu (%)', xticks=X_TICKS, xticklabels=X_LABELS, yticks=[0, 1, 2, 3, 4, 5, 6])
add_panel_header(ax_a, '(a)', '519-case chronological test')
x_b = train_slots
lo_b = y_b - ci_b[:, 0]
hi_b = ci_b[:, 1] - y_b
ax_b.axhline(0.0, color=GRAY_REF, linewidth=0.5, linestyle=(0, (2.0, 2.0)), alpha=0.55, zorder=1)
ax_b.errorbar(x_b, y_b, yerr=[lo_b, hi_b], fmt='none', ecolor=ADAPT['line'], elinewidth=0.85, capsize=1.8, capthick=0.85, zorder=3)
ax_b.plot(x_b, y_b, '-o', color=ADAPT['line'], linewidth=1.4, markersize=4.0, markerfacecolor=ADAPT['fill'], markeredgecolor=ADAPT['line'], markeredgewidth=0.95, zorder=4)
ax_b.set_xlim(-55.0, 1120.0)
ax_b.set_ylim(-0.25, 9.55)
style_axis(ax_b, xlabel='Training cases', ylabel='RMSE reduction vs. Pangu (%)', xticks=X_TICKS, xticklabels=X_LABELS, yticks=[0, 2, 4, 6, 8])
add_panel_header(ax_b, '(b)', '428-case chronological validation')
fig.canvas.draw()
out_svg = OUT / 'figA1_budget_test_val.svg'
out_pdf = OUT / 'figA1_budget_test_val.pdf'
out_png = OUT / 'figA1_budget_test_val.png'
preview_png = SCRIPTS / 'figA1_budget_test_val_preview.png'
fig.savefig(out_svg, format='svg', facecolor='white')
fig.savefig(out_pdf, format='pdf', facecolor='white')
fig.savefig(out_png, format='png', dpi=300, facecolor='white')
fig.savefig(preview_png, format='png', dpi=300, facecolor='white')
for ax, name in ((ax_a, 'a'), (ax_b, 'b')):
    pos = ax.get_position()
    print(f'panel {name}: x0={pos.x0 * W:.3f} x1={pos.x1 * W:.3f} y0={pos.y0 * H:.3f} y1={pos.y1 * H:.3f} w={(pos.x1 - pos.x0) * W:.3f} h={(pos.y1 - pos.y0) * H:.3f} in')
plt.close(fig)
print('saved:', out_svg)
print('saved:', out_pdf)
print('saved:', out_png)
print('saved:', preview_png)
print('budgets:', budgets)
print('train_slots:', train_slots.tolist())
print('(a) y:', np.round(y_a, 3).tolist())
print('(a) ci:', np.round(ci_a, 3).tolist())
print('(b) y:', np.round(y_b, 3).tolist())
print('(b) ci:', np.round(ci_b, 3).tolist())
print('single-stage ref:', round(single_stage_ref, 3))
