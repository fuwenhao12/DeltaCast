"""Draw Figure A3 with intervention damage by channel and lead time.
Inputs: terrain intervention JSON and evaluation artifacts.
Outputs: Figure A3 image files."""
import json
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
OUT.mkdir(parents=True, exist_ok=True)
SCRIPTS.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.weight': 'normal', 'axes.labelweight': 'normal', 'font.size': 7.5, 'axes.labelsize': 7.2, 'xtick.labelsize': 6.7, 'ytick.labelsize': 6.7, 'axes.linewidth': 0.75, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.pad': 1.6, 'ytick.major.pad': 1.6, 'axes.labelpad': 2.0, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False, 'legend.frameon': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300})
TEXT = '#272727'
GRAY_REF = '#6C7A89'
BLUE = {'line': '#2B5B84', 'fill': '#C8DDF0'}
BLUE_LIGHT = {'line': '#5B8DB8', 'fill': '#E3EFF9'}
ORANGE = {'line': '#D55E00', 'fill': '#F8D5C8'}
FS_LETTER = 9.5
FS_TITLE = 8.5
FS_AXIS = 7.2
FS_TICK = 6.7
FS_VAL = 7.0
LABEL_CYCLIC = 'Cyclic shift'
LABEL_FLIP = 'Mirror flip'
LABEL_FLAT = '100% flattened'
terrain = json.loads((ARTIFACTS / 'southwest_china' / 'terrain_intervention.json').read_text(encoding='utf-8'))
assert terrain['selfcheck']['overall_pass'] is True
arms = terrain['arms']
ALL_CHANNELS = ['z1000', 't850', 'u850', 'v850', 'q850', 'z500']
for arm in ('roll', 'flat100', 'flip', 'noise', 'gradzero_both'):
    assert arm in arms
    assert sorted(arms[arm]['per_channel'].keys()) == sorted(ALL_CHANNELS)
channel_order = sorted(ALL_CHANNELS, key=lambda ch: -float(arms['roll']['per_channel'][ch]['damage_pct_precise']))
assert channel_order == ['z1000', 'z500', 'v850', 'u850', 'q850', 't850']
roll_ch = np.array([float(arms['roll']['per_channel'][ch]['damage_pct_precise']) for ch in channel_order])
flat_ch = np.array([float(arms['flat100']['per_channel'][ch]['damage_pct_precise']) for ch in channel_order])
roll_ch_ci = np.array([[float(v) for v in arms['roll']['per_channel'][ch]['damage_pct_slot_ci95']] for ch in channel_order])
flat_ch_ci = np.array([[float(v) for v in arms['flat100']['per_channel'][ch]['damage_pct_slot_ci95']] for ch in channel_order])
assert [round(float(arms['roll']['per_channel'][ch]['damage_pct']), 3) for ch in channel_order] == [2.204, 1.441, 0.371, 0.278, 0.147, 0.06]
assert [round(float(arms['flat100']['per_channel'][ch]['damage_pct']), 3) for ch in channel_order] == [0.798, 0.514, 0.199, 0.114, -0.062, -0.281]
np.testing.assert_allclose(roll_ch, [2.203666, 1.441423, 0.371034, 0.278448, 0.146557, 0.060273], atol=1e-05)
np.testing.assert_allclose(flat_ch, [0.797864, 0.513636, 0.199146, 0.113994, -0.061841, -0.280758], atol=1e-05)
np.testing.assert_allclose(roll_ch_ci, [[1.751, 2.696], [1.307, 1.57], [0.323, 0.414], [0.231, 0.325], [0.104, 0.191], [-0.12, 0.266]], atol=1e-06)
np.testing.assert_allclose(flat_ch_ci, [[0.439, 1.19], [0.428, 0.604], [0.178, 0.221], [0.095, 0.133], [-0.085, -0.038], [-0.415, -0.134]], atol=1e-06)
assert round(float(arms['roll']['per_channel']['z1000']['damage_pct']), 2) == 2.2
leads = np.arange(6, 73, 6)
roll_lead = np.array(arms['roll']['damage_by_lead_pct'], dtype=float)
flip_lead = np.array(arms['flip']['damage_by_lead_pct'], dtype=float)
flat_lead = np.array(arms['flat100']['damage_by_lead_pct'], dtype=float)
assert leads.tolist() == [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72]
assert roll_lead.shape == flip_lead.shape == flat_lead.shape == (12,)
np.testing.assert_allclose(roll_lead, [0.471, 0.543, 0.658, 0.627, 0.648, 0.596, 0.553, 0.64, 0.312, 0.186, 0.259, 0.133], atol=0.0005)
np.testing.assert_allclose(flip_lead, [0.378, 0.332, 0.251, 0.22, 0.187, 0.182, 0.183, 0.174, 0.197, 0.128, 0.159, 0.136], atol=0.0005)
np.testing.assert_allclose(flat_lead, [0.298, 0.151, 0.181, 0.256, 0.216, 0.22, 0.122, 0.246, 0.167, 0.072, 0.139, 0.047], atol=0.0005)
peak_idx = int(np.argmax(roll_lead))
assert peak_idx == 2 and int(leads[peak_idx]) == 18
assert round(float(roll_lead[peak_idx]), 2) == 0.66
W, H = (6.75, 2.2)
LEFT_IN, RIGHT_IN = (0.42, 0.07)
BOTTOM_IN, TOP_IN = (0.41, 1.79)
GAP_IN = 0.6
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
x_ch = np.arange(len(channel_order), dtype=float)
ax_a.axhline(0.0, color=GRAY_REF, linewidth=0.5, linestyle=(0, (2.0, 2.0)), alpha=0.55, zorder=1)
ax_a.errorbar(x_ch, roll_ch, yerr=[roll_ch - roll_ch_ci[:, 0], roll_ch_ci[:, 1] - roll_ch], fmt='none', ecolor=BLUE['line'], elinewidth=0.85, capsize=1.8, capthick=0.85, zorder=3)
h_roll, = ax_a.plot(x_ch, roll_ch, '-o', color=BLUE['line'], linewidth=1.35, markersize=4.0, markerfacecolor=BLUE['fill'], markeredgecolor=BLUE['line'], markeredgewidth=0.95, zorder=4, label=LABEL_CYCLIC)
ax_a.errorbar(x_ch, flat_ch, yerr=[flat_ch - flat_ch_ci[:, 0], flat_ch_ci[:, 1] - flat_ch], fmt='none', ecolor=ORANGE['line'], elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=3)
h_flat, = ax_a.plot(x_ch, flat_ch, '--s', color=ORANGE['line'], linewidth=1.2, markersize=3.8, markerfacecolor=ORANGE['fill'], markeredgecolor=ORANGE['line'], markeredgewidth=0.95, zorder=4, label=LABEL_FLAT)
leg_a = ax_a.legend(handles=[h_roll, h_flat], loc='upper right', bbox_to_anchor=(0.985, 0.985), fontsize=FS_TICK, handlelength=1.35, handletextpad=0.4, labelspacing=0.35, borderaxespad=0.0, borderpad=0.0)
leg_a.set_zorder(8)
ax_a.set_xlim(-0.55, 5.55)
ax_a.set_ylim(-0.62, 3.35)
style_axis(ax_a, ylabel='RMSE damage (%)', xticks=x_ch, xticklabels=channel_order, yticks=[0, 1, 2], yticklabels=['0', '1', '2'])
add_panel_header(ax_a, '(a)', 'Per-channel damage by intervention')
ax_b.axhline(0.0, color=GRAY_REF, linewidth=0.5, linestyle=(0, (2.0, 2.0)), alpha=0.55, zorder=1)
h_roll_b, = ax_b.plot(leads, roll_lead, '-o', color=BLUE['line'], linewidth=1.55, markersize=3.6, markerfacecolor=BLUE['fill'], markeredgecolor=BLUE['line'], markeredgewidth=0.95, zorder=5, label=LABEL_CYCLIC)
h_flip_b, = ax_b.plot(leads, flip_lead, '-^', color=BLUE_LIGHT['line'], linewidth=1.15, markersize=3.5, markerfacecolor=BLUE_LIGHT['fill'], markeredgecolor=BLUE_LIGHT['line'], markeredgewidth=0.95, zorder=4, label=LABEL_FLIP)
h_flat_b, = ax_b.plot(leads, flat_lead, '--s', color=ORANGE['line'], linewidth=1.2, markersize=3.4, markerfacecolor=ORANGE['fill'], markeredgecolor=ORANGE['line'], markeredgewidth=0.95, zorder=4, label=LABEL_FLAT)
leg_b = ax_b.legend(handles=[h_roll_b, h_flip_b, h_flat_b], loc='upper right', bbox_to_anchor=(0.985, 0.985), fontsize=FS_TICK, handlelength=1.35, handletextpad=0.4, labelspacing=0.35, borderaxespad=0.0, borderpad=0.0)
leg_b.set_zorder(8)
ax_b.set_xlim(2.5, 75.5)
ax_b.set_ylim(-0.045, 0.87)
style_axis(ax_b, xlabel='Lead time (h)', ylabel='RMSE damage (%)', xticks=[12, 24, 36, 48, 60, 72], xticklabels=['12', '24', '36', '48', '60', '72'], yticks=[0.0, 0.2, 0.4, 0.6, 0.8], yticklabels=['0', '0.2', '0.4', '0.6', '0.8'])
add_panel_header(ax_b, '(b)', 'Damage across 12 forecast leads')
fig.canvas.draw()
out_svg = OUT / 'figA2_channel_lead.svg'
out_pdf = OUT / 'figA2_channel_lead.pdf'
out_png = OUT / 'figA2_channel_lead.png'
preview_png = SCRIPTS / 'figA2_channel_lead_preview.png'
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
print('channel order:', channel_order)
print('(a) roll:', np.round(roll_ch, 3).tolist())
print('(a) roll ci:', np.round(roll_ch_ci, 3).tolist())
print('(a) flat100:', np.round(flat_ch, 3).tolist())
print('(a) flat100 ci:', np.round(flat_ch_ci, 3).tolist())
print('(b) leads:', leads.tolist())
print('(b) roll:', np.round(roll_lead, 3).tolist())
print('(b) flip:', np.round(flip_lead, 3).tolist())
print('(b) flat100:', np.round(flat_lead, 3).tolist())
print('peak:', int(leads[peak_idx]), round(float(roll_lead[peak_idx]), 3))
