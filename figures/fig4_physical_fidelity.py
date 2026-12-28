"""Draw Figure 4 with physical fidelity and station diagnostics.
Inputs: main evaluation JSON, station records, and terrain data.
Outputs: Figure 4 image files."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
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
PANGU = {'line': '#6C7A89', 'fill': '#DCE2E8'}
NEGATIVE = {'line': '#D55E00', 'fill': '#F8D5C8'}
FS_LETTER = 9.5
FS_TITLE = 8.5
FS_AXIS = 7.2
FS_TICK = 6.7
FS_VAL = 7.0
main_eval = json.loads((DATA / 'eval_main.json').read_text(encoding='utf-8'))
bias_channels = ['z500', 'z1000', 't850', 'q850', 'v850', 'u850']
bias_pangu = main_eval['bias2_share']['pangu_backbone']
bias_delta = main_eval['bias2_share']['cascade_ens_field']
pangu_bias = np.array([bias_pangu[ch]['bias2_share_pct'] for ch in bias_channels], dtype=float)
delta_bias = np.array([bias_delta[ch]['bias2_share_pct'] for ch in bias_channels], dtype=float)
leads = np.arange(6, 73, 6)
warm_tail = np.array(main_eval['per_lead_tail_reductions']['t850_warm_P95']['red_pct_vs_pangu_by_lead']['cascade_ens_field'], dtype=float)
warm_mean = float(warm_tail.mean())
st_model = main_eval['station_tavg']['models']['cascade_ens_field']
stations = sorted(((zh, float(v['skill_pct'])) for zh, v in st_model['per_station'].items()), key=lambda s: -s[1])
station_names = [s[0] for s in stations]
station_vals = np.array([s[1] for s in stations], dtype=float)
station_mean = float(station_vals.mean())
W, H = (6.75, 2.35)
LEFT_IN, RIGHT_IN = (0.33, 0.04)
BOTTOM_IN, TOP_IN = (0.36, 2.07)
GAP_IN = 0.6
usable = W - LEFT_IN - RIGHT_IN
plot_total = usable - 2.0 * GAP_IN
mean_w = plot_total / 3.0
wspace = GAP_IN / mean_w
fig = plt.figure(figsize=(6.75, 2.35), dpi=300, facecolor='white')
gs = fig.add_gridspec(1, 3, left=LEFT_IN / W, right=1.0 - RIGHT_IN / W, bottom=BOTTOM_IN / H, top=TOP_IN / H, wspace=wspace)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[0, 2])
ax_a.set_gid('a')
ax_b.set_gid('b')
ax_c.set_gid('c')

def add_panel_header(ax, letter, title, dx=0.065):
    ax.text(-0.055, 1.06, letter, transform=ax.transAxes, fontsize=FS_LETTER, fontweight='bold', color='black', ha='left', va='bottom')
    ax.text(dx, 1.06, title, transform=ax.transAxes, fontsize=FS_TITLE, fontweight='normal', color=TEXT, ha='left', va='bottom')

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
        ax.tick_params(axis='y', length=0.0, pad=2.0)
y_a = np.arange(len(bias_channels))[::-1]
bar_h = 0.32
ax_a.barh(y_a + 0.17, pangu_bias, height=bar_h, color=PANGU['fill'], edgecolor=PANGU['line'], linewidth=EDGE_LW, zorder=3)
ax_a.barh(y_a - 0.17, delta_bias, height=bar_h, color=MAIN['fill'], edgecolor=MAIN['line'], linewidth=EDGE_LW, zorder=3)
ax_a.set_xlim(0.0, 26.5)
ax_a.set_ylim(-0.62, 5.62)
style_axis(ax_a, xlabel='Bias² share of MSE (%)', xticks=[0, 5, 10, 15, 20, 25], xticklabels=['0', '5', '10', '15', '20', '25'], yticks=y_a, yticklabels=bias_channels, ytick_marks=False)
handles_a = [Patch(facecolor=PANGU['fill'], edgecolor=PANGU['line'], linewidth=EDGE_LW, label='Pangu'), Patch(facecolor=MAIN['fill'], edgecolor=MAIN['line'], linewidth=EDGE_LW, label='DeltaCast')]
leg_a = ax_a.legend(handles=handles_a, loc='lower right', bbox_to_anchor=(0.985, 0.015), ncol=1, fontsize=FS_TICK, handlelength=0.9, handleheight=0.65, handletextpad=0.35, labelspacing=0.3, borderaxespad=0.0, borderpad=0.0)
leg_a.set_zorder(8)
add_panel_header(ax_a, '(a)', 'Systematic bias removal')
y_b = np.arange(len(leads))[::-1]
ax_b.barh(y_b, warm_tail, height=0.62, color=MAIN['fill'], edgecolor=MAIN['line'], linewidth=EDGE_LW, zorder=3)
ax_b.axvline(warm_mean, color=GRAY_REF, linewidth=0.6, linestyle=(0, (3.0, 2.2)), zorder=4)
ax_b.set_xlim(0.0, 16.8)
ax_b.set_ylim(-0.55, 12.55)
style_axis(ax_b, xlabel='RMSE reduction vs. Pangu (%)', xticks=[0, 5, 10, 15], xticklabels=['0', '5', '10', '15'], yticks=y_b, yticklabels=[f'{lead}h' for lead in leads], ytick_marks=False)
add_panel_header(ax_b, '(b)', 'Warm-extreme (t850 P95) reduction')
y_c = np.arange(len(stations))[::-1]
for yy, (name, val) in zip(y_c, stations):
    if name == 'Deqin':
        col_fill, col_edge = (MAIN['line'], MAIN['line'])
    elif val >= 0:
        col_fill, col_edge = (MAIN['fill'], MAIN['line'])
    else:
        col_fill = NEGATIVE['fill']
        col_edge = NEGATIVE['line']
    ax_c.barh(yy, val, height=0.66, color=col_fill, edgecolor=col_edge, linewidth=EDGE_LW, zorder=3)
ax_c.axvline(0.0, color=GRAY_REF, linewidth=0.75, zorder=2)
ax_c.axvline(station_mean, color=GRAY_REF, linewidth=0.6, linestyle=(0, (3.0, 2.2)), zorder=4)
ax_c.set_xlim(-4.4, 6.6)
ax_c.set_ylim(-0.95, 14.65)
style_axis(ax_c, xlabel='MAE reduction vs. Pangu (%)', xticks=[-4, -2, 0, 2, 4, 6], xticklabels=['−4', '−2', '0', '2', '4', '6'], yticks=y_c, yticklabels=station_names, ytick_marks=False)
add_panel_header(ax_c, '(c)', '15-station temperature skill')
fig.canvas.draw()
out_svg = OUT / 'fig4_physical_fidelity.svg'
out_pdf = OUT / 'fig4_physical_fidelity.pdf'
out_png = OUT / 'fig4_physical_fidelity.png'
preview_png = SCRIPTS / 'fig4_physical_fidelity_preview.png'
fig.savefig(out_svg, format='svg', facecolor='white')
fig.savefig(out_pdf, format='pdf', facecolor='white')
fig.savefig(out_png, format='png', dpi=300, facecolor='white')
fig.savefig(preview_png, format='png', dpi=300, facecolor='white')
for ax, name in ((ax_a, 'a'), (ax_b, 'b'), (ax_c, 'c')):
    pos = ax.get_position()
    print(f'panel {name}: x0={pos.x0 * W:.3f} x1={pos.x1 * W:.3f} y0={pos.y0 * H:.3f} y1={pos.y1 * H:.3f} w={(pos.x1 - pos.x0) * W:.3f} h={(pos.y1 - pos.y0) * H:.3f} in')
plt.close(fig)
print('saved:', out_svg)
print('saved:', out_pdf)
print('saved:', out_png)
print('saved:', preview_png)
print('warm mean:', round(warm_mean, 3))
print('station mean:', round(station_mean, 3))
print('stations:', [(n, round(v, 3)) for n, v in stations])
