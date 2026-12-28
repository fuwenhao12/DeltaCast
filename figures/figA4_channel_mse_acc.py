"""Draw Figure A4 with per-channel MSE and ACC comparisons.
Inputs: main evaluation JSON.
Outputs: Figure A4 image files."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
BASE = Path('/data/deltacast')
DATA = BASE / 'figure_data'
OUT = BASE / 'figs'
SCRIPTS = BASE / 'fig_scripts'
OUT.mkdir(parents=True, exist_ok=True)
SCRIPTS.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.weight': 'normal', 'axes.labelweight': 'normal', 'font.size': 7.5, 'axes.labelsize': 7.2, 'xtick.labelsize': 6.7, 'ytick.labelsize': 6.7, 'axes.linewidth': 0.75, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.pad': 1.6, 'ytick.major.pad': 1.6, 'axes.labelpad': 2.0, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False, 'legend.frameon': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300})
TEXT = '#272727'
CHANNELS = ['t850', 'u850', 'v850', 'q850', 'z500', 'z1000']
LEADS = np.arange(6, 73, 6)
MODELS = [('Pangu', 'pangu_backbone', {'line': '#6C7A89', 'fill': '#DCE2E8'}, '-o', 1.15, 2.4), ('Ridge', 'ridge_val', {'line': '#2B5B84', 'fill': '#C8DDF0'}, '-s', 1.15, 2.2), ('DeltaCast', 'cascade_ens_field', {'line': '#008970', 'fill': '#B8E4DB'}, '-^', 1.45, 2.7)]
FS_TITLE = 8.0
FS_AXIS = 7.2
FS_TICK = 6.7
main_eval = json.loads((DATA / 'eval_main.json').read_text(encoding='utf-8'))
pm = main_eval['physical_metrics']['models']
assert LEADS.tolist() == [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72]
mse = {}
acc = {}
for _label, key, _spec, _fmt, _lw, _ms in MODELS:
    bv = pm[key]['by_variable']
    assert sorted(bv.keys()) == sorted(CHANNELS)
    mse[key] = {}
    acc[key] = {}
    for ch in CHANNELS:
        r = np.asarray(bv[ch]['rmse_by_lead'], dtype=float)
        a = np.asarray(bv[ch]['acc_by_lead'], dtype=float)
        assert r.shape == (len(LEADS),) and a.shape == (len(LEADS),)
        assert np.all(np.isfinite(r)) and np.all(r > 0)
        assert np.all(np.isfinite(a)) and np.all((a >= 0.8) & (a <= 1.0))
        mse[key][ch] = r ** 2
        acc[key][ch] = a
ratio = {key: {} for _l, key, _s, _f, _w, _m in MODELS}
for ch in CHANNELS:
    base = mse['pangu_backbone'][ch]
    for key in ratio:
        ratio[key][ch] = mse[key][ch] / base
    np.testing.assert_allclose(ratio['pangu_backbone'][ch], 1.0, atol=1e-12)
W, H = (6.75, 3.05)
LEFT_IN, RIGHT_IN = (0.46, 0.06)
BOTTOM_IN, TOP_IN = (0.42, 2.5)
V_GAP_IN = 0.36
ROW_H = (TOP_IN - BOTTOM_IN - V_GAP_IN) / 2.0
HSPACE = V_GAP_IN / ROW_H
WSPACE = 0.42
fig, axes = plt.subplots(2, 6, figsize=(W, H), dpi=300, facecolor='white')
fig.subplots_adjust(left=LEFT_IN / W, right=1.0 - RIGHT_IN / W, bottom=BOTTOM_IN / H, top=TOP_IN / H, wspace=WSPACE, hspace=HSPACE)
ylim_info = {}
for col, ch in enumerate(CHANNELS):
    ax_top = axes[0, col]
    ax_bot = axes[1, col]
    ax_top.set_gid(f'mse_{ch}')
    ax_bot.set_gid(f'acc_{ch}')
    for row, ax in ((0, ax_top), (1, ax_bot)):
        for side in ('left', 'bottom'):
            ax.spines[side].set_linewidth(0.75)
            ax.spines[side].set_color(TEXT)
        ax.tick_params(axis='both', which='major', direction='out', length=2.2, width=0.6, pad=1.6, colors=TEXT, labelsize=FS_TICK)
        ax.set_xlim(0.0, 78.0)
        ax.set_xticks(LEADS[[0, 3, 7, 11]])
        ax.set_xticklabels(['6', '24', '48', '72'])
        for lab in ax.get_xticklabels():
            lab.set_fontsize(FS_TICK)
            lab.set_color(TEXT)
            lab.set_fontweight('normal')
            lab.set_fontfamily('sans-serif')
    vals = np.concatenate([[1.0], ratio['ridge_val'][ch], ratio['cascade_ens_field'][ch]])
    rmin, rmax = (float(vals.min()), float(vals.max()))
    pad = 0.08 * (rmax - rmin)
    ylo, yhi = (rmin - pad, rmax + pad)
    ax_top.set_ylim(ylo, yhi)
    ax_top.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax_top.ticklabel_format(axis='y', style='plain', useOffset=False)
    ax_top.set_title(ch, fontsize=FS_TITLE, color=TEXT, pad=2.5, fontweight='normal')
    ax_top.axhline(1.0, color='#6C7A89', linewidth=0.8, linestyle=(0, (3.0, 2.2)), zorder=2)
    for _label, key, spec, fmt, lw, ms in MODELS:
        if key == 'pangu_backbone':
            continue
        ax_top.plot(LEADS, ratio[key][ch], fmt, color=spec['line'], linewidth=lw, markersize=ms, markerfacecolor=spec['fill'], markeredgecolor=spec['line'], markeredgewidth=0.6, zorder=4, clip_on=True)
    ax_bot.set_ylim(0.8, 1.0)
    ax_bot.set_yticks([0.8, 0.9, 1.0])
    ax_bot.set_yticklabels(['0.80', '0.90', '1.00'])
    for _label, key, spec, fmt, lw, ms in MODELS:
        ax_bot.plot(LEADS, acc[key][ch], fmt, color=spec['line'], linewidth=lw, markersize=ms, markerfacecolor=spec['fill'], markeredgecolor=spec['line'], markeredgewidth=0.6, zorder=4, clip_on=True)
    for ax in (ax_top, ax_bot):
        for lab in ax.get_yticklabels():
            lab.set_fontsize(FS_TICK)
            lab.set_color(TEXT)
            lab.set_fontweight('normal')
            lab.set_fontfamily('sans-serif')
    ylim_info[ch] = (rmin, rmax, ylo, yhi)
axes[0, 0].set_ylabel('MSE / Pangu', fontsize=FS_AXIS, color=TEXT, labelpad=3.0)
axes[1, 0].set_ylabel('ACC', fontsize=FS_AXIS, color=TEXT, labelpad=3.0)
PLOT_CX = (LEFT_IN + (W - RIGHT_IN)) / 2.0 / W
handles = []
for label, key, spec, fmt, lw, ms in MODELS:
    if key == 'pangu_backbone':
        handles.append(Line2D([0], [0], color=spec['line'], linewidth=0.8, linestyle=(0, (3.0, 2.2)), label=label))
    else:
        handles.append(Line2D([0], [0], color=spec['line'], linewidth=lw, marker=fmt[-1], markersize=ms, markerfacecolor=spec['fill'], markeredgecolor=spec['line'], markeredgewidth=0.6, label=label))
leg = fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(PLOT_CX, 0.992), ncol=3, fontsize=FS_TICK, handlelength=1.35, handletextpad=0.4, columnspacing=1.3, borderaxespad=0.0, borderpad=0.0)
leg.set_zorder(8)
fig.text(PLOT_CX, 0.016, 'Lead (h)', ha='center', va='bottom', fontsize=FS_AXIS, color=TEXT)
fig.canvas.draw()
for c, ch in enumerate(CHANNELS):
    rmin, rmax, ylo, yhi = ylim_info[ch]
    ticks = [round(float(t), 4) for t in axes[0, c].get_yticks()]
    print(f'channel {ch:5s} ratio {rmin:.4f}..{rmax:.4f} ylim=({ylo:.4f}, {yhi:.4f}) ticks={ticks}')
out_svg = OUT / 'figA4_channel_mse.svg'
out_pdf = OUT / 'figA4_channel_mse.pdf'
out_png = OUT / 'figA4_channel_mse.png'
preview_png = SCRIPTS / 'figA4_channel_mse_preview.png'
fig.savefig(out_svg, format='svg', facecolor='white')
fig.savefig(out_pdf, format='pdf', facecolor='white')
fig.savefig(out_png, format='png', dpi=300, facecolor='white')
fig.savefig(preview_png, format='png', dpi=300, facecolor='white')
for r, name in ((0, 'top/MSE'), (1, 'bottom/ACC')):
    p = axes[r, 0].get_position()
    print(f'row {name}: y0={p.y0 * H:.3f} y1={p.y1 * H:.3f} h={(p.y1 - p.y0) * H:.3f} in')
for c, ch in enumerate(CHANNELS):
    p = axes[0, c].get_position()
    pb = axes[1, c].get_position()
    print(f'col {ch:5s}: x0={p.x0 * W:.3f} x1={p.x1 * W:.3f} w={(p.x1 - p.x0) * W:.3f} in | x match={abs(p.x0 - pb.x0) < 1e-09 and abs(p.x1 - pb.x1) < 1e-09}')
plt.close(fig)
print('saved:', out_svg)
print('saved:', out_pdf)
print('saved:', out_png)
print('saved:', preview_png)
all_acc = np.concatenate([acc[key][ch] for key in acc for ch in CHANNELS])
print('ACC range all panels:', f'{all_acc.min():.4f}', f'{all_acc.max():.4f}')
