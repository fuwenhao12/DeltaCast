"""Draw Figure A2 with terrain intervention maps and summary bars.
Inputs: terrain intervention JSON and terrain fields.
Outputs: Figure A2 image files."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
BASE = Path('/data/deltacast')
DATA = BASE / 'figure_data'
OUT = BASE / 'figs'
SCRIPTS = BASE / 'fig_scripts'
import map_helpers as ml
OUT.mkdir(parents=True, exist_ok=True)
SCRIPTS.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.weight': 'normal', 'axes.labelweight': 'normal', 'font.size': 6.5, 'axes.labelsize': 7.2, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.linewidth': 0.75, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.pad': 1.6, 'ytick.major.pad': 1.6, 'axes.labelpad': 2.0, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False, 'legend.frameon': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300})
EDGE_LW = 0.95
TEXT = '#272727'
ZERO = '#CCCCCC'
BLUE = {'line': '#2B5B84', 'fill': '#C8DDF0'}
ORANGE = {'line': '#D55E00', 'fill': '#F8D5C8'}
G = 9.81
TERRAIN_CMAP = 'YlGnBu'
PROXY_VMIN, PROXY_VMAX = (40.0, 210.0)
FS_LETTER = 9.5
FS_TITLE = 8.5
FS_AXIS = 7.2
FS_TICK = 6.5
FS_VAL = 7.0
terrain = json.loads((DATA / 'terrain_intervention.json').read_text(encoding='utf-8'))
arms_json = terrain['arms']
zc = np.load(DATA / 'zc_clim_ch5.npy').astype(np.float64)
m_phys = zc / G
LONS = np.arange(121) * 0.25 + 90.0
LATS = 40.0 - np.arange(121) * 0.25
COAST10 = ml.load('coast10')

def clip_segments(segs, xmin, xmax, ymin, ymax):
    x0, y0, x1, y1 = (segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3])
    dx, dy = (x1 - x0, y1 - y0)
    p = np.stack([-dx, dx, -dy, dy])
    q = np.stack([x0 - xmin, xmax - x0, y0 - ymin, ymax - y0])
    t0 = np.zeros(len(segs))
    t1 = np.ones(len(segs))
    ok = np.ones(len(segs), dtype=bool)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = q / p
    for k in range(4):
        pk = p[k]
        parallel = np.abs(pk) < 1e-15
        ok &= ~(parallel & (q[k] < 0))
        neg = ~parallel & (pk < 0)
        pos = ~parallel & (pk > 0)
        t0[neg] = np.maximum(t0[neg], r[k][neg])
        t1[pos] = np.minimum(t1[pos], r[k][pos])
    ok &= t0 <= t1
    ax_ = x0 + t0 * dx
    ay_ = y0 + t0 * dy
    bx_ = x1 - (1.0 - t1) * dx
    by_ = y1 - (1.0 - t1) * dy
    clipped = np.stack([np.stack([ax_, ay_], 1), np.stack([bx_, by_], 1)], 1)
    return clipped[ok]

def coastlines_clipped(ax, xlim, ylim, lw, color, zorder):
    lines = clip_segments(COAST10, xlim[0], xlim[1], ylim[0], ylim[1])
    vertices = np.empty((2 * len(lines), 2), dtype=float)
    vertices[0::2] = lines[:, 0]
    vertices[1::2] = lines[:, 1]
    codes = np.empty(2 * len(lines), dtype=MplPath.code_type)
    codes[0::2] = MplPath.MOVETO
    codes[1::2] = MplPath.LINETO
    patch = PathPatch(MplPath(vertices, codes), facecolor='none', edgecolor=color, linewidth=lw, zorder=zorder)
    ax.add_patch(patch)
    return patch
ARM_ROWS = [('shifted', 'roll', BLUE), ('flipped', 'flip', BLUE), ('shuffled', 'noise', BLUE), ('100% flattened', 'flat100', ORANGE), ('gradients zeroed', 'gradzero_both', ORANGE), ('75% flattened', 'dose75', ORANGE), ('50% flattened', 'dose50', ORANGE), ('25% flattened', 'dose25', ORANGE)]
arm_names = [row[0] for row in ARM_ROWS]
arm_vals = np.array([float(arms_json[key]['damage_pct_precise']) for _, key, _ in ARM_ROWS])
arm_ci = np.array([[float(v) for v in arms_json[key]['damage_pct_block7d_ci95']] for _, key, _ in ARM_ROWS])
flat_val = float(arms_json['flat100']['damage_pct_precise'])
mean_p = float(m_phys.mean())
dev_p = m_phys - mean_p
_rng = np.random.Generator(np.random.PCG64(1701))
_shuf = m_phys.ravel()[_rng.permutation(m_phys.size)].reshape(m_phys.shape)
FIELDS = [('50% flattened', mean_p + 0.5 * dev_p, ORANGE['line']), ('100% flattened', np.full_like(m_phys, mean_p), ORANGE['line']), ('shifted', np.roll(m_phys, 60, axis=0), BLUE['line']), ('flipped', m_phys[:, ::-1].copy(), BLUE['line']), ('shuffled', _shuf, BLUE['line'])]
W, H = (6.75, 1.81)
MAP_X, MAP_Y, MAP_S = (0.3, 0.32, 1.06)
TX, TY, TW, TG, RG = (1.5, 0.32, 0.48, 0.15, 0.18)
CB_W = 0.065
AX_X, AX_Y, AX_W, AX_H = (4.0, 0.32, 2.58, 1.06)
TITLE_TOP = 0.065
fig = plt.figure(figsize=(6.75, 1.81), dpi=300, facecolor='white')

def axin(x, y_top, w, h):
    return fig.add_axes([x / W, (H - y_top - h) / H, w / W, h / H])
ax_map = axin(MAP_X, MAP_Y, MAP_S, MAP_S)
ax_map.set_gid('a')
ax_map.set_aspect('equal')
ima = ax_map.pcolormesh(LONS, LATS, m_phys, cmap=TERRAIN_CMAP, vmin=PROXY_VMIN, vmax=PROXY_VMAX, shading='nearest', rasterized=True)
coastlines_clipped(ax_map, (90, 120), (10, 40), lw=0.4, color='#1A1A1A', zorder=6)
ax_map.plot([97.5, 106.5, 106.5, 97.5, 97.5], [21, 21, 29.5, 29.5, 21], color='white', lw=0.8, ls=(0, (3.2, 2.0)), zorder=8, path_effects=[pe.withStroke(linewidth=1.35, foreground='#1A1A1A')])
_st = dict(fontsize=FS_TICK, color='white', ha='center', va='center', zorder=8, path_effects=[pe.withStroke(linewidth=1.5, foreground='k')])
ax_map.text(96.0, 36.6, 'Tibetan\nPlateau', **_st)
ax_map.text(100.0, 24.6, 'Hengduan\nMts.', **_st)
ax_map.text(107.2, 28.2, 'study core', fontsize=FS_TICK, color='white', ha='left', va='center', zorder=8, path_effects=[pe.withStroke(linewidth=1.4, foreground='k')])
ax_map.set_xlim(90, 120)
ax_map.set_ylim(10, 40)
ax_map.set_xticks([90, 105, 120])
ax_map.set_xticklabels(['90°E', '105°E', '120°E'])
ax_map.set_yticks([40, 25, 10])
ax_map.set_yticklabels(['40°N', '25°N', '10°N'])
ax_map.get_xticklabels()[0].set_ha('left')
ax_map.get_xticklabels()[-1].set_ha('right')
ax_map.tick_params(axis='both', which='major', direction='out', length=1.8, width=0.5, pad=1.4, colors=TEXT, labelsize=FS_TICK)
for side in ('left', 'bottom'):
    ax_map.spines[side].set_visible(True)
    ax_map.spines[side].set_linewidth(0.75)
    ax_map.spines[side].set_color(TEXT)
for side in ('top', 'right'):
    ax_map.spines[side].set_visible(False)
for lab in ax_map.get_xticklabels() + ax_map.get_yticklabels():
    lab.set_fontsize(FS_TICK)
    lab.set_color(TEXT)
    lab.set_fontweight('normal')
    lab.set_fontfamily('sans-serif')

def tile(x, y_top, fld, edge):
    ak = axin(x, y_top, TW, TW)
    ak.imshow(fld, cmap=TERRAIN_CMAP, vmin=PROXY_VMIN, vmax=PROXY_VMAX, origin='upper', interpolation='nearest', extent=(LONS[0] - 0.125, LONS[-1] + 0.125, LATS[-1] - 0.125, LATS[0] + 0.125))
    tx0, tx1 = (LONS[0] - 0.125, LONS[-1] + 0.125)
    ty0, ty1 = (LATS[-1] - 0.125, LATS[0] + 0.125)
    coastlines_clipped(ak, (tx0, tx1), (ty0, ty1), lw=0.25, color='#1A1A1A', zorder=6)
    ak.set_xlim(tx0, tx1)
    ak.set_ylim(ty0, ty1)
    ak.set_xticks([])
    ak.set_yticks([])
    for s_ in ak.spines.values():
        s_.set_visible(True)
        s_.set_linewidth(1.1)
        s_.set_color(edge)
    return ak
for k, (name, fld, edge) in enumerate(FIELDS):
    r, c = divmod(k, 3)
    tx = TX + c * (TW + TG)
    ty = TY + r * (TW + RG)
    tile(tx, ty, fld, edge)
    fig.text((tx + TW / 2) / W, 1 - (ty + TW + 0.018) / H, name, fontsize=FS_TICK, ha='center', va='top', color=TEXT, fontfamily='Arial', fontweight='normal')
cbar_x = TX + 2 * (TW + TG) + (TW - CB_W) / 2
cbe = fig.colorbar(ima, cax=axin(cbar_x, TY + TW + RG, CB_W, TW), orientation='vertical')
cbe.set_ticks([50, 100, 150, 200])
cbe.ax.tick_params(labelsize=FS_TICK, width=0.4, length=1.5, pad=1.0, colors=TEXT)
cbe.outline.set_linewidth(0.4)
cbe.ax.yaxis.set_ticks_position('right')
for lab in cbe.ax.get_yticklabels():
    lab.set_fontsize(FS_TICK)
    lab.set_fontweight('normal')
    lab.set_color(TEXT)
    lab.set_fontfamily('sans-serif')
ax_b = axin(AX_X, AX_Y, AX_W, AX_H)
ax_b.set_gid('b')
ys = np.array([7.85, 6.85, 5.85, 4.45, 3.45, 2.45, 1.45, 0.45])
BAR_H = 0.6
ax_b.axvline(0.0, color=ZERO, lw=0.5, zorder=2)
ax_b.axvline(flat_val, color=ORANGE['line'], lw=0.85, ls='--', zorder=4)
for yy, val, (lo, hi), (_name, _key, grp) in zip(ys, arm_vals, arm_ci, ARM_ROWS):
    ax_b.barh(yy, val, height=BAR_H, color=grp['fill'], edgecolor=grp['line'], linewidth=EDGE_LW, zorder=3)
    ax_b.errorbar(val, yy, xerr=[[val - lo], [hi - val]], fmt='none', ecolor=grp['line'], elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=5)
ax_b.set_xlim(-0.04, 0.62)
ax_b.set_ylim(-0.35, 9.3)
ax_b.set_xticks([0.0, 0.2, 0.4, 0.6])
ax_b.set_xticklabels(['0.0', '0.2', '0.4', '0.6'])
ax_b.set_yticks(ys)
ax_b.set_yticklabels(arm_names)
ax_b.tick_params(axis='x', which='major', direction='out', length=2.2, width=0.6, pad=1.6, colors=TEXT, labelsize=FS_TICK)
ax_b.tick_params(axis='y', which='major', length=0.0, width=0.0, pad=3.0, colors=TEXT, labelsize=FS_TICK)
ax_b.set_xlabel('pooled RMSE damage (%)', fontsize=FS_AXIS, color=TEXT, labelpad=2.0, fontweight='normal')
for side in ('left', 'bottom'):
    ax_b.spines[side].set_linewidth(0.75)
    ax_b.spines[side].set_color(TEXT)
ax_b.spines['left'].set_visible(False)
ax_b.spines['bottom'].set_visible(True)
for side in ('top', 'right'):
    ax_b.spines[side].set_visible(False)
for lab in ax_b.get_xticklabels() + ax_b.get_yticklabels():
    lab.set_fontsize(FS_TICK)
    lab.set_color(TEXT)
    lab.set_fontweight('normal')
    lab.set_fontfamily('sans-serif')
Y_LABEL_FRAC = (MAP_Y + MAP_S - TITLE_TOP) / MAP_S
ax_map.text((0.03 - MAP_X) / MAP_S, Y_LABEL_FRAC, '(a)', transform=ax_map.transAxes, fontsize=FS_LETTER, fontweight='bold', color='black', ha='left', va='top', fontfamily='Arial')
ax_map.text((0.215 - MAP_X) / MAP_S, Y_LABEL_FRAC, 'terrain proxy (z1000 climatology, m) and interventions', transform=ax_map.transAxes, fontsize=FS_TITLE, fontweight='normal', color=TEXT, ha='left', va='top', fontfamily='Arial')
ax_b.text((3.4 - AX_X) / AX_W, Y_LABEL_FRAC, '(b)', transform=ax_b.transAxes, fontsize=FS_LETTER, fontweight='bold', color='black', ha='left', va='top', fontfamily='Arial')
ax_b.text((3.6 - AX_X) / AX_W, Y_LABEL_FRAC, 'pooled RMSE damage (519 cases, 95% block CI)', transform=ax_b.transAxes, fontsize=FS_TITLE, fontweight='normal', color=TEXT, ha='left', va='top', fontfamily='Arial')
fig.canvas.draw()
out_svg = OUT / 'fig2_terrain_slim.svg'
out_pdf = OUT / 'fig2_terrain_slim.pdf'
out_png = OUT / 'fig2_terrain_slim.png'
preview_png = SCRIPTS / 'fig_terrain_slim_preview.png'
fig.savefig(out_svg, format='svg', facecolor='white')
fig.savefig(out_pdf, format='pdf', facecolor='white')
fig.savefig(out_png, format='png', dpi=300, facecolor='white')
fig.savefig(preview_png, format='png', dpi=300, facecolor='white')
for ax, name in ((ax_map, 'a'), (ax_b, 'b')):
    pos = ax.get_position()
    print(f'panel {name}: x0={pos.x0 * W:.3f} x1={pos.x1 * W:.3f} y0={(1 - pos.y1) * H:.3f} y1={(1 - pos.y0) * H:.3f} w={(pos.x1 - pos.x0) * W:.3f} h={(pos.y1 - pos.y0) * H:.3f} in')
plt.close(fig)
print('saved:', out_svg)
print('saved:', out_pdf)
print('saved:', out_png)
print('saved:', preview_png)
print('proxy range (m):', round(float(m_phys.min()), 1), '-', round(float(m_phys.max()), 1), '| flat level (m):', round(mean_p, 1))
print('panel b order:', [n for n in arm_names])
print('panel b values:', [round(float(v), 4) for v in arm_vals])
print('panel b ci95:', [[round(float(x), 4) for x in row] for row in arm_ci])
print('anchors:', f'+{arm_vals[0]:.2f}%', '| flat line:', round(flat_val, 4), f'full flat. +{flat_val:.2f}%')
