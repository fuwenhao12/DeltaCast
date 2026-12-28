"""Draw coastlines and administrative boundaries on map axes.
Inputs: Natural Earth GeoJSON files.
Outputs: reusable plotting helpers for map figure scripts."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'figs', 'mapdata')
SOURCE_DIR = os.environ.get('NE_GEOJSON_DIR', '/data/deltacast/naturalearth')
BBOX = (88.0, 122.5, 8.0, 42.5)
FILES = {'coast10': 'ne_10m_coastline.geojson', 'coast50': 'ne_50m_coastline.geojson', 'border': 'ne_50m_admin_0_countries.geojson', 'province': 'ne_50m_admin_1_states_provinces_lines.geojson'}

def _rings(geom):
    t, c = (geom['type'], geom['coordinates'])
    if t == 'LineString':
        yield np.asarray(c, float)[:, :2]
    elif t == 'MultiLineString':
        for part in c:
            yield np.asarray(part, float)[:, :2]
    elif t == 'Polygon':
        for ring in c:
            yield np.asarray(ring, float)[:, :2]
    elif t == 'MultiPolygon':
        for poly in c:
            for ring in poly:
                yield np.asarray(ring, float)[:, :2]

def build(tag, fname=None, bbox=BBOX):
    os.makedirs(CACHE, exist_ok=True)
    src = os.path.join(SOURCE_DIR, fname or FILES[tag])
    j = json.load(open(src, encoding='utf-8'))
    x0, x1, y0, y1 = bbox
    segs = []
    for ft in j['features']:
        for ring in _rings(ft['geometry']):
            inside = (ring[:, 0] >= x0) & (ring[:, 0] <= x1) & (ring[:, 1] >= y0) & (ring[:, 1] <= y1)
            if not inside.any():
                continue
            keep = inside[:-1] & inside[1:]
            a, b = (ring[:-1][keep], ring[1:][keep])
            if len(a):
                segs.append(np.hstack([a, b]))
    arr = np.vstack(segs) if segs else np.zeros((0, 4))
    np.savez_compressed(os.path.join(CACHE, f'ne_lines_{tag}.npz'), segs=arr, bbox=np.asarray(bbox))
    return arr

def load(tag):
    p = os.path.join(CACHE, f'ne_lines_{tag}.npz')
    if not os.path.isfile(p):
        return build(tag)
    return np.load(p)['segs']

def draw(ax, tag, **kw):
    from matplotlib.collections import LineCollection
    segs = load(tag)
    if not len(segs):
        return None
    lines = [np.asarray([[s[0], s[1]], [s[2], s[3]]]) for s in segs]
    lc = LineCollection(lines, **kw)
    ax.add_collection(lc)
    ax.autoscale_view()
    return lc

def coastlines(ax, lw=0.5, color='#1A1A1A', zorder=6, scale='10'):
    return draw(ax, 'coast' + scale, linewidths=lw, colors=color, zorder=zorder)

def borders(ax, lw=0.6, color='#1A1A1A', zorder=7):
    return draw(ax, 'border', linewidths=lw, colors=color, zorder=zorder)

def provinces(ax, lw=0.35, color='#4A4A4A', zorder=6, linestyle='--'):
    return draw(ax, 'province', linewidths=lw, colors=color, zorder=zorder, linestyles=linestyle)
if __name__ == '__main__':
    for t in FILES:
        a = build(t)
        print(t, 'segments:', len(a))
