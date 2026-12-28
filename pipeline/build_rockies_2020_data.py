"""Build the full-year 2020 Rocky Mountains dataset from cropped ARCO fields.
Inputs: cropped ARCO source, autumn 2020 data, and Pangu background forecasts.
Outputs: rockies_2020 truth, land, splits, normalization, and backgrounds."""
import os
import sys
import json
import glob
import time
import datetime as dt
import numpy as np
CROP = '/data/deltacast/rockies_2020_source/crop_2020_jan_aug'
PREV_ROOT = '/data/deltacast/rockies'
PREV_LAND8 = '/data/deltacast/rockies_2020_source/rockies_2nd_land8/land'
BACKGROUND_DIR = '/data/deltacast/pangu_background'
OUT_ROOT = '/data/deltacast/rockies_2020'
OUT = OUT_ROOT + '/data'
BACKGROUND_OUT = OUT_ROOT + '/pangu_background'
START = dt.datetime(2020, 1, 1, 18, 0)
END = dt.datetime(2021, 1, 1, 18, 0)
PREV_START = dt.datetime(2020, 9, 1, 0)
STEP = dt.timedelta(hours=6)
T_GRID = int((END - START).total_seconds() // 21600) + 1
LAND_SFC_IDX = [5, 10, 12, 13, 8, 9, 14, 15]
LAND_NAMES = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
TRUTH_CH = [('t', 850), ('u', 850), ('v', 850), ('q', 850), ('z', 500), ('z', 1000)]
LV = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
PL_VARS = ['geopotential', 'temperature', 'u_component_of_wind', 'v_component_of_wind', 'vertical_velocity', 'specific_humidity']

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def tag_of(k):
    return (START + k * STEP).strftime('%Y%m%d%H')

def k_of(tag):
    t = dt.datetime.strptime(tag, '%Y%m%d%H')
    return int((t - START).total_seconds() // 21600)

def background_filename(tag):
    return f'background_roll_{tag[:8]}_{tag[8:]}.npy'

def crop_truth6(z):
    pl = z['pl']
    i850 = LV.index(850)
    i500 = LV.index(500)
    i1000 = LV.index(1000)
    return np.stack([pl[1, i850], pl[2, i850], pl[3, i850], pl[5, i850], pl[0, i500], pl[0, i1000]], axis=0).astype(np.float32)

def directional_barrier(dem, bearing_deg, max_px=16):
    theta = np.deg2rad(bearing_deg)
    ux, uy = (np.sin(theta), -np.cos(theta))
    running = dem.copy()
    h, w = dem.shape
    for k in range(1, max_px + 1):
        dy, dx = (int(round(uy * k)), int(round(ux * k)))
        out = np.full_like(dem, -1000000000.0, dtype=dem.dtype)
        ys = slice(max(0, -dy), h - max(0, dy))
        xs = slice(max(0, -dx), w - max(0, dx))
        yd = slice(max(0, dy), h - max(0, -dy))
        xd = slice(max(0, dx), w - max(0, -dx))
        out[yd, xd] = dem[ys, xs]
        running = np.maximum(running, out)
    return (running - dem).astype('float32')

def main():
    os.makedirs(OUT + '/profiles', exist_ok=True)
    os.makedirs(OUT + '/land', exist_ok=True)
    os.makedirs(BACKGROUND_OUT, exist_ok=True)
    t0 = time.time()
    log(f'T_GRID={T_GRID} START={START} END={END}')
    crop_files = sorted(glob.glob(CROP + '/rockies_*.npz'))
    crop_tags = {os.path.basename(p)[len('rockies_'):-len('.npz')].replace('_', ''): p for p in crop_files}
    log(f'crop files={len(crop_files)}')
    exp975 = [tag_of(k) for k in range(975)]
    missing_crop = [t for t in exp975 if t not in crop_tags]
    assert not missing_crop, missing_crop[:10]
    assert not set(crop_tags) - set(exp975), list(set(crop_tags) - set(exp975))[:10]
    prev_truth = np.load(PREV_ROOT + '/data/truth.npy', mmap_mode='r')
    prev_valid = np.load(PREV_ROOT + '/data/truth_valid.npy')
    assert prev_truth.shape[0] == 492 and prev_valid.shape[0] == 492
    truth = np.full((T_GRID, 6, 121, 121), np.nan, np.float32)
    valid = np.zeros(T_GRID, bool)
    bad_mask = 0
    maxdiff = 0.0
    n_from_new = n_from_prev = n_both = 0
    for k in range(T_GRID):
        t = START + k * STEP
        tk = t.strftime('%Y%m%d%H')
        new_t = None
        if tk in crop_tags:
            with np.load(crop_tags[tk]) as z:
                if not z['available_land_mask'].all():
                    bad_mask += 1
                new_t = crop_truth6(z)
        prev_k = int((t - PREV_START).total_seconds() // 21600)
        prev_t = None
        if 0 <= prev_k < 492 and bool(prev_valid[prev_k]):
            prev_t = np.asarray(prev_truth[prev_k], dtype=np.float32)
        if prev_t is not None:
            truth[k] = prev_t
            valid[k] = True
            n_from_prev += 1
            if new_t is not None:
                n_both += 1
                d = float(np.nanmax(np.abs(prev_t - new_t)))
                maxdiff = max(maxdiff, d)
        elif new_t is not None and np.isfinite(new_t).all():
            truth[k] = new_t
            valid[k] = True
            n_from_new += 1
    log(f'truth built: valid={int(valid.sum())}/{T_GRID} from_new={n_from_new} from_prev={n_from_prev} overlap={n_both} maxdiff_new_vs_prev={maxdiff:.4g} crop_mask_not_all8={bad_mask}')
    np.save(OUT + '/truth.npy', truth)
    np.save(OUT + '/truth_valid.npy', valid)
    background_five_year_raw_names = sorted((os.path.basename(p)[len('background_roll_'):-len('.npy')] for p in glob.glob(BACKGROUND_DIR + '/background_roll_2020*.npy')))
    background_five_year_tags = [r.replace('_', '') for r in background_five_year_raw_names if '20200101_18' <= r <= '20200831_18']
    new_tags = [t for t in background_five_year_tags if t in crop_tags]
    prev_splits = json.load(open(PREV_ROOT + '/data/splits.json'))
    prev_tags = sorted((s['tag'] for s in prev_splits['slots']))
    assert len(new_tags) > 250, len(new_tags)
    assert len(prev_tags) == 350, len(prev_tags)
    assert not set(new_tags) & set(prev_tags)
    slots = new_tags + prev_tags
    log(f'slots new={len(new_tags)} prev={len(prev_tags)} total={len(slots)}')
    bad_land = 0
    for tag in new_tags:
        with np.load(crop_tags[tag]) as z:
            pl = z['pl']
            sfc = z['sfc']
        profiles = np.stack([pl[1], pl[5]], axis=0).astype(np.float32)
        land = sfc[LAND_SFC_IDX].astype(np.float32)
        if not np.isfinite(profiles).all():
            raise ValueError(f'non-finite profiles {tag}')
        if not np.isfinite(land).all():
            bad_land += 1
            raise ValueError(f'non-finite land {tag}')
        np.save(f'{OUT}/profiles/profile_{tag}.npy', profiles)
        np.save(f'{OUT}/land/land_{tag}.npy', land)
    for tag in prev_tags:
        for src, dst in [(f'{PREV_ROOT}/data/profiles/profile_{tag}.npy', f'{OUT}/profiles/profile_{tag}.npy'), (f'{PREV_LAND8}/land_{tag}.npy', f'{OUT}/land/land_{tag}.npy')]:
            if not os.path.exists(src):
                raise FileNotFoundError(src)
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(src, dst)
    for tag in new_tags:
        src = f'{BACKGROUND_DIR}/{background_filename(tag)}'
        dst = f'{BACKGROUND_OUT}/{background_filename(tag)}'
        if not os.path.exists(src):
            raise FileNotFoundError(src)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)
    for tag in prev_tags:
        src = f'{PREV_ROOT}/pangu_background/{background_filename(tag)}'
        if not os.path.exists(src):
            src = f'{PREV_ROOT}/pangu_background/background_roll_{tag}.npy'
        dst = f'{BACKGROUND_OUT}/{background_filename(tag)}'
        if not os.path.exists(src):
            raise FileNotFoundError(src)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)
    log('profiles/land/pangu_background written')
    recs = []
    for s in slots:
        k = k_of(s)
        hist = bool(k >= 3 and all((valid[k + d] for d in (-3, -2, -1, 0))))
        leads = [bool(0 <= k + 1 + l < T_GRID and valid[k + 1 + l]) for l in range(12)]
        init_ok = bool(valid[k] and os.path.exists(f'{OUT}/profiles/profile_{s}.npy') and os.path.exists(f'{OUT}/land/land_{s}.npy') and os.path.exists(f'{BACKGROUND_OUT}/{background_filename(s)}'))
        full = init_ok and hist and all(leads)
        why = []
        if not init_ok:
            why.append('init')
        if not hist:
            why.append('history')
        if not all(leads):
            why.append(f'leads={sum(leads)}')
        recs.append({'tag': s, 'k': k, 'date': s[:8], 'hour': int(s[8:10]), 'hist_ok': hist, 'leads_ok': leads, 'n_valid_leads': sum(leads), 'init_ok': init_ok, 'full': full, 'drop': why})
    splits = {}
    for name, lo, hi in [('train', '20200101', '20200630'), ('val', '20200701', '20200831'), ('test', '20200901', '20201231')]:
        sel = [r for r in recs if lo <= r['date'] <= hi]
        splits[name] = [r['tag'] for r in sel if r['full']]
        splits[name + '_all'] = [r['tag'] for r in sel]
        splits[name + '_dropped'] = [r for r in sel if not r['full']]
    for a in ('train', 'val', 'test'):
        for b in ('train', 'val', 'test'):
            if a < b:
                assert not set(splits[a]) & set(splits[b])
    json.dump({'slots': recs, **splits}, open(f'{OUT}/splits.json', 'w'), indent=1)
    log(f"splits train={len(splits['train'])}/{len(splits['train_all'])} val={len(splits['val'])}/{len(splits['val_all'])} test={len(splits['test'])}/{len(splits['test_all'])}")
    tr_k = [k_of(s) for s in splits['train']]
    A = truth[tr_k].astype(np.float64)
    mu = A.mean(axis=(0, 2, 3)).astype(np.float64)
    sd = A.std(axis=(0, 2, 3)).astype(np.float64)
    norm = {'mu': mu.tolist(), 'sd': sd.tolist(), 'fit': 'valid train split init truth', 'fit_slots': len(tr_k), 'fit_range': [splits['train'][0], splits['train'][-1]], 'std_ddof': 0}
    json.dump(norm, open(f'{OUT}/norm.json', 'w'), indent=1)
    log('norm mu=' + str(np.round(mu, 5).tolist()) + ' sd=' + str(np.round(sd, 5).tolist()))
    zs = []
    for k in range(T_GRID):
        t = START + k * STEP
        if dt.date(2020, 1, 1) <= t.date() <= dt.date(2020, 6, 30) and t.hour == 0 and valid[k]:
            zs.append(truth[k, 5].astype(np.float64))
    log(f'static samples={len(zs)}')
    zc = np.mean(np.stack(zs), axis=0).astype(np.float32)
    dem = ((zc - zc.mean()) / (zc.std() + 1e-06)).astype(np.float32)
    gy, gx = np.gradient(dem)
    static = np.stack([dem, gx * 10, gy * 10]).astype(np.float32)
    np.save(f'{OUT}/static.npy', static)
    lut = np.empty((16, 121, 121), np.float32)
    for kk in range(16):
        lut[kk] = np.tanh(directional_barrier(zc, kk * 360.0 / 16, 16) / 800.0)
    np.save(f'{OUT}/directional_barrier.npy', lut)
    log(f'static saved dem mean/std={dem.mean():.3f}/{dem.std():.3f} zc range=({zc.min():.1f},{zc.max():.1f})')
    report = {'region': {'name': 'Rockies', 'shape': [121, 121]}, 'timeline': {'start': START.isoformat(), 'n': T_GRID, 'step_h': 6, 'last': END.isoformat(), 'valid_steps': int(valid.sum())}, 'slots': {'total': len(slots), 'new': len(new_tags), 'prev': len(prev_tags), 'train': len(splits['train']), 'val': len(splits['val']), 'test': len(splits['test']), 'train_all': len(splits['train_all']), 'val_all': len(splits['val_all']), 'test_all': len(splits['test_all'])}, 'norm': norm, 'truth_overlap_maxdiff': maxdiff, 'ts': time.strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_s': round(time.time() - t0, 1)}
    json.dump(report, open(f'{OUT}/data_report.json', 'w'), indent=1)
    log(f'BUILD-DONE report={OUT}/data_report.json elapsed={time.time() - t0:.0f}s')
if __name__ == '__main__':
    main()
