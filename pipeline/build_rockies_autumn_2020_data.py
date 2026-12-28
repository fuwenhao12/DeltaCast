"""Build the Rocky Mountains autumn 2020 dataset from ERA5 GRIB files.
Inputs: ERA5 GRIB files, AIFS rollouts, profiles, and land data.
Outputs: rockies/data truth, profiles, land, splits, normalization, and barrier lookup."""
import argparse
import collections
import concurrent.futures as cf
import datetime as dt
import glob
import json
import os
import time
import numpy as np
import eccodes as ec
WORK = '/root/deltacast/rockies'
ROLL = '/data/deltacast/aifs_roll'
ERA = '/data/deltacast/era5'
ROWS = slice(140, 261)
COLS = slice(940, 1061)
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
PLVARS = ['z', 't', 'u', 'v', 'q']
TRUTH6 = [('t', 850), ('u', 850), ('v', 850), ('q', 850), ('z', 500), ('z', 1000)]
TRUTH_IDX = {(p, lv): i for i, (p, lv) in enumerate(TRUTH6)}
LVARS = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
LAND_HAVE = {'skt': 0, 'stl1': 1, 'swvl1': 4, 'swvl2': 5}
SFC_PARAMS = ['10u', '10v', '2d', '2t', 'msl', 'skt', 'sp', 'stl1', 'stl2', 'swvl1', 'swvl2', 'tcw']
START = dt.datetime(2020, 9, 1, 0)
T_GRID = 492

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def slot_tkey(s):
    return f'{s[:8]}_{int(s[8:10]) * 100:04d}'

def dt_tkey(t):
    return f'{t:%Y%m%d}_{t.hour * 100:04d}'

def shift_tag(s, hours):
    t = dt.datetime.strptime(s, '%Y%m%d%H') + dt.timedelta(hours=hours)
    return t.strftime('%Y%m%d%H')

def choose_file(files):
    for pat in ('refill', 'train'):
        c = [f for f in files if pat in f]
        if c:
            return sorted(c)[0]
    c = [f for f in files if 'quick_run' not in f]
    return sorted(c)[0] if c else sorted(files)[0]

def crop(a):
    return np.ascontiguousarray(a.reshape(721, 1440)[ROWS, COLS], dtype=np.float32)

def name_of(g, key):
    v = ec.codes_get(g, key)
    if isinstance(v, bytes):
        v = v.decode()
    return v
OUT = '/data/deltacast/rockies/data'

def worker(task):
    kind, base, plan = task
    path = f'{ERA}/{base}'
    idx = {}
    nmsg = ndup = 0
    if kind == 'pl':
        truth = {tk: np.full((6, 121, 121), np.nan, np.float32) for tk in plan}
        profiles = {tk: np.full((2, 13, 121, 121), np.nan, np.float32) for tk, pl in plan.items() if pl['is_init']}
        slot_of = {tk: pl['slot'] for tk, pl in plan.items() if pl['is_init']}
    else:
        land = {tk: np.full((8, 121, 121), np.nan, np.float32) for tk in plan}
        slot_of = {tk: pl['slot'] for tk, pl in plan.items()}
    t0 = time.time()
    with open(path, 'rb') as fh:
        while True:
            g = ec.codes_grib_new_from_file(fh)
            if g is None:
                break
            nmsg += 1
            p = name_of(g, 'shortName')
            lv = int(ec.codes_get(g, 'level'))
            d = int(ec.codes_get(g, 'dataDate'))
            tm = int(ec.codes_get(g, 'dataTime'))
            tk = f'{d:08d}_{tm:04d}'
            if tk not in plan:
                ec.codes_release(g)
                continue
            off = int(round(ec.codes_get(g, 'offset')))
            if kind == 'pl':
                key = f'{p}_{lv}'
                dkt = idx.setdefault(tk, {})
                if key in dkt:
                    ndup += 1
                else:
                    dkt[key] = [base, off]
                is_init = plan[tk]['is_init']
                need_t = (p, lv) in TRUTH_IDX
                need_profiles = is_init and p in ('t', 'q') and (lv in LEVELS)
                if need_t or need_profiles:
                    v = crop(ec.codes_get_values(g))
                    if need_t:
                        truth[tk][TRUTH_IDX[p, lv]] = v
                    if need_profiles:
                        ti = LEVELS.index(lv)
                        profiles[tk][0 if p == 't' else 1, ti] = v
            else:
                dkt = idx.setdefault(tk, {})
                if p in dkt:
                    ndup += 1
                else:
                    dkt[p] = [base, off]
                if p in LAND_HAVE:
                    land[tk][LAND_HAVE[p]] = crop(ec.codes_get_values(g))
            ec.codes_release(g)
    if kind == 'pl':
        ntr = n_profiles_ok = ntr_bad = n_profiles_bad = 0
        for tk, a in truth.items():
            if np.isfinite(a).all():
                np.save(f'{OUT}/truth_parts/truth_{tk}.npy', a)
                ntr += 1
            else:
                ntr_bad += 1
        for tk, a in profiles.items():
            if np.isfinite(a).all():
                np.save(f'{OUT}/profiles/profile_{slot_of[tk]}.npy', a)
                n_profiles_ok += 1
            else:
                n_profiles_bad += 1
        log(f'[{kind}] {base}: msgs={nmsg} times={len(plan)} truth_ok={ntr} bad={ntr_bad} profiles_ok={n_profiles_ok} bad={n_profiles_bad} dup={ndup} ({time.time() - t0:.0f}s)')
    else:
        nland = nland_bad = 0
        for tk, a in land.items():
            if np.isfinite(a[[0, 1, 4, 5]]).all():
                np.save(f'{OUT}/land/land_{slot_of[tk]}.npy', a)
                nland += 1
            else:
                nland_bad += 1
        log(f'[{kind}] {base}: msgs={nmsg} times={len(plan)} land_ok={nland} bad={nland_bad} dup={ndup} ({time.time() - t0:.0f}s)')
    return (kind, base, idx, nmsg, ndup)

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
    global OUT
    ap = argparse.ArgumentParser(description='Build the Rocky Mountains autumn 2020 dataset from ERA5 GRIB files.')
    ap.add_argument('--out', default='/data/deltacast/rockies/data', help='output file path')
    ap.add_argument('--workers', type=int, default=6, help='worker process count')
    ap.add_argument('--max-files', type=int, default=0, help='quick run: limit files per variable')
    ap.add_argument('--limit-times', type=int, default=0, help='limit times per file for quick run')
    args = ap.parse_args()
    OUT = args.out
    for d in ['', '/profiles', '/land', '/truth_parts']:
        os.makedirs(OUT + d, exist_ok=True)
    t_all = time.time()
    slots = sorted((os.path.basename(f)[len('aifs_roll_'):-4] for f in glob.glob(f'{ROLL}/aifs_roll_*.npy')))
    assert len(slots) == 350 and slots[0] == '2020090106' and (slots[-1] == '2020122912'), (len(slots), slots[:2])
    need_tags = set()
    for s in slots:
        for h in range(-18, 73, 6):
            need_tags.add(shift_tag(s, h))
    cc = json.load(open(f'{WORK}/coverage_check.json'))
    pl_full, sfc_full = (cc['pl_full'], cc['sfc_full'])
    need_pl = sorted((tk for tk in {slot_tkey(s) for s in need_tags} if tk in pl_full))
    init_tk = [slot_tkey(s) for s in slots]
    assert all((tk in pl_full for tk in init_tk))
    assert all((tk in sfc_full for tk in init_tk))
    pl_plan = collections.defaultdict(dict)
    for s in slots:
        tk = slot_tkey(s)
        pl_plan[choose_file(pl_full[tk])][tk] = {'is_init': True, 'slot': s}
    init_set = set(init_tk)
    for tk in need_pl:
        if tk not in init_set:
            pl_plan[choose_file(pl_full[tk])][tk] = {'is_init': False, 'slot': None}
    sfc_plan = collections.defaultdict(dict)
    for s in slots:
        tk = slot_tkey(s)
        sfc_plan[choose_file(sfc_full[tk])][tk] = {'is_init': True, 'slot': s}
    tasks = [('pl', f, dict(plan)) for f, plan in sorted(pl_plan.items())] + [('sfc', f, dict(plan)) for f, plan in sorted(sfc_plan.items())]
    if args.max_files:
        pls = [t for t in tasks if t[0] == 'pl'][:args.max_files]
        sfcs = [t for t in tasks if t[0] == 'sfc'][:args.max_files]
        tasks = pls + sfcs
        if args.limit_times:
            newtasks = []
            for kind, f, plan in tasks:
                items = list(plan.items())[:args.limit_times]
                newtasks.append((kind, f, dict(items)))
            tasks = newtasks
    log(f'slots={len(slots)} need_pl_complete={len(need_pl)} chosen_pl_files={len(pl_plan)} sfc_files={len(sfc_plan)} tasks={len(tasks)} workers={args.workers} out={OUT}')
    idx_pl, idx_sfc = ({}, {})
    total_msgs = total_dups = 0
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker, t) for t in tasks]
        for fut in cf.as_completed(futs):
            kind, base, idx, nmsg, ndup = fut.result()
            total_msgs += nmsg
            total_dups += ndup
            tgt = idx_pl if kind == 'pl' else idx_sfc
            for tk, dkt in idx.items():
                for k, v in dkt.items():
                    tgt.setdefault(tk, {}).setdefault(k, v)
    log(f'workers done: msgs={total_msgs} dups={total_dups} idx_pl_times={len(idx_pl)} idx_sfc_times={len(idx_sfc)} ({time.time() - t_all:.0f}s)')
    json.dump({'pl': idx_pl, 'sfc': idx_sfc, 'pl_files': sorted(pl_plan.keys()), 'sfc_files': sorted(sfc_plan.keys())}, open(f'{OUT}/grib_index.json', 'w'))
    log('wrote grib_index.json')
    truth = np.full((T_GRID, 6, 121, 121), np.nan, np.float32)
    valid = np.zeros(T_GRID, bool)
    miss_truth = []
    for tk in need_pl:
        t = dt.datetime.strptime(tk, '%Y%m%d_%H%M')
        k = int((t - START).total_seconds() // 21600)
        p = f'{OUT}/truth_parts/truth_{tk}.npy'
        if 0 <= k < T_GRID and os.path.exists(p):
            truth[k] = np.load(p)
            valid[k] = True
        else:
            miss_truth.append(tk)
    np.save(f'{OUT}/truth.npy', truth)
    np.save(f'{OUT}/truth_valid.npy', valid)
    log(f'truth merged: shape={truth.shape} valid_steps={int(valid.sum())} missing={len(miss_truth)} {miss_truth[:10]}')
    missing_profiles = [s for s in slots if not os.path.exists(f'{OUT}/profiles/profile_{s}.npy')]
    miss_land = [s for s in slots if not os.path.exists(f'{OUT}/land/land_{s}.npy')]
    log(f'profiles files {350 - len(missing_profiles)}/350 missing={len(missing_profiles)}; land files {350 - len(miss_land)}/350 missing={len(miss_land)}')

    def k_of(s):
        t = dt.datetime.strptime(s, '%Y%m%d%H')
        return int((t - START).total_seconds() // 21600)
    recs = []
    for s in slots:
        k = k_of(s)
        hist = bool(all((valid[k + d] for d in (-3, -2, -1, 0))))
        leads = [bool(valid[k + 1 + l]) for l in range(12)]
        init_ok = bool(valid[k] and s not in missing_profiles and (s not in miss_land))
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
    for name, lo, hi in [('train', '20200901', '20201031'), ('val', '20201101', '20201130'), ('test', '20201201', '20201231')]:
        sel = [r for r in recs if lo <= r['date'] <= hi]
        splits[name] = [r['tag'] for r in sel if r['full']]
        splits[name + '_all'] = [r['tag'] for r in sel]
        splits[name + '_dropped'] = [r for r in sel if not r['full']]
    assert len(set(splits['train']) & set(splits['val'])) == 0
    assert len(set(splits['train']) & set(splits['test'])) == 0
    assert len(set(splits['val']) & set(splits['test'])) == 0
    json.dump({'slots': recs, **splits}, open(f'{OUT}/splits.json', 'w'), indent=1)
    log(f"splits: train={len(splits['train'])}/{len(splits['train_all'])} val={len(splits['val'])}/{len(splits['val_all'])} test={len(splits['test'])}/{len(splits['test_all'])}")
    tr_k = [k_of(s) for s in splits['train']]
    A = truth[tr_k].astype(np.float64)
    mu = A.mean(axis=(0, 2, 3)).astype(np.float64)
    sd = A.std(axis=(0, 2, 3)).astype(np.float64)
    norm = {'mu': mu.tolist(), 'sd': sd.tolist(), 'fit': 'valid train split slots init truth only', 'fit_slots': len(tr_k), 'fit_range': [splits['train'][0], splits['train'][-1]], 'std_ddof': 0}
    json.dump(norm, open(f'{OUT}/norm.json', 'w'), indent=1)
    log('norm mu=' + str(np.round(mu, 5).tolist()) + ' sd=' + str(np.round(sd, 5).tolist()))
    zs = []
    for k in range(T_GRID):
        t = START + dt.timedelta(hours=6 * k)
        if dt.date(2020, 9, 1) <= t.date() <= dt.date(2020, 10, 31) and t.hour == 0 and valid[k]:
            zs.append(truth[k, 5].astype(np.float64))
    zc = np.mean(np.stack(zs), axis=0).astype(np.float32)
    dem = ((zc - zc.mean()) / (zc.std() + 1e-06)).astype(np.float32)
    gy, gx = np.gradient(dem)
    static = np.stack([dem, gx * 10, gy * 10]).astype(np.float32)
    np.save(f'{OUT}/static.npy', static)
    lut = np.empty((16, 121, 121), np.float32)
    for kk in range(16):
        lut[kk] = np.tanh(directional_barrier(zc, kk * 360.0 / 16, 16) / 800.0)
    np.save(f'{OUT}/directional_barrier.npy', lut)
    log(f'static saved {static.shape} dem mean/std={dem.mean():.3f}/{dem.std():.3f} zc range=({zc.min():.1f},{zc.max():.1f}) lut range=({lut.min():.3f},{lut.max():.3f})')
    report = {'region': {'name': 'Rockies', 'lat_range': [55.0, 25.0], 'lon_range': [235.0, 265.0], 'rows': [140, 261], 'cols': [940, 1061], 'shape': [121, 121], 'global_grid': [721, 1440], 'note': 'lat desc 90..-90, lon 0..359.75 @0.25deg'}, 'timeline': {'start': '2020-09-01T00', 'n': T_GRID, 'step_h': 6, 'last': '2021-01-01T18', 'valid_steps': int(valid.sum())}, 'slots': {'total': 350, 'range': [slots[0], slots[-1]], 'train': len(splits['train']), 'val': len(splits['val']), 'test': len(splits['test']), 'train_all': 205, 'val_all': 83, 'test_all': 62, 'train_dropped': splits['train_dropped'], 'val_dropped': splits['val_dropped'], 'test_dropped': splits['test_dropped']}, 'norm': norm, 'profiles_files': 350 - len(missing_profiles), 'land_files': 350 - len(miss_land), 'land_available': [v for v in LVARS if v in LAND_HAVE], 'land_missing': [v for v in LVARS if v not in LAND_HAVE], 'ts': time.strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_s': round(time.time() - t_all, 1)}
    json.dump(report, open(f'{OUT}/data_report.json', 'w'), indent=1)
    log('BUILD-DATA-DONE ' + json.dumps({'train': report['slots']['train'], 'val': report['slots']['val'], 'test': report['slots']['test']}))
if __name__ == '__main__':
    main()
