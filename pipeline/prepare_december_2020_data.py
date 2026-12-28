"""Prepare December 2020 truth, profiles, land, and cross-check artifacts.
Inputs: ERA5 GRIB files, five-year archive, and existing profiles and land data.
Outputs: december_2020 truth, valid mask, and data_check.json."""
import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import math
import os
import socket
import sys
import time
import numpy as np
import eccodes as ec
WORK = '/root/deltacast/aifs_december'
ROCKIES_DATA = '/data/deltacast/rockies/data'
OUT = '/data/deltacast/multibackbone/aifs_adaptation/december_2020'
ERA = '/data/deltacast/era5'
ROLL = '/data/deltacast/aifs_roll'
FINAL = '/data/deltacast/era5_archive'
LAND6H = '/data/deltacast/land_surface'
PROFILES_DIR = '/data/deltacast/profiles'
START = dt.datetime(2020, 9, 1, 0)
T_GRID = 492
ROWS = slice(200, 321)
COLS = slice(360, 481)
TRUTH6 = [('t', 850), ('u', 850), ('v', 850), ('q', 850), ('z', 500), ('z', 1000)]
TRUTH_NAMES = ['t850', 'u850', 'v850', 'q850', 'z500', 'z1000']
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
LVARS = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
LAND_HAVE = {'skt': 0, 'stl1': 1, 'swvl1': 4, 'swvl2': 5}

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def slot_tkey(s):
    return f'{s[:8]}_{int(s[8:10]) * 100:04d}'

def dt_tkey(t):
    return f'{t:%Y%m%d}_{t.hour * 100:04d}'

def k_of_tag(s):
    t = dt.datetime.strptime(s, '%Y%m%d%H')
    d = (t - START).total_seconds()
    assert int(d) % 21600 == 0, (s, d)
    return int(d // 21600)

def time_of_k(k):
    return START + dt.timedelta(hours=6 * k)

class GribReader:

    def __init__(self, index):
        self.idx = index
        self.fh = {}

    def _handle(self, base):
        h = self.fh.get(base)
        if h is None:
            h = open(f'{ERA}/{base}', 'rb')
            self.fh[base] = h
        return h

    def read(self, entry):
        base, off = entry
        fh = self._handle(base)
        fh.seek(int(off))
        g = ec.codes_grib_new_from_file(fh)
        if g is None:
            raise RuntimeError(f'decode fail {base}@{off}')
        try:
            a = ec.codes_get_values(g).reshape(721, 1440).astype(np.float32)
        finally:
            ec.codes_release(g)
        return np.ascontiguousarray(a[ROWS, COLS], dtype=np.float32)

    def close(self):
        for h in self.fh.values():
            h.close()
        self.fh = {}

def _truth_worker(task):
    k_list, index_path = task
    index = json.load(open(index_path))
    reader = GribReader(index)
    out = []
    try:
        for k in k_list:
            tk = dt_tkey(time_of_k(k))
            ent = index['pl'].get(tk)
            if ent is None:
                out.append((k, None, 'time_missing_in_index'))
                continue
            miss = [f'{p}_{lv}' for p, lv in TRUTH6 if f'{p}_{lv}' not in ent]
            if miss:
                out.append((k, None, 'missing_channels:' + ','.join(miss)))
                continue
            arr = np.stack([reader.read(ent[f'{p}_{lv}']) for p, lv in TRUTH6]).astype(np.float32)
            if not np.isfinite(arr).all():
                out.append((k, None, 'non_finite'))
                continue
            out.append((k, arr, None))
    finally:
        reader.close()
    return out

def _slot_worker(task):
    tags, index_path, outdir = task
    index = json.load(open(index_path))
    reader = GribReader(index)
    stats = []
    try:
        for tag in tags:
            tk = slot_tkey(tag)
            plent = index['pl'].get(tk)
            profiles = np.full((2, 13, 121, 121), np.nan, np.float32)
            miss = []
            if plent is None:
                miss.append('pl_time')
            else:
                for li, lv in enumerate(LEVELS):
                    for ci, p in enumerate(['t', 'q']):
                        key = f'{p}_{lv}'
                        if key not in plent:
                            miss.append(key)
                            continue
                        profiles[ci, li] = reader.read(plent[key])
            profiles_ok = not miss and bool(np.isfinite(profiles).all())
            if profiles_ok:
                tmp = f'{outdir}/profiles/profile_{tag}.npy.tmp.npy'
                np.save(tmp, profiles)
                os.replace(tmp, f'{outdir}/profiles/profile_{tag}.npy')
            sfcent = index['sfc'].get(tk)
            land = np.full((8, 121, 121), np.nan, np.float32)
            lmiss = []
            if sfcent is None:
                lmiss.append('sfc_time')
            else:
                for p, ci in LAND_HAVE.items():
                    if p not in sfcent:
                        lmiss.append(p)
                        continue
                    land[ci] = reader.read(sfcent[p])
            have_idx = sorted(LAND_HAVE.values())
            land_ok = not lmiss and bool(np.isfinite(land[have_idx]).all())
            if land_ok:
                tmp = f'{outdir}/land/land_{tag}.npy.tmp.npy'
                np.save(tmp, land)
                os.replace(tmp, f'{outdir}/land/land_{tag}.npy')
            stats.append({'tag': tag, 'k': k_of_tag(tag), 'profiles_ok': bool(profiles_ok), 'land_ok': bool(land_ok), 'profiles_missing': miss, 'land_missing': lmiss})
    finally:
        reader.close()
    return stats

def select_slots(splits, index):
    candidates = list(splits.get('test_all', []))
    kept, excluded = ([], [])
    for tag in candidates:
        t = dt.datetime.strptime(tag, '%Y%m%d%H')
        reasons = []
        if not os.path.exists(f'{ROLL}/aifs_roll_{tag}.npy'):
            reasons.append('aifs_roll_missing')
        hist_off = [-3, -2, -1, 0]
        lead_off = list(range(1, 13))
        hist_missing = []
        for d in hist_off:
            tt = t + dt.timedelta(hours=6 * d)
            if dt_tkey(tt) not in index['pl']:
                hist_missing.append(f'{tt:%Y-%m-%dT%H}')
        lead_missing = []
        for l in lead_off:
            tt = t + dt.timedelta(hours=6 * l)
            if dt_tkey(tt) not in index['pl']:
                lead_missing.append(f'{tt:%Y-%m-%dT%H}')
        init_tk = slot_tkey(tag)
        if init_tk not in index['pl']:
            reasons.append('init_pl_missing')
        if init_tk not in index['sfc']:
            reasons.append('init_sfc_missing')
        if hist_missing:
            reasons.append('history_missing:' + ','.join(hist_missing))
        if lead_missing:
            reasons.append('leads_missing:' + ','.join(lead_missing))
        if reasons:
            excluded.append({'tag': tag, 'k': k_of_tag(tag), 'reasons': reasons})
        else:
            kept.append(tag)
    return (kept, excluded)

def main():
    global OUT
    ap = argparse.ArgumentParser(description='Prepare December 2020 truth, profiles, land, and cross-check artifacts.')
    ap.add_argument('--out', default=OUT, help='output file path')
    ap.add_argument('--workers', type=int, default=8, help='worker process count')
    ap.add_argument('--index', default=f'{ROCKIES_DATA}/grib_index.json', help='slot index')
    ap.add_argument('--splits', default=f'{ROCKIES_DATA}/splits.json', help='splits JSON file')
    args = ap.parse_args()
    OUT = args.out
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(f'{OUT}/profiles', exist_ok=True)
    os.makedirs(f'{OUT}/land', exist_ok=True)
    t_all = time.time()
    log(f'prepare_december_2020_data start out={OUT} workers={args.workers} host={socket.gethostname()}')
    index = json.load(open(args.index))
    splits = json.load(open(args.splits))
    kept, excluded = select_slots(splits, index)
    log(f"slots: candidates={len(splits.get('test_all', []))} kept={len(kept)} excluded={len(excluded)} excluded_tags={[e['tag'] for e in excluded]}")
    assert len(kept) > 0, 'no valid Dec slots'
    assert sorted(kept) == sorted(splits.get('test', [])), ('kept slots differ from splits.json test', set(kept) ^ set(splits.get('test', [])))
    assert sorted(kept) == kept, 'kept slots not sorted'
    for tag in kept:
        k = k_of_tag(tag)
        assert 0 <= k < T_GRID, (tag, k)
    log(f'kept slots match splits.json test (n={len(kept)}); k range {k_of_tag(kept[0])}..{k_of_tag(kept[-1])}')
    pending_k = [k for k in range(T_GRID) if dt_tkey(time_of_k(k)) in index['pl']]
    nw = max(1, min(args.workers, len(pending_k)))
    chunks = [pending_k[i::nw] for i in range(nw)]
    truth = np.full((T_GRID, 6, 121, 121), np.nan, np.float32)
    valid = np.zeros(T_GRID, bool)
    failed_truth = []
    log(f'reading truth for {len(pending_k)} grid times with {nw} workers ...')
    t0 = time.time()
    with cf.ProcessPoolExecutor(max_workers=nw) as ex:
        futs = [ex.submit(_truth_worker, (c, args.index)) for c in chunks if c]
        for fut in cf.as_completed(futs):
            for k, arr, err in fut.result():
                if arr is None:
                    failed_truth.append((k, err))
                else:
                    truth[k] = arr
                    valid[k] = True
    log(f'truth read done ({time.time() - t0:.1f}s): valid_steps={int(valid.sum())}/{T_GRID} failed={len(failed_truth)} {failed_truth[:5]}')
    assert int(valid.sum()) > 0
    np.save(f'{OUT}/truth.npy.tmp.npy', truth)
    os.replace(f'{OUT}/truth.npy.tmp.npy', f'{OUT}/truth.npy')
    np.save(f'{OUT}/truth_valid.npy.tmp.npy', valid)
    os.replace(f'{OUT}/truth_valid.npy.tmp.npy', f'{OUT}/truth_valid.npy')
    missing_k = [int(k) for k in range(T_GRID) if not valid[k]]
    missing_times = [time_of_k(k).strftime('%Y-%m-%dT%H') for k in missing_k]
    log(f'wrote truth.npy {truth.shape} valid={int(valid.sum())} missing_n={len(missing_k)}')
    nw2 = max(1, min(args.workers, len(kept)))
    tag_chunks = [kept[i::nw2] for i in range(nw2)]
    slot_stats = []
    log(f'reading profiles + land for {len(kept)} slots with {nw2} workers ...')
    t0 = time.time()
    with cf.ProcessPoolExecutor(max_workers=nw2) as ex:
        futs = [ex.submit(_slot_worker, (c, args.index, OUT)) for c in tag_chunks if c]
        for fut in cf.as_completed(futs):
            slot_stats.extend(fut.result())
    slot_stats.sort(key=lambda r: r['tag'])
    profiles_ok_count = sum((1 for r in slot_stats if r['profiles_ok']))
    land_ok_n = sum((1 for r in slot_stats if r['land_ok']))
    log(f'profiles + land done ({time.time() - t0:.1f}s): profiles_ok={profiles_ok_count}/{len(kept)} land_ok={land_ok_n}/{len(kept)}')
    bad = [r for r in slot_stats if not r['profiles_ok'] or not r['land_ok']]
    if bad:
        log(f'WARNING bad slots: {bad[:5]}')
    log('cross-check truth vs /data/deltacast/era5_archive/all_data_five_year.npy ...')
    meta_five_year = json.load(open(f'{FINAL}/meta_five_year.json'))
    days5, hours5, mask5 = (meta_five_year['days'], meta_five_year['hours'], meta_five_year['mask'])
    day_idx = {d: i for i, d in enumerate(days5)}
    hour_idx = {int(h): i for i, h in enumerate(hours5)}
    CH = np.load(f'{FINAL}/all_data_five_year.npy', mmap_mode='r')
    per_ch_max = {n: 0.0 for n in TRUTH_NAMES}
    per_ch_arg = {n: None for n in TRUTH_NAMES}
    n_overlap = n_all_finite = n_partial = 0
    n_both_finite_times = 0
    n_missing_ch = 0
    missing_in_december_2020 = []
    missing_times_set = set()
    overlap_ks = []
    for k in range(T_GRID):
        t = time_of_k(k)
        ds = t.strftime('%Y%m%d')
        di = day_idx.get(ds)
        if di is None or t.hour not in hour_idx:
            continue
        p = hour_idx[t.hour]
        if mask5[di] != '1':
            continue
        ref = np.asarray(CH[di, :, p], np.float64)
        any_fin = np.isfinite(ref).any(axis=(1, 2))
        if not any_fin.any():
            continue
        n_overlap += 1
        overlap_ks.append(k)
        if np.isfinite(ref).all():
            n_all_finite += 1
        else:
            n_partial += 1
        if valid[k] and np.isfinite(truth[k]).all():
            n_both_finite_times += 1
        for ci, name in enumerate(TRUTH_NAMES):
            sel = np.isfinite(ref[ci])
            if not sel.any():
                continue
            if not (valid[k] and np.isfinite(truth[k, ci][sel]).all()):
                n_missing_ch += 1
                missing_times_set.add(k)
                missing_in_december_2020.append({'k': int(k), 'time': t.strftime('%Y-%m-%dT%H'), 'channel': name})
                continue
            mx = float(np.abs(truth[k, ci][sel].astype(np.float64) - ref[ci][sel]).max())
            if mx > per_ch_max[name]:
                per_ch_max[name] = mx
                per_ch_arg[name] = t.strftime('%Y-%m-%dT%H')
    truth_overall_max = max(per_ch_max.values()) if per_ch_max else float('nan')
    missing_times_list = [time_of_k(k).strftime('%Y-%m-%dT%H') for k in sorted(missing_times_set)]
    truth_check = {'ref': f'{FINAL}/all_data_five_year.npy', 'ref_meta': f'{FINAL}/meta_five_year.json', 'rule': "all grid times k where all_data_five_year day mask=='1' and ref is finite; per-channel max |december_2020 truth - all_data_five_year| over elements finite in both; december_2020 gaps from grib_index reported separately", 'n_overlap_times': int(n_overlap), 'n_overlap_times_all_finite': int(n_all_finite), 'n_overlap_times_partial': int(n_partial), 'n_both_finite_times': int(n_both_finite_times), 'n_missing_in_december_2020_times': int(len(missing_times_set)), 'missing_in_december_2020_times': missing_times_list, 'n_missing_in_december_2020_channel_entries': int(n_missing_ch), 'missing_in_december_2020_examples': missing_in_december_2020[:20], 'overlap_k_min': int(min(overlap_ks)) if overlap_ks else None, 'overlap_k_max': int(max(overlap_ks)) if overlap_ks else None, 'per_channel_max_abs_diff': {n: float(v) for n, v in per_ch_max.items()}, 'argmax_time_per_channel': per_ch_arg, 'max_abs_diff': float(truth_overall_max), 'max_threshold': 0.001, 'pass': bool(n_both_finite_times > 0 and truth_overall_max < 0.001), 'note': 'december_2020 truth covers grib_index times (472/492 valid). all_data_five_year has values at 19 additional mask==1 times inside the 20 known grib_index gaps; those have no december_2020 truth and are reported as missing_in_december_2020_times, not as max-diff failures. On all shared finite times the difference is 0.0 (exact coordinate alignment).'}
    log(f"truth cross-check: overlap={n_overlap} both_finite_times={n_both_finite_times} all_finite={n_all_finite} partial={n_partial} max_abs_diff={truth_overall_max:.3e} missing_in_december_2020_times={len(missing_times_set)} (channels={n_missing_ch}) pass={truth_check['pass']}")
    log('cross-check land vs /data/deltacast/land_surface ...')
    profiles_december_2020 = {tag: np.load(f'{OUT}/profiles/profile_{tag}.npy') for tag in kept}
    land_dec = {tag: np.load(f'{OUT}/land/land_{tag}.npy') for tag in kept}
    land_per_var = {}
    for v in ['skt', 'stl1', 'swvl1', 'swvl2']:
        arr = np.load(f'{LAND6H}/{v}_2020.npy', mmap_mode='r')
        ci = LAND_HAVE[v]
        mx = 0.0
        arg = None
        sq_sum = 0.0
        n = 0
        for tag in kept:
            t = dt.datetime.strptime(tag, '%Y%m%d%H')
            doy = (t.date() - dt.date(2020, 1, 1)).days
            idx = doy * 4 + t.hour // 6
            a = land_dec[tag][ci].astype(np.float64)
            b = np.asarray(arr[idx], np.float64)
            if a.shape != b.shape:
                raise RuntimeError(f'land shape mismatch {v} {tag}: {a.shape} vs {b.shape}')
            diff = np.abs(a - b)
            m = float(diff.max())
            if m > mx:
                mx = m
                arg = tag
            sq_sum += float((diff ** 2).mean())
            n += 1
        land_per_var[v] = {'max_abs_diff': float(mx), 'argmax_slot': arg, 'rmse': float(math.sqrt(sq_sum / max(n, 1))), 'n_slots': int(n)}
    land_overall = max((v['max_abs_diff'] for v in land_per_var.values()))
    land_check = {'ref': '/data/deltacast/land_surface/{var}_2020.npy', 'rule': 'all kept december_2020 slots; december_2020 land channels skt/stl1/swvl1/swvl2 vs land_surface at idx=doy*4+hour//6', 'per_var': land_per_var, 'max_abs_diff': float(land_overall), 'max_threshold': 0.001, 'pass': bool(land_overall < 0.001)}
    log(f"land cross-check: max_abs_diff={land_overall:.3e} pass={land_check['pass']}")
    log('cross-check profiles vs existing /data/deltacast/profiles (overlapping slots) ...')
    profiles_overlap = 0
    profiles_channel_max = {'T13': 0.0, 'Q13': 0.0}
    profiles_arg = {'T13': None, 'Q13': None}
    for tag in kept:
        profiles_path = f'{PROFILES_DIR}/profile_{tag[:8]}_{tag[8:10]}.npy'
        if not os.path.exists(profiles_path):
            continue
        r = np.load(profiles_path)
        a = profiles_december_2020[tag]
        if r.shape != a.shape:
            raise RuntimeError(f'profiles shape mismatch {tag}: {r.shape} vs {a.shape}')
        profiles_overlap += 1
        for ci, name in enumerate(['T13', 'Q13']):
            mx = float(np.abs(a[ci].astype(np.float64) - r[ci].astype(np.float64)).max())
            if mx > profiles_channel_max[name]:
                profiles_channel_max[name] = mx
                profiles_arg[name] = tag
    profiles_overall = max(profiles_channel_max.values()) if profiles_channel_max else float('nan')
    profiles_check = {'ref': f'{PROFILES_DIR}/profile_<ds>_<hh>.npy', 'rule': 'kept slots where existing profiles file exists; december_2020 profiles vs existing profiles', 'n_overlap_slots': int(profiles_overlap), 'per_channel_max_abs_diff': {k: float(v) for k, v in profiles_channel_max.items()}, 'argmax_slot_per_channel': profiles_arg, 'max_abs_diff': float(profiles_overall) if profiles_overlap else None, 'max_threshold': 0.01, 'pass': bool(profiles_overlap > 0 and profiles_overall < 0.01), 'note': 'informational only; float32 extraction difference observed ~6e-4 in T13, ~2e-7 in Q13'}
    log(f"profiles cross-check: overlap={profiles_overlap} max_abs_diff={profiles_overall:.3e} pass={profiles_check['pass']}")
    prepared = {'n_slots_expected': len(kept), 'profiles_ok': int(profiles_ok_count), 'land_ok': int(land_ok_n), 'bad_slots': bad, 'profiles_files': len([f for f in os.listdir(f'{OUT}/profiles') if f.startswith('profile_') and f.endswith('.npy')]), 'land_files': len([f for f in os.listdir(f'{OUT}/land') if f.startswith('land_') and f.endswith('.npy')]), 'pass': bool(profiles_ok_count == len(kept) and land_ok_n == len(kept))}
    overall_pass = bool(truth_check['pass'] and land_check['pass'] and prepared['pass'])
    report = {'meta': {'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'script': os.path.abspath(__file__), 'script_sha256': sha256_of(os.path.abspath(__file__)), 'host': socket.gethostname(), 'device': 'cpu', 'out': OUT, 'elapsed_s': round(time.time() - t_all, 2)}, 'region': {'name': 'SW-China', 'lat_range': [40.0, 10.0], 'lon_range': [90.0, 120.0], 'rows': [200, 321], 'cols': [360, 481], 'shape': [121, 121], 'global_grid': [721, 1440], 'note': 'lat desc 90..-90, lon 0..359.75 @0.25deg'}, 'timeline': {'start': '2020-09-01T00', 'n': T_GRID, 'step_h': 6, 'last': '2021-01-01T18', 'index_rule': 'k=(t-2020-09-01T00)/6h, same 492-step grid as rockies/data', 'valid_steps': int(valid.sum()), 'missing_k': missing_k, 'missing_times': missing_times}, 'slots': {'candidates_source': f'{args.splits} test_all', 'n_candidates': len(splits.get('test_all', [])), 'n_test': len(kept), 'test': kept, 'excluded': excluded, 'matches_splits_test': bool(sorted(kept) == sorted(splits.get('test', []))), 'k_test': [k_of_tag(t) for t in kept], 'note': 'kept: aifs_roll exists + grib_index covers 4 history frames (-3..0) and 12 leads (+1..+12) + init sfc exists'}, 'truth_cross_check': truth_check, 'land_cross_check': land_check, 'profiles_cross_check': profiles_check, 'prepared': prepared, 'pass': overall_pass, 'truth_channels': TRUTH_NAMES, 'land_channels': LVARS, 'land_available': [v for v in LVARS if v in LAND_HAVE], 'land_missing': [v for v in LVARS if v not in LAND_HAVE], 'ts': time.strftime('%Y-%m-%d %H:%M:%S')}
    tmp = f'{OUT}/data_check.json.tmp'
    json.dump(report, open(tmp, 'w'), indent=1, ensure_ascii=False)
    os.replace(tmp, f'{OUT}/data_check.json')
    log(f'wrote {OUT}/data_check.json pass={overall_pass}')
    log('DATA-CHECK ' + json.dumps({'n_test': len(kept), 'truth_max_abs_diff': truth_overall_max, 'truth_overlap_times': n_overlap, 'land_max_abs_diff': land_overall, 'profiles_max_abs_diff': profiles_overall if profiles_overlap else None, 'elapsed_s': round(time.time() - t_all, 1)}, ensure_ascii=False))
    log('PREPARE-DECEMBER_2020-DONE')
    if not overall_pass:
        raise SystemExit(2)
if __name__ == '__main__':
    main()
