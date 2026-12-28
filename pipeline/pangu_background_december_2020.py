"""Generate Pangu background forecasts for December 2020 evaluation slots.
Inputs: December 2020 slots, Rocky Mountains fields, and the Pangu ONNX model.
Outputs: background rollout arrays for December 2020."""
import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import sys
import time
import numpy as np
import eccodes as ec
DEC = '/data/deltacast/multibackbone/aifs_adaptation/december_2020'
ROCKIES_DATA = '/data/deltacast/rockies/data'
PANGU_BACKGROUND_DIR = '/data/deltacast/pangu_background'
ONNX_6H = '/data/models/pangu/pangu_weather_6.onnx'
ERA = '/data/deltacast/era5'
ROLL = '/data/deltacast/aifs_roll'
ROWS = slice(200, 321)
COLS = slice(360, 481)
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
PL_ORDER = [('z', 'geopotential'), ('q', 'specific_humidity'), ('t', 'temperature'), ('u', 'u_component_of_wind'), ('v', 'v_component_of_wind')]
SFC_ORDER = ['msl', '10u', '10v', '2t']
CROP_CH = [('t', 850), ('u', 850), ('v', 850), ('q', 850), ('z', 500), ('z', 1000)]
CH_NAMES = ['t850', 'u850', 'v850', 'q850', 'z500', 'z1000']
RK = 12
SHAPE = (RK, 6, 121, 121)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
import onnxruntime as ort

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def slot_tkey(s):
    return f'{s[:8]}_{int(s[8:10]) * 100:04d}'

def sha256_of(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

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
        return a

    def close(self):
        for h in self.fh.values():
            h.close()
        self.fh = {}

def load_inputs(reader, index, tag):
    tk = slot_tkey(tag)
    pl = index['pl'][tk]
    sf = index['sfc'][tk]
    upper = np.empty((5, 13, 721, 1440), np.float32)
    for vi, (short, _long) in enumerate(PL_ORDER):
        for li, lv in enumerate(LEVELS):
            k = f'{short}_{lv}'
            if k not in pl:
                raise KeyError(f'missing {tag} {k}')
            upper[vi, li] = reader.read(pl[k])
    surface = np.empty((4, 721, 1440), np.float32)
    for i, p in enumerate(SFC_ORDER):
        if p not in sf:
            raise KeyError(f'missing sfc {tag} {p}')
        surface[i] = reader.read(sf[p])
    if not (np.isfinite(upper).all() and np.isfinite(surface).all()):
        raise RuntimeError(f'non-finite input {tag}')
    return (upper, surface)

def cropped6(upper):
    vi = {s: i for i, (s, _) in enumerate(PL_ORDER)}
    li = {lv: i for i, lv in enumerate(LEVELS)}
    return np.stack([upper[vi[v], li[lv], ROWS, COLS] for v, lv in CROP_CH]).astype(np.float32)

def make_sess(use_cpu=False):
    if use_cpu:
        prov = ['CPUExecutionProvider']
    else:
        prov = [('CUDAExecutionProvider', {'gpu_mem_limit': int(34 * 1024 ** 3), 'arena_extend_strategy': 'kSameAsRequested'}), 'CPUExecutionProvider']
    sess = ort.InferenceSession(ONNX_6H, providers=prov)
    got = sess.get_providers()
    log(f'ORT providers requested={(prov[0] if isinstance(prov[0], str) else prov[0][0])} got={got}')
    if not use_cpu and 'CUDAExecutionProvider' not in got:
        raise RuntimeError(f'CUDA provider not active: {got}')
    return sess

def run_12(sess, upper, surface):
    inp, inps = (upper, surface)
    frames = []
    for _ in range(RK):
        inp, inps = sess.run(None, {'input': inp, 'input_surface': inps})
        frames.append(cropped6(inp))
    arr = np.stack(frames).astype(np.float32)
    if arr.shape != SHAPE:
        raise RuntimeError(f'unexpected output shape {arr.shape}')
    if not np.isfinite(arr).all():
        raise RuntimeError('non-finite pangu output')
    if not (180 < float(arr[:, 0].mean()) < 340 and 40000 < float(arr[:, 4].mean()) < 62000):
        raise RuntimeError(f'implausible pangu output scale t850={arr[:, 0].mean():.2f} z500={arr[:, 4].mean():.1f}')
    return arr

def valid_background_file(path):
    try:
        if not os.path.exists(path):
            return False
        a = np.load(path, mmap_mode='r')
        if tuple(a.shape) != SHAPE:
            return False
        return bool(np.isfinite(a).all())
    except Exception:
        return False

def load_december_2020_slots():
    dc = f'{DEC}/data_check.json'
    if os.path.exists(dc):
        d = json.load(open(dc))
        slots = d.get('slots', {}).get('test', [])
        if slots:
            return (list(slots), dc)
    sp = json.load(open(f'{ROCKIES_DATA}/splits.json'))
    return (list(sp['test']), f'{ROCKIES_DATA}/splits.json')

def existing_check_ok(check_path, slot, ref_path):
    try:
        d = json.load(open(check_path))
        if not d.get('pass', False) or d.get('slot') != slot:
            return None
        if d.get('ref_file') != ref_path:
            return None
        if d.get('ref_size') is not None and int(d['ref_size']) != os.path.getsize(ref_path):
            return None
        if d.get('threshold_t850_rmse') is not None and float(d.get('t850_rmse', 1000000000.0)) >= float(d['threshold_t850_rmse']):
            return None
        return d
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser(description='Generate Pangu background forecasts for December 2020 evaluation slots.')
    ap.add_argument('--out', default=f'{DEC}/pangu_background', help='output file path')
    ap.add_argument('--check', default=f'{DEC}/pangu_check.json', help='run consistency check only')
    ap.add_argument('--cpu', action='store_true', help='run on CPU')
    args = ap.parse_args()
    outdir = args.out
    os.makedirs(outdir, exist_ok=True)
    t_all = time.time()
    slots, slot_src = load_december_2020_slots()
    log(f"pangu_background_december_2020 start slots={len(slots)} from={slot_src} out={outdir} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} cpu={args.cpu}")
    assert len(slots) > 0, 'no december_2020 slots'
    missing_prep = [t for t in slots if not os.path.exists(f'{DEC}/profiles/profile_{t}.npy') or not os.path.exists(f'{DEC}/land/land_{t}.npy')]
    if missing_prep:
        raise RuntimeError(f'december_2020 prepare artifacts missing for {len(missing_prep)} slots: {missing_prep[:5]}; run prepare_december_2020_data.py first')

    def fn_of(tag):
        return f'background_roll_{tag[:8]}_{tag[8:10]}.npy'
    reused, pending = ([], [])
    for tag in slots:
        src = f'{PANGU_BACKGROUND_DIR}/{fn_of(tag)}'
        dst = f'{outdir}/{fn_of(tag)}'
        if valid_background_file(src):
            if os.path.islink(dst):
                if os.path.realpath(dst) != os.path.realpath(src):
                    os.remove(dst)
                    os.symlink(src, dst)
            elif os.path.lexists(dst):
                os.remove(dst)
                os.symlink(src, dst)
            else:
                os.symlink(src, dst)
            reused.append(tag)
        else:
            pending.append(tag)
    log(f'scan: reuse_existing={len(reused)} need_inference={len(pending)} missing_tags={pending}')
    assert len(reused) + len(pending) == len(slots)
    val_slot = None
    for tag in slots:
        if valid_background_file(f'{PANGU_BACKGROUND_DIR}/{fn_of(tag)}'):
            val_slot = tag
            break
    ref_path = f'{PANGU_BACKGROUND_DIR}/{fn_of(val_slot)}' if val_slot else None
    check = existing_check_ok(args.check, val_slot, ref_path) if val_slot else None
    need_verify = bool(val_slot and check is None)
    if check is not None:
        log(f"existing pangu_check.json valid for slot={val_slot} t850_rmse={check.get('t850_rmse')}; skip fresh verify")
    elif val_slot is None:
        log('WARNING: no existing 2020-12 pangu_background slot found; validation skipped')
    else:
        log(f'will verify fresh 12-step inference vs existing slot={val_slot}')
    if pending or need_verify:
        GI = json.load(open(f'{ROCKIES_DATA}/grib_index.json'))
        sess = make_sess(args.cpu)
        reader = GribReader(GI)
        try:
            if need_verify:
                log(f'VALIDATION start slot={val_slot} ref={ref_path}')
                t0 = time.time()
                upper, surface = load_inputs(reader, GI, val_slot)
                arr = run_12(sess, upper, surface)
                ref = np.load(ref_path).astype(np.float32)
                diff = arr - ref
                per_ch_rmse = [float(np.sqrt(np.mean(diff[:, c] ** 2))) for c in range(6)]
                max_abs = float(np.abs(diff).max())
                overall_rmse = float(np.sqrt(np.mean(diff ** 2)))
                t850_rmse = per_ch_rmse[0]
                check = {'slot': val_slot, 'ref_file': ref_path, 'ref_size': int(os.path.getsize(ref_path)), 'ref_sha256': sha256_of(ref_path), 'shape': list(arr.shape), 'finite': bool(np.isfinite(arr).all()), 'max_abs_diff': max_abs, 'rmse_per_channel': {n: per_ch_rmse[i] for i, n in enumerate(CH_NAMES)}, 'rmse_per_channel_list': per_ch_rmse, 't850_rmse': t850_rmse, 'z500_rmse': per_ch_rmse[4], 'overall_rmse': overall_rmse, 'threshold_t850_rmse': 0.5, 'pass': bool(t850_rmse < 0.5), 'providers': list(sess.get_providers()), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_s': round(time.time() - t0, 2)}
                os.makedirs(os.path.dirname(os.path.abspath(args.check)), exist_ok=True)
                tmp = args.check + '.tmp'
                json.dump(check, open(tmp, 'w'), indent=1)
                os.replace(tmp, args.check)
                log('PANGU-CHECK ' + json.dumps({k: check[k] for k in ('slot', 'max_abs_diff', 't850_rmse', 'z500_rmse', 'overall_rmse', 'pass')}))
                if not check['pass']:
                    raise RuntimeError(f'pangu validation failed: t850_rmse={t850_rmse:.4f} >= 0.5')
            if pending:
                ex = cf.ThreadPoolExecutor(max_workers=1)
                fut = ex.submit(load_inputs, reader, GI, pending[0])
                n_read = n_inf = 0.0
                for i, tag in enumerate(pending):
                    ts = time.time()
                    upper, surface = fut.result()
                    if i + 1 < len(pending):
                        fut = ex.submit(load_inputs, reader, GI, pending[i + 1])
                    t_read = time.time() - ts
                    ti = time.time()
                    arr = run_12(sess, upper, surface)
                    t_inf = time.time() - ti
                    dst = f'{outdir}/{fn_of(tag)}'
                    tmp = dst + '.tmp.npy'
                    np.save(tmp, arr)
                    os.replace(tmp, dst)
                    n_read += t_read
                    n_inf += t_inf
                    el = time.time() - t_all
                    log(f'[{i + 1}/{len(pending)}] {tag} done read={t_read:.1f}s inf={t_inf:.1f}s shape={arr.shape} t850_mean={float(arr[:, 0].mean()):.1f} z500_mean={float(arr[:, 4].mean()):.0f} avg_read={n_read / (i + 1):.1f}s avg_inf={n_inf / (i + 1):.1f}s elapsed={el:.0f}s')
                ex.shutdown()
        finally:
            reader.close()
    else:
        log('nothing to infer and validation already recorded')
    missing_final = []
    for tag in slots:
        dst = f'{outdir}/{fn_of(tag)}'
        if not valid_background_file(dst):
            missing_final.append(tag)
    if missing_final:
        raise RuntimeError(f'final pangu_background missing/invalid for {len(missing_final)} slots: {missing_final[:5]}')
    if check is None:
        check = {'slot': None, 'pass': False, 'note': 'no existing pangu_background slot found'}
    check['suite_summary'] = {'n_slots': len(slots), 'reused_existing': len(reused), 'generated': len(pending), 'reused_slots': reused, 'generated_slots': pending, 'all_present_finite': True, 'outdir': outdir, 'updated': time.strftime('%Y-%m-%d %H:%M:%S'), 'total_elapsed_s': round(time.time() - t_all, 1)}
    os.makedirs(os.path.dirname(os.path.abspath(args.check)), exist_ok=True)
    tmp = args.check + '.tmp'
    json.dump(check, open(tmp, 'w'), indent=1)
    os.replace(tmp, args.check)
    log(f"PANGU-BG-DONE n={len(slots)} reused={len(reused)} generated={len(pending)} total={time.time() - t_all:.0f}s check_pass={check.get('pass')}")
    log('PANGU-DECEMBER_2020-BG-DONE')
if __name__ == '__main__':
    main()
