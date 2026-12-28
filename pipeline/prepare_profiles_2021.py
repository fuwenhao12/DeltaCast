"""Extract temperature and humidity profiles for January 2021 slots.
Inputs: ARCO January 2021 fields and slot list.
Outputs: profile NPZ arrays."""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ap = argparse.ArgumentParser(description='Extract temperature and humidity profiles for January 2021 slots.')
ap.add_argument('--slots', default='/data/deltacast/arco_aifs_2021_n320/slots_january_2021.json', help='slot indices to evaluate')
ap.add_argument('--src', default='/data/deltacast/arco_aifs_2021', help='source directory')
ap.add_argument('--out-dir', default='/data/deltacast/southwest_china/independent_seeds/aifs2021/profiles_2021', help='output directory')
ap.add_argument('--tags', nargs='*', default=None, help='explicit slot tags')
ap.add_argument('--limit', type=int, default=0, help='limit number of processed slots')
ap.add_argument('--workers', type=int, default=2, help='worker process count')
ap.add_argument('--overwrite', action='store_true', help='overwrite existing outputs')
ap.add_argument('--verify-850', action='store_true', help='verify 850 hPa variables')
A = ap.parse_args()
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
ROWS = slice(200, 321)
COLS = slice(360, 481)

def log(m):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

def one(tag):
    out = os.path.join(A.out_dir, f'profile_{tag}.npy')
    if not A.overwrite and os.path.isfile(out) and (os.path.getsize(out) == 1522792):
        return ('skip', tag, 0.0)
    t0 = time.time()
    src = os.path.join(A.src, f'aifsinit_{tag}.npz')
    with np.load(src) as z:
        pl = np.asarray(z['pl'])
    if pl.shape != (6, 13, 721, 1440):
        return ('err', tag, f'bad pl shape {pl.shape}')
    t13 = pl[1][:, ROWS, COLS]
    q13 = pl[5][:, ROWS, COLS]
    arr = np.stack([t13, q13]).astype(np.float32)
    if arr.shape != (2, 13, 121, 121) or not np.isfinite(arr).all():
        return ('err', tag, f'bad out shape/finite {arr.shape}')
    if float(arr[0].min()) < 150 or float(arr[0].max()) > 350:
        return ('err', tag, f'T range suspicious {arr[0].min()}..{arr[0].max()}')
    tmp = out + f'.tmp{os.getpid()}.npy'
    np.save(tmp, arr)
    os.replace(tmp, out)
    return ('ok', tag, round(time.time() - t0, 2))

def main():
    os.makedirs(A.out_dir, exist_ok=True)
    if A.tags:
        tags = [t.replace('-', '_') for t in A.tags]
    else:
        slots = json.load(open(A.slots))
        tags = [s['tag'] for s in slots]
    if A.limit:
        tags = tags[:A.limit]
    log(f'tags={len(tags)} src={A.src} out={A.out_dir} workers={A.workers}')
    ok = err = skip = 0
    t0 = time.time()
    if A.workers <= 1:
        results = [one(t) for t in tags]
    else:
        with ProcessPoolExecutor(max_workers=A.workers) as ex:
            results = list(ex.map(one, tags))
    for r in results:
        if r[0] == 'ok':
            ok += 1
        elif r[0] == 'skip':
            skip += 1
        else:
            err += 1
            log(f'ERR {r[1]}: {r[2]}')
    log(f'done ok={ok} skip={skip} err={err} elapsed={time.time() - t0:.1f}s')
    if A.verify_850:
        tag = tags[0]
        arr = np.load(os.path.join(A.out_dir, f'profile_{tag}.npy'))
        meta = json.load(open('/data/deltacast/era5_archive/meta.json'))
        truth = np.load('/data/deltacast/era5_archive/all_data.npy', mmap_mode='r')
        ds, hh = (tag[:8], int(tag[9:11]))
        k = meta['days'].index(ds) * 4 + meta['hours'].index(hh)
        tr = np.asarray(truth[k // 4, :, k % 4], np.float64)
        dt_ = float(np.abs(arr[0, 2] - tr[0]).max())
        dq_ = float(np.abs(arr[1, 2] - tr[3]).max())
        log(f'verify_850 {tag}: maxabs T850={dt_:.6g}K Q850={dq_:.6g} (vs all_data)')
        assert dt_ < 0.01 and dq_ < 1e-05, (dt_, dq_)
        log('VERIFY-850-OK')
if __name__ == '__main__':
    main()
