"""Download global initial fields for Rocky Mountains 2020 slots.
Inputs: Rocky Mountains split slot list.
Outputs: init NPZ files per slot for background generation."""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import datetime as dt
import json
import multiprocessing as mp
import shutil
import sys
import time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import download_rockies_2020 as pr
OUT_DIR = '/data/deltacast/rockies_init_2020'
TMP_ROOT = '/root/deltacast/rockies_2020/_curl_global'
SPLITS = '/data/deltacast/rockies_2020/data/splits.json'
MIN_FREE_GB = 20.0
NLAT, NLON = (721, 1440)

def log(m):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

def free_gb():
    return shutil.disk_usage('/data/deltacast').free / 1024.0 ** 3

def tags():
    sp = json.load(open(SPLITS))
    ts = sorted({r['tag'] for r in sp['slots'] if r['date'] <= '20200831'})
    assert len(ts) == 312, len(ts)
    return ts

def worker(tag):
    out = os.path.join(OUT_DIR, f'init_{tag}.npz')
    if os.path.exists(out) and os.path.getsize(out) > 100000:
        try:
            with np.load(out) as z:
                if z['pl'].shape == (6, 13, NLAT, NLON) and z['sfc'].shape == (12, NLAT, NLON):
                    return ('skip', tag, 0.0)
        except Exception:
            pass
    t0 = time.time()
    ts = dt.datetime.strptime(tag, '%Y%m%d%H')
    hidx6 = pr.hidx6_of(ts)
    hidx1 = pr.hidx1_of(ts)
    tdir = os.path.join(TMP_ROOT, f'w{os.getpid()}')
    os.makedirs(tdir, exist_ok=True)
    pl = np.zeros((6, 13, NLAT, NLON), np.float32)
    sfc = np.zeros((12, NLAT, NLON), np.float32)
    PL_FETCH = [(0, 'geopotential'), (1, 'temperature'), (2, 'u_component_of_wind'), (3, 'v_component_of_wind'), (5, 'specific_humidity')]
    for idx, v in PL_FETCH:
        tmp = os.path.join(tdir, f'{v}_{tag}.bin')
        arr = pr.fetch_obj(f'{pr.BASE6}/{v}/{hidx6}.0.0.0', tmp, 13 * NLAT * NLON)
        g = arr.reshape(13, NLAT, NLON)
        pl[idx] = g[pr.PL_LV_IDX].astype(np.float32)
    SFC_FETCH = [(0, '10m_u_component_of_wind'), (1, '10m_v_component_of_wind'), (3, '2m_temperature'), (4, 'mean_sea_level_pressure')]
    for idx, v in SFC_FETCH:
        tmp = os.path.join(tdir, f'{v}_{tag}.bin')
        arr = pr.fetch_obj(f'{pr.BASE1}/{v}/{hidx1}.0.0', tmp, NLAT * NLON)
        sfc[idx] = arr.reshape(NLAT, NLON).astype(np.float32)
    if not np.isfinite(pl).all() or not np.isfinite(sfc).all():
        raise ValueError(f'nonfinite at {tag}')
    tmp_out = out + f'.tmp{os.getpid()}.npz'
    np.savez_compressed(tmp_out, pl=pl, sfc=sfc)
    os.replace(tmp_out, out)
    return ('ok', tag, round(time.time() - t0, 1))

def main():
    ap = argparse.ArgumentParser(description='Download global initial fields for Rocky Mountains 2020 slots.')
    ap.add_argument('--workers', type=int, default=6, help='worker process count')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TMP_ROOT, exist_ok=True)
    pr.TMP_DIR = TMP_ROOT
    pr.verify_pl_levels()
    ts = tags()
    pending = []
    for tag in ts:
        p = os.path.join(OUT_DIR, f'init_{tag}.npz')
        if not (os.path.exists(p) and os.path.getsize(p) > 100000):
            pending.append(tag)
    log(f'START total={len(ts)} existing={len(ts) - len(pending)} pending={len(pending)} workers={args.workers} free={free_gb():.1f}GB')
    if not pending:
        log('all_done')
        return 0
    t0 = time.time()
    ok = err = 0
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i, (status, tag, sec) in enumerate(pool.imap_unordered(worker, pending, chunksize=1), 1):
            if status == 'ok':
                ok += 1
            elif status != 'skip':
                err += 1
            if i % 10 == 0 or i == len(pending):
                el = time.time() - t0
                log(f'PROGRESS {i}/{len(pending)} ok={ok} err={err} rate={ok / max(el, 1) * 3600:.1f}/h elapsed={el / 3600:.2f}h free={free_gb():.1f}GB last={tag}({sec}s)')
    miss = [t for t in ts if not (os.path.exists(os.path.join(OUT_DIR, f'init_{t}.npz')) and os.path.getsize(os.path.join(OUT_DIR, f'init_{t}.npz')) > 100000)]
    json.dump({'total': len(ts), 'completed': len(ts) - len(miss), 'missing': miss, 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}, open(os.path.join(OUT_DIR, 'pull_report.json'), 'w'), indent=2)
    log(f'ALL-DONE completed={len(ts) - len(miss)}/{len(ts)} missing={len(miss)} err={err}')
    return 0 if not miss and err == 0 else 1
if __name__ == '__main__':
    raise SystemExit(main())
