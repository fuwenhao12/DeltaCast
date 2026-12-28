"""Interpolate ARCO January 2021 0.25-degree fields to N320 grids.
Inputs: ARCO 2021 source fields and the January 2021 slot list.
Outputs: N320 NPZ files and static fields for AIFS rollout."""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '2')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import datetime as dt
import glob
import json
import multiprocessing as mp
import shutil
import time
import numpy as np
SRC_DIR = '/data/deltacast/arco_aifs_2021'
OUT_DIR = '/data/deltacast/arco_aifs_2021_n320'
STATIC_SRC = '/data/deltacast/aifs_init/statics_n320.npz'
SLOTS_SRC = os.path.join(SRC_DIR, 'slots_january_2021.json')
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
PL_VARS = ('z', 't', 'u', 'v', 'w', 'q')
SFC_KEYS = ['10u', '10v', '2d', '2t', 'msl', 'skt', 'sp', 'tcw', 'swvl1', 'swvl2', 'stl1', 'stl2']
EXPECTED_KEYS = {f'{v}_{lv}' for v in PL_VARS for lv in LEVELS} | set(SFC_KEYS)

def log(m):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

def _to_n320(a):
    import earthkit.regrid as ekr
    return ekr.interpolate(np.asarray(a, dtype='float64'), {'grid': (0.25, 0.25)}, {'grid': 'N320'})

def convert_one(tag):
    src = os.path.join(SRC_DIR, f'aifsinit_{tag}.npz')
    dst = os.path.join(OUT_DIR, f'n320_{tag}.npz')
    if os.path.exists(dst) and os.path.getsize(dst) > 10000:
        return ('skip', tag, 0.0)
    t0 = time.time()
    with np.load(src) as z:
        pl = np.asarray(z['pl'])
        sfc = np.asarray(z['sfc'])
    if pl.shape != (6, 13, 721, 1440):
        raise ValueError(f'bad pl shape {pl.shape} in {tag}')
    if sfc.shape != (12, 721, 1440):
        raise ValueError(f'bad sfc shape {sfc.shape} in {tag}')
    fields = {}
    for i, v in enumerate(PL_VARS):
        for j, lv in enumerate(LEVELS):
            fields[f'{v}_{lv}'] = np.asarray(_to_n320(pl[i, j]), dtype='float64')
    for i, key in enumerate(SFC_KEYS):
        fields[key] = np.asarray(_to_n320(sfc[i]), dtype='float64')
    if set(fields) != EXPECTED_KEYS:
        raise ValueError(f'key mismatch {len(fields)} vs {len(EXPECTED_KEYS)}')
    bad = [k for k, a in fields.items() if not np.isfinite(a).all()]
    if bad:
        raise ValueError(f'non-finite keys {bad[:5]}')
    tmp = dst + f'.tmp{os.getpid()}.npz'
    np.savez_compressed(tmp, **fields)
    with np.load(tmp) as chk:
        if len(chk.files) != 90:
            raise ValueError(f'saved key check {len(chk.files)}')
    os.replace(tmp, dst)
    return ('ok', tag, round(time.time() - t0, 1))

def main():
    ap = argparse.ArgumentParser(description='Interpolate ARCO January 2021 0.25-degree fields to N320 grids.')
    ap.add_argument('--workers', type=int, default=2, help='worker process count')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    log(f'START pid={os.getpid()} src={SRC_DIR} out={OUT_DIR} workers={args.workers}')
    dst_static = os.path.join(OUT_DIR, 'statics_n320.npz')
    if not os.path.exists(dst_static) and os.path.isfile(STATIC_SRC):
        shutil.copy2(STATIC_SRC, dst_static)
        log(f'statics copied {dst_static} {os.path.getsize(dst_static) / 1000000.0:.1f}MB')
    if os.path.isfile(SLOTS_SRC):
        shutil.copy2(SLOTS_SRC, os.path.join(OUT_DIR, 'slots_january_2021.json'))
    files = sorted(glob.glob(os.path.join(SRC_DIR, 'aifsinit_*.npz')))
    tags = [os.path.basename(f)[len('aifsinit_'):-len('.npz')] for f in files]
    log(f'source count={len(tags)} first={(tags[0] if tags else None)} last={(tags[-1] if tags else None)}')
    pending = [t for t in tags if not (os.path.exists(os.path.join(OUT_DIR, f'n320_{t}.npz')) and os.path.getsize(os.path.join(OUT_DIR, f'n320_{t}.npz')) > 10000)]
    log(f'pending={len(pending)}')
    err = 0
    ok = 0
    t0 = time.time()
    if pending:
        ctx = mp.get_context('fork')
        with ctx.Pool(args.workers) as pool:
            for i, (status, tag, sec) in enumerate(pool.imap_unordered(convert_one, pending, chunksize=1), 1):
                if status == 'ok':
                    ok += 1
                elif status != 'skip':
                    err += 1
                if i % 5 == 0 or i == len(pending):
                    el = time.time() - t0
                    log(f'PROGRESS {i}/{len(pending)} ok={ok} err={err} elapsed={el / 60:.1f}min last={tag}({sec}s)')
    miss = [t for t in tags if not (os.path.exists(os.path.join(OUT_DIR, f'n320_{t}.npz')) and os.path.getsize(os.path.join(OUT_DIR, f'n320_{t}.npz')) > 10000)]
    rep = {'total': len(tags), 'done': len(tags) - len(miss), 'missing': miss, 'out_dir': OUT_DIR, 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}
    json.dump(rep, open(os.path.join(OUT_DIR, 'conv_report.json'), 'w'), indent=2)
    log(f'ALL-DONE completed={len(tags) - len(miss)}/{len(tags)} missing={len(miss)} err={err}')
    return 0 if not miss and err == 0 else 1
if __name__ == '__main__':
    raise SystemExit(main())
