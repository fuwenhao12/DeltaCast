"""Interpolate ARCO 2020 0.25-degree fields to N320 grids.
Inputs: ARCO source fields and January-August slot list.
Outputs: N320 NPZ files and static fields for AIFS rollout."""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '2')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import datetime as dt
import glob
import json
import shutil
import time
import numpy as np
import earthkit.data as ekd
import earthkit.regrid as ekr
OUT_DIR = '/data/deltacast/multibackbone/arco_2020'
SLOTS_JSON = os.path.join(OUT_DIR, 'slots_jan_aug_2020.json')
PULL_DONE = os.path.join(OUT_DIR, '.pull_done')
STATIC_SRC = '/data/deltacast/aifs_init/statics_n320.npz'
STATIC_DST = os.path.join(OUT_DIR, 'statics_n320.npz')
POLL_SEC = 5
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
PL_VARS = ('z', 't', 'u', 'v', 'w', 'q')
SFC_KEYS = ['10u', '10v', '2d', '2t', 'msl', 'skt', 'sp', 'tcw', 'swvl1', 'swvl2', 'stl1', 'stl2']
EXPECTED_KEYS = {f'{v}_{lv}' for v in PL_VARS for lv in LEVELS} | set(SFC_KEYS)
assert len(EXPECTED_KEYS) == 90

def log(m):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

def free_gb():
    return shutil.disk_usage('/data/deltacast').free / 1024.0 ** 3

def to_n320(a):
    return ekr.interpolate(np.asarray(a, dtype='float64'), {'grid': (0.25, 0.25)}, {'grid': 'N320'})

def ensure_statics():
    if not os.path.isfile(STATIC_SRC):
        raise FileNotFoundError(STATIC_SRC)
    if os.path.exists(STATIC_DST):
        log(f'statics present {STATIC_DST} ({os.path.getsize(STATIC_DST) / 1024 ** 2:.1f} MB)')
    else:
        tmp = STATIC_DST + f'.tmp{os.getpid()}'
        shutil.copy2(STATIC_SRC, tmp)
        os.replace(tmp, STATIC_DST)
        log(f'statics copied {STATIC_SRC} -> {STATIC_DST} ({os.path.getsize(STATIC_DST) / 1024 ** 2:.1f} MB)')
    with np.load(STATIC_DST) as z:
        keys = list(z.files)
        shape = tuple(z[keys[0]].shape) if keys else None
    log(f'statics ready keys={keys} shape={shape}')

def planned_tags():
    if not os.path.exists(SLOTS_JSON):
        return None
    try:
        slots = json.load(open(SLOTS_JSON))
        tags = set()
        for s in slots:
            for k in ('prev_iso', 'init_iso'):
                tags.add(dt.datetime.fromisoformat(s[k]).strftime('%Y%m%d_%H'))
        return tags
    except Exception as e:
        log(f'WARN cannot read slots json: {e!r}')
        return None

def progress(planned):
    if planned is None:
        n = len([f for f in glob.glob(os.path.join(OUT_DIR, 'n320_*.npz')) if '.tmp' not in os.path.basename(f)])
        return (n, None)
    done = sum((1 for t in planned if os.path.exists(os.path.join(OUT_DIR, f'n320_{t}.npz'))))
    return (done, len(planned))

def convert_one(src):
    base = os.path.basename(src)
    tag = base[len('aifsinit_'):-len('.npz')]
    dst = os.path.join(OUT_DIR, f'n320_{tag}.npz')
    tmp = dst + f'.tmp{os.getpid()}.npz'
    if os.path.exists(dst):
        return (0.0, tag)
    t0 = time.time()
    try:
        with np.load(src) as z:
            pl = np.asarray(z['pl'])
            sfc = np.asarray(z['sfc'])
        if pl.shape != (6, 13, 721, 1440):
            raise ValueError(f'bad pl shape {pl.shape} in {base}')
        if sfc.shape != (12, 721, 1440):
            raise ValueError(f'bad sfc shape {sfc.shape} in {base}')
        fields = {}
        for i, v in enumerate(PL_VARS):
            for j, lv in enumerate(LEVELS):
                fields[f'{v}_{lv}'] = np.asarray(to_n320(pl[i, j]), dtype='float64')
        for i, key in enumerate(SFC_KEYS):
            fields[key] = np.asarray(to_n320(sfc[i]), dtype='float64')
        if set(fields) != EXPECTED_KEYS:
            raise ValueError(f'key mismatch: have {len(fields)} keys, expected {len(EXPECTED_KEYS)}')
        bad = [k for k, a in fields.items() if not np.isfinite(a).all()]
        if bad:
            raise ValueError(f'non-finite output keys n={len(bad)} sample={bad[:5]}')
        np.savez_compressed(tmp, **fields)
        with np.load(tmp) as chk:
            saved_keys = list(chk.files)
        if len(saved_keys) != 90 or set(saved_keys) != EXPECTED_KEYS:
            raise ValueError(f'saved npz key check failed: {len(saved_keys)}')
        os.replace(tmp, dst)
        return (time.time() - t0, tag)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log(f'converter up pid={os.getpid()} out={OUT_DIR} poll={POLL_SEC}s free={free_gb():.1f}GB')
    ensure_statics()
    planned = planned_tags()
    done, total = progress(planned)
    log(f"PLANNED datetimes={(total if total is not None else 'n/a')} done={done} free={free_gb():.1f}GB")
    last_wait_log = 0.0
    while True:
        files = sorted((f for f in glob.glob(os.path.join(OUT_DIR, 'aifsinit_*.npz')) if '.tmp' not in os.path.basename(f) and (not os.path.exists(os.path.join(OUT_DIR, 'n320_' + os.path.basename(f)[len('aifsinit_'):-len('.npz')] + '.npz')))))
        if not files:
            if os.path.exists(PULL_DONE):
                if planned is None:
                    planned = planned_tags()
                done, total = progress(planned)
                log(f"pull done + queue empty -> exit done={done}/{(total if total is not None else 'n/a')} free={free_gb():.1f}GB")
                return 0
            now = time.time()
            if now - last_wait_log >= 60:
                if planned is None:
                    planned = planned_tags()
                done, total = progress(planned)
                log(f"WAIT puller... done={done}/{(total if total is not None else 'n/a')} queue=0 free={free_gb():.1f}GB")
                last_wait_log = now
            time.sleep(POLL_SEC)
            continue
        for idx, src in enumerate(files):
            base = os.path.basename(src)
            tag = base[len('aifsinit_'):-len('.npz')]
            dst = os.path.join(OUT_DIR, f'n320_{tag}.npz')
            queue_left = len(files) - idx - 1
            if os.path.exists(dst):
                note = 'keep aifsinit'
                if planned is None:
                    planned = planned_tags()
                done, total = progress(planned)
                log(f"SKIP {tag} n320 exists; {note} done={done}/{(total if total is not None else 'n/a')} queue={queue_left} free={free_gb():.1f}GB")
                continue
            try:
                w, tag = convert_one(src)
                if planned is None:
                    planned = planned_tags()
                done, total = progress(planned)
                log(f"N320 {tag} conv={w:.0f}s done={done}/{(total if total is not None else 'n/a')} queue={queue_left} free={free_gb():.1f}GB")
            except Exception as e:
                log(f'CONV-ERR {tag}: {repr(e)[:250]} free={free_gb():.1f}GB')
                time.sleep(5)
if __name__ == '__main__':
    raise SystemExit(main())
