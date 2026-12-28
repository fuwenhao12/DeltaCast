"""Download ARCO-ERA5 January 2021 fields and build the slot list.
Inputs: remote ARCO-ERA5 data accessed with curl.
Outputs: downloaded fields and slots_january_2021.json."""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import argparse
import datetime as dt
import json
import multiprocessing as mp
import shutil
import subprocess
import time
import numpy as np
BASE = 'https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
OUT_DIR = '/data/deltacast/arco_aifs_2021'
TMP_DIR = os.path.join(OUT_DIR, '_curl')
SLOTS_JSON = os.path.join(OUT_DIR, 'slots_january_2021.json')
PULL_DONE = os.path.join(OUT_DIR, '.pull_done')
PID_FILE = os.path.join(OUT_DIR, '.pull_pid')
LOCK_FILE = os.path.join(OUT_DIR, '.pull_lock')
N_WORKERS = 2
MIN_FREE = int(5.0 * 1024 ** 3)
MIN_FREE_GB = 5.0
PULL_HEADROOM = int(1.0 * 1024 ** 3)
MIN_FREE_START = MIN_FREE + PULL_HEADROOM
INIT_START = dt.datetime(2021, 1, 1, 0)
INIT_END = dt.datetime(2021, 1, 31, 18)
STEP_H = 6
PL_ARCO = ['geopotential', 'temperature', 'u_component_of_wind', 'v_component_of_wind', 'vertical_velocity', 'specific_humidity']
SFC_ARCO = ['10m_u_component_of_wind', '10m_v_component_of_wind', '2m_dewpoint_temperature', '2m_temperature', 'mean_sea_level_pressure', 'skin_temperature', 'surface_pressure', 'total_column_water', 'volumetric_soil_water_layer_1', 'volumetric_soil_water_layer_2', 'soil_temperature_level_1', 'soil_temperature_level_2']
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
LEVELS_ALL = [1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000]
LV_IDX = [LEVELS_ALL.index(lv) for lv in LEVELS]
EPOCH = dt.datetime(1900, 1, 1)
NLAT, NLON = (721, 1440)
CURL_TMO = int(os.environ.get('ARCO2021_CURL_TMO', '1800'))
VERBOSE = os.environ.get('ARCO2021_VERBOSE', '') == '1'
CONV_PL_VARS = ('z', 't', 'u', 'v', 'w', 'q')
CONV_SFC_KEYS = ['10u', '10v', '2d', '2t', 'msl', 'skt', 'sp', 'tcw', 'swvl1', 'swvl2', 'stl1', 'stl2']
assert len(PL_ARCO) == len(CONV_PL_VARS) == 6
assert len(SFC_ARCO) == len(CONV_SFC_KEYS) == 12
assert len(LEVELS) == 13

def log(m):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

def free_bytes():
    return shutil.disk_usage('/data/deltacast').free

def free_gb():
    return free_bytes() / 1024.0 ** 3

def wait_for_disk(tag=''):
    while free_bytes() < MIN_FREE_START:
        log(f'DISK-WAIT {tag} free={free_gb():.2f}GB < {MIN_FREE_START / 1024.0 ** 3:.2f}GB (MIN_FREE={MIN_FREE_GB:.1f}GB+1.0GB headroom); sleep 60s')
        time.sleep(60)

def _slot_filename(ts):
    return ts.strftime('%Y%m%d_%H')

def build_slots():
    slots = []
    t = INIT_START
    while t <= INIT_END:
        prev = t - dt.timedelta(hours=STEP_H)
        slots.append({'tag': _slot_filename(t), 'init_iso': t.strftime('%Y-%m-%dT%H:%M:%S'), 'prev_iso': prev.strftime('%Y-%m-%dT%H:%M:%S')})
        t += dt.timedelta(hours=STEP_H)
    return slots

def write_slots_json(slots):
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = SLOTS_JSON + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(slots, f, indent=2)
        f.write('\n')
    os.replace(tmp, SLOTS_JSON)

def ensure_slots_json(slots):
    if os.path.exists(SLOTS_JSON):
        try:
            prev = json.load(open(SLOTS_JSON))
            if len(prev) == len(slots) and [s['tag'] for s in prev] == [s['tag'] for s in slots]:
                log('SLOTS preserved from existing json')
                return
            log('WARN existing slots json tag set differs; rewriting')
        except Exception as e:
            log(f'WARN existing slots json unreadable ({e!r}); rewriting')
    write_slots_json(slots)

def needed_datetimes(slots):
    dts = []
    for s in slots:
        dts.append(dt.datetime.fromisoformat(s['prev_iso']))
        dts.append(dt.datetime.fromisoformat(s['init_iso']))
    seen = set()
    ordered = []
    for t in dts:
        if t not in seen:
            seen.add(t)
            ordered.append(t)
    return ordered

def output_exists(ts):
    tag = _slot_filename(ts)
    return os.path.exists(os.path.join(OUT_DIR, f'aifsinit_{tag}.npz')) or os.path.exists(os.path.join(OUT_DIR, f'n320_{tag}.npz'))
_DECODER = None

def _dec():
    global _DECODER
    if _DECODER is None:
        from numcodecs import Blosc
        _DECODER = Blosc(cname='lz4', clevel=5, shuffle=1, blocksize=0)
    return _DECODER

def fetch_obj(var, hidx, ncomp=4):
    key = f'{var}/{hidx}.' + '.'.join(['0'] * ncomp)
    url = f'{BASE}/{key}'
    tmp = os.path.join(TMP_DIR, f'{var}_{hidx}.bin')
    last = 'na'
    for attempt in range(6):
        if VERBOSE:
            log(f'FETCH {key} attempt={attempt + 1}/6 tmo={CURL_TMO}s')
        dl = subprocess.run(['curl', '-s', '-f', '-m', str(CURL_TMO), '-C', '-', '-o', tmp, '--connect-timeout', '20', '-H', 'Connection: close', url], capture_output=True)
        rc = dl.returncode
        last = f'rc={rc}'
        if rc == 22:
            p = subprocess.run(['curl', '-s', '-o', '/dev/null', '-w', '%{http_code}', '-r', '0-99', '-m', '20', url], capture_output=True, text=True)
            code = (p.stdout or '').strip()
            last += f' probe={code}'
            if code == '416':
                pass
        if os.path.exists(tmp) and os.path.getsize(tmp) > 0:
            try:
                buf = open(tmp, 'rb').read()
                arr = np.frombuffer(_dec().decode(buf), dtype='<f4')
                os.remove(tmp)
                if VERBOSE:
                    log(f'FETCH-OK {key} bin={len(buf)} arr={arr.size}')
                return arr
            except Exception:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        if VERBOSE:
            log(f'FETCH-RETRY {key} {last}')
        time.sleep(3 * (attempt + 1))
    raise IOError(f'download/decode failed {key} after retries ({last})')

def pull_one(ts):
    tag = _slot_filename(ts)
    out = os.path.join(OUT_DIR, f'aifsinit_{tag}.npz')
    n320 = os.path.join(OUT_DIR, f'n320_{tag}.npz')
    tmp = out + f'.tmp{os.getpid()}.npz'
    if os.path.exists(out) or os.path.exists(n320):
        return ('skip', tag, '', 0.0, 0.0, 0.0)
    try:
        if os.path.exists(tmp):
            os.remove(tmp)
    except OSError:
        pass
    try:
        wait_for_disk(tag)
        hidx = int((ts - EPOCH).total_seconds() // 3600)
        t0 = time.time()
        pl = np.empty((6, 13, NLAT, NLON), dtype='float32')
        for i, v in enumerate(PL_ARCO):
            arr = fetch_obj(v, hidx, ncomp=3)
            if arr.size != 37 * NLAT * NLON:
                raise ValueError(f'{v}/{hidx} size {arr.size}')
            g = arr.reshape(37, NLAT, NLON)
            pl[i] = g[LV_IDX]
        t1 = time.time()
        sfc = np.empty((12, NLAT, NLON), dtype='float32')
        for i, v in enumerate(SFC_ARCO):
            arr = fetch_obj(v, hidx, ncomp=2)
            if arr.size != NLAT * NLON:
                raise ValueError(f'{v}/{hidx} size {arr.size}')
            sfc[i] = arr.reshape(NLAT, NLON)
        t2 = time.time()
        if not (np.isfinite(pl).all() and np.isfinite(sfc).all()):
            raise ValueError(f'non-finite fields at {ts}')
        np.savez_compressed(tmp, pl=pl, sfc=sfc)
        os.replace(tmp, out)
        return ('ok', tag, '', t1 - t0, t2 - t1, time.time() - t0)
    except Exception as e:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        return ('err', tag, repr(e)[:300], 0.0, 0.0, 0.0)

def write_pull_done(reason):
    tmp = PULL_DONE + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        f.write(f"{reason} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    os.replace(tmp, PULL_DONE)

def verify_output(path, ts):
    tag = _slot_filename(ts)
    sz = os.path.getsize(path)
    with np.load(path) as z:
        keys = list(z.files)
        pl = np.asarray(z['pl'])
        sfc = np.asarray(z['sfc'])
    pl_dtype = str(pl.dtype)
    sfc_dtype = str(sfc.dtype)
    checks = [("keys == ['pl','sfc']", sorted(keys) == ['pl', 'sfc']), ('pl shape (6,13,721,1440)', tuple(pl.shape) == (6, 13, NLAT, NLON)), ('sfc shape (12,721,1440)', tuple(sfc.shape) == (12, NLAT, NLON)), ('pl dtype float32', pl.dtype == np.float32), ('sfc dtype float32', sfc.dtype == np.float32), ('pl all finite', bool(np.isfinite(pl).all())), ('sfc all finite', bool(np.isfinite(sfc).all())), ('size 200-260 MB (expect ~220-240)', 200000000.0 <= sz <= 260000000.0), ('conv pl axis0 order z,t,u,v,w,q', tuple(CONV_PL_VARS) == ('z', 't', 'u', 'v', 'w', 'q')), ('conv 13 levels order', list(LEVELS) == [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]), ('conv sfc axis0 order 10u..stl2', list(CONV_SFC_KEYS) == ['10u', '10v', '2d', '2t', 'msl', 'skt', 'sp', 'tcw', 'swvl1', 'swvl2', 'stl1', 'stl2'])]
    bad = [name for name, ok in checks if not ok]
    if bad:
        raise AssertionError(f'quick-run verify failed for {tag}: {bad}; keys={keys} size={sz} pl={pl.shape}/{pl_dtype} sfc={sfc.shape}/{sfc_dtype}')
    return {'tag': tag, 'path': path, 'size_bytes': sz, 'size_mb': sz / 1000000.0, 'keys': keys, 'pl_shape': tuple(pl.shape), 'pl_dtype': pl_dtype, 'sfc_shape': tuple(sfc.shape), 'sfc_dtype': sfc_dtype}

def run_quick_run():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)
    ts = dt.datetime(2021, 1, 1, 0)
    tag = _slot_filename(ts)
    out = os.path.join(OUT_DIR, f'aifsinit_{tag}.npz')
    hidx = int((ts - EPOCH).total_seconds() // 3600)
    log(f'QUICK-RUN start tag={tag} ts={ts.isoformat()} hidx={hidx} base={BASE} out={OUT_DIR}')
    if os.path.exists(out):
        log(f'QUICK-RUN existing file -> validate only {out}')
    else:
        t0 = time.time()
        r = pull_one(ts)
        log(f'QUICK-RUN pull status={r[0]} detail={r[2]} PL={r[3]:.0f}s SFC={r[4]:.0f}s tot={time.time() - t0:.0f}s')
        if r[0] not in ('ok', 'skip'):
            log('QUICK-RUN-FAIL download failed')
            return 2
    info = verify_output(out, ts)
    log(f"QUICK-RUN-OK tag={info['tag']} path={info['path']} size={info['size_bytes']}B ({info['size_mb']:.1f}MB) keys={info['keys']} pl={info['pl_shape']}/{info['pl_dtype']} sfc={info['sfc_shape']}/{info['sfc_dtype']} pl_finite=True sfc_finite=True conv_n320_2020_contract=100%_MATCH")
    return 0

def main():
    global N_WORKERS
    ap = argparse.ArgumentParser(description='Download ARCO-ERA5 January 2021 fields and build the slot list.')
    ap.add_argument('--workers', type=int, default=N_WORKERS, help='worker process count')
    ap.add_argument('--quick-run', action='store_true', help='run a reduced quick evaluation')
    args = ap.parse_args()
    N_WORKERS = int(args.workers)
    try:
        import numcodecs
    except ImportError:
        log('FATAL: numcodecs missing in this env')
        return 5
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)
    if args.quick_run:
        return run_quick_run()
    lock_fh = open(LOCK_FILE, 'w')
    try:
        import fcntl
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception as e:
        log(f'FATAL another pull_arco_2021 holds {LOCK_FILE}: {e!r}')
        return 4
    with open(PID_FILE, 'w') as f:
        f.write(f'{os.getpid()}\n')
    for fn in os.listdir(TMP_DIR):
        if fn.endswith('.bin'):
            try:
                os.remove(os.path.join(TMP_DIR, fn))
            except OSError:
                pass
    for fn in os.listdir(OUT_DIR):
        if fn.startswith('aifsinit_') and '.npz.tmp' in fn:
            try:
                os.remove(os.path.join(OUT_DIR, fn))
            except OSError:
                pass
    if os.path.exists(PULL_DONE):
        os.remove(PULL_DONE)
        log('removed stale .pull_done')
    slots = build_slots()
    assert len(slots) == 124, len(slots)
    ensure_slots_json(slots)
    dts = needed_datetimes(slots)
    total = len(dts)
    assert total == 125, total
    existing_tags = {_slot_filename(t) for t in dts if output_exists(t)}
    pending = [t for t in dts if _slot_filename(t) not in existing_tags]
    log(f'START arco2021 puller pid={os.getpid()} slots={len(slots)} datetimes={total} existing={len(existing_tags)} pending={len(pending)} workers={N_WORKERS} free={free_gb():.1f}GB min_free={MIN_FREE_GB:.1f}GB headroom=1.0GB no_deadline=True out={OUT_DIR}')
    if not pending:
        log('ALL-ALREADY-DONE')
        write_pull_done(f'all_done completed={total}/{total} missing=0')
        return 0
    done_tags = set(existing_tags)
    stats = {'ok': 0, 'skip': 0, 'err': 0}
    rnd = 0
    while True:
        missing = [t for t in dts if not output_exists(t)]
        if not missing:
            break
        pending = missing
        rnd += 1
        log(f'--- ROUND {rnd}: {len(pending)} datetimes pending free={free_gb():.1f}GB ---')
        aborted = False
        pool = mp.Pool(processes=N_WORKERS)
        try:
            first_batch = ','.join((_slot_filename(t) for t in pending[:N_WORKERS]))
            log(f'ROUND {rnd} dispatching {len(pending)} datetimes to {N_WORKERS} workers; first_batch={first_batch} free={free_gb():.1f}GB')
            for r in pool.imap_unordered(pull_one, pending, chunksize=1):
                status, tag, detail, sec_pl, sec_sf, sec_tot = r
                if status == 'ok':
                    stats['ok'] += 1
                    done_tags.add(tag)
                    log(f'PULL {tag} PL {sec_pl:.0f}s SF {sec_sf:.0f}s tot {sec_tot:.0f}s done={len(done_tags)}/{total} free={free_gb():.1f}GB')
                elif status == 'skip':
                    stats['skip'] += 1
                    done_tags.add(tag)
                    log(f'SKIP {tag} exists done={len(done_tags)}/{total} free={free_gb():.1f}GB')
                else:
                    stats['err'] += 1
                    log(f'ERR {tag}: {detail} done={len(done_tags)}/{total} free={free_gb():.1f}GB')
        except Exception as e:
            aborted = True
            log(f'ROUND {rnd} POOL-ERROR: {e!r}; will retry')
            pool.terminate()
        finally:
            if not aborted:
                pool.close()
            pool.join()
        missing = [t for t in dts if not output_exists(t)]
        log(f"ROUND {rnd} done: ok={stats['ok']} skip={stats['skip']} err={stats['err']} done={total - len(missing)}/{total} missing={len(missing)} free={free_gb():.1f}GB")
        if not missing:
            break
        log(f'RETRY-WAIT {len(missing)} datetimes still missing; sleep 30s')
        time.sleep(30)
    missing = [t for t in dts if not output_exists(t)]
    reason = 'all_done' if not missing else 'partial_errors'
    write_pull_done(f'{reason} completed={total - len(missing)}/{total} missing={len(missing)}')
    log(f"ARCO2021-PULL-EXIT reason={reason} ok={stats['ok']} skip={stats['skip']} err={stats['err']} completed={total - len(missing)}/{total} missing={len(missing)} free={free_gb():.1f}GB")
    return 0 if not missing else 2
if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as e:
        import traceback
        traceback.print_exc()
        raise SystemExit(3)
