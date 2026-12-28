"""Download and crop Rocky Mountains 2020 initial-condition source fields.
Inputs: global ERA5 source data and split tags.
Outputs: cropped source arrays for the Rocky Mountains dataset."""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import datetime as dt
import json
import multiprocessing as mp
import shutil
import subprocess
import time
import numpy as np
BASE6 = 'https://storage.googleapis.com/gcp-public-data-arco-era5/ar/1959-2022-6h-1440x721.zarr'
BASE1 = 'https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
OUT_DIR = '/data/deltacast/rockies_2020_source/crop_2020_jan_aug'
TMP_DIR = '/root/deltacast/rockies_2020/_curl'
LOCAL_DIR = '/data/deltacast/multibackbone/arco_2020'
DONE_FILE = os.path.join(OUT_DIR, '.pull_done')
SUMMARY = os.path.join(OUT_DIR, 'summary.json')
ROWS = slice(140, 261)
COLS = slice(940, 1061)
NLAT, NLON = (721, 1440)
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
PL_VARS = ['geopotential', 'temperature', 'u_component_of_wind', 'v_component_of_wind', 'vertical_velocity', 'specific_humidity']
SFC_STD = ['10m_u_component_of_wind', '10m_v_component_of_wind', '2m_dewpoint_temperature', '2m_temperature', 'mean_sea_level_pressure', 'skin_temperature', 'surface_pressure', 'total_column_water', 'volumetric_soil_water_layer_1', 'volumetric_soil_water_layer_2', 'soil_temperature_level_1', 'soil_temperature_level_2']
SFC_ADDITIONAL = ['soil_temperature_level_3', 'soil_temperature_level_4', 'volumetric_soil_water_layer_3', 'volumetric_soil_water_layer_4']
SFC_ALL = SFC_STD + SFC_ADDITIONAL
LAND_NAMES = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
LAND_SFC_IDX = [5, 10, 12, 13, 8, 9, 14, 15]
TIME_START = dt.datetime(2020, 1, 1, 18)
TIME_END = dt.datetime(2020, 9, 1, 6)
STEP_H = 6
EPOCH6 = dt.datetime(1959, 1, 1)
EPOCH1 = dt.datetime(1900, 1, 1)
N_WORKERS = 4
MIN_FREE_GB = 15.0
CURL_TMO = int(os.environ.get('ROCKIES_CURL_TMO', '900'))
N_RETRY_OBJ = 5
PL_LV_IDX = list(range(12, -1, -1))

class MissingObject(Exception):
    pass

def log(m):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

def free_gb():
    return shutil.disk_usage('/data/deltacast').free / 1024.0 ** 3
_DEC = None

def dec():
    global _DEC
    if _DEC is None:
        from numcodecs import Blosc
        _DEC = Blosc(cname='lz4', clevel=5, shuffle=1, blocksize=0)
    return _DEC

def fetch_obj(url, tmp, expected_elems, dtype='<f4'):
    last = 'na'
    for attempt in range(N_RETRY_OBJ):
        if os.path.exists(tmp) and os.path.getsize(tmp) == 0:
            try:
                os.remove(tmp)
            except OSError:
                pass
        dl = subprocess.run(['curl', '-s', '-f', '-m', str(CURL_TMO), '-C', '-', '-o', tmp, '--connect-timeout', '20', '-H', 'Connection: close', url], capture_output=True)
        rc = dl.returncode
        last = f'rc={rc}'
        if rc == 22:
            p = subprocess.run(['curl', '-s', '-o', '/dev/null', '-w', '%{http_code}', '-r', '0-99', '-m', '20', url], capture_output=True, text=True)
            code = (p.stdout or '').strip()
            last += f' http={code}'
            if code in ('404', '416'):
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except OSError:
                    pass
                raise MissingObject(f'{url} http={code}')
        if os.path.exists(tmp) and os.path.getsize(tmp) > 0:
            try:
                buf = open(tmp, 'rb').read()
                arr = np.frombuffer(dec().decode(buf), dtype=dtype)
                os.remove(tmp)
                if arr.size != expected_elems:
                    raise ValueError(f'decoded {arr.size} != {expected_elems}')
                return arr
            except MissingObject:
                raise
            except Exception as e:
                last = f'decode-err={type(e).__name__}:{str(e)[:60]}'
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except OSError:
                    pass
        if attempt + 1 < N_RETRY_OBJ:
            time.sleep(2 * (attempt + 1))
    try:
        if os.path.exists(tmp):
            os.remove(tmp)
    except OSError:
        pass
    raise IOError(f'fetch failed {url} ({last})')

def wait_for_disk(tag):
    waited = 0
    while free_gb() < MIN_FREE_GB:
        log(f'DISK-WAIT {tag} free={free_gb():.2f}GB < {MIN_FREE_GB:.1f}GB; sleep 60s waited={waited}s')
        time.sleep(60)
        waited += 60

def hidx6_of(ts):
    sec = (ts - EPOCH6).total_seconds()
    assert sec % 21600 == 0, ts
    return int(sec // 21600)

def hidx1_of(ts):
    sec = (ts - EPOCH1).total_seconds()
    assert sec % 3600 == 0, ts
    return int(sec // 3600)

def process_one(ts):
    tag = ts.strftime('%Y%m%d_%H')
    out = os.path.join(OUT_DIR, f'rockies_{tag}.npz')
    if os.path.exists(out) and os.path.getsize(out) > 10000:
        return ('skip', tag, 'exists', 0.0)
    wait_for_disk(tag)
    t0 = time.time()
    tmp_out = out + f'.tmp{os.getpid()}.npz'
    tdir = os.path.join(TMP_DIR, f'w{os.getpid()}')
    os.makedirs(tdir, exist_ok=True)
    try:
        hidx6 = hidx6_of(ts)
        hidx1 = hidx1_of(ts)
        local = os.path.join(LOCAL_DIR, f'aifsinit_{tag}.npz')
        pl = np.empty((6, 13, 121, 121), dtype=np.float32)
        sfc = np.full((16, 121, 121), np.nan, dtype=np.float32)
        src = 'net'
        if os.path.isfile(local) and os.path.getsize(local) > 10000:
            src = 'local-pl+sfc12+net-4additional'
            with np.load(local) as z:
                plg = z['pl']
                surface_12 = z['sfc']
            if plg.shape != (6, 13, NLAT, NLON) or surface_12.shape != (12, NLAT, NLON):
                raise ValueError(f'bad local shapes {plg.shape} {surface_12.shape}')
            for i in range(6):
                pl[i] = plg[i][:, ROWS, COLS]
            for j in range(12):
                sfc[j] = surface_12[j][ROWS, COLS]
            del plg, surface_12
            for j, v in enumerate(SFC_ADDITIONAL):
                tmp = os.path.join(tdir, f'sfc_{v}_{hidx1}.bin')
                try:
                    arr = fetch_obj(f'{BASE1}/{v}/{hidx1}.0.0', tmp, NLAT * NLON)
                except MissingObject:
                    log(f'WARN missing additional {v} at {tag}; mask=False')
                    continue
                sfc[12 + j] = arr.reshape(NLAT, NLON)[ROWS, COLS]
        else:
            for i, v in enumerate(PL_VARS):
                tmp = os.path.join(tdir, f'pl_{v}_{hidx6}.bin')
                arr = fetch_obj(f'{BASE6}/{v}/{hidx6}.0.0.0', tmp, 13 * NLAT * NLON)
                g = arr.reshape(13, NLAT, NLON)
                pl[i] = g[PL_LV_IDX][:, ROWS, COLS]
            for j, v in enumerate(SFC_ALL):
                tmp = os.path.join(tdir, f'sfc_{v}_{hidx1}.bin')
                try:
                    arr = fetch_obj(f'{BASE1}/{v}/{hidx1}.0.0', tmp, NLAT * NLON)
                except MissingObject:
                    if j < 12:
                        raise
                    log(f'WARN missing additional {v} at {tag}; mask=False')
                    continue
                sfc[j] = arr.reshape(NLAT, NLON)[ROWS, COLS]
        mask = np.array([bool(np.isfinite(sfc[k]).all()) for k in LAND_SFC_IDX], dtype=bool)
        if not np.isfinite(pl).all():
            raise ValueError(f'non-finite pl at {tag}')
        if not np.isfinite(sfc[:12]).all():
            raise ValueError(f'non-finite standard sfc at {tag}')
        np.savez_compressed(tmp_out, pl=pl, sfc=sfc, available_land_mask=mask, sfc_names=np.array(SFC_ALL), land_names=np.array(LAND_NAMES))
        os.replace(tmp_out, out)
        return ('ok', tag, f'{src} size={os.path.getsize(out) / 1000000.0:.2f}MB', round(time.time() - t0, 1))
    except Exception as e:
        try:
            if os.path.exists(tmp_out):
                os.remove(tmp_out)
        except OSError:
            pass
        return ('err', tag, repr(e)[:300], round(time.time() - t0, 1))

def build_times():
    n = int((TIME_END - TIME_START).total_seconds() // (STEP_H * 3600)) + 1
    times = [TIME_START + dt.timedelta(hours=STEP_H * i) for i in range(n)]
    assert times[0] == TIME_START and times[-1] == TIME_END, (times[0], times[-1])
    assert len(times) == 975, len(times)
    return times

def verify_pl_levels():
    global PL_LV_IDX
    os.makedirs(TMP_DIR, exist_ok=True)
    tmp = os.path.join(TMP_DIR, f'level_coord_{os.getpid()}.bin')
    arr = fetch_obj(f'{BASE6}/level/0', tmp, 13, dtype='<i8')
    lv6 = [int(x) for x in arr]
    assert sorted(lv6) == sorted(LEVELS), (lv6, LEVELS)
    PL_LV_IDX = [lv6.index(x) for x in LEVELS]
    log(f'PL levels zarr={lv6} -> LEVELS={LEVELS} idx={PL_LV_IDX}')

def main():
    global OUT_DIR, DONE_FILE, SUMMARY, MIN_FREE_GB
    ap = argparse.ArgumentParser(description='Download and crop Rocky Mountains 2020 initial-condition source fields.')
    ap.add_argument('--out', default=OUT_DIR, help='output file path')
    ap.add_argument('--workers', type=int, default=N_WORKERS, help='worker process count')
    ap.add_argument('--only', default='', help='quick run: process one ISO timestamp')
    ap.add_argument('--min-free-gb', type=float, default=15.0, help='minimum free disk space in GB')
    args = ap.parse_args()
    OUT_DIR = args.out
    DONE_FILE = os.path.join(OUT_DIR, '.pull_done')
    SUMMARY = os.path.join(OUT_DIR, 'summary.json')
    MIN_FREE_GB = args.min_free_gb
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)
    try:
        import numcodecs
    except ImportError:
        log('FATAL: numcodecs missing')
        return 5
    verify_pl_levels()
    times = build_times()
    total = len(times)
    local_reuse = sorted((t.strftime('%Y%m%d_%H') for t in times if os.path.isfile(os.path.join(LOCAL_DIR, f"aifsinit_{t.strftime('%Y%m%d_%H')}.npz"))))
    log(f'PLAN range={TIME_START:%Y-%m-%d %H:%M}..{TIME_END:%Y-%m-%d %H:%M} step={STEP_H}h total={total} local_reuse={len(local_reuse)} {local_reuse[:4]}... out={OUT_DIR} workers={args.workers} free={free_gb():.1f}GB')
    if args.only:
        ts = dt.datetime.fromisoformat(args.only)
        assert ts in times, f'{ts} not in grid'
        log(f'QUICK-RUN single ts={ts:%Y-%m-%d %H:%M} (pid={os.getpid()})')
        r = process_one(ts)
        log(f'QUICK-RUN RESULT {r}')
        return 0 if r[0] == 'ok' else 2
    ordered = sorted(times, key=lambda t: (t.day, t.month, t.hour))
    pending = [t for t in ordered if not (os.path.exists(os.path.join(OUT_DIR, f'rockies_{t:%Y%m%d_%H}.npz')) and os.path.getsize(os.path.join(OUT_DIR, f'rockies_{t:%Y%m%d_%H}.npz')) > 10000)]
    n_existing = total - len(pending)
    log(f'START pid={os.getpid()} total={total} existing={n_existing} pending={len(pending)} order=day-of-month x month x hour (interleaved seasons) workers={args.workers} free={free_gb():.1f}GB')
    if not pending:
        log('ALL-ALREADY-DONE')
        with open(DONE_FILE, 'w') as f:
            f.write(f"all_done completed={total}/{total} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        return 0
    t_start = time.time()
    stats = {'ok': 0, 'skip': 0, 'err': 0}
    done = n_existing
    failed = []
    rnd = 0
    file_sizes = []
    while pending:
        rnd += 1
        log(f'--- ROUND {rnd}: pending={len(pending)} workers={args.workers} free={free_gb():.1f}GB ---')
        new_failed = []
        processed_this_round = 0
        pool = mp.Pool(processes=args.workers)
        try:
            for status, tag, detail, sec in pool.imap_unordered(process_one, pending, chunksize=1):
                processed_this_round += 1
                if status == 'ok':
                    stats['ok'] += 1
                    done += 1
                    p = os.path.join(OUT_DIR, f'rockies_{tag}.npz')
                    if os.path.exists(p):
                        file_sizes.append(os.path.getsize(p))
                    if processed_this_round % 20 == 0 or done % 20 == 0:
                        el = time.time() - t_start
                        rate = max(processed_this_round, 1) / max(el, 1e-06) * 3600.0 if rnd == 1 else stats['ok'] / max(el, 1e-06) * 3600.0
                        remain = len(pending) - processed_this_round
                        eta_h = remain / max(rate, 1e-06)
                        avg_mb = sum(file_sizes) / len(file_sizes) / 1000000.0 if file_sizes else 0.0
                        log(f"PROGRESS done={done}/{total} ok={stats['ok']} err={stats['err']} remaining_round={remain} elapsed={el / 3600:.2f}h rate={rate:.1f}ts/h eta={eta_h:.1f}h avg={avg_mb:.2f}MB free={free_gb():.1f}GB last={tag}({detail},{sec:.0f}s)")
                elif status == 'skip':
                    stats['skip'] += 1
                    done += 1
                else:
                    stats['err'] += 1
                    new_failed.append(tag)
                    log(f'ERR {tag}: {detail} ({sec:.0f}s) free={free_gb():.1f}GB')
        finally:
            pool.close()
            pool.join()
        log(f"ROUND {rnd} done: ok={stats['ok']} err={stats['err']} failed={new_failed[:10]} free={free_gb():.1f}GB")
        pending = [t for t in pending if t.strftime('%Y%m%d_%H') in set(new_failed)]
        if pending:
            log(f'RETRY-WAIT {len(pending)} failed; sleep 30s')
            time.sleep(30)
    missing = [t.strftime('%Y%m%d_%H') for t in times if not (os.path.exists(os.path.join(OUT_DIR, f'rockies_{t:%Y%m%d_%H}.npz')) and os.path.getsize(os.path.join(OUT_DIR, f'rockies_{t:%Y%m%d_%H}.npz')) > 10000)]
    el = time.time() - t_start
    avg_mb = sum(file_sizes) / len(file_sizes) / 1000000.0 if file_sizes else 0.0
    reason = 'all_done' if not missing else 'partial_errors'
    summary = {'reason': reason, 'completed': total - len(missing), 'total': total, 'missing': missing, 'elapsed_s': round(el, 1), 'ok': stats['ok'], 'err': stats['err'], 'avg_file_mb': round(avg_mb, 3), 'files_bytes': sum((os.path.getsize(os.path.join(OUT_DIR, f)) for f in os.listdir(OUT_DIR) if f.startswith('rockies_') and f.endswith('.npz'))), 'free_gb': round(free_gb(), 2), 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(SUMMARY, 'w') as f:
        json.dump(summary, f, indent=1)
    with open(DONE_FILE, 'w') as f:
        f.write(f"{reason} completed={total - len(missing)}/{total} missing={len(missing)} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    log(f'EXIT reason={reason} completed={total - len(missing)}/{total} missing={len(missing)} elapsed={el / 3600:.2f}h avg={avg_mb:.2f}MB free={free_gb():.1f}GB')
    return 0 if not missing else 2
if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as e:
        import traceback
        traceback.print_exc()
        try:
            with open(DONE_FILE, 'w') as f:
                f.write(f"fatal {type(e).__name__}: {str(e)[:120]} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        except Exception:
            pass
        raise SystemExit(1)
