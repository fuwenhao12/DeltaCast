"""Download ARCO-ERA5 2020 fields and build the January-August slot list.
Inputs: remote ARCO-ERA5 data accessed with curl.
Outputs: downloaded fields and slots_jan_aug_2020.json."""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import datetime as dt
import json
import multiprocessing as mp
import shutil
import subprocess
import time
import numpy as np
BASE = 'https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
OUT_DIR = '/data/deltacast/multibackbone/arco_2020'
TMP_DIR = os.path.join(OUT_DIR, '_curl')
SLOTS_JSON = os.path.join(OUT_DIR, 'slots_jan_aug_2020.json')
PULL_DONE = os.path.join(OUT_DIR, '.pull_done')
FINAL = '/data/deltacast/era5_archive'
TAG = '_five_year'
N_WORKERS = 6
DEADLINE_STR = os.environ.get('ARCO_PULL_DEADLINE', '2099-12-31 23:59:59')
DEADLINE = dt.datetime.strptime(DEADLINE_STR, '%Y-%m-%d %H:%M:%S')
MIN_FREE = 15 * 1024 ** 3
PL_ARCO = ['geopotential', 'temperature', 'u_component_of_wind', 'v_component_of_wind', 'vertical_velocity', 'specific_humidity']
SFC_ARCO = ['10m_u_component_of_wind', '10m_v_component_of_wind', '2m_dewpoint_temperature', '2m_temperature', 'mean_sea_level_pressure', 'skin_temperature', 'surface_pressure', 'total_column_water', 'volumetric_soil_water_layer_1', 'volumetric_soil_water_layer_2', 'soil_temperature_level_1', 'soil_temperature_level_2']
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
LEVELS_ALL = [1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000]
LV_IDX = [LEVELS_ALL.index(lv) for lv in LEVELS]
EPOCH = dt.datetime(1900, 1, 1)
NLAT, NLON = (721, 1440)
CURL_TMO = int(os.environ.get('ARCO2020_CURL_TMO', '1800'))

class DeadlineHit(Exception):
    pass

def log(m):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

def free_bytes():
    return shutil.disk_usage('/data/deltacast').free

def free_gb():
    return free_bytes() / 1024.0 ** 3

def wait_for_disk(tag=''):
    while free_bytes() < MIN_FREE:
        log(f'DISK-WAIT {tag} free={free_gb():.2f}GB < 15.00GB; sleep 60s')
        time.sleep(60)

def _slot_filename(ts):
    return ts.strftime('%Y%m%d_%H')

def build_slots():
    meta = json.load(open(os.path.join(FINAL, f'meta{TAG}.json')))
    days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
    day_index = {str(d): i for i, d in enumerate(days)}
    arr = np.load(os.path.join(FINAL, f'all_data{TAG}.npy'), mmap_mode='r')
    if arr.shape[1] != 6:
        raise ValueError(f'unexpected truth channels: {arr.shape}')
    cache = {}

    def valid_ts(ts):
        key = _slot_filename(ts)
        if key in cache:
            return cache[key]
        ds, hh = (ts.strftime('%Y%m%d'), ts.hour)
        ok = False
        if ds in day_index and hh in hours:
            di = day_index[ds]
            hi = hours.index(hh)
            if str(mask[di]) == '1':
                ok = bool(np.isfinite(arr[di, :, hi]).all())
        cache[key] = ok
        return ok
    slots = []
    candidates = 0
    invalid_dates = []
    for month in range(1, 9):
        for day in range(2, 31, 2):
            try:
                init = dt.datetime(2020, month, day, 0)
            except ValueError:
                invalid_dates.append(f'{month:02d}-{day:02d}')
                continue
            candidates += 1
            prev = init - dt.timedelta(hours=6)
            need = [prev] + [init + dt.timedelta(hours=6 * k) for k in range(1, 13)]
            if all((valid_ts(x) for x in need)):
                slots.append({'tag': _slot_filename(init), 'init_iso': init.strftime('%Y-%m-%dT%H:%M:%S'), 'prev_iso': prev.strftime('%Y-%m-%dT%H:%M:%S')})
    slots.sort(key=lambda s: s['init_iso'])
    return (slots, candidates, invalid_dates, len(cache))

def write_slots_json(slots):
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = SLOTS_JSON + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(slots, f, indent=2)
        f.write('\n')
    os.replace(tmp, SLOTS_JSON)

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
        if dt.datetime.now() >= DEADLINE:
            raise DeadlineHit()
        rem = max(30, int((DEADLINE - dt.datetime.now()).total_seconds()))
        tmo = min(CURL_TMO, rem)
        dl = subprocess.run(['curl', '-s', '-f', '-m', str(tmo), '-C', '-', '-o', tmp, '--connect-timeout', '20', '-H', 'Connection: close', url], capture_output=True)
        rc = dl.returncode
        last = f'rc={rc}'
        if dt.datetime.now() >= DEADLINE and rc != 0:
            raise DeadlineHit()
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
                return arr
            except Exception:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        time.sleep(3 * (attempt + 1))
    raise IOError(f'download/decode failed {key} after retries ({last})')

def pull_one(ts):
    tag = _slot_filename(ts)
    out = os.path.join(OUT_DIR, f'aifsinit_{tag}.npz')
    n320 = os.path.join(OUT_DIR, f'n320_{tag}.npz')
    tmp = out + f'.tmp{os.getpid()}.npz'
    if os.path.exists(out) or os.path.exists(n320):
        return ('skip', tag, '', 0.0, 0.0, 0.0)
    if dt.datetime.now() >= DEADLINE:
        return ('deadline', tag, '', 0.0, 0.0, 0.0)
    try:
        wait_for_disk(tag)
        if dt.datetime.now() >= DEADLINE:
            return ('deadline', tag, '', 0.0, 0.0, 0.0)
        hidx = int((ts - EPOCH).total_seconds() // 3600)
        t0 = time.time()
        pl = np.empty((6, 13, NLAT, NLON), dtype='float32')
        for i, v in enumerate(PL_ARCO):
            if dt.datetime.now() >= DEADLINE:
                raise DeadlineHit()
            arr = fetch_obj(v, hidx, ncomp=3)
            if arr.size != 37 * NLAT * NLON:
                raise ValueError(f'{v}/{hidx} size {arr.size}')
            g = arr.reshape(37, NLAT, NLON)
            pl[i] = g[LV_IDX]
        t1 = time.time()
        sfc = np.empty((12, NLAT, NLON), dtype='float32')
        for i, v in enumerate(SFC_ARCO):
            if dt.datetime.now() >= DEADLINE:
                raise DeadlineHit()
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
    except DeadlineHit:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        return ('deadline', tag, '', 0.0, 0.0, 0.0)
    except Exception as e:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        return ('err', tag, repr(e)[:300], 0.0, 0.0, 0.0)

def write_pull_done(reason):
    with open(PULL_DONE, 'w') as f:
        f.write(f"{reason} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

def main():
    try:
        import numcodecs
    except ImportError:
        log('FATAL: numcodecs missing in this env')
        return 5
    if os.path.exists(PULL_DONE):
        os.remove(PULL_DONE)
        log('removed stale .pull_done')
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)
    slots, candidates, invalid_dates, n_checked = build_slots()
    if os.path.exists(SLOTS_JSON):
        try:
            prev_slots = json.load(open(SLOTS_JSON))
            if len(prev_slots) == len(slots) and {s['tag'] for s in prev_slots} == {s['tag'] for s in slots}:
                slots = prev_slots
                log('SLOTS-ORDER preserved from existing json')
            else:
                write_slots_json(slots)
        except Exception as e:
            log(f'WARN existing slots json unreadable ({e!r}); rewriting')
            write_slots_json(slots)
    else:
        write_slots_json(slots)
    months = {m: sum((1 for s in slots if int(s['init_iso'][5:7]) == m)) for m in range(1, 9)}
    log(f'SLOTS ={len(slots)} candidates={candidates} invalid_dates={invalid_dates} ts_checked={n_checked} months={months} json={SLOTS_JSON}')
    dts = needed_datetimes(slots)
    total = len(dts)
    existing_tags = {_slot_filename(t) for t in dts if output_exists(t)}
    pending = [t for t in dts if _slot_filename(t) not in existing_tags]
    log(f'START arco2020 puller pid={os.getpid()} slots={len(slots)} datetimes={total} existing={len(existing_tags)} pending={len(pending)} workers={N_WORKERS} deadline={DEADLINE_STR} free={free_gb():.1f}GB')
    if not pending:
        log('ALL-ALREADY-DONE')
        write_pull_done(f'all_done completed={total}/{total}')
        return 0
    tag2ts = {_slot_filename(t): t for t in dts}
    done_tags = set(existing_tags)
    pending = list(pending)
    stats = {'ok': 0, 'skip': 0, 'err': 0, 'deadline': 0}
    rnd = 0
    while pending:
        if dt.datetime.now() >= DEADLINE:
            log(f'DEADLINE {DEADLINE_STR} reached before round; stopping')
            break
        rnd += 1
        log(f'--- ROUND {rnd}: {len(pending)} datetimes pending ---')
        failed = []
        first_batch = ','.join((_slot_filename(t) for t in pending[:N_WORKERS]))
        pool = mp.Pool(processes=N_WORKERS)
        try:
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
                elif status == 'deadline':
                    stats['deadline'] += 1
                    if stats['deadline'] == 1:
                        log(f'DEADLINE {DEADLINE_STR} reached; aborting in-flight datetimes done={len(done_tags)}/{total} free={free_gb():.1f}GB')
                else:
                    stats['err'] += 1
                    if tag in tag2ts:
                        failed.append(tag2ts[tag])
                    log(f'ERR {tag}: {detail} done={len(done_tags)}/{total} free={free_gb():.1f}GB')
        finally:
            pool.close()
            pool.join()
        log(f"ROUND {rnd} done: ok={stats['ok']} skip={stats['skip']} err={stats['err']} deadline_aborted={stats['deadline']} done={len(done_tags)}/{total} free={free_gb():.1f}GB")
        pending = sorted(set(failed))
        if pending and dt.datetime.now() < DEADLINE:
            log(f'RETRY-WAIT {len(pending)} failed datetimes; sleep 30s')
            time.sleep(30)
    missing = [t for t in dts if not output_exists(t)]
    if missing:
        reason = 'deadline_reached' if dt.datetime.now() >= DEADLINE or stats['deadline'] > 0 else 'partial_errors'
    else:
        reason = 'all_done'
    write_pull_done(f'{reason} completed={total - len(missing)}/{total} missing={len(missing)}')
    log(f"ARCO-PULL-EXIT reason={reason} ok={stats['ok']} skip={stats['skip']} err={stats['err']} deadline_aborted={stats['deadline']} completed={total - len(missing)}/{total} missing={len(missing)} free={free_gb():.1f}GB")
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
            write_pull_done(f'fatal {type(e).__name__}: {str(e)[:120]}')
        except Exception:
            pass
        raise SystemExit(3)
