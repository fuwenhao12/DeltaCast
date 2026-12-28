"""Generate Pangu background forecasts and profile caches for ARCO 2020 slots.
Inputs: ARCO fields, slot list, and the Pangu ONNX model.
Outputs: background arrays and cached profile arrays."""
import datetime as dt
import hashlib
import json
import os
import sys
import time
import numpy as np
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
ARCO = '/data/deltacast/multibackbone/arco_2020'
SLOTS_JSON = os.path.join(ARCO, 'slots_jan_aug_2020.json')
AIFS_ROLL_DIR = os.path.join(ARCO, 'aifs_roll')
OUT_DIR = os.path.join(ARCO, 'pangu_background')
PROFILES_CACHE_DIR = os.path.join(ARCO, 'profiles')
PANGU_BACKGROUND_DIR = '/data/deltacast/pangu_background'
ONNX_6H = '/data/models/pangu/pangu_weather_6.onnx'
CHECK_JSON = os.path.join(ARCO, 'pangu_check.json')
SOURCES_JSON = os.path.join(OUT_DIR, 'sources.json')
ROWS = slice(200, 321)
COLS = slice(360, 481)
RK = 12
SHAPE = (RK, 6, 121, 121)
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
PL_ARCO = ['geopotential', 'temperature', 'u_component_of_wind', 'v_component_of_wind', 'vertical_velocity', 'specific_humidity']
SFC_ARCO = ['10m_u_component_of_wind', '10m_v_component_of_wind', '2m_dewpoint_temperature', '2m_temperature', 'mean_sea_level_pressure', 'skin_temperature', 'surface_pressure', 'total_column_water', 'volumetric_soil_water_layer_1', 'volumetric_soil_water_layer_2', 'soil_temperature_level_1', 'soil_temperature_level_2']
PL_ARCO_SHORT = ['z', 't', 'u', 'v', 'w', 'q']
PL_UPPER_SHORT = ['z', 'q', 't', 'u', 'v']
PL_UPPER_IDX = [PL_ARCO_SHORT.index(v) for v in PL_UPPER_SHORT]
PL_UPPER_ORDER = [PL_ARCO_SHORT[i] for i in PL_UPPER_IDX]
SFC_SHORT = ['10u', '10v', '2d', '2t', 'msl', 'skt', 'sp', 'tcw', 'swvl1', 'swvl2', 'stl1', 'stl2']
SFC_SURFACE_ORDER = ['msl', '10u', '10v', '2t']
SFC_SURFACE_IDX = [SFC_SHORT.index(v) for v in SFC_SURFACE_ORDER]
CROP_CH = [('t', 850), ('u', 850), ('v', 850), ('q', 850), ('z', 500), ('z', 1000)]
CH_NAMES = ['t850', 'u850', 'v850', 'q850', 'z500', 'z1000']
assert PL_UPPER_IDX == [0, 5, 1, 2, 3], PL_UPPER_IDX
assert SFC_SURFACE_IDX == [4, 0, 1, 3], SFC_SURFACE_IDX

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def nonempty(path):
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False

def valid_background_file(path):
    try:
        if not os.path.exists(path):
            return False
        a = np.load(path, mmap_mode='r')
        if tuple(a.shape) != SHAPE:
            return False
        return bool(np.isfinite(np.asarray(a)).all())
    except Exception:
        return False

def valid_profiles_file(path):
    try:
        if not os.path.exists(path):
            return False
        a = np.load(path, mmap_mode='r')
        if tuple(a.shape) not in ((2, 13, 121, 121), (26, 121, 121)):
            return False
        return bool(np.isfinite(np.asarray(a)).all())
    except Exception:
        return False

def write_json_atomic(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)

def find_aifs_roll(tag):
    cands = [os.path.join(AIFS_ROLL_DIR, f'aifs_roll_{tag}.npy'), os.path.join(AIFS_ROLL_DIR, f"aifs_roll_{tag.replace('_', '')}.npy")]
    for p in cands:
        if nonempty(p):
            return p
    return None

def ensure_symlink(dst, src):
    if os.path.islink(dst) and os.path.realpath(dst) == os.path.realpath(src):
        return False
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + f'.tmp{os.getpid()}'
    if os.path.lexists(tmp):
        os.remove(tmp)
    os.symlink(src, tmp)
    os.replace(tmp, dst)
    return True

def is_symlink_to(dst, src):
    try:
        return os.path.islink(dst) and os.path.realpath(dst) == os.path.realpath(src)
    except OSError:
        return False

def load_aifsinit_bundle(path):
    with np.load(path) as z:
        if 'pl' not in z.files or 'sfc' not in z.files:
            raise ValueError(f'aifsinit missing pl/sfc keys: {z.files}')
        pl = np.asarray(z['pl'])
        sfc = np.asarray(z['sfc'])
    if pl.shape != (6, 13, 721, 1440):
        raise ValueError(f'bad pl shape {pl.shape}')
    if sfc.shape != (12, 721, 1440):
        raise ValueError(f'bad sfc shape {sfc.shape}')
    profiles = np.ascontiguousarray(pl[[1, 5]][:, :, ROWS, COLS], dtype=np.float32)
    upper = np.ascontiguousarray(pl[PL_UPPER_IDX], dtype=np.float32)
    surface = np.ascontiguousarray(sfc[SFC_SURFACE_IDX], dtype=np.float32)
    del pl, sfc
    if not (np.isfinite(upper).all() and np.isfinite(surface).all()):
        raise ValueError(f'non-finite aifsinit input {path}')
    if not np.isfinite(profiles).all():
        raise ValueError(f'non-finite profiles crop {path}')
    return (upper, surface, profiles)

def load_profiles_crop_only(path):
    with np.load(path) as z:
        pl = np.asarray(z['pl'])
    if pl.shape != (6, 13, 721, 1440):
        raise ValueError(f'bad pl shape {pl.shape}')
    profiles = np.ascontiguousarray(pl[[1, 5]][:, :, ROWS, COLS], dtype=np.float32)
    if not np.isfinite(profiles).all():
        raise ValueError(f'non-finite profiles crop {path}')
    return profiles

def cropped6(upper):
    vi = {s: i for i, s in enumerate(PL_UPPER_ORDER)}
    li = {lv: i for i, lv in enumerate(LEVELS)}
    return np.stack([upper[vi[v], li[lv], ROWS, COLS] for v, lv in CROP_CH]).astype(np.float32)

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

def make_sess():
    import onnxruntime as ort
    prov = [('CUDAExecutionProvider', {'gpu_mem_limit': int(34 * 1024 ** 3), 'arena_extend_strategy': 'kSameAsRequested'}), 'CPUExecutionProvider']
    sess = ort.InferenceSession(ONNX_6H, providers=prov)
    got = sess.get_providers()
    log(f'ORT providers requested={prov[0][0]} got={got}')
    if 'CUDAExecutionProvider' not in got:
        raise RuntimeError(f'CUDA provider not active: {got}')
    return sess

def save_profiles_cache(tag, profiles):
    path = os.path.join(PROFILES_CACHE_DIR, f'profile_{tag}.npy')
    if valid_profiles_file(path):
        return False
    os.makedirs(PROFILES_CACHE_DIR, exist_ok=True)
    tmp = path + f'.tmp{os.getpid()}.npy'
    np.save(tmp, profiles.astype(np.float32))
    os.replace(tmp, path)
    return True

def load_existing_check():
    try:
        d = json.load(open(CHECK_JSON))
        if not d.get('pass', False):
            return None
        thr = float(d.get('threshold_t850_rmse', 0.5))
        if float(d.get('t850_rmse', 1000000000.0)) >= thr:
            return None
        ref = d.get('ref_file')
        if not ref or not os.path.exists(ref):
            return None
        if d.get('ref_size') is not None and int(d['ref_size']) != os.path.getsize(ref):
            return None
        return d
    except Exception:
        return None

def main():
    t_all = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PROFILES_CACHE_DIR, exist_ok=True)
    if not os.path.isfile(SLOTS_JSON):
        raise FileNotFoundError(SLOTS_JSON)
    slots = json.load(open(SLOTS_JSON))
    slots.sort(key=lambda s: s['init_iso'])
    log(f"start slots={len(slots)} arco={ARCO} out={OUT_DIR} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    prev_sources = {}
    try:
        if os.path.exists(SOURCES_JSON):
            prev_sources = json.load(open(SOURCES_JSON)).get('slots', {})
    except Exception:
        prev_sources = {}
    items = []
    for s in slots:
        init = dt.datetime.fromisoformat(s['init_iso'])
        prev = dt.datetime.fromisoformat(s['prev_iso'])
        tag = init.strftime('%Y%m%d_%H')
        roll = find_aifs_roll(tag)
        if roll is None:
            continue
        items.append({'slot': tag, 'ds': tag[:8], 'hh': tag[9:11], 'init': init, 'prev': prev, 'prev_tag': prev.strftime('%Y%m%d_%H'), 'aifs_roll': roll, 'prev_path': os.path.join(PANGU_BACKGROUND_DIR, f'background_roll_{tag}.npy'), 'dst': os.path.join(OUT_DIR, f'background_roll_{tag}.npy'), 'aifsinit': os.path.join(ARCO, f'aifsinit_{tag}.npz'), 'status': '', 'source': ''})
    log(f'slots_with_aifs_roll={len(items)} (of {len(slots)})')
    pending_infer, existing_local, reused_existing = ([], [], [])
    for it in items:
        dst, prev_path = (it['dst'], it['prev_path'])
        if valid_background_file(prev_path):
            ensure_symlink(dst, prev_path)
            it['status'] = 'reused_existing'
            it['source'] = 'pangu_background'
            reused_existing.append(it)
        elif valid_background_file(dst):
            prev = prev_sources.get(it['slot'], {})
            src = prev.get('source') or ('pangu_background' if is_symlink_to(dst, prev_path) else 'arco_aifsinit')
            it['status'] = 'existing_local'
            it['source'] = src
            existing_local.append(it)
        elif not nonempty(it['aifsinit']):
            it['status'] = 'missing_aifsinit'
            it['source'] = 'missing'
            log(f"[MISSING-AIFSINIT] {it['slot']} no background_roll_5y and no {it['aifsinit']}")
        else:
            it['status'] = 'pending_infer'
            it['source'] = 'arco_aifsinit'
            pending_infer.append(it)
    log(f"plan reuse_old={len(reused_existing)} existing_local={len(existing_local)} pending_infer={len(pending_infer)} missing_aifsinit={sum((1 for it in items if it['status'] == 'missing_aifsinit'))}")
    profiles_needed = set()
    for it in items:
        previous_profiles = f"/data/deltacast/profiles/profile_{it['slot']}.npy"
        profiles_cache_path = os.path.join(PROFILES_CACHE_DIR, f"profile_{it['slot']}.npy")
        if not valid_profiles_file(previous_profiles) and (not valid_profiles_file(profiles_cache_path)):
            profiles_needed.add(it['slot'])
    log(f'profiles_cache_needed={len(profiles_needed)} tags={sorted(profiles_needed)[:8]}')
    existing_check = load_existing_check()
    need_verify = existing_check is None
    val_item = None
    if need_verify:
        roll_slot_tags = {it['slot'] for it in items}
        all_tags = [dt.datetime.fromisoformat(x['init_iso']).strftime('%Y%m%d_%H') for x in slots]
        for tag in [t for t in all_tags if t in roll_slot_tags] + [t for t in all_tags if t not in roll_slot_tags]:
            aif = os.path.join(ARCO, f'aifsinit_{tag}.npz')
            prev_path = os.path.join(PANGU_BACKGROUND_DIR, f'background_roll_{tag}.npy')
            if nonempty(aif) and valid_background_file(prev):
                val_item = {'slot': tag, 'aifsinit': aif, 'prev_path': prev_path}
                break
        if val_item is None:
            if pending_infer:
                log('VALIDATION-BLOCKED: no slot with both aifsinit and pangu_background; refusing bulk inference')
                return 3
            log('VALIDATION-SKIPPED: no aifsinit+pangu_background slot found (no inference required)')
        else:
            log(f"VALIDATION will run fresh 12-step inference on slot={val_item['slot']} and compare with {val_item['prev_path']}")
    need_session = bool(pending_infer) or (need_verify and val_item is not None)
    sess = None
    check = existing_check
    if need_session:
        sess = make_sess()
    if need_verify and val_item is not None:
        tag = val_item['slot']
        t0 = time.time()
        upper, surface, profiles_crop = load_aifsinit_bundle(val_item['aifsinit'])
        if tag in profiles_needed and (not valid_profiles_file(os.path.join(PROFILES_CACHE_DIR, f'profile_{tag}.npy'))):
            save_profiles_cache(tag, profiles_crop)
        arr = run_12(sess, upper, surface)
        del upper, surface, profiles_crop
        ref = np.load(val_item['prev_path']).astype(np.float32)
        if tuple(ref.shape) != SHAPE:
            raise RuntimeError(f"bad pangu_background shape {ref.shape}: {val_item['prev_path']}")
        diff = arr - ref
        per_ch_rmse = [float(np.sqrt(np.mean(diff[:, c] ** 2))) for c in range(6)]
        t850_rmse = per_ch_rmse[0]
        check = {'slot': tag, 'mode': 'arco_aifsinit_vs_pangu_background', 'aifsinit': val_item['aifsinit'], 'aifsinit_size': int(os.path.getsize(val_item['aifsinit'])), 'ref_file': val_item['prev_path'], 'ref_size': int(os.path.getsize(val_item['prev_path'])), 'ref_sha256': sha256_of(val_item['prev_path']), 'shape': list(arr.shape), 'finite': bool(np.isfinite(arr).all()), 'max_abs_diff': float(np.abs(diff).max()), 'rmse_per_channel': {n: per_ch_rmse[i] for i, n in enumerate(CH_NAMES)}, 'rmse_per_channel_list': per_ch_rmse, 't850_rmse': t850_rmse, 'z500_rmse': per_ch_rmse[4], 'overall_rmse': float(np.sqrt(np.mean(diff ** 2))), 'threshold_t850_rmse': 0.5, 'pass': bool(t850_rmse < 0.5), 'channel_map': {'pl_arco_order': PL_ARCO_SHORT, 'pl_upper_order': PL_UPPER_ORDER, 'pl_upper_idx': PL_UPPER_IDX, 'sfc_arco_order': SFC_SHORT, 'sfc_surface_order': SFC_SURFACE_ORDER, 'sfc_surface_idx': SFC_SURFACE_IDX, 'levels': LEVELS}, 'providers': list(sess.get_providers()), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_s': round(time.time() - t0, 2)}
        write_json_atomic(CHECK_JSON, check)
        log('PANGU-CHECK ' + json.dumps({k: check[k] for k in ('slot', 'max_abs_diff', 't850_rmse', 'z500_rmse', 'overall_rmse', 'pass')}))
        if not check['pass']:
            log(f'VALIDATION-FAIL t850_rmse={t850_rmse:.4f} >= 0.5 -> exit(3)')
            sys.exit(3)
    elif check is not None:
        log(f"existing pangu_check.json valid for slot={check.get('slot')} t850_rmse={check.get('t850_rmse')}; skip fresh verify")
    if pending_infer:
        log(f'inference start n={len(pending_infer)}')
        n_ok = n_err = 0
        for i, it in enumerate(pending_infer):
            tag = it['slot']
            dst = it['dst']
            if valid_background_file(dst):
                continue
            t0 = time.time()
            try:
                upper, surface, profiles_crop = load_aifsinit_bundle(it['aifsinit'])
                if tag in profiles_needed and (not valid_profiles_file(os.path.join(PROFILES_CACHE_DIR, f'profile_{tag}.npy'))):
                    save_profiles_cache(tag, profiles_crop)
                t_load = time.time() - t0
                ti = time.time()
                arr = run_12(sess, upper, surface)
                t_inf = time.time() - ti
                del upper, surface, profiles_crop
                tmp = dst + '.tmp.npy'
                np.save(tmp, arr)
                os.replace(tmp, dst)
                it['status'] = 'generated'
                it['source'] = 'arco_aifsinit'
                n_ok += 1
                log(f'[{i + 1}/{len(pending_infer)}] {tag} done load={t_load:.1f}s inf={t_inf:.1f}s shape={arr.shape} t850_mean={float(arr[:, 0].mean()):.1f} z500_mean={float(arr[:, 4].mean()):.0f} elapsed={time.time() - t_all:.0f}s')
            except Exception as e:
                n_err += 1
                it['status'] = 'infer_error'
                it['source'] = 'missing'
                log(f'[INFER-ERR] {i + 1}/{len(pending_infer)} {tag}: {repr(e)[:300]}')
        log(f'inference done ok={n_ok} err={n_err}')
    n_profiles_new = 0
    for tag in sorted(profiles_needed):
        profiles_cache_path = os.path.join(PROFILES_CACHE_DIR, f'profile_{tag}.npy')
        if valid_profiles_file(profiles_cache_path):
            continue
        aif = os.path.join(ARCO, f'aifsinit_{tag}.npz')
        if not nonempty(aif):
            log(f'[PROFILES-CACHE-MISS] {tag}: aifsinit missing')
            continue
        try:
            save_profiles_cache(tag, load_profiles_crop_only(aif))
            n_profiles_new += 1
            log(f'[PROFILES-CACHE] {tag} -> {profiles_cache_path}')
        except Exception as e:
            log(f'[PROFILES-CACHE-ERR] {tag}: {repr(e)[:200]}')
    log(f'profiles_cache_written_this_run={n_profiles_new} total_needed={len(profiles_needed)}')
    entries = {}
    counts = {'reused_existing': 0, 'existing_local': 0, 'generated': 0, 'missing_aifsinit': 0, 'pending_infer': 0, 'infer_error': 0}
    for it in items:
        is_valid = bool(valid_background_file(it['dst']))
        if not is_valid:
            it['source'] = 'missing'
            it['status'] = it['status'] if it['status'] in ('missing_aifsinit', 'pending_infer', 'infer_error') else 'missing'
        counts[it['status']] = counts.get(it['status'], 0) + 1
        entries[it['slot']] = {'slot': it['slot'], 'file': os.path.basename(it['dst']), 'aifs_roll': it['aifs_roll'], 'source': it['source'], 'status': it['status'], 'src': it['prev_path'] if it['source'] == 'pangu_background' else it['aifsinit'], 'valid': is_valid, 'size': int(os.path.getsize(it['dst'])) if is_valid else None}
    done_tags = {it['slot'] for it in items if valid_background_file(it['dst'])}
    log(f'backgrounds done={len(done_tags)}/{len(items)} counts={counts}')
    protected = set()
    for s in slots:
        init = dt.datetime.fromisoformat(s['init_iso'])
        prev = dt.datetime.fromisoformat(s['prev_iso'])
        tag = init.strftime('%Y%m%d_%H')
        if tag not in done_tags:
            protected.add(init.strftime('%Y%m%d_%H'))
            protected.add(prev.strftime('%Y%m%d_%H'))
    removed, skipped_protected = ([], [])
    freed_bytes = 0
    removed_set = set()
    for it in items:
        if it['slot'] not in done_tags:
            continue
        for dt_tag in (it['slot'], it['prev_tag']):
            if dt_tag in protected:
                if dt_tag not in skipped_protected:
                    skipped_protected.append(dt_tag)
                continue
            for prefix in ('aifsinit_', 'n320_'):
                p = os.path.join(ARCO, f'{prefix}{dt_tag}.npz')
                if p in removed_set or not os.path.exists(p):
                    continue
                try:
                    sz = os.path.getsize(p)
                    os.remove(p)
                    removed_set.add(p)
                    freed_bytes += sz
                    removed.append(p)
                except OSError as e:
                    log(f'[TEMP-REMOVAL-WARN] {p}: {repr(e)[:160]}')
    log(f'TEMP-REMOVAL removed_files={len(removed)} freed_gb={freed_bytes / 1024 ** 3:.2f} protected_dts={len(protected)} skipped_protected={len(skipped_protected)}')
    manifest = {'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'arco': ARCO, 'outdir': OUT_DIR, 'channel_map': {'pl_arco_short': PL_ARCO_SHORT, 'pl_upper_short': PL_UPPER_ORDER, 'pl_upper_idx': PL_UPPER_IDX, 'sfc_short': SFC_SHORT, 'sfc_surface_order': SFC_SURFACE_ORDER, 'sfc_surface_idx': SFC_SURFACE_IDX, 'crop_rows': [ROWS.start, ROWS.stop], 'crop_cols': [COLS.start, COLS.stop]}, 'slots_total': len(slots), 'slots_with_aifs_roll': len(items), 'counts': counts, 'done_bg_slots': len(done_tags), 'profiles_cache_needed': len(profiles_needed), 'check': {k: check.get(k) for k in ('slot', 't850_rmse', 'pass', 'ref_file')} if isinstance(check, dict) else None, 'temp_removal': {'removed_files': len(removed), 'freed_bytes': freed_bytes, 'protected_datetimes': len(protected), 'sample_removed': removed[:12]}, 'slots': entries}
    write_json_atomic(SOURCES_JSON, manifest)
    log(f"PANGU-BG-DONE slots_total={len(slots)} roll_slots={len(items)} done_bg={len(done_tags)} reused_existing={counts.get('reused_existing', 0)} generated={counts.get('generated', 0)} existing={counts.get('existing_local', 0)} missing={counts.get('missing_aifsinit', 0) + counts.get('infer_error', 0)} check_pass={bool(isinstance(check, dict) and check.get('pass'))} elapsed={time.time() - t_all:.0f}s")
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
