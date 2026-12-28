"""Shared utilities for splits, normalization, terrain features, slots, and paths.
Inputs: split JSON files, five-year archive, and slot lists.
Outputs: validated splits, arrays, and model input builders."""
import datetime as dt
import hashlib
import json
import os
import time
import numpy as np
DATA_ROOT = '/data/deltacast/southwest_china'
SCRIPT_ROOT = '/root/deltacast'
TRAIN_SLOTS_FILE = f'{SCRIPT_ROOT}/slots_train.json'
VAL_SLOTS_FILE = f'{SCRIPT_ROOT}/slots_val.json'
TEST_SLOTS_FILE = f'{SCRIPT_ROOT}/slots_test.json'
FINAL_DIR = '/data/deltacast/era5_archive'
META_FILE = f'{FINAL_DIR}/meta_five_year.json'
ALL_DATA = f'{FINAL_DIR}/all_data_five_year.npy'
BACKGROUND_DIR = '/data/deltacast/pangu_background'
PROFILES_DIR = '/data/deltacast/profiles'
LAND = '/data/deltacast/land_surface'
LUT_PATH = '/data/deltacast/terrain/directional_barrier.npy'
CKPT_ROOT = f'{DATA_ROOT}/ckpt'
STAGE1_CKPT = f'{CKPT_ROOT}/stage1_seed1701/checkpoint.pt'
STAGE1_POOL = f'{DATA_ROOT}/stage1_pool'
NORM_FILE = f'{DATA_ROOT}/norm_southwest_china.json'
EXPECTED_SPLIT_SIZES = {'train': 1024, 'val': 428, 'test': 519}
CHANNELS = ['t850', 'u850', 'v850', 'q850', 'z500', 'z1000']
H = 121
W = 121
N_PIXELS = H * W
NORM_SCOPE = 'train_slots_init_frames_only'

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def _read_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_slots(path):
    obj = _read_json(path)
    if isinstance(obj, dict):
        for key in ('slots', 'pool', 'train_slots', 'val_slots'):
            if key in obj:
                obj = obj[key]
                break
        else:
            raise ValueError(f'cannot find slot list in {path}: keys={list(obj)[:10]}')
    slots = [int(x) for x in obj]
    assert len(slots) > 0, f'empty slot list: {path}'
    assert len(set(slots)) == len(slots), f'duplicate slots in {path}'
    return slots

def load_meta():
    meta = _read_json(META_FILE)
    for k in ('days', 'hours', 'mask'):
        assert k in meta, f'meta missing {k}'
    return meta

def slot_datetime(k, meta):
    days, hours = (meta['days'], meta['hours'])
    k = int(k)
    assert 0 <= k < len(days) * 4, f'slot out of range: {k}'
    d, p = divmod(k, 4)
    ds = str(days[d])
    return dt.datetime(int(ds[:4]), int(ds[4:6]), int(ds[6:8])) + dt.timedelta(hours=int(hours[p]))

def validate_splits(meta=None):
    if meta is None:
        meta = load_meta()
    tr = load_slots(TRAIN_SLOTS_FILE)
    va = load_slots(VAL_SLOTS_FILE)
    te = load_slots(TEST_SLOTS_FILE)
    assert len(tr) == EXPECTED_SPLIT_SIZES['train'], (len(tr), EXPECTED_SPLIT_SIZES['train'])
    assert len(va) == EXPECTED_SPLIT_SIZES['val'], (len(va), EXPECTED_SPLIT_SIZES['val'])
    assert len(te) == EXPECTED_SPLIT_SIZES['test'], (len(te), EXPECTED_SPLIT_SIZES['test'])
    s_tr, s_va, s_te = (set(tr), set(va), set(te))
    ov_tv, ov_tt, ov_vt = (s_tr & s_va, s_tr & s_te, s_va & s_te)
    assert len(ov_tv) == 0, f'train/val overlap: {sorted(ov_tv)[:10]}'
    assert len(ov_tt) == 0, f'train/test overlap: {sorted(ov_tt)[:10]}'
    assert len(ov_vt) == 0, f'val/test overlap: {sorted(ov_vt)[:10]}'
    for name, slots in (('train', tr), ('val', va), ('test', te)):
        dts = [slot_datetime(k, meta) for k in slots]
        assert all((dts[i] < dts[i + 1] for i in range(len(dts) - 1))), f'{name} slot file is not strictly increasing in time'
    tr_dt = [slot_datetime(k, meta) for k in tr]
    va_dt = [slot_datetime(k, meta) for k in va]
    te_dt = [slot_datetime(k, meta) for k in te]
    assert max(tr_dt) < min(va_dt), f'not strictly ordered: max(train)={max(tr_dt)} min(val)={min(va_dt)}'
    assert max(va_dt) < min(te_dt), f'not strictly ordered: max(val)={max(va_dt)} min(test)={min(te_dt)}'
    return {'meta': meta, 'train': tr, 'val': va, 'test': te, 'train_file': TRAIN_SLOTS_FILE, 'val_file': VAL_SLOTS_FILE, 'test_file': TEST_SLOTS_FILE, 'sizes': {'train': len(tr), 'val': len(va), 'test': len(te)}, 'overlaps': {'train_val': 0, 'train_test': 0, 'val_test': 0}, 'first_dt': {'train': tr_dt[0].strftime('%Y-%m-%d %H:%M'), 'val': va_dt[0].strftime('%Y-%m-%d %H:%M'), 'test': te_dt[0].strftime('%Y-%m-%d %H:%M')}, 'last_dt': {'train': tr_dt[-1].strftime('%Y-%m-%d %H:%M'), 'val': va_dt[-1].strftime('%Y-%m-%d %H:%M'), 'test': te_dt[-1].strftime('%Y-%m-%d %H:%M')}}

def background_path(k, meta):
    d, p = divmod(int(k), 4)
    days, hours = (meta['days'], meta['hours'])
    return f'{BACKGROUND_DIR}/background_roll_{days[d]}_{int(hours[p]):02d}.npy'

def profiles_path(k, meta):
    d, p = divmod(int(k), 4)
    days, hours = (meta['days'], meta['hours'])
    return f'{PROFILES_DIR}/profile_{days[d]}_{int(hours[p]):02d}.npy'

def valid_kl(kl, meta, ch_mm):
    days, mask = (meta['days'], meta['mask'])
    n_days = len(days)
    kl = int(kl)
    if not 0 <= kl < n_days * 4:
        return False
    d, p = divmod(kl, 4)
    d = min(d, n_days - 1)
    if str(mask[d]) != '1':
        return False
    return bool(np.isfinite(np.asarray(ch_mm[d, :, p])).all())

def _validate_norm_object(norm, require_scope=True):
    assert isinstance(norm, dict), 'norm must be a dict'
    mu = np.asarray(norm.get('mu', []), dtype=np.float64)
    sd = np.asarray(norm.get('sd', []), dtype=np.float64)
    assert mu.shape == (6,) and sd.shape == (6,), f'bad norm shapes mu={mu.shape} sd={sd.shape}'
    assert np.isfinite(mu).all() and np.isfinite(sd).all(), 'non-finite norm values'
    assert (sd > 0).all(), f'non-positive sd: {sd}'
    if require_scope:
        assert int(norm.get('n_slots', -1)) == 1024, f"norm not from 1024 slots: {norm.get('n_slots')}"
        assert norm.get('scope') == NORM_SCOPE, f"unexpected norm scope: {norm.get('scope')}"
        if 'train_slots_sha256' in norm:
            cur = sha256_file(TRAIN_SLOTS_FILE)
            assert str(norm['train_slots_sha256']) == cur, 'norm train_slots_sha256 mismatch'
    return (mu, sd)

def ensure_norm(force=False, verbose=True):
    if os.path.exists(NORM_FILE) and (not force):
        norm = _read_json(NORM_FILE)
        _validate_norm_object(norm, require_scope=True)
        if verbose:
            log(f"norm_southwest_china validated (existing): {NORM_FILE} scope={norm.get('scope')} n_slots={norm.get('n_slots')}")
        return norm
    splits = validate_splits()
    meta = splits['meta']
    train_slots = splits['train']
    ch_mm = np.load(ALL_DATA, mmap_mode='r')
    sum_c = np.zeros(6, dtype=np.float64)
    sumsq_c = np.zeros(6, dtype=np.float64)
    cnt_c = np.zeros(6, dtype=np.int64)
    t0 = time.time()
    for i, k in enumerate(train_slots):
        d, p = divmod(int(k), 4)
        a = np.asarray(ch_mm[d, :, p], dtype=np.float64)
        fin = np.isfinite(a)
        if fin.all():
            sum_c += a.sum(axis=(1, 2))
            sumsq_c += np.square(a).sum(axis=(1, 2))
            cnt_c += a.shape[1] * a.shape[2]
        else:
            a0 = np.where(fin, a, 0.0)
            sum_c += a0.sum(axis=(1, 2))
            sumsq_c += np.square(a0).sum(axis=(1, 2))
            cnt_c += fin.sum(axis=(1, 2))
        if (i + 1) % 256 == 0 or i + 1 == len(train_slots):
            log(f'norm_southwest_china accumulation {i + 1}/{len(train_slots)} ({time.time() - t0:.1f}s)')
    assert (cnt_c > 0).all(), f'empty channel in train norm: {cnt_c.tolist()}'
    mu = sum_c / cnt_c
    var = sumsq_c / cnt_c - mu * mu
    sd = np.sqrt(np.maximum(var, 0.0))
    assert np.isfinite(mu).all() and np.isfinite(sd).all() and (sd > 0).all(), 'bad computed norm'
    norm = {'mu': [float(x) for x in mu], 'sd': [float(x) for x in sd], 'channels': CHANNELS, 'scope': NORM_SCOPE, 'description': 'Only the initialization-time frame (k) of each of the 1024 chronological training slots is used; all 6 channels and finite pixels only. No validation or test frame contributes.', 'source_all_data': ALL_DATA, 'train_slots_file': TRAIN_SLOTS_FILE, 'train_slots_sha256': sha256_file(TRAIN_SLOTS_FILE), 'n_slots': len(train_slots), 'n_frames': len(train_slots), 'pixels_per_frame': N_PIXELS, 'counts_per_channel': [int(x) for x in cnt_c.tolist()], 'created_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    os.makedirs(os.path.dirname(NORM_FILE), exist_ok=True)
    tmp = NORM_FILE + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(norm, f, indent=1, ensure_ascii=False)
    os.replace(tmp, NORM_FILE)
    assert os.path.exists(NORM_FILE)
    if verbose:
        for c, m, s, n in zip(CHANNELS, norm['mu'], norm['sd'], norm['counts_per_channel']):
            log(f'norm_southwest_china channel {c:5s}: mu={m:.10g} sd={s:.10g} n={n}')
        log(f'wrote {NORM_FILE} (scope={NORM_SCOPE}, n_slots={len(train_slots)})')
    return norm

def build_static_terrain(train_slots=None, meta=None, ch_mm=None, verbose=True):
    if meta is None or train_slots is None or ch_mm is None:
        splits = validate_splits()
        meta = splits['meta'] if meta is None else meta
        train_slots = splits['train'] if train_slots is None else train_slots
        ch_mm = np.load(ALL_DATA, mmap_mode='r') if ch_mm is None else ch_mm
    zsum = np.zeros((H, W), dtype=np.float64)
    zcnt = 0
    for k in train_slots:
        d, p = divmod(int(k), 4)
        a = np.asarray(ch_mm[d, 5, p], dtype=np.float64)
        fin = np.isfinite(a)
        if fin.any():
            zsum += np.where(fin, a, 0.0)
            zcnt += 1
    assert zcnt > 0, 'no finite train z1000 frames for static terrain'
    zc = (zsum / zcnt).astype(np.float32)
    dem = ((zc - zc.mean()) / (zc.std() + 1e-06)).astype(np.float32)
    gy, gx = np.gradient(dem)
    static = np.stack([dem, gx * 10, gy * 10]).astype(np.float32)
    digest = hashlib.sha256(static.tobytes()).hexdigest()
    if verbose:
        log(f'static terrain built from {len(train_slots)} train slots only (used_frames={zcnt}); sha256={digest[:16]}...')
    return (static, digest)

def main():
    t0 = time.time()
    splits = validate_splits()
    log('split validation PASS')
    log(f"train n={splits['sizes']['train']} {splits['first_dt']['train']} .. {splits['last_dt']['train']} file={TRAIN_SLOTS_FILE}")
    log(f"val   n={splits['sizes']['val']} {splits['first_dt']['val']} .. {splits['last_dt']['val']} file={VAL_SLOTS_FILE}")
    log(f"test n={splits['sizes']['test']} {splits['first_dt']['test']} .. {splits['last_dt']['test']} file={TEST_SLOTS_FILE}")
    log(f"overlaps train_val={splits['overlaps']['train_val']} train_test={splits['overlaps']['train_test']} val_test={splits['overlaps']['val_test']}")
    log(f"strict order PASS: max(train)={splits['last_dt']['train']} < min(val)={splits['first_dt']['val']} < min(test)={splits['first_dt']['test']}")
    norm = ensure_norm()
    for c, m, s in zip(CHANNELS, norm['mu'], norm['sd']):
        log(f'norm_southwest_china[{c}] mu={m:.10g} sd={s:.10g}')
    log(f'COMMON-1024-DONE elapsed={time.time() - t0:.1f}s norm={NORM_FILE}')
if __name__ == '__main__':
    main()
