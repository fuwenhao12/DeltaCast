"""Evaluate Pangu and AIFS model families on the 2020 AIFS splits.
Inputs: AIFS rollouts, truth arrays, split metadata, and checkpoints.
Outputs: JSON and NPZ summaries; produces the multi-model comparison in Table 2."""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import sys
import time
import types
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch
from torch import nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train'))
from terrain_backbone import TerrainBackbone
ap = argparse.ArgumentParser(description='Evaluate Pangu and AIFS model families on the 2020 AIFS splits.')
ap.add_argument('--mode', choices=['full_year_2020', 'summer_2020'], required=True, help='run mode')
ap.add_argument('--threads', type=int, default=16, help='CPU thread count')
ap.add_argument('--B', type=int, default=1000, help='bootstrap resamples')
ap.add_argument('--rng', type=int, default=20261219, help='random seed')
args = ap.parse_args()
MODE = args.mode
B = int(args.B)
RNG_SEED = int(args.rng)
torch.set_num_threads(args.threads)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass
FINAL = '/data/deltacast/era5_archive'
AIFS_DIR = '/data/deltacast/aifs_roll'
BACKGROUND_DIR = '/data/deltacast/pangu_background'
PROFILES_DIR = '/data/deltacast/profiles'
LAND = '/data/deltacast/land_surface'
ARCO = os.environ.get('AIFS_2020_ROOT', '/data/deltacast/multibackbone/arco_2020')
CKPTDIR = os.path.join(ARCO, 'checkpoints')
LOGDIR = os.path.join(ARCO, 'logs')
OUT_JSON = os.path.join(ARCO, f'eval_{MODE}.json')
OUT_TXT = os.path.join(ARCO, f'eval_{MODE}.txt')
OUT_NPZ = os.path.join(ARCO, f'per_slot_totals_{MODE}.npz')
LINEAR_PANGU_FILE = '/data/deltacast/baseline/static_fit.npz'
AIFS_ADAPTATION_ROOT = '/data/deltacast/multibackbone/aifs_adaptation'
DEC = os.path.join(AIFS_ADAPTATION_ROOT, 'december_2020')
PANGU_BACKGROUND_DEC = os.path.join(DEC, 'pangu_background')
PROFILES_DEC = os.path.join(DEC, 'profiles')
LAND_DEC = os.path.join(DEC, 'land')
TRUTH_DEC_FILE = os.path.join(DEC, 'truth.npy')
VALID_DEC_FILE = os.path.join(DEC, 'truth_valid.npy')
DATA_CHECK = os.path.join(DEC, 'data_check.json')
START_DEC = dt.datetime(2020, 9, 1, 0)
T_GRID_DEC = 492
SEEDS = [1701, 2701, 3701]
RK = 12
NP = 121 * 121
SHAPE = (RK, 6, 121, 121)
LVARS = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
PREFIXED_SINGLE = ['pangu', 'deltacast_pangu_ens', 'blend_linear_pangu', 'aifs_backbone', 'deltacast_aifs_stage1', 'deltacast_aifs_cascade']
SINGLE_BB_ALL = ['pangu', 'linear_pangu', 'deltacast_pangu_ens', 'blend_linear_pangu', 'aifs_backbone', 'linear_aifs', 'deltacast_aifs_stage1', 'deltacast_aifs_cascade'] + [f'aifs_stage1_seed{s}' for s in SEEDS] + [f'aifs_cascade_seed{s}' for s in SEEDS]
MODEL_NAMES = ['pangu', 'linear_pangu', 'deltacast_pangu_ens', 'blend_linear_pangu', 'aifs_backbone', 'linear_aifs'] + [f'aifs_stage1_seed{s}' for s in SEEDS] + ['deltacast_aifs_stage1'] + [f'aifs_cascade_seed{s}' for s in SEEDS] + ['deltacast_aifs_cascade'] + ['avg_three', 'avg_pangu_aifs', 'avg_blend_aifs']

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def write_json_atomic(path, obj):
    tmp = path + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)

def nonempty(path):
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False

def valid_npy_shape(path, shape):
    try:
        if not nonempty(path):
            return False
        a = np.load(path, mmap_mode='r')
        return tuple(a.shape) == tuple(shape)
    except Exception:
        return False

def valid_background_file(path, shape=SHAPE, check_finite=True):
    try:
        if not os.path.exists(path):
            return False
        a = np.load(path, mmap_mode='r')
        if tuple(a.shape) != tuple(shape):
            return False
        if check_finite and (not bool(np.isfinite(np.asarray(a)).all())):
            return False
        return True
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
meta = json.load(open(os.path.join(FINAL, 'meta_five_year.json')))
norm = json.load(open(os.path.join(FINAL, 'norm_five_year.json')))
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
CH = np.load(os.path.join(FINAL, 'all_data_five_year.npy'), mmap_mode='r')
mu64 = np.asarray(norm['mu'], np.float64).reshape(6, 1, 1)
sd64 = np.asarray(norm['sd'], np.float64).reshape(6, 1, 1)
mu_np = np.asarray(norm['mu'], np.float32).reshape(6, 1, 1)
sd_np = np.asarray(norm['sd'], np.float32).reshape(6, 1, 1)
mu_t = torch.tensor(norm['mu'], dtype=torch.float32).view(6, 1, 1)
sd_t = torch.tensor(norm['sd'], dtype=torch.float32).view(6, 1, 1)
ONES = np.ones((1, NP), np.float64)

def truth_at_five_year_frame(kl):
    if kl < 0 or kl >= T:
        return None
    d, p = divmod(kl, 4)
    d = min(d, N - 1)
    if mask[d] != '1':
        return None
    a = np.asarray(CH[d, :, p], np.float64)
    if not np.isfinite(a).all():
        return None
    return a

def normalized_frame_five_year(k):
    d, p = divmod(k, 4)
    return (np.asarray(CH[d, :, p], np.float32) - mu_np) / sd_np

def parse_tag(tag):
    if '_' in tag:
        ds, hh = tag.split('_')
        return (ds, int(hh))
    return (tag[:8], int(tag[8:10]))

def arco_roll_path(tag):
    cands = [os.path.join(ARCO, 'aifs_roll', f'aifs_roll_{tag}.npy'), os.path.join(ARCO, 'aifs_roll', f"aifs_roll_{tag.replace('_', '')}.npy")]
    for p in cands:
        if valid_npy_shape(p, SHAPE):
            return p
    return None

def load_cpu_eval_common():
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval_common.py'), encoding='utf-8').read()
    assert 'DEV = "cuda"' in src
    src = src.replace('DEV = "cuda"', 'DEV = "cpu"', 1)
    mod = types.ModuleType('eval_common_cpu')
    mod.__file__ = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval_common.py')
    sys.modules['eval_common_cpu'] = mod
    exec(compile(src, 'eval_common_cpu', 'exec'), mod.__dict__)
    return mod

def collect_pool():
    pool, excluded_arco = ([], [])
    slots_path = os.path.join(ARCO, 'slots_jan_aug_2020.json')
    if not os.path.isfile(slots_path):
        raise FileNotFoundError(slots_path)
    for s in json.load(open(slots_path)):
        init = dt.datetime.fromisoformat(s['init_iso'])
        tag = init.strftime('%Y%m%d_%H')
        ds, hh = (tag[:8], int(tag[9:11]))
        if not '20200101' <= ds <= '20200831':
            continue
        roll = arco_roll_path(tag)
        background = os.path.join(ARCO, 'pangu_background', f'background_roll_{ds}_{hh:02d}.npy')
        if roll is None or not valid_npy_shape(background, SHAPE):
            excluded_arco.append({'tag': tag, 'reason': 'missing_aifs_roll' if roll is None else 'missing_pangu_background'})
            continue
        if ds not in days or hh not in hours:
            excluded_arco.append({'tag': tag, 'reason': 'not_in_meta_timeline'})
            continue
        k = days.index(ds) * 4 + hours.index(hh)
        pool.append({'k': int(k), 'ds': ds, 'hh': int(hh), 'tag': tag, 'datetime': f'{ds[:4]}-{ds[4:6]}-{ds[6:8]}T{hh:02d}', 'path': roll, 'source': 'arco_2020'})
    n_arco = len(pool)
    n_aifs = 0
    for path in sorted(glob.glob(f'{AIFS_DIR}/aifs_roll_*.npy')):
        tag = os.path.basename(path)[len('aifs_roll_'):-4]
        ds, hh = parse_tag(tag)
        if not '20200901' <= ds <= '20201231':
            continue
        if ds not in days or hh not in hours:
            continue
        if not valid_npy_shape(path, SHAPE):
            continue
        k = days.index(ds) * 4 + hours.index(hh)
        pool.append({'k': int(k), 'ds': ds, 'hh': int(hh), 'tag': f'{ds}_{hh:02d}', 'datetime': f'{ds[:4]}-{ds[4:6]}-{ds[6:8]}T{hh:02d}', 'path': path, 'source': 'aifs_roll_2020'})
        n_aifs += 1
    pool.sort(key=lambda r: r['k'])
    ks = [r['k'] for r in pool]
    assert len(ks) == len(set(ks)), 'duplicate k in pool'
    return (pool, n_arco, n_aifs, excluded_arco)
pool, n_pool_arco, n_pool_aifs, arco_excluded = collect_pool()
if MODE == 'full_year_2020':
    train_recs = [r for r in pool if r['ds'] <= '20200630' or '20200901' <= r['ds'] <= '20201031']
    val_recs = [r for r in pool if '20201101' <= r['ds'] <= '20201130']
    split_test_region = [r for r in pool if r['ds'] >= '20201201']
else:
    train_recs = [r for r in pool if r['ds'] <= '20200531']
    val_recs = [r for r in pool if '20200601' <= r['ds'] <= '20200630']
    split_test_region = [r for r in pool if '20200701' <= r['ds'] <= '20200831']
tr_k = {r['k'] for r in train_recs}
va_k = {r['k'] for r in val_recs}
te_k = {r['k'] for r in split_test_region}
assert not tr_k & va_k and (not tr_k & te_k) and (not va_k & te_k), 'training split overlap'
assert len(train_recs) > 0
log(f'[split] mode={MODE} pool={len(pool)} arco={n_pool_arco} aifs={n_pool_aifs} train={len(train_recs)} val={len(val_recs)} split_test_region={len(split_test_region)} overlaps=0 arco_excluded={len(arco_excluded)}')

def fit_linear_ridge(recs):
    XtX = np.zeros((RK, NP, 13, 13), np.float64)
    Xty = np.zeros((RK, NP, 13, 6), np.float64)
    ntr = np.zeros(RK, np.int64)
    for rec in recs:
        raw = np.load(rec['path']).astype(np.float64)
        background_norm = (raw - mu64[None]) / sd64[None]
        b0 = background_norm[0].reshape(6, NP)
        for l in range(RK):
            tr = truth_at_five_year_frame(rec['k'] + 1 + l)
            if tr is None:
                continue
            trn = (tr - mu64) / sd64
            b = background_norm[l].reshape(6, NP)
            dn = (trn - background_norm[l]).reshape(6, NP)
            features_13 = np.concatenate([b, b - b0, ONES], axis=0)
            XtX[l] += np.einsum('fn,gn->nfg', features_13, features_13, optimize=True)
            Xty[l] += np.einsum('fn,cn->nfc', features_13, dn, optimize=True)
            ntr[l] += 1
    lam = 0.001 * np.trace(XtX, axis1=-2, axis2=-1).mean() / 13.0
    W = np.linalg.solve(XtX + lam * np.eye(13)[None, None], Xty)
    return (W.reshape(RK, 121, 121, 13, 6), float(lam), ntr.tolist())
log(f'fit linear_aifs (13-feature ridge) on {len(train_recs)} {MODE} train slots ONLY ...')
t0 = time.time()
W_A, lam_A, ntr_A = fit_linear_ridge(train_recs)
W_A16 = W_A.reshape(RK, NP, 13, 6).astype(np.float64)
log(f'linear fit done ({time.time() - t0:.0f}s): lam_A={lam_A:.9g} ntr={ntr_A}')
z_linear_pangu = np.load(LINEAR_PANGU_FILE)
W_LINEAR_PANGU = z_linear_pangu['W13'].reshape(RK, NP, 13, 6).astype(np.float64)
lam_linear_pangu = float(z_linear_pangu['lam13'])

def lin_field(background_norm, W):
    out = np.empty_like(background_norm)
    for l in range(RK):
        b = background_norm[l]
        f = np.concatenate([b.reshape(6, NP), (b - background_norm[0]).reshape(6, NP), ONES], axis=0).T
        out[l] = (b.reshape(6, NP).T + np.einsum('nf,nfc->nc', f, W[l])).T.reshape(6, 121, 121)
    return out

class DeepHead(nn.Module):

    def __init__(self, cin=128):
        super().__init__()
        self.c1 = nn.Conv2d(cin, 256, 1)
        self.c2 = nn.Conv2d(256, 256, 1)
        self.c3 = nn.Conv2d(256, 6, 1)

    def forward(self, x):
        return self.c3(torch.nn.functional.gelu(self.c2(torch.nn.functional.gelu(self.c1(x)))))

def make_backbone():
    m = TerrainBackbone(history_steps=4, state_channels=6, global_channels=12, static_channels=3, terrain_feature_channels=6, width=128, heads=8, use_sfilm=True, use_terrain_features=False, use_enc1_attn=False, window_bottleneck=True, up_bilinear=True, binned_bins=0, use_lead_film=True)
    m.increment_head = DeepHead(128)
    return m
ckpt_records = {}
models_roll = {}
loaded_checkpoint_paths = []
expected_n_train = len(train_recs)
expected_n_val = len(val_recs)
for fam in ('stage1', 'cascade'):
    for s in SEEDS:
        p = os.path.join(CKPTDIR, f'aifs_{fam}_{MODE}_seed{s}', 'checkpoint.pt')
        if not os.path.isfile(p):
            raise FileNotFoundError(f'required 2020 checkpoint missing: {p}')
        st = torch.load(p, map_location='cpu', weights_only=False)
        m = make_backbone()
        m.load_state_dict(st['model'], strict=True)
        m.eval()
        jp = os.path.join(LOGDIR, f'train_{fam}_{MODE}_{s}.json')
        meta_j = json.load(open(jp)) if os.path.exists(jp) else None
        if meta_j is not None:
            assert meta_j.get('n_train') == expected_n_train, f"train/eval pool mismatch {fam} seed {s}: log n_train={meta_j.get('n_train')} eval={expected_n_train}"
            assert meta_j.get('n_val') == expected_n_val, f"train/eval val mismatch {fam} seed {s}: log n_val={meta_j.get('n_val')} eval={expected_n_val}"
        rec = {'path': p, 'sha256': sha256_of(p), 'step': int(st.get('step', -1)), 'best_step': int(st.get('best_step', st.get('step', -1))), 'val_best': st.get('val_best'), 'n_train_meta': (meta_j or {}).get('n_train'), 'n_val_meta': (meta_j or {}).get('n_val'), 'train_json': jp if os.path.exists(jp) else None}
        loaded_checkpoint_paths.append(p)
        ckpt_records[f'aifs_{fam}_seed{s}'] = rec
        models_roll[f'aifs_{fam}_seed{s}'] = m
        log(f"loaded {fam} seed={s}: step={rec['step']} best_step={rec['best_step']} val_best={rec['val_best']} sha={rec['sha256'][:12]} n_train={rec['n_train_meta']} n_val={rec['n_val_meta']}")
assert all((p.startswith(CKPTDIR + os.sep) for p in loaded_checkpoint_paths))
assert all((not p.startswith(os.path.join(AIFS_ADAPTATION_ROOT, 'checkpoints') + os.sep) for p in loaded_checkpoint_paths))

def slot_truth_check_5y(k):
    hist_ok = all((truth_at_five_year_frame(k + d) is not None for d in (-3, -2, -1, 0)))
    leads_ok = all((truth_at_five_year_frame(k + 1 + l) is not None for l in range(RK)))
    return hist_ok and leads_ok

def pangu_coverage_5y(ds, hh2):
    background = os.path.join(BACKGROUND_DIR, f'background_roll_{ds}_{hh2}.npy')
    if not os.path.exists(background):
        return (False, 'missing pangu background_roll_5y')
    profiles = os.path.join(PROFILES_DIR, f'profile_{ds}_{hh2}.npy')
    if not os.path.exists(profiles):
        return (False, 'missing profiles')
    y = int(ds[:4])
    doy = (dt.date(y, int(ds[4:6]), int(ds[6:8])) - dt.date(y, 1, 1)).days
    idx = doy * 4 + int(hh2) // 6
    for v in LVARS:
        p = os.path.join(LAND, f'{v}_{y}.npy')
        if not os.path.exists(p):
            return (False, f'missing land {v}_{y}')
        if idx >= np.load(p, mmap_mode='r').shape[0]:
            return (False, f'land index out of range {v}_{y}')
    return (True, 'ok')

def prepare_fallback_11():
    allrecs = []
    for path in sorted(glob.glob(f'{AIFS_DIR}/aifs_roll_*.npy')):
        tag = os.path.basename(path)[len('aifs_roll_'):-4]
        ds, hh = parse_tag(tag)
        if ds >= '20201201' and ds in days and (hh in hours):
            k = days.index(ds) * 4 + hours.index(hh)
            allrecs.append({'tag': f'{ds}_{hh:02d}', 'file_tag': tag, 'ds': ds, 'hh': int(hh), 'datetime': f'{ds[:4]}-{ds[4:6]}-{ds[6:8]}T{hh:02d}', 'path': path, 'source': 'aifs_roll_2020', 'idx': int(k), 'truth_src': 'fivey'})
    test_recs, excluded = ([], [])
    for r in allrecs:
        if not slot_truth_check_5y(r['idx']):
            excluded.append({'tag': r['tag'], 'reason': 'truth_invalid'})
            continue
        ok, why = pangu_coverage_5y(r['ds'], f"{r['hh']:02d}")
        if not ok:
            excluded.append({'tag': r['tag'], 'reason': why})
            continue
        r = dict(r)
        r['pangu_background'] = os.path.join(BACKGROUND_DIR, f"background_roll_{r['ds']}_{r['hh']:02d}.npy")
        r['profiles'] = os.path.join(PROFILES_DIR, f"profile_{r['ds']}_{r['hh']:02d}.npy")
        test_recs.append(r)
    assert len(test_recs) > 0, 'fallback eval_aifs_adaptation test set is empty'
    return (test_recs, {'suite': 'eval_aifs_adaptation_fallback', 'candidates': len(allrecs), 'n_ready': len(test_recs), 'excluded': excluded})
TRUTH_DEC = None
VALID_DEC = None

def load_december_2020_truth():
    global TRUTH_DEC, VALID_DEC
    TRUTH_DEC = np.load(TRUTH_DEC_FILE, mmap_mode='r')
    VALID_DEC = np.load(VALID_DEC_FILE).astype(bool)
    assert tuple(TRUTH_DEC.shape) == (T_GRID_DEC, 6, 121, 121), TRUTH_DEC.shape
    assert tuple(VALID_DEC.shape) == (T_GRID_DEC,), VALID_DEC.shape

def december_step_index(ds, hh):
    t = dt.datetime(int(ds[:4]), int(ds[4:6]), int(ds[6:8]), int(hh))
    d = (t - START_DEC).total_seconds()
    assert int(d) % 21600 == 0, (ds, hh, d)
    return int(d // 21600)

def truth_at_december_step(kd):
    if kd < 0 or kd >= T_GRID_DEC or TRUTH_DEC is None:
        return None
    if not VALID_DEC[kd]:
        return None
    a = np.asarray(TRUTH_DEC[kd], np.float64)
    if not np.isfinite(a).all():
        return None
    return a

def normalized_truth_december_2020(kd):
    return (np.asarray(TRUTH_DEC[kd], np.float32) - mu_np) / sd_np

def prepare_december_2020():
    info = {'suite': 'december_2020', 'dec_dir': DEC, 'data_check_exists': os.path.isfile(DATA_CHECK), 'truth_exists': os.path.isfile(TRUTH_DEC_FILE), 'valid_exists': os.path.isfile(VALID_DEC_FILE), 'missing_counts': {}, 'missing_examples': {}, 'n_expected': 0, 'n_ready': 0, 'ready': False, 'reason': ''}
    if not (info['data_check_exists'] and info['truth_exists'] and info['valid_exists']):
        info['reason'] = 'december_2020 core files missing (data_check/truth/truth_valid)'
        return (None, info)
    try:
        dc = json.load(open(DATA_CHECK))
        tags = list(dc.get('slots', {}).get('test', []))
    except Exception as e:
        info['reason'] = f'december_2020 data_check unreadable: {repr(e)}'
        return (None, info)
    info['n_expected'] = len(tags)
    if not tags:
        info['reason'] = 'december_2020 data_check has no test slots'
        return (None, info)
    load_december_2020_truth()
    counts = {'aifs_roll': 0, 'profiles': 0, 'land': 0, 'pangu_background': 0, 'truth': 0}
    examples = {k: [] for k in counts}
    recs = []
    for tag in tags:
        ds, hh = (tag[:8], int(tag[8:10]))
        hh2 = f'{hh:02d}'
        ok = True
        roll = os.path.join(AIFS_DIR, f'aifs_roll_{tag}.npy')
        if not valid_npy_shape(roll, SHAPE):
            counts['aifs_roll'] += 1
            examples['aifs_roll'].append(tag)
            ok = False
        profiles_old = os.path.join(PROFILES_DIR, f'profile_{ds}_{hh2}.npy')
        profiles_december_2020 = os.path.join(PROFILES_DEC, f'profile_{tag}.npy')
        if valid_profiles_file(profiles_old):
            profiles_source_path = profiles_old
        elif valid_profiles_file(profiles_december_2020):
            profiles_source_path = profiles_december_2020
        else:
            counts['profiles'] += 1
            examples['profiles'].append(tag)
            profiles_source_path = None
            ok = False
        land_dec = os.path.join(LAND_DEC, f'land_{tag}.npy')
        if not os.path.isfile(land_dec):
            counts['land'] += 1
            examples['land'].append(tag)
            ok = False
        background = os.path.join(PANGU_BACKGROUND_DEC, f'background_roll_{ds}_{hh2}.npy')
        if not valid_background_file(background, SHAPE, check_finite=True):
            counts['pangu_background'] += 1
            examples['pangu_background'].append(tag)
            ok = False
        kd = december_step_index(ds, hh)
        truth_ok = all((truth_at_december_step(kd + d) is not None for d in (-3, -2, -1, 0))) and all((truth_at_december_step(kd + 1 + l) is not None for l in range(RK)))
        if not truth_ok:
            counts['truth'] += 1
            examples['truth'].append(tag)
            ok = False
        if ok:
            recs.append({'tag': tag, 'ds': ds, 'hh': hh, 'datetime': f'{ds[:4]}-{ds[4:6]}-{ds[6:8]}T{hh2}', 'aifs_roll': roll, 'pangu_background': background, 'profiles': profiles_source_path, 'source': 'december_2020', 'truth_src': 'december_2020', 'idx': kd})
    info['missing_counts'] = counts
    info['missing_examples'] = {k: v[:8] for k, v in examples.items() if v}
    info['n_ready'] = len(recs)
    info['ready'] = bool(len(recs) == len(tags) and (not any(counts.values())))
    if not info['ready']:
        info['reason'] = f'december_2020 not fully ready: ready={len(recs)}/{len(tags)} missing={ {k: v for k, v in counts.items() if v}}'
        return (None, info)
    info['reason'] = 'ok'
    return (recs, info)

def prepare_summer():
    info = {'suite': 'arco2020_summer_2020_07_08', 'candidates': 0, 'n_ready': 0, 'excluded': []}
    slots = json.load(open(os.path.join(ARCO, 'slots_jan_aug_2020.json')))
    cands = [s for s in slots if '20200701' <= s['tag'][:8] <= '20200831']
    info['candidates'] = len(cands)
    recs = []
    for s in cands:
        init = dt.datetime.fromisoformat(s['init_iso'])
        tag = init.strftime('%Y%m%d_%H')
        ds, hh = (tag[:8], int(tag[9:11]))
        hh2 = f'{hh:02d}'
        roll = arco_roll_path(tag)
        background = os.path.join(ARCO, 'pangu_background', f'background_roll_{ds}_{hh2}.npy')
        if roll is None:
            info['excluded'].append({'tag': tag, 'reason': 'missing_aifs_roll'})
            continue
        if not valid_background_file(background, SHAPE, check_finite=True):
            info['excluded'].append({'tag': tag, 'reason': 'missing_pangu_background'})
            continue
        profiles_old = os.path.join(PROFILES_DIR, f'profile_{ds}_{hh2}.npy')
        profiles_cache = os.path.join(ARCO, 'profiles', f'profile_{tag}.npy')
        if valid_profiles_file(profiles_old):
            profiles_source_path = profiles_old
        elif valid_profiles_file(profiles_cache):
            profiles_source_path = profiles_cache
        else:
            info['excluded'].append({'tag': tag, 'reason': 'missing_profiles'})
            continue
        if ds not in days or hh not in hours:
            info['excluded'].append({'tag': tag, 'reason': 'not_in_meta_timeline'})
            continue
        k = days.index(ds) * 4 + hours.index(hh)
        if not slot_truth_check_5y(k):
            info['excluded'].append({'tag': tag, 'reason': 'truth_invalid'})
            continue
        recs.append({'tag': tag, 'ds': ds, 'hh': hh, 'datetime': f'{ds[:4]}-{ds[4:6]}-{ds[6:8]}T{hh2}', 'aifs_roll': roll, 'pangu_background': background, 'profiles': profiles_source_path, 'source': 'arco_2020', 'truth_src': 'fivey', 'idx': int(k)})
    info['n_ready'] = len(recs)
    info['excluded_n'] = len(info['excluded'])
    assert len(recs) > 0, 'summer_2020 test set is empty'
    return (recs, info)
used_december_2020_fallback = False
fallback_reason = ''
if MODE == 'full_year_2020':
    dec_recs, dec_info = prepare_december_2020()
    if dec_recs is not None:
        test_recs = dec_recs
        test_suite = 'december_2020'
        suite_info = {'suite': 'december_2020', 'december_2020': dec_info}
        log(f'[test] suite=december_2020 n_test={len(test_recs)} (all ~60 Dec-2020 slots ready)')
    else:
        used_december_2020_fallback = True
        fallback_reason = dec_info.get('reason', 'december_2020 not ready')
        test_recs, fb_info = prepare_fallback_11()
        test_suite = 'eval_aifs_adaptation_fallback'
        suite_info = {'suite': test_suite, 'december_2020': dec_info, 'fallback': fb_info}
        log(f'!!! FALLBACK TEST SUITE: december_2020 NOT READY ({fallback_reason}) -> using eval_aifs_adaptation 11-slot test set, n_test={len(test_recs)} !!!')
else:
    test_recs, sum_info = prepare_summer()
    test_suite = 'arco2020_summer_2020_07_08'
    suite_info = {'suite': test_suite, 'summer': sum_info}
    log(f"[test] suite={test_suite} candidates={sum_info['candidates']} n_test={len(test_recs)} excluded={sum_info.get('excluded_n', 0)}")
    if sum_info.get('excluded'):
        log(f"[test] excluded: {sum_info['excluded']}")
test_tags = [r['tag'] for r in test_recs]
test_ds = {r['ds'] for r in test_recs}
n_test = len(test_recs)
if n_test == 0:
    skip_out = {'meta': {'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'script': os.path.abspath(__file__), 'script_sha256': sha256_of(os.path.abspath(__file__)), 'device': 'cpu', 'root': ARCO, 'mode': MODE, 'n_test': 0, 'test_suite': test_suite, 'status': 'SKIPPED_NO_READY_TEST_SLOTS'}, 'split': {'mode': MODE, 'train_n': len(train_recs), 'val_n': len(val_recs), 'split_test_region_n': len(split_test_region), 'train_range': [train_recs[0]['datetime'], train_recs[-1]['datetime']], 'val_range': [val_recs[0]['datetime'], val_recs[-1]['datetime']] if val_recs else None}, 'test_selection': {'test_suite': test_suite, 'n_test': 0, 'suite_info': suite_info, 'arco_slots_pool_excluded': arco_excluded}, 'note': 'No ready test slots for this mode; evaluation skipped (empty-result guard).'}
    write_json_atomic(OUT_JSON, skip_out)
    with open(OUT_TXT + f'.tmp{os.getpid()}', 'w', encoding='utf-8') as f:
        f.write('=' * 108 + '\n')
        f.write(f'ARCO-2020 {MODE.upper()} EVALUATION SKIPPED: NO READY TEST SLOTS (n_test=0)\n')
        f.write('=' * 108 + '\n')
        f.write(f'test_suite={test_suite}  candidates/excluded={suite_info}\n')
        f.write(f'train_n={len(train_recs)} val_n={len(val_recs)} split_test_region_n={len(split_test_region)}\n')
        f.write('This explicit skip record is written instead of crashing; see eval_%s.json.\n' % MODE)
    os.replace(OUT_TXT + f'.tmp{os.getpid()}', OUT_TXT)
    log(f'SKIPPED_NO_READY_TEST_SLOTS mode={MODE} suite={test_suite} excluded={suite_info}')
    log(f'EVAL-ARCO2020-{MODE.upper()}-SKIPPED')
    raise SystemExit(0)
assert n_test > 0
assert len(set(test_tags)) == n_test
train_ds = {r['ds'] for r in train_recs}
val_ds = {r['ds'] for r in val_recs}
assert not test_ds & train_ds and (not test_ds & val_ds), 'test overlaps train/val dates'
assert not train_ds & val_ds, 'train/val date overlap'
if MODE == 'full_year_2020':
    assert all((r['ds'] >= '20201201' for r in test_recs))
else:
    assert all(('20200701' <= r['ds'] <= '20200831' for r in test_recs))
log(f"[test] range {test_recs[0]['datetime']} .. {test_recs[-1]['datetime']} n_test={n_test} suite={test_suite}")
test_slot_overlap = None
try:
    test_slot_set = set((int(x) for x in json.load(open('/root/deltacast/slots_test.json'))))
    k5s = []
    for r in test_recs:
        ds, hh = (r['ds'], int(r['hh']))
        k5s.append(days.index(ds) * 4 + hours.index(hh) if ds in days and hh in hours else -1)
    test_slot_overlap = sum((1 for k in k5s if k in test_slot_set))
except Exception:
    test_slot_overlap = None
n_tr_days = int(N * 0.7)
zsum = np.zeros((121, 121), 'float64')
zcnt = 0
for di in range(n_tr_days):
    if mask[di] == '1':
        zsum += np.asarray(CH[di, 5, 0], 'float64')
        zcnt += 1
zc_ = (zsum / max(zcnt, 1)).astype('float32')
dem = (zc_ - zc_.mean()) / (zc_.std() + 1e-06)
gy, gx = np.gradient(dem)
STATIC = torch.from_numpy(np.stack([dem, gx * 10, gy * 10]).astype('float32')[None])
log('load eval_common (CPU) + EvalPipeline + static_fit W13 ...')
AC = load_cpu_eval_common()
pipe = AC.EvalPipeline()
log(f'EvalPipeline ready (AC.DEV={AC.DEV}); STATIC from 5y truth first 70% days')

def truth_raw_at(rec, off):
    idx = rec['idx'] + off
    if rec['truth_src'] == 'december_2020':
        return truth_at_december_step(idx)
    return truth_at_five_year_frame(idx)

def hist_tensor_for(rec):
    idx = rec['idx']
    if rec['truth_src'] == 'fivey':
        return torch.stack([AC.normalized_frame(idx + i) for i in (-3, -2, -1, 0)])
    return torch.from_numpy(np.stack([normalized_truth_december_2020(idx + i) for i in (-3, -2, -1, 0)]))

@torch.no_grad()
def rollout_pangu_side(background_raw, hist_t, profiles_raw, b_raw, valid):
    background_forecast = (torch.from_numpy(np.ascontiguousarray(background_raw, dtype=np.float32)).float() - mu_t[None]) / sd_t[None]
    background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
    directional_barriers, directional_barriers_moisture = zip(*[AC.directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(RK)])
    w0 = hist_t.unsqueeze(0).clone()
    profiles_raw_tensor = torch.from_numpy(np.ascontiguousarray(profiles_raw, dtype=np.float32).reshape(26, 121, 121))
    wf = w0.clone()
    incs = []
    for l in range(RK):
        pl = pipe.stage1_model(wf, background_with_drift[min(l, 11)][None], AC.STATIC, lead=l, directional_barrier=directional_barriers[min(l, 11)][None], directional_barrier_moisture=directional_barriers_moisture[min(l, 11)][None])
        inc = pl['increment'].float()
        if inc.dim() == 4:
            inc = inc[0]
        incs.append(inc)
        wf = torch.cat([wf[:, 1:], (background_forecast[min(l, 11)] + inc)[None, None]], dim=1)
    incs_t = torch.stack(incs)
    preds = {'pangu': background_forecast, 'stage1': background_forecast + incs_t}
    for s in AC.SEEDS:
        ckm = pipe.ckmeta[s]
        profiles = (profiles_raw_tensor - ckm['profiles_mean']) / ckm['profiles_std']
        bn = np.nan_to_num((np.nan_to_num(b_raw) - ckm['lm']) / ckm['ls'], nan=0.0).astype('float32')
        land = torch.from_numpy(np.concatenate([bn, valid[None]], 0))
        plist = []
        for l in range(RK):
            d1l = incs_t[min(l, 11)][None]
            background = background_forecast[min(l, 11)][None]
            d2 = pipe.heads[s](torch.cat([d1l, background, profiles[None], land[None]], dim=1))[0]
            plist.append((background + d1l)[0] + d2)
        preds[f's{s}'] = torch.stack(plist)
    ens = (preds['s1701'] + preds['s2701'] + preds['s3701']) / 3.0
    return (background_forecast.double().cpu().numpy(), ens.double().cpu().numpy())

def rollout_model(model, hist_t, aifs6_t, background_with_drift):
    out = torch.zeros(RK, 6, 121, 121, dtype=torch.float32)
    wf = hist_t.unsqueeze(0).clone()
    with torch.no_grad():
        for l in range(RK):
            pl = model(wf, background_with_drift[min(l, 11)][None], STATIC, lead=l)
            nf = aifs6_t[l] + pl['increment'].float()[0]
            out[l] = nf
            wf = torch.cat([wf[:, 1:], nf[None, None]], dim=1)
    return out
E = {m: np.zeros((n_test, RK), np.float64) for m in MODEL_NAMES}
log(f'rolling out {n_test} {MODE} test slots on CPU (suite={test_suite}) ...')
t0 = time.time()
truth_diff_note = None
for i, rec in enumerate(test_recs):
    raw = np.load(rec['aifs_roll'])
    assert tuple(raw.shape) == SHAPE, (rec, raw.shape)
    aifs6_np32 = (raw.astype(np.float32) - mu_np[None]) / sd_np[None]
    aifs6_t = torch.from_numpy(aifs6_np32)
    background_with_drift = torch.cat([aifs6_t, aifs6_t - aifs6_t[0:1]], dim=1)
    aifs6_f64 = (raw.astype(np.float64) - mu64[None]) / sd64[None]
    truth64 = np.empty((RK, 6, 121, 121), np.float64)
    for l in range(RK):
        tr = truth_raw_at(rec, 1 + l)
        assert tr is not None, f"invalid truth at lead {l} for {rec['tag']}"
        truth64[l] = (tr - mu64) / sd64
    hist_t = hist_tensor_for(rec)
    background_raw = np.load(rec['pangu_background']).astype(np.float32)
    assert tuple(background_raw.shape) == SHAPE
    profiles_array = np.load(rec['profiles']).astype(np.float32).reshape(26, 121, 121)
    b_raw, valid = AC.land_at(rec['ds'], f"{int(rec['hh']):02d}")
    pangu, deltacast_pangu_ens = rollout_pangu_side(background_raw, hist_t, profiles_array, b_raw, valid)
    background_norm_pangu = (background_raw.astype(np.float64) - mu64[None]) / sd64[None]
    linear_pangu = lin_field(background_norm_pangu, W_LINEAR_PANGU)
    blend_linear_pangu = 0.5 * linear_pangu + 0.5 * deltacast_pangu_ens
    linear_aifs = lin_field(aifs6_f64, W_A16)
    P = {'pangu': pangu, 'linear_pangu': linear_pangu, 'deltacast_pangu_ens': deltacast_pangu_ens, 'blend_linear_pangu': blend_linear_pangu, 'aifs_backbone': aifs6_f64, 'linear_aifs': linear_aifs}
    for s in SEEDS:
        P[f'aifs_stage1_seed{s}'] = rollout_model(models_roll[f'aifs_stage1_seed{s}'], hist_t, aifs6_t, background_with_drift).double().numpy()
    P['deltacast_aifs_stage1'] = np.mean([P[f'aifs_stage1_seed{s}'] for s in SEEDS], axis=0)
    for s in SEEDS:
        P[f'aifs_cascade_seed{s}'] = rollout_model(models_roll[f'aifs_cascade_seed{s}'], hist_t, aifs6_t, background_with_drift).double().numpy()
    P['deltacast_aifs_cascade'] = np.mean([P[f'aifs_cascade_seed{s}'] for s in SEEDS], axis=0)
    P['avg_three'] = (P['deltacast_pangu_ens'] + P['deltacast_aifs_cascade'] + P['linear_pangu']) / 3.0
    P['avg_pangu_aifs'] = 0.5 * P['deltacast_pangu_ens'] + 0.5 * P['deltacast_aifs_cascade']
    P['avg_blend_aifs'] = 0.5 * P['blend_linear_pangu'] + 0.5 * P['deltacast_aifs_cascade']
    for m in MODEL_NAMES:
        pred = P[m]
        assert pred.shape == (RK, 6, 121, 121) and np.isfinite(pred).all(), f"non-finite pred {m} at {rec['tag']}"
        E[m][i] = np.square(pred - truth64).mean(axis=(1, 2, 3))
    del P, aifs6_t, background_with_drift, truth64, hist_t, background_raw, profiles_array, b_raw, valid, pangu, deltacast_pangu_ens
    if (i + 1) % 2 == 0 or i + 1 == n_test:
        el = time.time() - t0
        log(f'  test {i + 1}/{n_test} ({el:.0f}s, eta {(n_test - i - 1) * el / (i + 1):.0f}s)')
log(f'rollouts + errors done ({time.time() - t0:.0f}s)')
assert all((np.isfinite(E[m]).all() for m in MODEL_NAMES))
V = np.ones((n_test, RK), bool)

def stats_from_E(Emat, idx=None):
    if idx is None:
        e, v = (Emat, V)
    else:
        e, v = (Emat[idx], V[idx])
    cnt = v.sum(0)
    mse_l = np.where(v, e, 0.0).sum(0) / np.maximum(cnt, 1)
    rmse_l = np.sqrt(mse_l)
    return (float(np.sqrt(mse_l.sum())), rmse_l, cnt)

def boot_direct(Emat, idx, bidx):
    e, v = (Emat[idx], V[idx])
    e0 = np.where(v, e, 0.0)
    s = e0[bidx].sum(axis=1)
    c = v[bidx].sum(axis=1).astype(np.float64)
    mse = s / np.maximum(c, 1.0)
    return (np.sqrt(mse.sum(axis=1)), np.sqrt(mse))
all_idx = np.arange(n_test)
rng_boot = np.random.default_rng(RNG_SEED)
bidx = rng_boot.integers(0, n_test, size=(B, n_test), dtype=np.int64)
bb_pangu_pool, bb_pangu_lead, _ = stats_from_E(E['pangu'])
bb_aifs_pool, bb_aifs_lead, _ = stats_from_E(E['aifs_backbone'])
blocks = {}
BOOT = {}
for m in MODEL_NAMES:
    p, rl, cnt = stats_from_E(E[m])
    pb, rlb = boot_direct(E[m], all_idx, bidx)
    red_p = (1 - p / bb_pangu_pool) * 100.0
    red_a = (1 - p / bb_aifs_pool) * 100.0
    blocks[m] = {'pooled_rmse': round(float(p), 6), 'per_lead_rmse': [round(float(x), 6) for x in rl], 'red_vs_pangu_pct': round(float(red_p), 3), 'red_vs_aifs_pct': round(float(red_a), 3), 'per_lead_red_vs_pangu_pct': [round(float((1 - a / b) * 100.0), 3) for a, b in zip(rl, bb_pangu_lead)], 'all12_leads_pos_vs_pangu': bool(np.all((1 - rl / bb_pangu_lead) * 100.0 > 0)), 'per_slot_total': [round(float(x), 6) for x in np.sqrt(E[m].sum(axis=1))]}
    BOOT[m] = (pb, rlb)
bb_pangu_pb, bb_pangu_rlb = BOOT['pangu']
bb_aifs_pb, bb_aifs_rlb = BOOT['aifs_backbone']
for m in MODEL_NAMES:
    pb, rlb = BOOT[m]
    red_p_b = (1 - pb / bb_pangu_pb) * 100.0
    red_a_b = (1 - pb / bb_aifs_pb) * 100.0
    red_l_p = (1 - rlb / bb_pangu_rlb) * 100.0
    blocks[m]['red_vs_pangu_ci95'] = [round(float(np.percentile(red_p_b, 2.5)), 3), round(float(np.percentile(red_p_b, 97.5)), 3)]
    blocks[m]['red_vs_aifs_ci95'] = [round(float(np.percentile(red_a_b, 2.5)), 3), round(float(np.percentile(red_a_b, 97.5)), 3)]
    blocks[m]['pooled_rmse_ci95'] = [round(float(np.percentile(pb, 2.5)), 6), round(float(np.percentile(pb, 97.5)), 6)]
    blocks[m]['per_lead_red_vs_pangu_ci95'] = [[round(float(np.percentile(red_l_p[:, l], 2.5)), 3), round(float(np.percentile(red_l_p[:, l], 97.5)), 3)] for l in range(RK)]

def best_of(cands):
    return min(cands, key=lambda m: blocks[m]['pooled_rmse'])
best_single = best_of(SINGLE_BB_ALL)
best_prefixed_single = best_of(PREFIXED_SINGLE)

def compare(a, b):
    pba, rlba = BOOT[a]
    pbb, rlbb = BOOT[b]
    d_red_p = (1 - pba / bb_pangu_pb - (1 - pbb / bb_pangu_pb)) * 100.0
    d_red_a = (1 - pba / bb_aifs_pb - (1 - pbb / bb_aifs_pb)) * 100.0
    d_rmse = pbb - pba
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]
    ci6 = lambda x: [round(float(np.percentile(x, 2.5)), 6), round(float(np.percentile(x, 97.5)), 6)]
    return {'a_model': a, 'b_model': b, 'a_pooled_rmse': blocks[a]['pooled_rmse'], 'b_pooled_rmse': blocks[b]['pooled_rmse'], 'a_red_vs_pangu_pct': blocks[a]['red_vs_pangu_pct'], 'b_red_vs_pangu_pct': blocks[b]['red_vs_pangu_pct'], 'delta_red_pp_vs_pangu': round(blocks[a]['red_vs_pangu_pct'] - blocks[b]['red_vs_pangu_pct'], 3), 'delta_red_pp_vs_pangu_ci95': ci(d_red_p), 'delta_red_pp_vs_aifs': round(blocks[a]['red_vs_aifs_pct'] - blocks[b]['red_vs_aifs_pct'], 3), 'delta_red_pp_vs_aifs_ci95': ci(d_red_a), 'delta_rmse': round(blocks[b]['pooled_rmse'] - blocks[a]['pooled_rmse'], 6), 'delta_rmse_ci95': ci6(d_rmse), 'frac_delta_red_vs_pangu_gt0': round(float((d_red_p > 0).mean()), 3)}
comparisons = {}
for cand in PREFIXED_SINGLE:
    comparisons[f'avg_pangu_aifs_vs_{cand}'] = compare('avg_pangu_aifs', cand)
comparisons['avg_pangu_aifs_vs_best_single'] = {'best_single_backbone': best_single, **compare('avg_pangu_aifs', best_single)}
comparisons['avg_pangu_aifs_vs_best_prefixed_single'] = {'best_prefixed_single': best_prefixed_single, **compare('avg_pangu_aifs', best_prefixed_single)}
comparisons['avg_three_vs_best_single'] = {'best_single_backbone': best_single, **compare('avg_three', best_single)}
comparisons['avg_blend_aifs_vs_best_single'] = {'best_single_backbone': best_single, **compare('avg_blend_aifs', best_single)}
months = sorted(set((r['ds'][:6] for r in test_recs)))
monthly = {}
for mo in months:
    idx = np.array([i for i, r in enumerate(test_recs) if r['ds'][:6] == mo], dtype=np.int64)
    pm = {}
    bp, _, _ = stats_from_E(E['pangu'], idx)
    ba, _, _ = stats_from_E(E['aifs_backbone'], idx)
    for m in MODEL_NAMES:
        p, rl, _ = stats_from_E(E[m], idx)
        pm[m] = {'pooled_rmse': round(float(p), 6), 'red_vs_pangu_pct': round(float((1 - p / bp) * 100.0), 3), 'red_vs_aifs_pct': round(float((1 - p / ba) * 100.0), 3)}
    monthly[mo] = {'n': int(len(idx)), 'models': pm}
seed_mean_metrics = {}
for fam, names in [('aifs_stage1', [f'aifs_stage1_seed{s}' for s in SEEDS]), ('aifs_cascade', [f'aifs_cascade_seed{s}' for s in SEEDS])]:
    seed_mean_metrics[fam] = {'pooled_rmse_mean': round(float(np.mean([blocks[n]['pooled_rmse'] for n in names])), 6), 'red_vs_pangu_mean_pct': round(float(np.mean([blocks[n]['red_vs_pangu_pct'] for n in names])), 3), 'red_vs_aifs_mean_pct': round(float(np.mean([blocks[n]['red_vs_aifs_pct'] for n in names])), 3), 'per_seed_pooled': {n: blocks[n]['pooled_rmse'] for n in names}, 'per_seed_red_vs_pangu': {n: blocks[n]['red_vs_pangu_pct'] for n in names}}
sc = {'pass': True, 'items': {}}
split_item = {'mode': MODE, 'train_n': len(train_recs), 'train_range': [train_recs[0]['datetime'], train_recs[-1]['datetime']], 'val_n': len(val_recs), 'val_range': [val_recs[0]['datetime'], val_recs[-1]['datetime']] if val_recs else None, 'split_test_region_n': len(split_test_region), 'split_test_region_range': [split_test_region[0]['datetime'], split_test_region[-1]['datetime']] if split_test_region else None, 'test_suite': test_suite, 'used_december_2020_fallback': bool(used_december_2020_fallback), 'fallback_reason': fallback_reason, 'n_test': n_test, 'test_range': [test_recs[0]['datetime'], test_recs[-1]['datetime']], 'test_times': [r['datetime'] for r in test_recs], 'test_tags': test_tags, 'test_ks_or_indices': [int(r['idx']) for r in test_recs], 'overlap_train_val': 0, 'overlap_train_test': 0, 'overlap_val_test': 0, 'note': 'full_year_2020: train=2020-01..06 U 2020-09..10; val=2020-11; test=december_2020 2020-12 (or explicit eval_aifs_adaptation 11-slot fallback). summer_2020: train=2020-01..05; val=2020-06; test=2020-07..08 ready arco_2020 slots.', 'test_slot_overlap_count': test_slot_overlap}
sc['items']['split_disjoint'] = {'pass': True, **split_item}
ck_item = {'new_checkpoints': ckpt_records, 'loaded_checkpoint_paths': loaded_checkpoint_paths, 'new_checkpoints_under_arco_root': all((p.startswith(CKPTDIR + os.sep) for p in loaded_checkpoint_paths)), 'new_checkpoints_not_under_aifs_adaptation': all((not p.startswith(os.path.join(AIFS_ADAPTATION_ROOT, 'checkpoints') + os.sep) for p in loaded_checkpoint_paths))}
ck_item['pass'] = bool(ck_item['new_checkpoints_under_arco_root'] and ck_item['new_checkpoints_not_under_aifs_adaptation'])
sc['items']['checkpoint_separation'] = ck_item
sc['pass'] = sc['pass'] and ck_item['pass']
finite_item = {'all_finite': bool(all((np.isfinite(E[m]).all() for m in MODEL_NAMES))), 'e_l_shapes': {m: list(E[m].shape) for m in ['pangu', 'aifs_backbone', 'avg_pangu_aifs']}, 'pass': bool(all((np.isfinite(E[m]).all() for m in MODEL_NAMES)))}
sc['items']['all_finite'] = finite_item
sc['pass'] = sc['pass'] and finite_item['pass']
if MODE == 'full_year_2020':
    sc['items']['december_2020_suite'] = {'used': bool(test_suite == 'december_2020'), 'fallback': bool(used_december_2020_fallback), 'fallback_reason': fallback_reason, 'december_2020_info': suite_info.get('december_2020'), 'pass': True}
proto_notes = {'normalization': 'norm_five_year fixed (mu/sd from 2016-01-01..2019-07-01); no statistic computed from 2020 test.', 'static_prior': 'Static terrain prior identical to AIFS scripts: first 70% days of 5y truth (mask==1) z1000 mean + gradients; no 2020 test input.', 'truth': '5y-timeline slots use all_data_five_year.npy; december_2020 slots use december_2020/truth.npy from global ERA5 GRIB cross-checked against all_data_five_year by prepare_december_2020_data.py (see december_2020/data_check.json).', 'pangu_side': 'deltacast_pangu_ens = 3-seed field mean of deltacast_main heads via eval_common.EvalPipeline (CPU-patched); pangu = Pangu background (bg6 normalized); linear_pangu = baseline/static_fit.npz W13; blend_linear_pangu = 0.5*linear_pangu + 0.5*deltacast_pangu_ens.', 'aifs_side': "aifs_stage1_{mode}_seed{1701,2701,3701}, aifs_cascade_{mode}_seed{1701,2701,3701} trained in this 2020 split; deltacast_aifs_stage1 / deltacast_aifs_cascade = 3-seed field means; linear_aifs = 13-feature ridge fitted ONLY on current mode's train slots.", 'avg_three': 'pre-fixed (deltacast_pangu_ens + deltacast_aifs_cascade + linear_pangu)/3.', 'avg_pangu_aifs': 'pre-fixed symmetric dual-backbone equal-weight 0.5*deltacast_pangu_ens + 0.5*deltacast_aifs_cascade.', 'avg_blend_aifs': 'pre-fixed symmetric 0.5*blend_linear_pangu + 0.5*deltacast_aifs_cascade.', 'delta_convention': 'delta_red_pp = red(A)-red(B), delta_rmse = pooled(B)-pooled(A); positive means model A (avg_pangu_aifs) better.', 'bootstrap': f'paired slot bootstrap B={B}, rng={RNG_SEED}, same resample matrix for all models.', 'fallback_note': 'If full_year_2020 december_2020 is not fully ready, test set automatically falls back to the 11 eval_aifs_adaptation Dec-2020 slots and is explicitly marked (test_suite=eval_aifs_adaptation_fallback).'}
out = {'meta': {'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'script': os.path.abspath(__file__), 'script_sha256': sha256_of(os.path.abspath(__file__)), 'device': 'cpu', 'root': ARCO, 'mode': MODE, 'n_test': n_test, 'test_suite': test_suite, 'used_december_2020_fallback': bool(used_december_2020_fallback), 'fallback_reason': fallback_reason}, 'protocol': proto_notes, 'split': split_item, 'test_selection': {'test_suite': test_suite, 'n_test': n_test, 'suite_info': suite_info, 'arco_slots_pool_excluded': arco_excluded, 'test_slot_overlap_count': test_slot_overlap}, 'linear_fit': {'train_slots_n': len(train_recs), 'valid_slots_per_lead': ntr_A, 'lambda_linear_ridge': lam_A, 'fit_on': 'current mode train slots only (no val/test)', 'linear_pangu_W13_lambda': lam_linear_pangu}, 'checkpoints': ckpt_records, 'models': blocks, 'monthly': monthly, 'seed_mean_metrics': seed_mean_metrics, 'paired_bootstrap': {'B': B, 'rng_seed': RNG_SEED, 'unit': 'slot', 'paired': True, 'note': 'same B x n_test resample matrix for all models; reductions relative to pangu and aifs_backbone.'}, 'comparisons': comparisons, 'best_single_backbone': {'name': best_single, 'candidates': SINGLE_BB_ALL, 'prefixed_candidates': PREFIXED_SINGLE, 'best_prefixed_single': best_prefixed_single, 'pooled_rmse': blocks[best_single]['pooled_rmse'], 'red_vs_pangu_pct': blocks[best_single]['red_vs_pangu_pct']}, 'per_slot': {'slots': [{'tag': r['tag'], 'datetime': r['datetime'], 'truth_src': r['truth_src'], 'index': int(r['idx']), 'n_leads': RK} for r in test_recs], 'total': {m: blocks[m]['per_slot_total'] for m in MODEL_NAMES}}, 'self_check': sc}
write_json_atomic(OUT_JSON, out)
np.savez(OUT_NPZ, slots=np.array(test_tags), model_names=np.array(MODEL_NAMES), per_slot_total=np.stack([np.sqrt(E[m].sum(axis=1)) for m in MODEL_NAMES], axis=0), e_l=np.stack([E[m] for m in MODEL_NAMES], axis=0))
lines = []
A = lines.append
A('=' * 108)
A(f'ARCO-2020 {MODE.upper()} EVALUATION (eval_aifs_multimodel.py)')
A('=' * 108)
A(f"Generated: {out['meta']['generated']}   device: CPU   n_test={n_test}   suite={test_suite}   script sha256={out['meta']['script_sha256'][:16]}...")
if used_december_2020_fallback:
    A('')
    A('*** FALLBACK TEST SUITE: december_2020 NOT READY -> USING eval_aifs_adaptation 11-SLOT TEST SET (EXPLICITLY MARKED) ***')
    A(f'*** fallback_reason: {fallback_reason}')
    A(f"*** december_2020 missing counts: {suite_info.get('december_2020', {}).get('missing_counts')}")
A('')
A('SPLIT (strict chronological; zero overlap)')
A(f"  mode={MODE}  train: n={len(train_recs)}  {train_recs[0]['datetime']} .. {train_recs[-1]['datetime']}")
A(f"  val  : n={len(val_recs)}  {(val_recs[0]['datetime'] + ' .. ' + val_recs[-1]['datetime'] if val_recs else 'EMPTY')}")
A(f"  test : n={n_test}  {test_recs[0]['datetime']} .. {test_recs[-1]['datetime']}  suite={test_suite}")
A(f'  overlaps: train&test=0, val&test=0, train&val=0')
A('')
A('CHECKPOINTS')
for k, r in ckpt_records.items():
    A(f"  {k:24s} {r['path']} step={r['step']} best_step={r['best_step']} val_best={r['val_best']} sha={r['sha256'][:12]}..")
A('')
A('LINEAR FITS')
A(f'  linear_aifs: 13-feature ridge fitted ONLY on {len(train_recs)} {MODE} train slots; lambda={lam_A:.8g}; valid/lead={ntr_A}')
A(f'  linear_pangu (Pangu side): static_fit W13 (random-split pool-train), lambda={lam_linear_pangu:.8g}')
A('')
A('MAIN RESULTS (normalized domain; pooled=sqrt(mean_l(mean_slots(e_l))); reductions in %)')
A(f"  {'model':28s} {'pooled':>9s} {'redP%':>8s} {'CI95(redP)':>18s} {'redA%':>8s}  per-lead redP%")
for m in MODEL_NAMES:
    b = blocks[m]
    A(f"  {m:28s} {b['pooled_rmse']:9.4f} {b['red_vs_pangu_pct']:+8.2f}  [{b['red_vs_pangu_ci95'][0]:+6.2f},{b['red_vs_pangu_ci95'][1]:+6.2f}] {b['red_vs_aifs_pct']:+8.2f}  {b['per_lead_red_vs_pangu_pct']}")
A('')
A('PER-LEAD RMSE (key models)')
keys = ['pangu', 'linear_pangu', 'deltacast_pangu_ens', 'blend_linear_pangu', 'aifs_backbone', 'linear_aifs', 'deltacast_aifs_stage1', 'deltacast_aifs_cascade', 'avg_three', 'avg_pangu_aifs', 'avg_blend_aifs']
A('  lead  ' + ' '.join((f'{m:>14s}' for m in keys)))
for l in range(RK):
    A(f'  +{6 * (l + 1):2d}h ' + ' '.join((f"{blocks[m]['per_lead_rmse'][l]:14.4f}" for m in keys)))
A('')
A('MONTHLY SUBSET (init month): ' + ', '.join((f"{mo}: n={monthly[mo]['n']}" for mo in months)))
for mo in months:
    A(f'  {mo} red vs Pangu: ' + '  '.join((f"{m}={monthly[mo]['models'][m]['red_vs_pangu_pct']:+.2f}%" for m in ['pangu', 'deltacast_pangu_ens', 'blend_linear_pangu', 'aifs_backbone', 'deltacast_aifs_stage1', 'deltacast_aifs_cascade', 'linear_aifs', 'avg_three', 'avg_pangu_aifs', 'avg_blend_aifs'])))
A('')
A('avg_pangu_aifs vs PRE-FIXED SINGLE-BACKBONE SYSTEMS (paired slot bootstrap; positive = avg_pangu_aifs better)')
A(f"  best_single (all single-backbone rows) = {best_single}  pooled={blocks[best_single]['pooled_rmse']:.6f}  redP={blocks[best_single]['red_vs_pangu_pct']:+.3f}%")
A(f'  best_prefixed_single = {best_prefixed_single}')
for k, v in comparisons.items():
    if k.startswith('avg_pangu_aifs_vs_'):
        A(f"  {k:38s} d_red(P)={v['delta_red_pp_vs_pangu']:+7.3f}pp CI[{v['delta_red_pp_vs_pangu_ci95'][0]:+7.3f},{v['delta_red_pp_vs_pangu_ci95'][1]:+7.3f}]  d_red(A)={v['delta_red_pp_vs_aifs']:+7.3f}pp CI[{v['delta_red_pp_vs_aifs_ci95'][0]:+7.3f},{v['delta_red_pp_vs_aifs_ci95'][1]:+7.3f}]  d_rmse={v['delta_rmse']:+8.5f} CI[{v['delta_rmse_ci95'][0]:+8.5f},{v['delta_rmse_ci95'][1]:+8.5f}]")
A('')
A('SEED MEAN OF PER-SEED METRICS (descriptive)')
for fam, v in seed_mean_metrics.items():
    A(f"  {fam:12s} pooled_mean={v['pooled_rmse_mean']:.6f} redP_mean={v['red_vs_pangu_mean_pct']:+.3f}% per_seed_pooled={v['per_seed_pooled']}")
A('')
A('SELF-CHECK')
A(f"  OVERALL SELF-CHECK PASS = {sc['pass']}")
for k, v in sc['items'].items():
    if 'pass' in v:
        A(f"  {k}: pass={v['pass']}")
A(f'  split: train={len(train_recs)} val={len(val_recs)} test={n_test} overlaps=0 suite={test_suite}')
A('')
A('NOTES / CAVEATS')
A(f'  * {MODE}: train={len(train_recs)} val={len(val_recs)} test={n_test}; small-sample evaluation, interpret CIs with caution.')
if used_december_2020_fallback:
    A('  * december_2020 was NOT fully ready; this run uses the 11-slot eval_aifs_adaptation fallback test set (explicitly marked above).')
A('  * norm_five_year and static terrain prior are fixed from 2015/2016-2019, no 2020 test statistics; linear_aifs fitted only on train.')
A('  * No test-time weight/variant selection: avg_three/avg_pangu_aifs/avg_blend_aifs weights are pre-fixed equal weights.')
A('  * pangu / deltacast_pangu_ens / linear_pangu use frozen existing Pangu side models (2016-2019-06 fit); new AIFS checkpoints trained on the 2020 split.')
A('=' * 108)
with open(OUT_TXT + f'.tmp{os.getpid()}', 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
os.replace(OUT_TXT + f'.tmp{os.getpid()}', OUT_TXT)
log(f'wrote {OUT_JSON} ({os.path.getsize(OUT_JSON)} bytes), {OUT_TXT}, {OUT_NPZ}')
log(f"best_single={best_single} pooled={blocks[best_single]['pooled_rmse']:.6f} redP={blocks[best_single]['red_vs_pangu_pct']:+.3f}%; avg_pangu_aifs pooled={blocks['avg_pangu_aifs']['pooled_rmse']:.6f} redP={blocks['avg_pangu_aifs']['red_vs_pangu_pct']:+.3f}%")
log(f'EVAL-ARCO2020-{MODE.upper()}-DONE')
