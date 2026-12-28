"""Evaluate independently retrained seeds for the cascade and single-stage models.
Inputs: split files, Stage-1 pools, and head or Stage-1 checkpoints.
Outputs: JSON and text seed summary for the supporting seed analysis."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train'))
import common as cc
RK = 12
CIN = 47
H = W = 121
CELLS = H * W
N_PIXELS = CELLS
VAR_NAMES = cc.CHANNELS
VAR_UNITS = ['K', 'm/s', 'm/s', 'g/kg', 'm2/s2', 'm2/s2']
VAR_SCALE = np.asarray([1.0, 1.0, 1.0, 1000.0, 1.0, 1.0], dtype=np.float64)
DEFAULT_POOLS = ','.join([cc.STAGE1_POOL, f'{cc.DATA_ROOT}/independent_seeds/stage1/pool_seed2701', f'{cc.DATA_ROOT}/independent_seeds/stage1/pool_seed3701'])
DEFAULT_HEADS = ','.join([f'{cc.CKPT_ROOT}/head_seed1701/checkpoint.pt', f'{cc.DATA_ROOT}/independent_seeds/heads/head_seed2701/checkpoint.pt', f'{cc.DATA_ROOT}/independent_seeds/heads/head_seed3701/checkpoint.pt'])
DEFAULT_STAGE1_CKPTS = ','.join([cc.STAGE1_CKPT, f'{cc.DATA_ROOT}/independent_seeds/stage1/stage1_seed2701/checkpoint.pt', f'{cc.DATA_ROOT}/independent_seeds/stage1/stage1_seed3701/checkpoint.pt'])
ap = argparse.ArgumentParser(description='Evaluate independently retrained seeds for the cascade and single-stage models.')
ap.add_argument('--out', default=f'{cc.DATA_ROOT}/independent_seeds/eval/eval_independent_seeds.json', help='output file path')
ap.add_argument('--anchor-file', default='/data/deltacast/linear/linear_anchor.npz', help='linear baseline weight file (linear_anchor.npz)')
ap.add_argument('--refit-anchor-only', action='store_true', help='only refit the linear baseline')
ap.add_argument('--seeds', default='1701,2701,3701', help='seed ids matching pools, heads, checkpoints')
ap.add_argument('--pools', default=DEFAULT_POOLS, help='Stage-1 pool directories, one per seed')
ap.add_argument('--heads', default=DEFAULT_HEADS, help='head checkpoints, one per seed')
ap.add_argument('--stage1-ckpts', default=DEFAULT_STAGE1_CKPTS, help='Stage-1 checkpoints, one per seed')
ap.add_argument('--limit-slots', type=int, default=0, help='evaluate first N slots only (0 = all)')
A = ap.parse_args()

def _split_csv(s):
    return [x.strip() for x in str(s).split(',') if x.strip()]
SEEDS = [int(x) for x in _split_csv(A.seeds)]
POOL_PATHS = _split_csv(A.pools)
HEAD_PATHS = _split_csv(A.heads)
STAGE1_CKPT_PATHS = _split_csv(A.stage1_ckpts)
assert len(SEEDS) >= 2, f'need >=2 seeds, got {SEEDS}'
assert len(POOL_PATHS) == len(SEEDS) == len(HEAD_PATHS) == len(STAGE1_CKPT_PATHS), (len(SEEDS), len(POOL_PATHS), len(HEAD_PATHS), len(STAGE1_CKPT_PATHS))
assert len(set(SEEDS)) == len(SEEDS), f'duplicate seeds: {SEEDS}'
POOL_BY_SEED = dict(zip(SEEDS, POOL_PATHS))
HEAD_BY_SEED = dict(zip(SEEDS, HEAD_PATHS))
STAGE1_CKPT_BY_SEED = dict(zip(SEEDS, STAGE1_CKPT_PATHS))
QUICK_RUN = A.limit_slots > 0
assert not QUICK_RUN or 0 < A.limit_slots <= 519, A.limit_slots
N_EVAL = A.limit_slots if QUICK_RUN else 519
USE_LINEAR = not QUICK_RUN

def _coverage_for(pool):
    p = os.path.join(pool, 'precompute_coverage.json')
    if os.path.exists(p):
        return p
    return f'{cc.DATA_ROOT}/precompute_coverage.json'
COVERAGE_BY_SEED = {s: _coverage_for(POOL_BY_SEED[s]) for s in SEEDS}
MODELS = ['pangu_backbone']
for _s in SEEDS:
    MODELS.append(f'stage1_only_s{_s}')
if len(SEEDS) >= 2:
    MODELS.append('stage1_only_ens_field')
for _s in SEEDS:
    MODELS.append(f'cascade_seed{_s}')
MODELS.append('cascade_ens_field')
if USE_LINEAR:
    MODELS += ['linear_anchor', 'ridge_val', 'blend_linear_cascade']
torch.set_num_threads(max(1, min(16, os.cpu_count() or 1)))
DEV = 'cpu'

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj

def atomic_write_text(text, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(text)
    os.replace(tmp, path)

class Head(nn.Module):

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))

    def forward(self, x):
        return self.net(x)
t_start_all = time.time()
log(f'eval_main start pid={os.getpid()} host={os.uname().nodename} device={DEV} threads={torch.get_num_threads()} torch={torch.__version__} cuda_visible={torch.cuda.is_available()}')
splits = cc.validate_splits()
meta = splits['meta']
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
train_slots = splits['train']
val_slots = splits['val']
test_slots = splits['test']
assert len(train_slots) == 1024 and len(val_slots) == 428 and (len(test_slots) == 519)
norm = cc.ensure_norm()
assert os.path.abspath(cc.NORM_FILE).endswith('southwest_china/norm_southwest_china.json')
norm_sha = cc.sha256_file(cc.NORM_FILE)
CH = np.load(cc.ALL_DATA, mmap_mode='r')
mu32 = np.asarray(norm['mu'], dtype=np.float32).reshape(6, 1, 1)
sd32 = np.asarray(norm['sd'], dtype=np.float32).reshape(6, 1, 1)
mu64 = np.asarray(norm['mu'], dtype=np.float64).reshape(6, 1, 1)
sd64 = np.asarray(norm['sd'], dtype=np.float64).reshape(6, 1, 1)
mu32b = mu32[None]
sd32b = sd32[None]
mu64b = mu64[None]
sd64b = sd64[None]
log(f"splits PASS train=1024 val=428 test=519 overlaps=0 strict_order=True; norm={cc.NORM_FILE} scope={norm.get('scope')} sha256={norm_sha[:16]}...")

def truth_raw_at(kl, dtype=np.float32):
    kl = int(kl)
    assert 0 <= kl < T, f'slot out of range: {kl}'
    d, p = divmod(kl, 4)
    d = min(d, N - 1)
    assert str(mask[d]) == '1', f'truth mask missing at kl={kl}'
    a = np.asarray(CH[d, :, p], dtype=dtype)
    assert np.isfinite(a).all(), f'non-finite truth at kl={kl}'
    return a
LVARS = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
LAND_MM = {y: [np.load(f'{cc.LAND}/{v}_{y}.npy', mmap_mode='r') for v in LVARS] for y in range(2016, 2021)}

def land_at(ds, hh):
    y = int(ds[:4])
    doy = (dt.date(y, int(ds[4:6]), int(ds[6:8])) - dt.date(y, 1, 1)).days
    idx = doy * 4 + int(hh) // 6
    ms = LAND_MM.get(y)
    blocks = [np.array(m[idx], 'float32') if ms and idx < m.shape[0] else np.full((121, 121), np.nan, 'float32') for m in ms or []]
    b = np.stack(blocks)
    return (b, np.isfinite(b).all(axis=0).astype('float32'))

def check_stage1_lineage_for_seed(s):
    ckpt_path = STAGE1_CKPT_BY_SEED[s]
    pool_path = POOL_BY_SEED[s]
    cov_file = COVERAGE_BY_SEED[s]
    assert os.path.exists(ckpt_path), f'missing Stage-1 checkpoint (seed {s}): {ckpt_path}'
    sha = cc.sha256_file(ckpt_path)
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    assert ck.get('init') == 'random_from_scratch', f"Stage-1 init={ck.get('init')}"
    assert ck.get('window_bottleneck') is True and ck.get('train_window_bottleneck') is True
    assert ck.get('precompute_window_bottleneck') is True
    assert os.path.abspath(str(ck.get('norm_file', ''))) == os.path.abspath(cc.NORM_FILE)
    if ck.get('norm_sha256'):
        assert str(ck['norm_sha256']) == norm_sha, 'Stage-1 norm sha mismatch'
    assert int(ck.get('n_train_slots_used', -1)) == 1024 and int(ck.get('train_limit', 0)) == 0
    assert os.path.exists(cov_file), f'missing precompute coverage (seed {s}): {cov_file}'
    with open(cov_file, 'r', encoding='utf-8') as f:
        cov = json.load(f)
    assert cov.get('checkpoint_sha256') == sha, 'precompute coverage checkpoint sha mismatch'
    assert cov.get('norm_sha256') == norm_sha, 'precompute coverage norm sha mismatch'
    assert cov.get('window_bottleneck') is True and cov.get('init') == 'random_from_scratch'
    assert int(cov.get('candidates_history_valid', -1)) == 1971 and int(cov.get('files_ok', -1)) == 1971
    assert cov.get('split_sizes') == {'train': 1024, 'val': 428, 'test': 519}
    if cov.get('out_dir') is not None:
        assert os.path.abspath(str(cov['out_dir'])) == os.path.abspath(pool_path), f"coverage out_dir mismatch seed {s}: {cov.get('out_dir')} vs {pool_path}"
    return {'seed': int(s), 'checkpoint': ckpt_path, 'checkpoint_sha256': sha, 'pool_dir': pool_path, 'init': ck.get('init'), 'window_bottleneck': True, 'norm_file': ck.get('norm_file'), 'best_val': ck.get('best_val'), 'best_step': ck.get('best_step'), 'static_hash': ck.get('static_hash'), 'coverage_file': cov_file, 'coverage_sha256': cc.sha256_file(cov_file), 'coverage_files_ok': int(cov['files_ok']), 'coverage_candidates': int(cov['candidates_history_valid'])}

def load_heads():
    heads, stats, head_info = ({}, {}, {})
    for s in SEEDS:
        p = HEAD_BY_SEED[s]
        if os.path.isdir(p):
            p = os.path.join(p, 'checkpoint.pt')
        assert os.path.exists(p), f'missing head checkpoint: {p}'
        ck = torch.load(p, map_location='cpu', weights_only=False)
        assert int(ck.get('seed', -1)) == s, f"head seed mismatch {p}: {ck.get('seed')}"
        assert int(ck.get('cin', -1)) == CIN and 'best_state' in ck and ('head' in ck)
        assert os.path.abspath(str(ck.get('train_slots_file', ''))) == os.path.abspath(cc.TRAIN_SLOTS_FILE)
        assert os.path.abspath(str(ck.get('val_slots_file', ''))) == os.path.abspath(cc.VAL_SLOTS_FILE)
        assert int(ck.get('n_train_slots_used', -1)) == 1024 and int(ck.get('train_limit', 0)) == 0
        assert int(ck.get('n_val_slots_used', -1)) == 428
        assert os.path.abspath(str(ck.get('norm_file', ''))) == os.path.abspath(cc.NORM_FILE)
        if ck.get('norm_sha256'):
            assert str(ck['norm_sha256']) == norm_sha, f'head norm sha mismatch {p}'
        assert ck.get('test_slots_used') is False, 'head checkpoint says test slots were used'
        h = Head(CIN).to(DEV)
        h.load_state_dict(ck['head'])
        h.eval()
        heads[s] = h
        profiles_mean = np.asarray(ck['profiles_mean'], dtype=np.float32).reshape(26, 1, 1)
        profiles_std = np.asarray(ck['profiles_std'], dtype=np.float32).reshape(26, 1, 1)
        lm = np.asarray(ck['land_mean'], dtype=np.float32).reshape(8, 1, 1)
        ls = np.asarray(ck['land_std'], dtype=np.float32).reshape(8, 1, 1)
        for arr in (profiles_mean, profiles_std, lm, ls):
            assert np.isfinite(arr).all()
        assert (profiles_std > 0).all() and (ls > 0).all()
        stats[s] = {'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': lm, 'land_std': ls}
        head_info[str(s)] = {'checkpoint': p, 'sha256': cc.sha256_file(p), 'best_val': ck.get('best_val'), 'best_ep': ck.get('best_ep'), 'cin': CIN}
        log(f"head s{s} lineage OK: {p} best_val={ck.get('best_val')} best_ep={ck.get('best_ep')}")
    return (heads, stats, head_info)

def fit_linear_anchor(train_slots, verbose=True):
    S = len(train_slots)
    F = 13
    t0 = time.time()
    B = np.empty((RK, S, 6, N_PIXELS), dtype=np.float64)
    for s, k in enumerate(train_slots):
        bp = cc.background_path(k, meta)
        assert os.path.exists(bp), f'missing bg for anchor fit: {bp}'
        raw = np.load(bp).astype(np.float64)
        bn = (raw - mu64b) / sd64b
        B[:, s] = bn.reshape(RK, 6, N_PIXELS)
        if (s + 1) % 256 == 0 or s + 1 == S:
            log(f'anchor fit: bg preload {s + 1}/{S} ({time.time() - t0:.0f}s)')
    b0 = B[0]
    XtX = np.empty((RK, N_PIXELS, F, F), dtype=np.float64)
    Xty = np.empty((RK, N_PIXELS, F, 6), dtype=np.float64)
    ntr = np.zeros(RK, dtype=np.int64)
    for l in range(RK):
        valid_s, valid_k, valid_tr = ([], [], [])
        for s, k in enumerate(train_slots):
            kl = int(k) + 1 + l
            if kl >= T:
                continue
            d, p = divmod(kl, 4)
            d = min(d, N - 1)
            if str(mask[d]) != '1':
                continue
            tr = np.asarray(CH[d, :, p], dtype=np.float64)
            if not np.isfinite(tr).all():
                continue
            valid_s.append(s)
            valid_k.append(k)
            valid_tr.append(tr)
        Sv = len(valid_s)
        ntr[l] = Sv
        s_idx = np.asarray(valid_s, dtype=np.int64)
        bl = np.ascontiguousarray(B[l, s_idx])
        blT = np.ascontiguousarray(bl.transpose(0, 2, 1))
        b0T = np.ascontiguousarray(b0[s_idx].transpose(0, 2, 1))
        Fmat = np.empty((Sv, N_PIXELS, F), dtype=np.float64)
        Fmat[:, :, :6] = blT
        Fmat[:, :, 6:12] = blT - b0T
        Fmat[:, :, 12] = 1.0
        Dmat = np.empty((Sv, 6, N_PIXELS), dtype=np.float64)
        for vi, tr in enumerate(valid_tr):
            trn = (tr - mu64) / sd64
            Dmat[vi] = trn.reshape(6, N_PIXELS) - bl[vi]
        X = np.ascontiguousarray(Fmat.transpose(1, 0, 2))
        Xt = np.ascontiguousarray(X.transpose(0, 2, 1))
        Dt = np.ascontiguousarray(Dmat.transpose(2, 0, 1))
        XtX[l] = np.matmul(Xt, X)
        Xty[l] = np.matmul(Xt, Dt)
        if verbose:
            log(f'anchor fit: lead {l} valid={Sv} XtX/Xty done ({time.time() - t0:.0f}s)')
        del bl, blT, b0T, Fmat, Dmat, X, Xt, Dt, valid_tr
    lam = 0.001 * float(np.trace(XtX, axis1=-2, axis2=-1).mean()) / F
    A_ = XtX + lam * np.eye(F)[None, None]
    W = np.linalg.solve(A_, Xty)
    W32 = W.reshape(RK, 121, 121, F, 6).astype(np.float32)
    assert np.isfinite(W32).all()
    meta_fit = {'fit_slots_file': cc.TRAIN_SLOTS_FILE, 'n_train_slots': S, 'n_valid_per_lead': [int(x) for x in ntr.tolist()], 'lam': float(lam), 'W_shape': list(W32.shape), 'W_dtype': 'float32', 'W_sha256': hashlib.sha256(W32.tobytes()).hexdigest(), 'fit_norm': cc.NORM_FILE, 'fit_norm_sha256': norm_sha, 'fit_dtype': 'float64', 'ridge_rule': 'lambda = 1e-3 * mean(trace(XtX)) / 13', 'features': 'f13=[b_norm(6), b_norm-b0_norm(6), 1]', 'target': 'truth_norm - b_norm', 'prediction': 'L = b_norm + f13 @ W[l]', 'elapsed_sec': round(time.time() - t0, 1)}
    expected = [1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1023, 1000, 999, 977]
    assert meta_fit['n_valid_per_lead'] == expected, meta_fit['n_valid_per_lead']
    del B, b0, A_, W
    return (W32, meta_fit, XtX, Xty, float(lam))

def val_ridge_search(XtX_tr, Xty_tr, lam_base, val_slots, verbose=True):
    S = len(val_slots)
    F = 13
    NP = N_PIXELS
    ONES = np.ones((1, NP), dtype=np.float64)
    XtXv = np.zeros((RK, NP, F, F), dtype=np.float64)
    Xtyv = np.zeros((RK, NP, F, 6), dtype=np.float64)
    d2v = np.zeros(RK, dtype=np.float64)
    nval = np.zeros(RK, dtype=np.int64)
    t0 = time.time()
    for s, k in enumerate(val_slots):
        k = int(k)
        bp = cc.background_path(k, meta)
        assert os.path.exists(bp), f'missing bg for val ridge search: {bp}'
        raw = np.load(bp).astype(np.float64)
        bn = ((raw - mu64b) / sd64b).reshape(RK, 6, NP)
        b0 = bn[0]
        for l in range(RK):
            kl = k + 1 + l
            if kl >= T:
                continue
            d, p = divmod(kl, 4)
            d = min(d, N - 1)
            if str(mask[d]) != '1':
                continue
            tr = np.asarray(CH[d, :, p], dtype=np.float64)
            if not np.isfinite(tr).all():
                continue
            trn = (tr - mu64) / sd64
            D = trn.reshape(6, NP) - bn[l]
            features_13 = np.concatenate([bn[l], bn[l] - b0, ONES], axis=0)
            XtXv[l] += np.einsum('fn,gn->nfg', features_13, features_13, optimize=True)
            Xtyv[l] += np.einsum('fn,cn->nfc', features_13, D, optimize=True)
            d2v[l] += float(np.dot(D.ravel(), D.ravel()))
            nval[l] += 1
        if (s + 1) % 100 == 0 or s + 1 == S:
            log(f'val ridge search: accum {s + 1}/{S} ({time.time() - t0:.0f}s) nval={nval.tolist()}')
    assert (nval > 0).all(), f'val lead without valid pairs: {nval.tolist()}'
    mults = [1, 3, 10, 30, 100, 300, 1000, 3000]
    grid = []
    W_best = None
    best = None
    for mult in mults:
        lam = float(mult) * float(lam_base)
        A_ = XtX_tr + lam * np.eye(F)[None, None]
        W = np.linalg.solve(A_, Xty_tr)
        assert np.isfinite(W).all()
        mse_l = np.empty(RK, dtype=np.float64)
        for l in range(RK):
            Wl = W[l]
            tmp = np.einsum('nfg,ngc->nfc', XtXv[l], Wl, optimize=True)
            quad = float(np.sum(tmp * Wl))
            lin = float(np.sum(Wl * Xtyv[l]))
            sse = quad - 2.0 * lin + d2v[l]
            mse_l[l] = sse / (float(nval[l]) * NP * 6.0)
        rmse_l = np.sqrt(np.maximum(mse_l, 0.0))
        pooled = float(np.sqrt(np.mean(mse_l)))
        grid.append({'mult': int(mult), 'lam': lam, 'val_pooled_rmse': pooled, 'val_per_lead_rmse': [float(x) for x in rmse_l]})
        log(f'val ridge grid mult={mult:5d} lam={lam:.9g} val_pooled_rmse={pooled:.6f}')
        if best is None or pooled < best[0]:
            best = (pooled, mult, lam, W.reshape(RK, 121, 121, F, 6).astype(np.float32))
    best_val, best_mult, best_lam, W_best32 = best
    meta_v = {'scope': 'val 428 slots ONLY for lambda selection; test 519 never read', 'val_slots_file': cc.VAL_SLOTS_FILE, 'n_val_slots': S, 'n_valid_per_lead': [int(x) for x in nval.tolist()], 'lam_base': float(lam_base), 'mult_grid': mults, 'best_mult': int(best_mult), 'best_lam': float(best_lam), 'best_val_pooled_rmse': float(best_val), 'grid': grid, 'elapsed_sec': round(time.time() - t0, 1)}
    del XtXv, Xtyv, d2v
    return (W_best32, meta_v)
if USE_LINEAR:
    assert os.path.exists(A.anchor_file), f'missing anchor file: {A.anchor_file}'
    az = np.load(A.anchor_file)
    assert 'W' in az.files, 'anchor npz missing W'
    W_cached = np.asarray(az['W'], dtype=np.float32)
    assert W_cached.shape == (RK, 121, 121, 13, 6), W_cached.shape
    assert np.isfinite(W_cached).all()
    cached_info = {'file': A.anchor_file, 'W_shape': list(W_cached.shape), 'W_dtype': str(W_cached.dtype), 'train_slots_file': str(az['train_slots_file']) if 'train_slots_file' in az.files else None, 'n_train_slots': int(az['n_train_slots']) if 'n_train_slots' in az.files else None, 'lam': float(az['lam']) if 'lam' in az.files else None, 'features': str(az['features']) if 'features' in az.files else None, 'ridge_rule': str(az['ridge_rule']) if 'ridge_rule' in az.files else None, 'norm_file': str(az['norm_file']) if 'norm_file' in az.files else None, 'norm_sha256': str(az['norm_sha256']) if 'norm_sha256' in az.files else None}
    assert cached_info['train_slots_file'] is not None and os.path.abspath(cached_info['train_slots_file']) == os.path.abspath(cc.TRAIN_SLOTS_FILE), f"cached linear anchor lineage mismatch: {cached_info['train_slots_file']}"
    assert cached_info['n_train_slots'] == 1024, cached_info['n_train_slots']
    cached_anchor_reusable = cached_info['norm_file'] is not None and os.path.abspath(cached_info['norm_file']) == os.path.abspath(cc.NORM_FILE) and (cached_info['norm_sha256'] == norm_sha)
    cached_info['reused_for_metrics'] = bool(cached_anchor_reusable)
    cached_info['has_train_norm_provenance'] = bool(cached_anchor_reusable)
    log(f'cached linear anchor lineage: 1024-train-file OK n=1024 shape={W_cached.shape}; has_train_norm_provenance={cached_anchor_reusable}')
    if A.refit_anchor_only:
        W_tmp, fit_tmp, _, _, _ = fit_linear_anchor(train_slots, verbose=True)
        log(f"REFIT-ANCHOR-ONLY DONE n_valid={fit_tmp['n_valid_per_lead']} lam={fit_tmp['lam']:.12f} W_sha={fit_tmp['W_sha256'][:16]}... elapsed={fit_tmp['elapsed_sec']}s")
        sys.exit(0)
    W32, fit_info, XtX_tr, Xty_tr, lam_base = fit_linear_anchor(train_slots, verbose=True)
    if cached_anchor_reusable:
        W32 = W_cached.copy()
        anchor_fit_info = {'source': 'cached_anchor_reused_validated_train_norm', **cached_info}
    else:
        log('cached linear anchor lacks norm_southwest_china provenance -> closed-form refit on 1024 train slots')
        anchor_fit_info = {'source': 'refit_closed_form_train_norm', **fit_info}
        log(f" linear_anchor refit DONE n_valid={fit_info['n_valid_per_lead']} lam={fit_info['lam']:.12f} W_sha={fit_info['W_sha256'][:16]}... elapsed={fit_info['elapsed_sec']}s")
    W64 = W32.astype(np.float64)
    log('val-428 RidgeCV search for ridge_val (val only; test 519 untouched) ...')
    W_ridge32, ridge_val_info = val_ridge_search(XtX_tr, Xty_tr, lam_base, val_slots, verbose=True)
    W_ridge64 = W_ridge32.astype(np.float64)
    del XtX_tr, Xty_tr
    log(f"ridge_val selected mult={ridge_val_info['best_mult']} lam={ridge_val_info['best_lam']:.9g} val_pooled_rmse={ridge_val_info['best_val_pooled_rmse']:.6f}")
else:
    cached_info = {'skipped_for_quick_run': True}
    cached_anchor_reusable = False
    anchor_fit_info = {'skipped_for_quick_run': True}
    ridge_val_info = {'skipped_for_quick_run': True}
    W32 = W64 = W_ridge32 = W_ridge64 = None
stage1_info_by_seed = {str(s): check_stage1_lineage_for_seed(s) for s in SEEDS}
stage1_info = stage1_info_by_seed.get('1701', next(iter(stage1_info_by_seed.values())))
heads, head_stats, head_info = load_heads()
for _s in SEEDS:
    _si = stage1_info_by_seed[str(_s)]
    log(f"Stage-1 s{_s} lineage OK: sha={_si['checkpoint_sha256'][:16]}... init={_si['init']} window_bottleneck=True coverage={_si['coverage_files_ok']}/1971 pool={_si['pool_dir']}")
static_np, static_hash = cc.build_static_terrain(train_slots, meta, CH)
dem_flat = static_np[0].astype(np.float64).ravel()
dem_order = np.argsort(dem_flat, kind='mergesort')
n_third = N_PIXELS // 3
mask_low_flat = np.zeros(N_PIXELS, dtype=bool)
mask_high_flat = np.zeros(N_PIXELS, dtype=bool)
mask_low_flat[dem_order[:n_third]] = True
mask_high_flat[dem_order[-n_third:]] = True
mask_low = mask_low_flat.reshape(H, W)
mask_high = mask_high_flat.reshape(H, W)
terrain_ctx = {'static_source': 'common.build_static_terrain (1024 train slots only, z1000 proxy)', 'static_hash': static_hash, 'n_grid_points': N_PIXELS, 'high_elevation_definition': 'top 1/3 static DEM grid points (highest values)', 'low_elevation_definition': 'bottom 1/3 static DEM grid points (lowest values, basin proxy)', 'high_pixels': int(n_third), 'low_pixels': int(n_third), 'excluded_middle_pixels': int(N_PIXELS - 2 * n_third), 'dem_high_min': float(dem_flat[dem_order[-n_third]]), 'dem_low_max': float(dem_flat[dem_order[n_third - 1]]), 'metric': 'normalized-domain MSE over all 519 slots x 12 leads x 6 channels x mask pixels; reduction% vs pangu_backbone'}
log(f"terrain masks: high top-{n_third} DEM>={terrain_ctx['dem_high_min']:.4f}, low bottom-{n_third} DEM<={terrain_ctx['dem_low_max']:.4f}, middle excluded={N_PIXELS - 2 * n_third}")
clim_sum = np.zeros((12, 6, H, W), dtype=np.float64)
clim_cnt = np.zeros(12, dtype=np.int64)
for k in train_slots:
    d, p = divmod(int(k), 4)
    mon = cc.slot_datetime(k, meta).month - 1
    raw = np.asarray(CH[d, :, p], dtype=np.float64)
    clim_sum[mon] += raw
    clim_cnt[mon] += 1
assert (clim_cnt > 0).all(), f'missing calendar month in train slots: {clim_cnt.tolist()}'
clim_raw = (clim_sum / clim_cnt[:, None, None, None]).astype(np.float32)
clim_norm = ((clim_raw - mu32b) / sd32b).astype(np.float32)
clim_ctx = {'scope': "monthly raw physical climatology computed ONLY from the 1024 train slots' init frames", 'month_counts': [int(x) for x in clim_cnt.tolist()], 'keyed_by': 'calendar month of the valid target time (truth/forecast anomaly = field - clim[month])', 'acc_definition': 'Per variable and lead: Pearson correlation over all 519 slots x 121 x 121 pixels between pred anomaly and truth anomaly; pooled ACC over all leads also reported.'}
log(f'calibration clim from 1024 train init frames: month_counts={clim_cnt.tolist()}')
del clim_sum, clim_raw
n_test = len(test_slots)
GH_DIR = '/data/deltacast/ghcnd_yunnan'
STATION_JSON = '/data/deltacast/stations.json'
STATIONS = {'CHM00056444': ('Deqin', 28.45, 98.883, 3318.0), 'CHM00056651': ('Lijiang', 26.833, 100.467, 2394.0), 'CHM00056739': ('Tengchong', 25.117, 98.483, 1650.0), 'CHM00056768': ('Chuxiong', 25.017, 101.517, 1775.0), 'CHM00056778': ('Kunming', 25.017, 102.683, 1892.0), 'CHM00056951': ('Lincang', 23.95, 100.217, 1503.0), 'CHM00056954': ('Lancang', 22.567, 99.933, 1055.0), 'CHM00056964': ("Pu'er", 22.767, 100.983, 1302.0), 'CHM00056985': ('Mengzi', 23.383, 103.383, 1301.0), 'CHM00056492': ('Yibin', 28.8, 104.6, 342.0), 'CHM00056671': ('Huili', 26.65, 102.25, 1788.0), 'CHM00057516': ('Chongqing', 29.583, 106.467, 416.0), 'CHM00057707': ('Bijie', 27.3, 105.233, 1511.0), 'CHM00057902': ('Xingren', 25.433, 105.183, 1379.0), 'CHM00059211': ('Baise', 23.9, 106.6, 177.0)}
SID_LIST = list(STATIONS.keys())
STATION_NAMES = [STATIONS[sid][0] for sid in SID_LIST]
STATION_MODELS = ['pangu_backbone', 'linear_anchor', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade']

def load_ghcn_tavg():
    tgt = {}
    for sid in STATIONS:
        with open(f'{GH_DIR}/{sid}.csv', newline='') as fh:
            for row in csv.DictReader(fh):
                d = row.get('DATE', '')
                if not d.startswith(('2019', '2020')):
                    continue
                v = row.get('TAVG', '')
                try:
                    x = float(v) / 10.0
                except (TypeError, ValueError):
                    continue
                if -60.0 <= x <= 60.0:
                    tgt[sid, d] = x
    return tgt
GHCN_TGT = load_ghcn_tavg()
with open(STATION_JSON, 'r', encoding='utf-8') as _f:
    _station = json.load(_f)
MOS_COEF = {sid: (float(_station['mos']['coef'][sid]['b']), float(_station['mos']['coef'][sid]['a'])) for sid in SID_LIST}
assert len(MOS_COEF) == 15 and _station.get('pairs') == 93420, 'station MOS protocol mismatch'
STATION_BIL = []
for sid in SID_LIST:
    name, lat, lon, elev = STATIONS[sid]
    i_f = (40.0 - lat) / 0.25
    j_f = (lon - 90.0) / 0.25
    i0 = min(max(int(math.floor(i_f)), 0), 119)
    j0 = min(max(int(math.floor(j_f)), 0), 119)
    di = min(max(i_f - i0, 0.0), 1.0)
    dj = min(max(j_f - j0, 0.0), 1.0)
    STATION_BIL.append((i0, j0, di, dj))
_st_i0 = np.asarray([x[0] for x in STATION_BIL], dtype=np.int64)
_st_j0 = np.asarray([x[1] for x in STATION_BIL], dtype=np.int64)
_st_di = np.asarray([x[2] for x in STATION_BIL], dtype=np.float64)
_st_dj = np.asarray([x[3] for x in STATION_BIL], dtype=np.float64)
STATION_Y = np.empty((n_test, RK, 15), dtype=np.float64)
for _i, _k in enumerate(test_slots):
    for _l in range(RK):
        _date = cc.slot_datetime(int(_k) + 1 + _l, meta).date().isoformat()
        for _si, _sid in enumerate(SID_LIST):
            _y = GHCN_TGT.get((_sid, _date))
            assert _y is not None, f'missing GHCN TAVG {_sid} {_date}'
            STATION_Y[_i, _l, _si] = _y
STATION_PRED = {m: np.empty((n_test, RK, 15), dtype=np.float64) for m in STATION_MODELS}
assert STATION_Y.size == 93420
log(f'station TAVG protocol ready: 15 stations x {n_test} slots x {RK} leads = {STATION_Y.size} pairs; MOS coefficients loaded verbatim from {STATION_JSON}')
n_test = len(test_slots)
total_cells = n_test * RK * CELLS
buf_t = np.empty(total_cells, dtype=np.float32)
buf_q = np.empty(total_cells, dtype=np.float32)
buf_w = np.empty(total_cells, dtype=np.float32)
pos = 0
t_thr = time.time()
for si, k in enumerate(test_slots):
    for l in range(RK):
        raw = truth_raw_at(int(k) + 1 + l, np.float32)
        buf_t[pos:pos + CELLS] = raw[0].ravel()
        buf_q[pos:pos + CELLS] = raw[3].ravel()
        u = raw[1]
        v = raw[2]
        buf_w[pos:pos + CELLS] = np.sqrt(u * u + v * v).ravel()
        pos += CELLS
    if (si + 1) % 100 == 0:
        log(f'tail-threshold truth prepass {si + 1}/{n_test} ({time.time() - t_thr:.0f}s)')
assert pos == total_cells
THR_T_P95 = float(np.quantile(buf_t, 0.95))
THR_T_P5 = float(np.quantile(buf_t, 0.05))
THR_Q_P90 = float(np.quantile(buf_q, 0.9))
THR_W_P90 = float(np.quantile(buf_w, 0.9))
del buf_t, buf_q, buf_w
tail_ctx = {'scope': 'thresholds from ALL evaluation-period physical truth values: 519 slots x 12 leads x 121 x 121 pixels', 't850_warm_P95': {'units': 'K', 'quantile': 0.95, 'threshold': THR_T_P95, 'rule': 'truth t850 > P95'}, 't850_cold_P5': {'units': 'K', 'quantile': 0.05, 'threshold': THR_T_P5, 'rule': 'truth t850 < P5'}, 'q850_wet_P90': {'units': 'g/kg', 'quantile': 0.9, 'threshold': THR_Q_P90 * 1000.0, 'rule': 'truth q850 > P90'}, 'wind850_P90': {'units': 'm/s', 'quantile': 0.9, 'threshold': THR_W_P90, 'rule': 'truth sqrt(u850^2+v850^2) > P90'}, 'pooling': 'same-weight mask pooling over all masked (slot, lead, pixel) cells; no additional weighting'}
log(f'tail thresholds: t850 P95={THR_T_P95:.3f}K P5={THR_T_P5:.3f}K | q850 P90={THR_Q_P90 * 1000:.4f}g/kg | wind850 P90={THR_W_P90:.3f}m/s')
EVENTS = ['t850_warm_P95', 't850_cold_P5', 'q850_wet_P90', 'wind850_P90']
WIN = np.outer(np.hanning(H), np.hanning(W)).astype(np.float32)
ky = np.fft.fftfreq(H)[:, None]
kx = np.fft.rfftfreq(W)[None, :]
KRAD = np.sqrt(ky * ky + kx * kx)
HF_KMIN = 0.25
HF_MASK = KRAD >= HF_KMIN
assert HF_MASK.any()
psd_ctx = {'method': '2D Hann-windowed periodogram of each physical field after spatial-mean removal; rfft2 power summed over radial high-frequency mask', 'band_definition': f'radial wavenumber k >= {HF_KMIN} cycles/grid-step (wavelength <= {1.0 / HF_KMIN:.1f} grid points)', 'k_min': HF_KMIN, 'k_max': float(KRAD.max()), 'hf_frequency_bins': int(HF_MASK.sum()), 'retention_ratio': 'sum of predicted high-frequency power / sum of truth high-frequency power, per variable/lead and pooled over leads'}
E = {m: np.zeros((n_test, RK), dtype=np.float64) for m in MODELS}
PHYS_SQ = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
PHYS_BIAS = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
STD_SUM_P = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
STD_SQ_P = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
ACC_SUM_P = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
ACC_SQ_P = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
ACC_AP_AT = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
PSD_P = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
REGION_SQ_HIGH = {m: 0.0 for m in MODELS}
REGION_SQ_LOW = {m: 0.0 for m in MODELS}
TAIL_SQ = {m: {ev: np.zeros(RK, dtype=np.float64) for ev in EVENTS} for m in MODELS}
TAIL_BIAS = {m: {ev: np.zeros(RK, dtype=np.float64) for ev in EVENTS} for m in MODELS}
ERR_PIX_SUM = {m: np.zeros((6, H, W), dtype=np.float64) for m in MODELS}
TRUTH_STD_SUM = np.zeros((RK, 6), dtype=np.float64)
TRUTH_STD_SQ = np.zeros((RK, 6), dtype=np.float64)
TRUTH_ACC_SUM = np.zeros((RK, 6), dtype=np.float64)
TRUTH_ACC_SQ = np.zeros((RK, 6), dtype=np.float64)
TRUTblend_linear_panguSD = np.zeros((RK, 6), dtype=np.float64)
TAIL_CNT = {ev: np.zeros(RK, dtype=np.int64) for ev in EVENTS}
SD_SCALE = sd64[:, 0, 0] * VAR_SCALE
SD_SCALE_SQ = SD_SCALE ** 2

def psd_hf(fields_phys):
    arr = fields_phys.astype(np.float32, copy=False)
    arr = arr - arr.mean(axis=(2, 3), keepdims=True)
    F = np.fft.rfft2(arr * WIN, axes=(2, 3))
    P = F.real * F.real + F.imag * F.imag
    return P[:, :, HF_MASK].sum(axis=-1).astype(np.float64) / float(CELLS * CELLS)

def acc_tail(name, ev, diff, mask):
    sq_acc = TAIL_SQ[name][ev]
    b_acc = TAIL_BIAS[name][ev]
    for l in range(RK):
        ml = mask[l]
        if ml.any():
            v = diff[l][ml].astype(np.float64)
            sq_acc[l] += float(np.dot(v, v))
            b_acc[l] += float(v.sum())
ones13 = np.ones((1, H, W), dtype=np.float64)
n_eval = N_EVAL
BACKGROUND_MAX_DIFF = 0.0
t_loop = time.time()
with torch.inference_mode():
    for i, k in enumerate(test_slots[:n_eval]):
        k = int(k)
        d, p = divmod(k, 4)
        ds = days[d]
        hh = f'{int(hours[p]):02d}'
        z_by_seed = {}
        background_forecast_reference = None
        for s in SEEDS:
            zpath = os.path.join(POOL_BY_SEED[s], f'slot_{k}.npz')
            assert os.path.exists(zpath), f'missing stage1 slot s{s}: {zpath}'
            with np.load(zpath) as z:
                assert tuple(z['d1'].shape) == (RK, 6, H, W) and tuple(z['bg6'].shape) == (RK, 6, H, W)
                d1_s = z['d1'].astype(np.float32)
                background_forecast_seed = z['bg6'].astype(np.float32)
            assert np.isfinite(d1_s).all() and np.isfinite(background_forecast_seed).all(), f'non-finite stage1 pool slot s{s} k={k}'
            if background_forecast_reference is None:
                background_forecast_reference = background_forecast_seed
            else:
                _bd = float(np.max(np.abs(background_forecast_seed - background_forecast_reference)))
                BACKGROUND_MAX_DIFF = max(BACKGROUND_MAX_DIFF, _bd)
                assert _bd <= 1e-05, f'bg6 mismatch across pools at slot k={k} seed s={s}: maxabs={_bd}'
            z_by_seed[s] = (d1_s, background_forecast_seed)
        background_forecast = background_forecast_reference
        stage1_preds = {}
        for s in SEEDS:
            d1_s, background_forecast_seed = z_by_seed[s]
            stage1_preds[s] = (background_forecast_seed + d1_s).astype(np.float32)
        tr_raw = np.stack([truth_raw_at(k + 1 + l, np.float32) for l in range(RK)], axis=0)
        tn32 = ((tr_raw - mu32b) / sd32b).astype(np.float32)
        truth64 = tn32.astype(np.float64)
        c_slot = np.empty((RK, 6, H, W), dtype=np.float32)
        for l in range(RK):
            mon = cc.slot_datetime(k + 1 + l, meta).month - 1
            c_slot[l] = clim_norm[mon]
        c64 = c_slot.astype(np.float64)
        at64 = truth64 - c64
        TRUTH_STD_SUM += truth64.sum(axis=(2, 3))
        TRUTH_STD_SQ += (truth64 * truth64).sum(axis=(2, 3))
        TRUTH_ACC_SUM += at64.sum(axis=(2, 3))
        TRUTH_ACC_SQ += (at64 * at64).sum(axis=(2, 3))
        TRUTblend_linear_panguSD += psd_hf(tr_raw)
        truth_wind = np.sqrt(tr_raw[:, 1] * tr_raw[:, 1] + tr_raw[:, 2] * tr_raw[:, 2]).astype(np.float32)
        ev_masks = {'t850_warm_P95': tr_raw[:, 0] > THR_T_P95, 't850_cold_P5': tr_raw[:, 0] < THR_T_P5, 'q850_wet_P90': tr_raw[:, 3] > THR_Q_P90, 'wind850_P90': truth_wind > THR_W_P90}
        for ev in EVENTS:
            TAIL_CNT[ev] += ev_masks[ev].sum(axis=(1, 2), dtype=np.int64)
        preds = {'pangu_backbone': background_forecast.astype(np.float32)}
        for s in SEEDS:
            preds[f'stage1_only_s{s}'] = stage1_preds[s]
        if len(SEEDS) >= 2:
            preds['stage1_only_ens_field'] = np.mean(np.stack([stage1_preds[s] for s in SEEDS], axis=0), axis=0).astype(np.float32)
        profiles_raw = np.load(cc.profiles_path(k, meta)).astype(np.float32).reshape(26, H, W)
        b_raw, valid_land = land_at(ds, hh)
        for s in SEEDS:
            st = head_stats[s]
            d1_s, background_forecast_seed = z_by_seed[s]
            profiles_normalized = ((profiles_raw - st['profiles_mean']) / st['profiles_std']).astype(np.float32)
            bn = np.nan_to_num((np.nan_to_num(b_raw) - st['land_mean']) / st['land_std'], nan=0.0).astype(np.float32)
            land_in = np.concatenate([bn, valid_land[None]], axis=0).astype(np.float32)
            d1_t = torch.from_numpy(d1_s)
            background_tensor = torch.from_numpy(background_forecast_seed)
            profiles_tensor = torch.from_numpy(profiles_normalized)[None].expand(RK, 26, H, W)
            land_t = torch.from_numpy(land_in)[None].expand(RK, 9, H, W)
            x = torch.cat([d1_t, background_tensor, profiles_tensor, land_t], dim=1)
            assert tuple(x.shape) == (RK, CIN, H, W), tuple(x.shape)
            out = heads[s](x)
            assert tuple(out.shape) == (RK, 6, H, W) and bool(torch.isfinite(out).all())
            preds[f'cascade_seed{s}'] = (stage1_preds[s] + out.numpy()).astype(np.float32)
        ens = np.mean(np.stack([preds[f'cascade_seed{s}'] for s in SEEDS], axis=0), axis=0).astype(np.float32)
        preds['cascade_ens_field'] = ens
        if USE_LINEAR:
            b64 = background_forecast.astype(np.float64)
            b0_64 = b64[0]
            L64 = np.empty((RK, 6, H, W), dtype=np.float64)
            for l in range(RK):
                features_13 = np.concatenate([b64[l], b64[l] - b0_64, ones13], axis=0)
                L64[l] = b64[l] + np.einsum('fhw,hwfc->chw', features_13, W64[l], optimize=True)
            preds['linear_anchor'] = L64.astype(np.float32)
            R64 = np.empty((RK, 6, H, W), dtype=np.float64)
            for l in range(RK):
                features_13 = np.concatenate([b64[l], b64[l] - b0_64, ones13], axis=0)
                R64[l] = b64[l] + np.einsum('fhw,hwfc->chw', features_13, W_ridge64[l], optimize=True)
            preds['ridge_val'] = R64.astype(np.float32)
            preds['blend_linear_cascade'] = (0.5 * L64 + 0.5 * ens.astype(np.float64)).astype(np.float32)
        for name in MODELS:
            pred = preds[name]
            pred64 = pred.astype(np.float64)
            dn64 = pred64 - truth64
            sqdn = dn64 * dn64
            E[name][i] = np.mean(sqdn, axis=(1, 2, 3))
            PHYS_SQ[name] += sqdn.sum(axis=(2, 3)) * SD_SCALE_SQ
            PHYS_BIAS[name] += dn64.sum(axis=(2, 3)) * SD_SCALE
            ERR_PIX_SUM[name] += dn64.sum(axis=0) * SD_SCALE[:, None, None]
            if name in STATION_PRED:
                _t850 = pred64[:, 0] * float(sd64[0, 0, 0]) + float(mu64[0, 0, 0])
                _v = _t850[:, _st_i0, _st_j0] * (1.0 - _st_di) * (1.0 - _st_dj) + _t850[:, _st_i0 + 1, _st_j0] * _st_di * (1.0 - _st_dj) + _t850[:, _st_i0, _st_j0 + 1] * (1.0 - _st_di) * _st_dj + _t850[:, _st_i0 + 1, _st_j0 + 1] * _st_di * _st_dj
                STATION_PRED[name][i] = _v
            STD_SUM_P[name] += pred64.sum(axis=(2, 3))
            STD_SQ_P[name] += (pred64 * pred64).sum(axis=(2, 3))
            ap64 = pred64 - c64
            ACC_SUM_P[name] += ap64.sum(axis=(2, 3))
            ACC_SQ_P[name] += (ap64 * ap64).sum(axis=(2, 3))
            ACC_AP_AT[name] += (ap64 * at64).sum(axis=(2, 3))
            REGION_SQ_HIGH[name] += float(sqdn[:, :, mask_high].sum())
            REGION_SQ_LOW[name] += float(sqdn[:, :, mask_low].sum())
            pred_phys = (pred * sd32b + mu32b).astype(np.float32)
            PSD_P[name] += psd_hf(pred_phys)
            d_t = pred_phys[:, 0] - tr_raw[:, 0]
            acc_tail(name, 't850_warm_P95', d_t, ev_masks['t850_warm_P95'])
            acc_tail(name, 't850_cold_P5', d_t, ev_masks['t850_cold_P5'])
            d_q = (pred_phys[:, 3] - tr_raw[:, 3]) * np.float32(1000.0)
            acc_tail(name, 'q850_wet_P90', d_q, ev_masks['q850_wet_P90'])
            pred_wind = np.sqrt(pred_phys[:, 1] * pred_phys[:, 1] + pred_phys[:, 2] * pred_phys[:, 2]).astype(np.float32)
            acc_tail(name, 'wind850_P90', pred_wind - truth_wind, ev_masks['wind850_P90'])
        if (i + 1) % 25 == 0 or i + 1 == n_eval:
            el = time.time() - t_loop
            log(f'test eval {i + 1}/{n_eval} ({el:.0f}s, eta {(n_eval - i - 1) * el / (i + 1):.0f}s)')
        del z_by_seed, tr_raw, tn32, truth64, c_slot, c64, at64, profiles_raw, b_raw, valid_land
assert np.isfinite(np.stack([E[m][:n_eval] for m in MODELS])).all(), 'non-finite core errors'
log(f'test eval loop done n_eval={n_eval} elapsed={time.time() - t_loop:.0f}s bg6_max_diff={BACKGROUND_MAX_DIFF:.3e}')
if QUICK_RUN:
    _base = {}
    for m in MODELS:
        _e = E[m][:n_eval]
        assert np.isfinite(_e).all()
        _per = np.sqrt(np.mean(_e, axis=0))
        _base[m] = {'pooled_rmse': float(np.sqrt(np.mean(_per ** 2))), 'per_lead_rmse': [float(x) for x in _per]}
    _pg = _base['pangu_backbone']['pooled_rmse']
    for m in MODELS:
        _base[m]['pooled_red_pct'] = (1.0 - _base[m]['pooled_rmse'] / _pg) * 100.0
    _res = {'task': 'eval_independent_seeds', 'quick_run_subset': True, 'limit_slots': int(n_eval), 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start_all, 1), 'device': DEV, 'seeds': [int(s) for s in SEEDS], 'pools': POOL_BY_SEED, 'heads': {str(s): os.path.join(HEAD_BY_SEED[s], 'checkpoint.pt') if os.path.isdir(HEAD_BY_SEED[s]) else HEAD_BY_SEED[s] for s in SEEDS}, 'stage1_ckpts': STAGE1_CKPT_BY_SEED, 'stage1': stage1_info, 'stage1_models': stage1_info_by_seed, 'heads_info': head_info, 'models': _base, 'bg6_max_diff_across_pools': float(BACKGROUND_MAX_DIFF), 'slots': [int(k) for k in test_slots[:n_eval]], 'selfcheck': {'all_core_errors_finite': True, 'quick_run_subset': True, 'heads_all_lineage_ok': bool(len(heads) == len(SEEDS)), 'bg6_consistent_across_pools': bool(BACKGROUND_MAX_DIFF <= 1e-05)}}
    _out_json = A.out
    _out_txt = _out_json[:-5] + '.txt' if _out_json.endswith('.json') else _out_json + '.txt'
    atomic_write_text(json.dumps(to_jsonable(_res), indent=1, ensure_ascii=False), _out_json)
    _lines = ['eval_independent_seeds QUICK-RUN SUBSET (first %d test slots)' % n_eval, f"elapsed_sec: {_res['elapsed_sec']}  bg6_max_diff={BACKGROUND_MAX_DIFF:.3e}", 'model  pooled_rmse  red_pct_vs_pangu']
    for _m in MODELS:
        _lines.append(f"{_m:26s} {_base[_m]['pooled_rmse']:.6f} {_base[_m]['pooled_red_pct']:+.3f}%")
    atomic_write_text('\n'.join(_lines) + '\n', _out_txt)
    log(f'QUICK-RUN-DONE wrote {_out_json} and {_out_txt}')
    raise SystemExit(0)
N_L = n_test * CELLS
N_ALL = n_test * RK * CELLS

def core_summary(e):
    assert e.shape == (n_test, RK) and np.isfinite(e).all()
    per = np.sqrt(np.mean(e, axis=0))
    pooled_primary = float(np.sqrt(np.mean(per ** 2)))
    pooled_sum_l = float(np.sqrt(np.sum(per ** 2)))
    return {'per_lead_rmse': per, 'pooled_primary': pooled_primary, 'pooled_sum_l': pooled_sum_l, 'per_slot_total_rmse': np.sqrt(np.sum(e, axis=1))}
base_sum = {m: core_summary(E[m]) for m in MODELS}
PG = base_sum['pangu_backbone']
for m in MODELS:
    s = base_sum[m]
    s['pooled_red_pct'] = (1.0 - s['pooled_primary'] / PG['pooled_primary']) * 100.0
    s['per_lead_red_pct'] = (1.0 - s['per_lead_rmse'] / PG['per_lead_rmse']) * 100.0

def summarize_seedmean():
    per = np.mean([base_sum[f'cascade_seed{s}']['per_lead_rmse'] for s in SEEDS], axis=0)
    prim = float(np.mean([base_sum[f'cascade_seed{s}']['pooled_primary'] for s in SEEDS]))
    leg = float(np.mean([base_sum[f'cascade_seed{s}']['pooled_sum_l'] for s in SEEDS]))
    red = (1.0 - prim / PG['pooled_primary']) * 100.0
    per_red = (1.0 - per / PG['per_lead_rmse']) * 100.0
    return {'per_lead_rmse': per, 'pooled_primary': prim, 'pooled_sum_l': leg, 'pooled_red_pct': red, 'per_lead_red_pct': per_red, 'per_slot_total_rmse': None, 'kind': 'scalar_seed_mean_not_a_field'}
SEEDMEAN_SUM = summarize_seedmean()
ALL_ROWS = {m: base_sum[m] for m in MODELS}
ALL_ROWS['cascade_seedmean'] = SEEDMEAN_SUM

def make_boot_indices():
    B = 1000
    rng_slot = np.random.default_rng(20261219)
    idx_slot = rng_slot.integers(0, n_test, size=(B, n_test), dtype=np.int32)
    dates = [cc.slot_datetime(k, meta).date() for k in test_slots]
    dmin, dmax = (min(dates), max(dates))
    windows = []
    day = dmin
    last_start = dmax - dt.timedelta(days=6)
    if last_start < dmin:
        last_start = dmin
    while day <= last_start:
        idxs = np.asarray([j for j, dd in enumerate(dates) if day <= dd < day + dt.timedelta(days=7)], dtype=np.int32)
        if len(idxs) > 0:
            windows.append(idxs)
        day += dt.timedelta(days=1)
    assert len(windows) > 0
    rng_blk = np.random.default_rng(20261219)
    idx_blk = np.empty((B, n_test), dtype=np.int32)
    for b in range(B):
        chunks = []
        total = 0
        while total < n_test:
            w = windows[int(rng_blk.integers(0, len(windows)))]
            chunks.append(w)
            total += len(w)
        idx_blk[b] = np.concatenate(chunks)[:n_test]
    sizes = np.asarray([len(w) for w in windows])
    block_meta = {'B': B, 'rng_seed': 20261219, 'n_test_slots': n_test, 'method': 'moving block bootstrap over overlapping 7-calendar-day windows [day, day+7) starting on every calendar day inside the test span; each of B replicates draws windows with replacement until >=519 slots, then trims to 519', 'n_windows': len(windows), 'slots_per_window_min': int(sizes.min()), 'slots_per_window_mean': float(sizes.mean()), 'slots_per_window_max': int(sizes.max()), 'date_min': str(dmin), 'date_max': str(dmax)}
    return (idx_slot, idx_blk, block_meta)

def boot_protocol(idx_mat):
    B = idx_mat.shape[0]
    pg_lead = E['pangu_backbone'][idx_mat].mean(axis=1)
    pg_prim = np.sqrt(np.mean(pg_lead, axis=1))
    pg_leg = np.sqrt(np.sum(pg_lead, axis=1))
    prim_by = {}
    summary = {}
    for m in MODELS:
        lead = E[m][idx_mat].mean(axis=1)
        prim = np.sqrt(np.mean(lead, axis=1))
        leg = np.sqrt(np.sum(lead, axis=1))
        red = (1.0 - prim / pg_prim) * 100.0
        diff = prim - pg_prim
        prim_by[m] = prim
        point_red = float(ALL_ROWS[m]['pooled_red_pct'])
        summary[m] = {'pooled_rmse_ci95': [float(x) for x in np.percentile(prim, [2.5, 97.5])], 'pooled_red_pct_ci95': [float(x) for x in np.percentile(red, [2.5, 97.5])], 'point_pooled_red_pct': point_red, 'boot_mean_red_pct': float(red.mean()), 'boot_median_red_pct': float(np.median(red)), 'boot_ratio_mean_red_pct': float((1.0 - prim.mean() / pg_prim.mean()) * 100.0), 'boot_ratio_median_red_pct': float((1.0 - np.median(prim) / np.median(pg_prim)) * 100.0), 'paired_rmse_diff_vs_pangu_mean': float(diff.mean()), 'paired_rmse_diff_vs_pangu_ci95': [float(x) for x in np.percentile(diff, [2.5, 97.5])], 'significant_better_than_pangu': bool(np.percentile(diff, 97.5) < 0.0), 'sum_l_pooled_rmse_ci95': [float(x) for x in np.percentile(leg, [2.5, 97.5])]}
    seed_prim = np.stack([prim_by[f'cascade_seed{s}'] for s in SEEDS], axis=1)
    prim_sm = seed_prim.mean(axis=1)
    red_sm = (1.0 - prim_sm / pg_prim) * 100.0
    diff_sm = prim_sm - pg_prim
    prim_by['cascade_seedmean'] = prim_sm
    point_red_sm = float(ALL_ROWS['cascade_seedmean']['pooled_red_pct'])
    summary['cascade_seedmean'] = {'pooled_rmse_ci95': [float(x) for x in np.percentile(prim_sm, [2.5, 97.5])], 'pooled_red_pct_ci95': [float(x) for x in np.percentile(red_sm, [2.5, 97.5])], 'point_pooled_red_pct': point_red_sm, 'boot_mean_red_pct': float(red_sm.mean()), 'boot_median_red_pct': float(np.median(red_sm)), 'boot_ratio_mean_red_pct': float((1.0 - prim_sm.mean() / pg_prim.mean()) * 100.0), 'boot_ratio_median_red_pct': float((1.0 - np.median(prim_sm) / np.median(pg_prim)) * 100.0), 'paired_rmse_diff_vs_pangu_mean': float(diff_sm.mean()), 'paired_rmse_diff_vs_pangu_ci95': [float(x) for x in np.percentile(diff_sm, [2.5, 97.5])], 'significant_better_than_pangu': bool(np.percentile(diff_sm, 97.5) < 0.0), 'sum_l_pooled_rmse_ci95': None}
    paired = {}
    for a, b in (('blend_linear_cascade', 'cascade_ens_field'), ('blend_linear_cascade', 'linear_anchor'), ('cascade_ens_field', 'linear_anchor'), ('ridge_val', 'cascade_ens_field'), ('ridge_val', 'linear_anchor'), ('blend_linear_cascade', 'ridge_val')):
        d_rmse = prim_by[a] - prim_by[b]
        d_red_pp = (prim_by[b] - prim_by[a]) / pg_prim * 100.0
        paired[f'{a}_vs_{b}'] = {'paired_pooled_rmse_diff_mean': float(d_rmse.mean()), 'paired_pooled_rmse_diff_ci95': [float(x) for x in np.percentile(d_rmse, [2.5, 97.5])], 'paired_reduction_diff_pp_mean': float(d_red_pp.mean()), 'paired_reduction_diff_pp_ci95': [float(x) for x in np.percentile(d_red_pp, [2.5, 97.5])], 'a_better_significant': bool(np.percentile(d_rmse, 97.5) < 0.0)}
    return (summary, paired)
idx_slot, idx_blk, block_meta = make_boot_indices()
boot_slot_models, paired_slot = boot_protocol(idx_slot)
boot_blk_models, paired_blk = boot_protocol(idx_blk)
BOOT_POINT_DEV = {}
for _proto, _summ in (('slot', boot_slot_models), ('block7d', boot_blk_models)):
    devs = {}
    for _m, _s in _summ.items():
        _p = _s['point_pooled_red_pct']
        d_mean = abs(_s['boot_mean_red_pct'] - _p)
        d_med = abs(_s['boot_median_red_pct'] - _p)
        devs[_m] = {'mean_abs_diff_pp': float(d_mean), 'median_abs_diff_pp': float(d_med)}
        assert d_mean < 0.35, f"bootstrap consistency FAIL [{_proto}] {_m}: point={_p:+.3f}% boot_mean={_s['boot_mean_red_pct']:+.3f}% diff={d_mean:.3f}pp"
        assert d_med < 0.35, f"bootstrap consistency FAIL [{_proto}] {_m}: point={_p:+.3f}% boot_median={_s['boot_median_red_pct']:+.3f}% diff={d_med:.3f}pp"
    BOOT_POINT_DEV[_proto] = devs
log(f"bootstraps done: paired slot B=1000 seed=20261219; block7d windows={block_meta['n_windows']} mean_slots={block_meta['slots_per_window_mean']:.2f} B=1000 seed=20261219; HARD ASSERT bootstrap point consistency PASS (max mean dev={max((v['mean_abs_diff_pp'] for p in BOOT_POINT_DEV.values() for v in p.values())):.4f}pp, max median dev={max((v['median_abs_diff_pp'] for p in BOOT_POINT_DEV.values() for v in p.values())):.4f}pp)")
N_HIGH = n_test * RK * 6 * int(mask_high.sum())
N_LOW = n_test * RK * 6 * int(mask_low.sum())

def build_phys_model(m):
    rmse_l = np.sqrt(PHYS_SQ[m] / N_L).T
    bias_l = (PHYS_BIAS[m] / N_L).T
    rmse_pool = np.sqrt(PHYS_SQ[m].sum(axis=0) / N_ALL)
    bias_pool = PHYS_BIAS[m].sum(axis=0) / N_ALL
    mp = STD_SUM_P[m] / N_L
    vp = np.maximum(STD_SQ_P[m] / N_L - mp * mp, 0.0)
    mt = TRUTH_STD_SUM / N_L
    vt = np.maximum(TRUTH_STD_SQ / N_L - mt * mt, 1e-30)
    sr_l = np.sqrt(vp / vt).T
    mp_all = STD_SUM_P[m].sum(axis=0) / N_ALL
    vp_all = np.maximum(STD_SQ_P[m].sum(axis=0) / N_ALL - mp_all * mp_all, 0.0)
    mt_all = TRUTH_STD_SUM.sum(axis=0) / N_ALL
    vt_all = np.maximum(TRUTH_STD_SQ.sum(axis=0) / N_ALL - mt_all * mt_all, 1e-30)
    sr_pool = np.sqrt(vp_all / vt_all)
    cov = ACC_AP_AT[m] - ACC_SUM_P[m] * TRUTH_ACC_SUM / N_L
    apv = np.maximum(ACC_SQ_P[m] - ACC_SUM_P[m] ** 2 / N_L, 0.0)
    atv = np.maximum(TRUTH_ACC_SQ - TRUTH_ACC_SUM ** 2 / N_L, 0.0)
    acc_l = (cov / np.sqrt(np.maximum(apv * atv, 1e-30))).T
    ap_at_all = ACC_AP_AT[m].sum(axis=0)
    ap_sum_all = ACC_SUM_P[m].sum(axis=0)
    ap_sq_all = ACC_SQ_P[m].sum(axis=0)
    at_sum_all = TRUTH_ACC_SUM.sum(axis=0)
    at_sq_all = TRUTH_ACC_SQ.sum(axis=0)
    cov_all = ap_at_all - ap_sum_all * at_sum_all / N_ALL
    vp_all_acc = np.maximum(ap_sq_all - ap_sum_all ** 2 / N_ALL, 0.0)
    vt_all_acc = np.maximum(at_sq_all - at_sum_all ** 2 / N_ALL, 0.0)
    acc_pool = cov_all / np.sqrt(np.maximum(vp_all_acc * vt_all_acc, 1e-30))
    psd_l = (PSD_P[m] / np.maximum(TRUTblend_linear_panguSD, 1e-30)).T
    psd_pool = PSD_P[m].sum(axis=0) / np.maximum(TRUTblend_linear_panguSD.sum(axis=0), 1e-30)
    out = {'by_variable': {}, 'extreme_tails': {}, 'terrain': {}}
    for ci, var in enumerate(VAR_NAMES):
        out['by_variable'][var] = {'rmse_by_lead': rmse_l[ci], 'rmse_pooled': rmse_pool[ci], 'bias_by_lead': bias_l[ci], 'bias_pooled': bias_pool[ci], 'acc_by_lead': acc_l[ci], 'acc_pooled': acc_pool[ci], 'std_ratio_by_lead': sr_l[ci], 'std_ratio_pooled': sr_pool[ci], 'psd_hf_retention_by_lead': psd_l[ci], 'psd_hf_retention_pooled': psd_pool[ci]}
    for ev in EVENTS:
        cnt = TAIL_CNT[ev].astype(np.float64)
        tot = float(cnt.sum())
        out['extreme_tails'][ev] = {'rmse_by_lead': np.sqrt(TAIL_SQ[m][ev] / np.maximum(cnt, 1.0)), 'bias_by_lead': TAIL_BIAS[m][ev] / np.maximum(cnt, 1.0), 'rmse_pooled': float(np.sqrt(TAIL_SQ[m][ev].sum() / max(tot, 1.0))), 'bias_pooled': float(TAIL_BIAS[m][ev].sum() / max(tot, 1.0))}
    pg_hi = float(np.sqrt(REGION_SQ_HIGH['pangu_backbone'] / N_HIGH))
    pg_lo = float(np.sqrt(REGION_SQ_LOW['pangu_backbone'] / N_LOW))
    rmse_hi = float(np.sqrt(REGION_SQ_HIGH[m] / N_HIGH))
    rmse_lo = float(np.sqrt(REGION_SQ_LOW[m] / N_LOW))
    out['terrain']['high_elevation'] = {'rmse_norm': rmse_hi, 'red_pct_vs_pangu': (1.0 - rmse_hi / pg_hi) * 100.0}
    out['terrain']['low_elevation'] = {'rmse_norm': rmse_lo, 'red_pct_vs_pangu': (1.0 - rmse_lo / pg_lo) * 100.0}
    return out

def combine_nested(vals):
    first = vals[0]
    if isinstance(first, dict):
        return {k: combine_nested([v[k] for v in vals]) for k in first}
    if isinstance(first, np.ndarray):
        return np.mean(np.stack(vals, axis=0), axis=0)
    return float(np.mean(vals))
PHYS_NUM = {m: build_phys_model(m) for m in MODELS}
PHYS_NUM['cascade_seedmean'] = combine_nested([PHYS_NUM[f'cascade_seed{s}'] for s in SEEDS])
log('physical-unit per-variable metrics, ACC, std ratio, PSD HF retention, tail RMSE/Bias, terrain strata done')
BIAS_SHARE_MODELS = ['pangu_backbone', f'stage1_only_s{SEEDS[0]}', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade']
BIAS_SHARE = {}
for _m in BIAS_SHARE_MODELS:
    _per = {}
    _b2sum, _msesum = (0.0, 0.0)
    for _ci, _var in enumerate(VAR_NAMES):
        _mean_err = ERR_PIX_SUM[_m][_ci] / float(n_test * RK)
        _b2 = float(np.mean(_mean_err * _mean_err))
        _mse = float(PHYS_SQ[_m][:, _ci].sum() / float(N_ALL))
        _per[_var] = {'bias2': _b2, 'mse': _mse, 'bias2_share_pct': _b2 / max(_mse, 1e-30) * 100.0}
        _b2sum += _b2
        _msesum += _mse
    _per['all_6ch_pooled'] = {'bias2': _b2sum, 'mse': _msesum, 'bias2_share_pct': _b2sum / max(_msesum, 1e-30) * 100.0}
    BIAS_SHARE[_m] = _per
bias_share_ctx = {'definition': 'physical-unit err=pred-truth per channel; mse=mean over (slot,lead,pixel) err^2; bias2=mean_pixels(mean_{slot,lead} err)^2; share=bias2/mse*100 (bias-share diagnostic); pooled over 12 leads x 519 slots', 'models_reported': BIAS_SHARE_MODELS}
log('bias2 share done: ' + ' | '.join((f"{m}={BIAS_SHARE[m]['all_6ch_pooled']['bias2_share_pct']:.2f}%" for m in BIAS_SHARE_MODELS)))
PER_LEAD_TAIL = {}
for _ev in ('t850_warm_P95', 'q850_wet_P90'):
    _cnt = TAIL_CNT[_ev].astype(np.float64)
    _rmse = {m: np.sqrt(TAIL_SQ[m][_ev] / np.maximum(_cnt, 1.0)) for m in MODELS}
    _pg = np.maximum(_rmse['pangu_backbone'], 1e-30)
    PER_LEAD_TAIL[_ev] = {'tail_counts_by_lead': [int(x) for x in TAIL_CNT[_ev].tolist()], 'rmse_by_lead': {m: [float(x) for x in _rmse[m]] for m in MODELS}, 'red_pct_vs_pangu_by_lead': {m: [float(x) for x in (1.0 - _rmse[m] / _pg) * 100.0] for m in ['linear_anchor', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade']}}
log('per-lead tail reductions done: cascade_ens_field t850_warm_P95=' + ','.join((f'{x:+.2f}' for x in PER_LEAD_TAIL['t850_warm_P95']['red_pct_vs_pangu_by_lead']['cascade_ens_field'])) + ' | q850_wet_P90=' + ','.join((f'{x:+.2f}' for x in PER_LEAD_TAIL['q850_wet_P90']['red_pct_vs_pangu_by_lead']['cascade_ens_field'])))
STATION_RES = {'models': {}, 'pairs': int(STATION_Y.size), 'n_stations': 15}
_ERR_BY_MODEL = {}
for _m in STATION_MODELS:
    _t850 = STATION_PRED[_m]
    _err_by_st = {}
    for _si, _sid in enumerate(SID_LIST):
        _b, _a = MOS_COEF[_sid]
        _pt = _b * (_t850[:, :, _si] - 273.15) + _a
        _err_by_st[_sid] = np.abs(_pt - STATION_Y[:, :, _si])
    _ERR_BY_MODEL[_m] = _err_by_st
_pg_mae_st = {sid: float(_ERR_BY_MODEL['pangu_backbone'][sid].mean()) for sid in SID_LIST}
STATION_RES['pangu_pooled_mae'] = float(np.concatenate([_ERR_BY_MODEL['pangu_backbone'][sid].ravel() for sid in SID_LIST]).mean())
STATION_RES['pangu_per_station_mae'] = {STATIONS[sid][0]: _pg_mae_st[sid] for sid in SID_LIST}
for _m in STATION_MODELS:
    _err_by_st = _ERR_BY_MODEL[_m]
    _per_st = {}
    _skills = []
    for _sid in SID_LIST:
        _nm = STATIONS[_sid][0]
        _mae = float(_err_by_st[_sid].mean())
        _sk = float(1.0 - _mae / max(_pg_mae_st[_sid], 1e-12))
        _per_st[_nm] = {'station_id': _sid, 'mae': _mae, 'skill': _sk, 'skill_pct': _sk * 100.0}
        _skills.append(_sk)
    _pool_mae = float(np.concatenate([_err_by_st[sid].ravel() for sid in SID_LIST]).mean())
    _pool_skill = float(1.0 - _pool_mae / max(STATION_RES['pangu_pooled_mae'], 1e-12))
    STATION_RES['models'][_m] = {'per_station': _per_st, 'pooled_mae': _pool_mae, 'pooled_skill': _pool_skill if _m != 'pangu_backbone' else 0.0, 'pooled_skill_pct': (_pool_skill if _m != 'pangu_backbone' else 0.0) * 100.0, 'macro_mean_skill_15st': float(np.mean(_skills)) if _m != 'pangu_backbone' else 0.0, 'macro_mean_skill_15st_pct': (float(np.mean(_skills)) if _m != 'pangu_backbone' else 0.0) * 100.0, 'positive_stations': int(sum((1 for x in _skills if x > 0))) if _m != 'pangu_backbone' else 0, 'positive_stations_of': 15}
STATION_RES['protocol'] = {'stations': {sid: {'name': v[0], 'lat': v[1], 'lon': v[2], 'elev': v[3]} for sid, v in STATIONS.items()}, 'mos_coef_source': STATION_JSON + ' (mos.coef verbatim; same training-period linear t850->TAVG fit as stations)', 'target': 'GHCN-Daily TAVG (tenths degC / 10), dates 2019/2020', 'pairs': int(STATION_Y.size), 'pair_rule': '15 stations x 519 slots x 12 leads = 93,420 pairs; same target-date rule as stations', 'skill_definition': '1 - MAE_model/MAE_pangu_backbone per station; macro mean over 15 stations; pooled also reported', 'predict_and_truth': 'prediction t850 bilinearly interpolated to station (verbatim station bilinearity), MOS linear mapping, vs day TAVG'}
log('station TAVG done: 93420 pairs; ' + ' | '.join((f"{m} macro15={STATION_RES['models'][m]['macro_mean_skill_15st_pct']:+.2f}% pooled={STATION_RES['models'][m].get('pooled_skill_pct', 0.0):+.2f}%" for m in STATION_MODELS)))
val_last_k = int(val_slots[-1])
val_last_dt = cc.slot_datetime(val_last_k, meta)
boundary_dt = val_last_dt + dt.timedelta(hours=72)
test_dts = [cc.slot_datetime(int(k), meta) for k in test_slots]
_idx_gt72 = [i for i, t in enumerate(test_dts) if t > boundary_dt]
_idx_drop8 = list(range(8, n_test))

def _subset_table(idx):
    idx = np.asarray(idx, dtype=np.int64)
    pts = {}
    pgs = float(np.sqrt(np.mean(E['pangu_backbone'][idx])))
    for m in MODELS:
        p = float(np.sqrt(np.mean(E[m][idx])))
        pts[m] = {'pooled_rmse': p, 'pooled_red_pct': (1.0 - p / pgs) * 100.0}
    psm = float(np.mean([np.sqrt(np.mean(E[f'cascade_seed{s}'][idx])) for s in SEEDS]))
    pts['cascade_seedmean'] = {'pooled_rmse': psm, 'pooled_red_pct': (1.0 - psm / pgs) * 100.0}
    return {'n_slots': int(len(idx)), 'pangu_pooled_rmse': pgs, 'models': pts}

def _slot_info(i):
    t = test_dts[i]
    return {'test_index': int(i), 'slot': int(test_slots[i]), 'datetime': t.strftime('%Y-%m-%d %H:%M'), 'gap_hours_from_val_last': float((t - val_last_dt).total_seconds() / 3600.0)}
TRIM = {'val_last_slot': val_last_k, 'val_last_dt': val_last_dt.strftime('%Y-%m-%d %H:%M'), 'boundary_plus72h_dt': boundary_dt.strftime('%Y-%m-%d %H:%M'), 'rule_gt72_init': 'keep test slots whose init time is strictly > val_last + 72h; drops test slots whose init frames fall inside the val-last 72h target window', 'gt72': {'n_slots': int(len(_idx_gt72)), 'first_kept': _slot_info(_idx_gt72[0]) if _idx_gt72 else None, 'dropped': [_slot_info(i) for i in range(n_test) if i not in set(_idx_gt72)], **_subset_table(_idx_gt72)}, 'drop_first_8': {'n_slots': int(len(_idx_drop8)), 'note': 'conservative test_511: drop first 8 test slots; the 8th (index 7) is at +84h from val last, dropped so the 24h history window [k-3,k] starts at/after val_last+72h', 'first_kept': _slot_info(_idx_drop8[0]) if _idx_drop8 else None, 'dropped': [_slot_info(i) for i in range(8)], **_subset_table(_idx_drop8)}}
log(f"trim72 sensitivity: val_last={TRIM['val_last_dt']} boundary={TRIM['boundary_plus72h_dt']} gt72 n={len(_idx_gt72)} first_kept={TRIM['gt72']['first_kept']['datetime']} | drop_first_8 n={len(_idx_drop8)} first_kept={TRIM['drop_first_8']['first_kept']['datetime']}")

def round_nested(obj, nd=6):
    if isinstance(obj, dict):
        return {k: round_nested(v, nd) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return np.round(obj.astype(np.float64), nd).tolist()
    if isinstance(obj, (list, tuple)):
        return [round_nested(v, nd) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), nd)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj
model_rows = {}
for name, row in ALL_ROWS.items():
    d = {'pooled_rmse': round(float(row['pooled_primary']), 6), 'pooled_rmse_precise': float(row['pooled_primary']), 'pooled_red_pct': round(float(row['pooled_red_pct']), 3), 'pooled_red_pct_precise': float(row['pooled_red_pct']), 'per_lead_rmse': [round(float(x), 6) for x in row['per_lead_rmse']], 'per_lead_rmse_precise': [float(x) for x in row['per_lead_rmse']], 'per_lead_red_pct': [round(float(x), 3) for x in row['per_lead_red_pct']], 'pooled_rmse_sum_l': round(float(row['pooled_sum_l']), 6), 'pooled_rmse_sum_l_precise': float(row['pooled_sum_l']), 'pooled_red_pct_sum_l': round((1.0 - row['pooled_sum_l'] / PG['pooled_sum_l']) * 100.0, 3), 'boot_slot': boot_slot_models[name], 'boot_block7d': boot_blk_models[name]}
    if row['per_slot_total_rmse'] is not None:
        d['per_slot_total_rmse'] = [round(float(x), 6) for x in row['per_slot_total_rmse']]
        d['per_slot_n_leads'] = [RK] * n_test
    if name == 'cascade_seedmean':
        d['kind'] = 'scalar_seed_mean_not_a_field'
    model_rows[name] = d
phys_ctx = {'units': {v: u for v, u in zip(VAR_NAMES, VAR_UNITS)}, 'variable_order': VAR_NAMES, 'q850_note': 'q850 reported in g/kg (raw kg/kg multiplied by 1000)', 'cell_counts': {'per_lead': N_L, 'all_12_leads': N_ALL, 'n_test_slots': n_test}, 'rmse_definition': 'per-lead RMSE = sqrt(mean over 519 slots x 121 x 121 pixels of squared physical error); pooled = sqrt(mean over all leads, slots, pixels)', 'bias_definition': 'mean(pred - truth) in physical units over the same cell set', 'std_ratio_definition': 'pooled std(pred)/std(truth) per variable over all 519 slots x 12 leads x pixels (computed in normalized domain; affine unit scaling cancels identically in the ratio)', 'acc': clim_ctx, 'psd_high_frequency': psd_ctx, 'extreme_tails': tail_ctx, 'tail_counts_by_lead': {ev: [int(x) for x in TAIL_CNT[ev].tolist()] for ev in EVENTS}, 'tail_counts_pooled': {ev: int(TAIL_CNT[ev].sum()) for ev in EVENTS}, 'terrain': terrain_ctx, 'seedmean_note': 'cascade_seedmean physical/tail/terrain entries are scalar means of the three per-seed entries (not a field ensemble)'}
res = {'task': 'eval_independent_seeds', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start_all, 1), 'device': 'cpu', 'host': os.uname().nodename, 'torch': torch.__version__, 'seeds': [int(s) for s in SEEDS], 'pools': {str(s): POOL_BY_SEED[s] for s in SEEDS}, 'head_paths': {str(s): os.path.join(HEAD_BY_SEED[s], 'checkpoint.pt') if os.path.isdir(HEAD_BY_SEED[s]) else HEAD_BY_SEED[s] for s in SEEDS}, 'stage1_ckpts': {str(s): STAGE1_CKPT_BY_SEED[s] for s in SEEDS}, 'bg6_max_diff_across_pools': float(BACKGROUND_MAX_DIFF), 'splits': {'train_slots_file': splits['train_file'], 'val_slots_file': splits['val_file'], 'test_slots_file': splits['test_file'], 'sizes': splits['sizes'], 'overlaps': splits['overlaps'], 'first_dt': splits['first_dt'], 'last_dt': splits['last_dt']}, 'normalization': {'file': cc.NORM_FILE, 'scope': norm.get('scope'), 'n_slots': norm.get('n_slots'), 'sha256': norm_sha, 'only_norm_used': 'norm_southwest_china.json'}, 'anchor': {'cached_anchor_lineage': cached_info, 'linear_anchor': anchor_fit_info, 'ridge_val_selection': ridge_val_info, 'ridge_val_W_sha256': hashlib.sha256(W_ridge32.tobytes()).hexdigest(), 'note': 'cached linear linear_anchor.npz was checked for 1024-slot lineage; it has no norm_southwest_china provenance and was NOT used for metrics. linear_anchor is the closed-form refit on the 1024 train slots with norm_southwest_china shown under linear_anchor; ridge_val uses the same family with the ridge multiplier selected ONLY on val 428 (test 519 untouched).'}, 'stage1': stage1_info, 'stage1_models': stage1_info_by_seed, 'heads': head_info, 'metric_definition': {'e_l': 'mean over 6 channels x 121 x 121 of (pred_norm - truth_norm)^2, norm_southwest_china domain', 'per_lead_rmse': 'sqrt(mean over 519 slots of e_l)', 'pooled_rmse': 'sqrt(mean_l(mean_slots(e_l)))  [primary per task spec]', 'pooled_rmse_sum_l': 'sqrt(sum_l(mean_slots(e_l)))  [sum_l convention; = sqrt(12)*primary here]', 'reduction_pct': '(1 - model/pangu_backbone) * 100 using the same pooled definition', 'per_seed_rows': "stage1_only_seed<seed> = bg6 + d1 from that seed's Stage-1 pool; cascade_seed<seed> = stage1_only_seed<seed> + head_seed<seed>(d1_seed,bg6_s,profiles,land)", 'cascade_ens_field': 'equal-weight field mean of cascade_seed1701/cascade_seed2701/cascade_seed3701 in norm_southwest_china space', 'stage1_only_ens_field': 'equal-weight field mean of the three per-seed stage1_only_seed<seed> fields', 'cascade_seedmean': 'scalar mean of the three per-seed cascade pooled metrics (not a field ensemble)', 'blend_linear_cascade': 'field-level 0.5*linear_anchor + 0.5*cascade_ens_field(deltacast_pangu_ens) in norm_southwest_china space'}, 'bootstrap': {'paired_slot': {'B': 1000, 'rng_seed': 20261219, 'method': 'paired bootstrap resampling the 519 test slots with replacement; identical indices for all models'}, 'moving_block_7d': block_meta, 'paired_comparisons_slot': paired_slot, 'paired_comparisons_block7d': paired_blk, 'note': 'per-model CIs are in models.<name>.boot_slot / boot_block7d'}, 'pangu_pooled_rmse': model_rows['pangu_backbone']['pooled_rmse'], 'models': model_rows, 'physical_metrics_context': phys_ctx, 'physical_metrics': {'models': round_nested(PHYS_NUM, 6)}, 'bias2_share_context': bias_share_ctx, 'bias2_share': round_nested(BIAS_SHARE, 6), 'per_lead_tail_reductions': round_nested(PER_LEAD_TAIL, 6), 'station_tavg': round_nested(STATION_RES, 6), 'trim72_sensitivity': round_nested(TRIM, 6), 'bootstrap_point_consistency': round_nested(BOOT_POINT_DEV, 6), 'slots': [int(k) for k in test_slots]}

def all_finite_nested(obj):
    if isinstance(obj, dict):
        return all((all_finite_nested(v) for v in obj.values()))
    if isinstance(obj, (list, tuple)):
        return all((all_finite_nested(v) for v in obj))
    if isinstance(obj, (np.ndarray,)):
        return bool(np.isfinite(obj).all())
    if isinstance(obj, (np.floating, float)):
        return bool(math.isfinite(float(obj)))
    return True

def headline_of(name):
    r = res['models'][name]
    return {'pooled_rmse': r['pooled_rmse'], 'pooled_red_pct': r['pooled_red_pct'], 'boot_slot_red_ci95': r['boot_slot']['pooled_red_pct_ci95'], 'boot_block7d_red_ci95': r['boot_block7d']['pooled_red_pct_ci95'], 'boot_block7d_paired_rmse_diff_ci95': r['boot_block7d']['paired_rmse_diff_vs_pangu_ci95']}
res['headline'] = {'pangu_backbone': headline_of('pangu_backbone'), 'stage1_only_ens_field': headline_of('stage1_only_ens_field'), 'linear_anchor': headline_of('linear_anchor'), 'ridge_val': headline_of('ridge_val'), 'cascade_ens_field_deltacast_pangu_ens': headline_of('cascade_ens_field'), 'blend_linear_cascade': headline_of('blend_linear_cascade'), 'cascade_seedmean': headline_of('cascade_seedmean')}
for _s in SEEDS:
    res['headline'][f'cascade_seed{_s}'] = headline_of(f'cascade_seed{_s}')
selfcheck = {'splits_zero_overlap_strict_order': True, 'test_slots_n': int(n_test), 'test_slots_n_is_expected': bool(n_test == 519), 'stage1_random_init_window_true': bool(all((v['init'] == 'random_from_scratch' and v['window_bottleneck'] is True for v in stage1_info_by_seed.values()))), 'heads_all_3_lineage': bool(len(heads) == len(SEEDS)), 'cached_anchor_lineage_ok': True, 'cached_anchor_reused_for_metrics': bool(cached_anchor_reusable), 'anchor_train_norm_or_refit': bool(cached_anchor_reusable or str(anchor_fit_info.get('source', '')).startswith('refit')), 'pool_coverage_1971': bool(all((v['coverage_files_ok'] == 1971 and v['coverage_candidates'] == 1971 for v in stage1_info_by_seed.values()))), 'all_core_errors_finite': bool(np.isfinite(np.stack([E[m] for m in MODELS])).all()), 'all_physical_metrics_finite': bool(all_finite_nested(PHYS_NUM)), 'pangu_reduction_zero': bool(abs(res['models']['pangu_backbone']['pooled_red_pct_precise']) < 1e-09), 'bootstrap_ci_finite': bool(all_finite_nested({m: res['models'][m]['boot_slot'] for m in res['models']}) and all_finite_nested({m: res['models'][m]['boot_block7d'] for m in res['models']})), 'bootstrap_point_consistency_slot': bool(all((v['mean_abs_diff_pp'] < 0.35 and v['median_abs_diff_pp'] < 0.35 for v in BOOT_POINT_DEV['slot'].values()))), 'bootstrap_point_consistency_block7d': bool(all((v['mean_abs_diff_pp'] < 0.35 and v['median_abs_diff_pp'] < 0.35 for v in BOOT_POINT_DEV['block7d'].values()))), 'ridge_val_selected_on_val_only': bool(ridge_val_info['val_slots_file'].endswith('slots_val.json')), 'ridge_val_best_mult': int(ridge_val_info['best_mult']), 'trim72_gt72_n_slots': int(len(_idx_gt72)), 'trim72_drop_first_8_n_slots': int(len(_idx_drop8)), 'station_tavg_pairs_is_93420': bool(STATION_Y.size == 93420), 'bias2_share_all_finite': bool(all_finite_nested(BIAS_SHARE))}
selfcheck['overall_pass'] = bool(selfcheck['test_slots_n_is_expected'] and selfcheck['stage1_random_init_window_true'] and selfcheck['heads_all_3_lineage'] and selfcheck['cached_anchor_lineage_ok'] and selfcheck['anchor_train_norm_or_refit'] and selfcheck['pool_coverage_1971'] and selfcheck['all_core_errors_finite'] and selfcheck['all_physical_metrics_finite'] and selfcheck['pangu_reduction_zero'] and selfcheck['bootstrap_ci_finite'] and selfcheck['bootstrap_point_consistency_slot'] and selfcheck['bootstrap_point_consistency_block7d'] and selfcheck['ridge_val_selected_on_val_only'] and selfcheck['station_tavg_pairs_is_93420'] and selfcheck['bias2_share_all_finite'])
res['selfcheck'] = selfcheck
res['elapsed_sec'] = round(time.time() - t_start_all, 1)
assert selfcheck['overall_pass'], f'selfcheck failed: {selfcheck}'
out_json = A.out
out_txt = out_json[:-5] + '.txt' if out_json.endswith('.json') else out_json + '.txt'
atomic_write_text(json.dumps(res, indent=1, ensure_ascii=False), out_json)
log(f'wrote {out_json}')

def fmt_ci(v, nd=3, signed=True):
    if v is None:
        return 'NA'
    fmt = f'{{:+.{nd}f}}' if signed else f'{{:.{nd}f}}'
    return '[' + ','.join((fmt.format(float(x)) for x in v)) + ']'
lines = []
add = lines.append
add('southwest China 3-seed Stage-1+head evaluation on 519 strict chronological test slots')
add(f"generated_at: {res['generated_at']}  elapsed_sec: {res['elapsed_sec']}  device: cpu  seeds={SEEDS}")
add(f"split: train 1024 ({splits['first_dt']['train']}..{splits['last_dt']['train']}), val 428 ({splits['first_dt']['val']}..{splits['last_dt']['val']}), test 519 ({splits['first_dt']['test']}..{splits['last_dt']['test']}); overlaps=0, strict order")
add(f"normalization: norm_southwest_china.json ONLY scope={norm.get('scope')} n_slots={norm.get('n_slots')} sha256={norm_sha[:16]}...")
add(f"cached linear anchor lineage: train_slots_file={cached_info['train_slots_file']} n={cached_info['n_train_slots']} shape={cached_info['W_shape']} train_norm_provenance={cached_info['has_train_norm_provenance']} reused={cached_anchor_reusable}")
add(f" linear anchor: source={anchor_fit_info.get('source')} n_train=1024 n_valid_per_lead={anchor_fit_info.get('n_valid_per_lead')} lam={anchor_fit_info.get('lam')} W_sha256={anchor_fit_info.get('W_sha256', 'NA')}")
add(f"ridge_val (lambda selected on validation only): lambda selected ONLY on val 428 (n={ridge_val_info['n_val_slots']}) mult_grid={ridge_val_info['mult_grid']} best_mult={ridge_val_info['best_mult']} best_lam={ridge_val_info['best_lam']:.9g} val_pooled_rmse={ridge_val_info['best_val_pooled_rmse']:.6f}")
for _s in SEEDS:
    _si = stage1_info_by_seed[str(_s)]
    add(f"Stage-1 s{_s}: {_si['checkpoint']} sha256={_si['checkpoint_sha256'][:16]}... pool={_si['pool_dir']} init={_si['init']} window_bottleneck=True best_val={_si['best_val']} best_step={_si['best_step']}")
add('heads: ' + ', '.join((f"s{s} best_val={head_info[str(s)]['best_val']}" for s in SEEDS)))
add(f'bg6 max abs diff across pools: {BACKGROUND_MAX_DIFF:.3e}')
add('Ensemble: cascade_ens_field = equal-weight field mean of cascade_seed<seed> in norm_southwest_china space; stage1_only_ens_field = equal-weight field mean of stage1_only_seed<seed>.')
add('')
add('Core pooled table (norm_southwest_china domain)')
add('  pooled_primary = sqrt(mean_l(mean_slots(e_l))) [task spec]')
add('  pooled_sum_l  = sqrt(sum_l(mean_slots(e_l)))  [sum_l convention; = sqrt(12)*primary here]')
add(f"  {'model':20s} {'pooled':>9s} {'sum_l':>9s} {'red_pct':>9s}  {'slot_red_CI95%':<20s} {'block7d_red_CI95%':<21s} {'block7d_diff_rmse_CI95':<23s}")
for name in list(ALL_ROWS):
    r = res['models'][name]
    add(f"  {name:20s} {r['pooled_rmse']:9.6f} {r['pooled_rmse_sum_l']:9.6f} {r['pooled_red_pct']:+8.3f}%  {fmt_ci(r['boot_slot']['pooled_red_pct_ci95']):<20s} {fmt_ci(r['boot_block7d']['pooled_red_pct_ci95']):<21s} {fmt_ci(r['boot_block7d']['paired_rmse_diff_vs_pangu_ci95'], 4):<23s}")
add('')
add('Bootstrap protocols:')
add(f"  slot: B={res['bootstrap']['paired_slot']['B']} rng={res['bootstrap']['paired_slot']['rng_seed']} {res['bootstrap']['paired_slot']['method']}")
bm = res['bootstrap']['moving_block_7d']
add(f"  block7d: B={bm['B']} rng={bm['rng_seed']} windows={bm['n_windows']} slots/window mean={bm['slots_per_window_mean']:.2f} range={bm['slots_per_window_min']}..{bm['slots_per_window_max']} method={bm['method']}")
for proto, pairs in (('slot', paired_slot), ('block7d', paired_blk)):
    for pname, p in pairs.items():
        add(f"  paired[{proto}] {pname}: rmse_diff={p['paired_pooled_rmse_diff_mean']:+.6f} CI95={fmt_ci(p['paired_pooled_rmse_diff_ci95'], 6)} | red_diff={p['paired_reduction_diff_pp_mean']:+.3f}pp CI95={fmt_ci(p['paired_reduction_diff_pp_ci95'], 3)}")
add('')
add('Per-lead RMSE (norm_southwest_china) for key models:')
key_models = ['pangu_backbone', f'stage1_only_s{SEEDS[0]}', 'linear_anchor', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade']
add('  lead  ' + '  '.join((f'{m:>16s}' for m in key_models)))
for l in range(RK):
    add(f'  {l:2d}    ' + '  '.join((f"{res['models'][m]['per_lead_rmse'][l]:16.6f}" for m in key_models)))
add('')
add('Physical-unit per-variable metrics (full per-lead arrays in eval_main.json):')
add('  units: ' + ', '.join((f'{v}={u}' for v, u in zip(VAR_NAMES, VAR_UNITS))) + '; q850 converted kg/kg -> g/kg (x1000)')
add(f"  ACC: monthly climatology from 1024 train-slot init frames only (month_counts={clim_ctx['month_counts']}); Pearson correlation of pred/truth anomalies over 519 slots x 121 x 121 pixels per lead; pooled also reported.")
add(f"  PSD: {psd_ctx['method']}; band={psd_ctx['band_definition']}; retention=pred/truth HF power")
for var, unit in zip(VAR_NAMES, VAR_UNITS):
    add(f"  [{var} ({unit})] {'model':20s} {'rmse_pool':>12s} {'bias_pool':>12s} {'acc_pool':>9s} {'acc_meanL':>10s} {'std_ratio':>10s} {'psd_ret':>9s}")
    for name in key_models:
        x = res['physical_metrics']['models'][name]['by_variable'][var]
        acc_mean = float(np.mean(x['acc_by_lead']))
        add(f"    {'':22s}{name:20s} {x['rmse_pooled']:12.6f} {x['bias_pooled']:+12.6f} {x['acc_pooled']:9.5f} {acc_mean:10.5f} {x['std_ratio_pooled']:10.5f} {x['psd_hf_retention_pooled']:9.5f}")
add('')
add('Extreme-tail conditional metrics (physical units; truth-quantile masks, same-weight pooling; pooled over all leads):')
for ev in EVENTS:
    tctx = phys_ctx['extreme_tails'][ev]
    add(f"  [{ev}] units={tctx['units']} rule={tctx['rule']} threshold={tctx['threshold']:.6g} pooled_cells={phys_ctx['tail_counts_pooled'][ev]}")
    for name in key_models:
        x = res['physical_metrics']['models'][name]['extreme_tails'][ev]
        add(f"    {name:20s} rmse={x['rmse_pooled']:.6f}  bias={x['bias_pooled']:+.6f}")
add('')
add('Terrain elevation strata: reduction% vs pangu_backbone (norm_southwest_china MSE; top/bottom 1/3 = 4880 pixels each):')
add(f"  dem_high_min={terrain_ctx['dem_high_min']:.5f} dem_low_max={terrain_ctx['dem_low_max']:.5f} middle_excluded={terrain_ctx['excluded_middle_pixels']}")
for name in res['models']:
    t = res['physical_metrics']['models'][name]['terrain']
    add(f"  {name:20s} high_elev_red={t['high_elevation']['red_pct_vs_pangu']:+7.3f}%  low_elev_red={t['low_elevation']['red_pct_vs_pangu']:+7.3f}%")
add('')
add('Bias^2 share of MSE (%) [physical units; err=pred-truth pooled over 12 leads x 519 slots; bias-share diagnostic]:')
add('  channel  ' + '  '.join((f'{m:>18s}' for m in BIAS_SHARE_MODELS)))
for var in VAR_NAMES:
    add(f'  {var:7s}  ' + '  '.join((f"{BIAS_SHARE[m][var]['bias2_share_pct']:18.3f}" for m in BIAS_SHARE_MODELS)))
add(f"  {'ALL6':7s}  " + '  '.join((f"{BIAS_SHARE[m]['all_6ch_pooled']['bias2_share_pct']:18.3f}" for m in BIAS_SHARE_MODELS)))
add('')
add('Per-lead extreme-tail RMSE & reduction% vs pangu_backbone (physical units;  cascade_ens_field):')
for ev in ('t850_warm_P95', 'q850_wet_P90'):
    rl = PER_LEAD_TAIL[ev]['rmse_by_lead']
    rr = PER_LEAD_TAIL[ev]['red_pct_vs_pangu_by_lead']
    add(f"  [{ev}] tail_counts_by_lead={PER_LEAD_TAIL[ev]['tail_counts_by_lead']}")
    add('    lead       pangu_rmse   cascade_rmse  cascade_red%  ridge_val_red%  blend_linear_cascade_red%')
    for l in range(RK):
        add(f"    {l:2d} ({6 * (l + 1):2d}h) {rl['pangu_backbone'][l]:11.6f} {rl['cascade_ens_field'][l]:13.6f} {rr['cascade_ens_field'][l]:+12.3f} {rr['ridge_val'][l]:+14.3f} {rr['blend_linear_cascade'][l]:+13.3f}")
    add(f'    pooled     ' + '  '.join((f"{m}={res['physical_metrics']['models'][m]['extreme_tails'][ev]['rmse_pooled']:.6f}" for m in ['pangu_backbone', 'cascade_ens_field', 'ridge_val', 'blend_linear_cascade'])))
add('')
add(f"15-station GHCN-Daily TAVG MAE skill (pairs={STATION_RES['pairs']}; stations protocol & MOS coefficients verbatim):")
add('  station        id          pangu_MAE  cascade_MAE  cascade_skill%  ridge_skill%  blend_linear_cascade_skill%')
for sid in SID_LIST:
    nm = STATIONS[sid][0]
    add(f"  {nm:8s} {sid:11s} {STATION_RES['models']['pangu_backbone']['per_station'][nm]['mae']:10.4f} {STATION_RES['models']['cascade_ens_field']['per_station'][nm]['mae']:12.4f} {STATION_RES['models']['cascade_ens_field']['per_station'][nm]['skill_pct']:+14.3f} {STATION_RES['models']['ridge_val']['per_station'][nm]['skill_pct']:+12.3f} {STATION_RES['models']['blend_linear_cascade']['per_station'][nm]['skill_pct']:+14.3f}")
for m in STATION_MODELS:
    sm = STATION_RES['models'][m]
    add(f"  {m:20s} macro_mean_skill_15st={sm['macro_mean_skill_15st_pct']:+.3f}%  pooled_skill={sm['pooled_skill_pct']:+.3f}%  pooled_MAE={sm['pooled_mae']:.4f}  positive={sm['positive_stations']}/15")
add('')
add('72h boundary-trim sensitivity (last validation day + 72h boundary):')
add(f"  val_last_slot={TRIM['val_last_slot']} val_last_dt={TRIM['val_last_dt']} boundary+72h={TRIM['boundary_plus72h_dt']}")
for key, label in (('gt72', 'strict >72h init (drops <=72h slots)'), ('drop_first_8', 'conservative drop first 8 (test_511)')):
    tr = TRIM[key]
    add(f"  [{key}] {label}: n_slots={tr['n_slots']} first_kept={tr['first_kept']['datetime']} (gap={tr['first_kept']['gap_hours_from_val_last']:.0f}h) dropped={[d['slot'] for d in tr['dropped']]}")
    add(f"    {'model':20s} {'pooled':>10s} {'red_pct':>9s}")
    for m in list(ALL_ROWS):
        row = tr['models'][m]
        add(f"    {m:20s} {row['pooled_rmse']:10.6f} {row['pooled_red_pct']:+8.3f}%")
add('')
add('Bootstrap point-consistency (max |boot mean/median red - point red| pp; hard assert < 0.35pp):')
for proto, devs in BOOT_POINT_DEV.items():
    for m, v in devs.items():
        add(f"  [{proto:7s}] {m:20s} mean_dev={v['mean_abs_diff_pp']:.4f}pp  median_dev={v['median_abs_diff_pp']:.4f}pp")
add('')
add('Selfcheck:')
for k, v in selfcheck.items():
    add(f'  {k}: {v}')
atomic_write_text('\n'.join(lines) + '\n', out_txt)
log(f'wrote {out_txt}')
log(f"EVAL-MAIN-DONE pass={selfcheck['overall_pass']} blend_linear_cascade_red={res['models']['blend_linear_cascade']['pooled_red_pct']:+.3f}% deltacast_pangu_ens_red={res['models']['cascade_ens_field']['pooled_red_pct']:+.3f}% linear_anchor_red={res['models']['linear_anchor']['pooled_red_pct']:+.3f}%")
