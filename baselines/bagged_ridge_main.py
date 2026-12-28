"""Fit and evaluate bagged ridge and a single ridge baseline for the southwest China split.
Inputs: five-year archive, split files, normalization, and Stage-1 pools.
Outputs: JSON summary and text report; supplies ridge rows for Table 1."""
import argparse
import datetime as dt
import gc
import hashlib
import json
import os
import sys
import time
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train'))
import common as cc
RK = 12
H = W = 121
NP = H * W
F = 13
MULTS = [1, 3, 10, 30, 100, 300, 1000, 3000]
DEFAULT_OUT = '/data/deltacast/southwest_china/independent_seeds/ridge/bagged_ridge_main.json'
DEFAULT_CACHE = '/data/deltacast/southwest_china/independent_seeds/ridge/bagged_ridge_main_cache'
DEFAULT_EVAL_JSON = '/data/deltacast/southwest_china/eval_main.json'
ANCHOR_W_SHA_REF = ''.join(('7db7cd4e', '80e469b7', '03eb3fd7', 'b466a259', 'd597e192', '49af7ba4', '63226338', '33c50b17'))
ap = argparse.ArgumentParser(description='Fit and evaluate bagged ridge and a single ridge baseline for the southwest China split.')
ap.add_argument('--stage', choices=['single', 'bagged', 'all'], default='all', help='ridge stage to run')
ap.add_argument('--out', default=DEFAULT_OUT, help='output file path')
ap.add_argument('--cache-dir', default=DEFAULT_CACHE, help='cache directory')
ap.add_argument('--eval-json', default=DEFAULT_EVAL_JSON, help='evaluation JSON file')
ap.add_argument('--bags', type=int, default=10, help='number of bagged ridge members')
ap.add_argument('--bag-mode', choices=['slot', 'block7d'], default='slot', help='bagging unit: slot or block7d')
ap.add_argument('--seed', type=int, default=20261223, help='random seed')
ap.add_argument('--B', type=int, default=1000, help='bootstrap resamples')
ap.add_argument('--rng', type=int, default=20261219, help='random seed')
ap.add_argument('--no-fixed-lam', action='store_true', help='disable fixed-lambda variant')
A = ap.parse_args()
os.makedirs(A.cache_dir, exist_ok=True)

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

def atomic_write_text(text, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(text)
    os.replace(tmp, path)

def atomic_save_npy(arr, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp.npy'
    np.save(tmp, arr)
    os.replace(tmp, path)

def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj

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
t_start = time.time()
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
mu64 = np.asarray(norm['mu'], dtype=np.float64).reshape(6, 1, 1)
sd64 = np.asarray(norm['sd'], dtype=np.float64).reshape(6, 1, 1)
mu64b = mu64[None]
sd64b = sd64[None]
mu32 = np.asarray(norm['mu'], dtype=np.float32).reshape(6, 1, 1)
sd32 = np.asarray(norm['sd'], dtype=np.float32).reshape(6, 1, 1)
mu32b = mu32[None]
sd32b = sd32[None]
ONES = np.ones((1, NP), dtype=np.float64)
ones13 = np.ones((1, H, W), dtype=np.float64)
EYE_F = np.eye(F, dtype=np.float64)[None, None]
log(f"bagged_ridge_main start pid={os.getpid()} host={os.uname().nodename} device=cpu numpy={np.__version__} stage={A.stage} cuda_visible='{os.environ.get('CUDA_VISIBLE_DEVICES')}'")
log(f'splits OK train=1024 val=428 test=519 overlaps=0 strict_order=True; norm={cc.NORM_FILE} sha={norm_sha[:16]}...')
try:
    ref = json.load(open(A.eval_json, 'r', encoding='utf-8'))
except Exception as exc:
    ref = None
    log(f'WARNING could not load eval reference json {A.eval_json}: {exc}')

def truth_raw_at(kl, dtype=np.float32):
    kl = int(kl)
    assert 0 <= kl < T, f'slot out of range: {kl}'
    d, p = divmod(kl, 4)
    d = min(d, N - 1)
    assert str(mask[d]) == '1', f'truth mask missing at kl={kl}'
    a = np.asarray(CH[d, :, p], dtype=dtype)
    assert np.isfinite(a).all(), f'non-finite truth at kl={kl}'
    return a

def compute_train_stats_exact():
    S = len(train_slots)
    t0 = time.time()
    B = np.empty((RK, S, 6, NP), dtype=np.float64)
    for s, k in enumerate(train_slots):
        bp = cc.background_path(k, meta)
        assert os.path.exists(bp), f'missing bg for anchor fit: {bp}'
        raw = np.load(bp).astype(np.float64)
        bn = (raw - mu64b) / sd64b
        B[:, s] = bn.reshape(RK, 6, NP)
        if (s + 1) % 256 == 0 or s + 1 == S:
            log(f'train anchor bg preload {s + 1}/{S} ({time.time() - t0:.0f}s)')
    b0 = B[0]
    XtX = np.empty((RK, NP, F, F), dtype=np.float64)
    Xty = np.empty((RK, NP, F, 6), dtype=np.float64)
    ntr = np.zeros(RK, dtype=np.int64)
    for l in range(RK):
        valid_s, valid_tr = ([], [])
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
            valid_tr.append(tr)
        Sv = len(valid_s)
        ntr[l] = Sv
        s_idx = np.asarray(valid_s, dtype=np.int64)
        bl = np.ascontiguousarray(B[l, s_idx])
        blT = np.ascontiguousarray(bl.transpose(0, 2, 1))
        b0T = np.ascontiguousarray(b0[s_idx].transpose(0, 2, 1))
        Fmat = np.empty((Sv, NP, F), dtype=np.float64)
        Fmat[:, :, :6] = blT
        Fmat[:, :, 6:12] = blT - b0T
        Fmat[:, :, 12] = 1.0
        Dmat = np.empty((Sv, 6, NP), dtype=np.float64)
        for vi, tr in enumerate(valid_tr):
            trn = (tr - mu64) / sd64
            Dmat[vi] = trn.reshape(6, NP) - bl[vi]
        X = np.ascontiguousarray(Fmat.transpose(1, 0, 2))
        Xt = np.ascontiguousarray(X.transpose(0, 2, 1))
        Dt = np.ascontiguousarray(Dmat.transpose(2, 0, 1))
        XtX[l] = np.matmul(Xt, X)
        Xty[l] = np.matmul(Xt, Dt)
        log(f'train anchor lead {l} valid={Sv} XtX/Xty done ({time.time() - t0:.0f}s)')
        del bl, blT, b0T, Fmat, Dmat, X, Xt, Dt, valid_tr
    expected = [1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1023, 1000, 999, 977]
    assert [int(x) for x in ntr.tolist()] == expected, ntr.tolist()
    del B, b0
    gc.collect()
    return (XtX, Xty, ntr)

def compute_val_stats():
    S = len(val_slots)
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
            log(f'val ridge accum {s + 1}/{S} ({time.time() - t0:.0f}s) nval={nval.tolist()}')
    expected = [428, 428, 428, 428, 428, 428, 428, 428, 423, 419, 417, 413]
    assert [int(x) for x in nval.tolist()] == expected, nval.tolist()
    return (XtXv, Xtyv, d2v, nval)

def ridge_lambda_base(XtX):
    return 0.001 * float(np.trace(XtX, axis1=-2, axis2=-1).mean()) / F

def val_grid_search(XtX, Xty, lam_base, val_stats, mults=MULTS, store_per_lead=True):
    XtXv, Xtyv, d2v, nval = val_stats
    grid = []
    best = None
    for mult in mults:
        lam = float(mult) * float(lam_base)
        Wm = np.linalg.solve(XtX + lam * EYE_F, Xty)
        assert np.isfinite(Wm).all()
        mse_l = np.empty(RK, dtype=np.float64)
        for l in range(RK):
            Wl = Wm[l]
            tmp = np.einsum('nfg,ngc->nfc', XtXv[l], Wl, optimize=True)
            quad = float(np.sum(tmp * Wl))
            lin = float(np.sum(Wl * Xtyv[l]))
            sse = quad - 2.0 * lin + d2v[l]
            mse_l[l] = sse / (float(nval[l]) * NP * 6.0)
            del tmp
        rmse_l = np.sqrt(np.maximum(mse_l, 0.0))
        pooled = float(np.sqrt(np.mean(mse_l)))
        g = {'mult': int(mult), 'lam': lam, 'val_pooled_rmse': pooled}
        if store_per_lead:
            g['val_per_lead_rmse'] = [float(x) for x in rmse_l]
        grid.append(g)
        if best is None or pooled < best[0]:
            W32 = Wm.reshape(RK, H, W, F, 6).astype(np.float32)
            best = (pooled, int(mult), lam, W32)
        del Wm
    assert best is not None
    return ({'lam_base': float(lam_base), 'mult_grid': [int(x) for x in mults], 'best_mult': int(best[1]), 'best_lam': float(best[2]), 'best_val_pooled_rmse': float(best[0]), 'grid': grid}, best[3])

def pool_stats(E):
    per_lead = np.sqrt(np.mean(E, axis=0))
    pooled = float(np.sqrt(np.mean(per_lead ** 2)))
    sum_l = float(np.sqrt(np.sum(per_lead ** 2)))
    return (per_lead, pooled, sum_l)

def eval_test_single(W_ridge32):
    n_test = len(test_slots)
    E_p = np.empty((n_test, RK), dtype=np.float64)
    E_r = np.empty((n_test, RK), dtype=np.float64)
    W64 = W_ridge32.astype(np.float64)
    t0 = time.time()
    for i, k in enumerate(test_slots):
        k = int(k)
        zpath = f'{cc.STAGE1_POOL}/slot_{k}.npz'
        assert os.path.exists(zpath), f'missing stage1 slot: {zpath}'
        z = np.load(zpath)
        background_forecast = z['bg6'].astype(np.float32)
        assert tuple(background_forecast.shape) == (RK, 6, H, W)
        tr_raw = np.stack([truth_raw_at(k + 1 + l, np.float32) for l in range(RK)], axis=0)
        tn32 = ((tr_raw - mu32b) / sd32b).astype(np.float32)
        truth64 = tn32.astype(np.float64)
        p32 = background_forecast.astype(np.float32)
        d = p32.astype(np.float64) - truth64
        E_p[i] = np.mean(d * d, axis=(1, 2, 3))
        b64 = background_forecast.astype(np.float64)
        b0_64 = b64[0]
        R64 = np.empty((RK, 6, H, W), dtype=np.float64)
        for l in range(RK):
            features_13 = np.concatenate([b64[l], b64[l] - b0_64, ones13], axis=0)
            R64[l] = b64[l] + np.einsum('fhw,hwfc->chw', features_13, W64[l], optimize=True)
        r32 = R64.astype(np.float32)
        d = r32.astype(np.float64) - truth64
        E_r[i] = np.mean(d * d, axis=(1, 2, 3))
        if (i + 1) % 50 == 0 or i + 1 == n_test:
            log(f'single test eval {i + 1}/{n_test} ({time.time() - t0:.0f}s)')
    return (E_p, E_r)

def run_single():
    log('=' * 78)
    log('STAGE SINGLE: refit exact train-1024 anchor stats + val-428 lambda selection')
    t0 = time.time()
    XtX_tr, Xty_tr, ntr = compute_train_stats_exact()
    lam_base = ridge_lambda_base(XtX_tr)
    W_anchor32 = np.linalg.solve(XtX_tr + lam_base * EYE_F, Xty_tr).reshape(RK, H, W, F, 6).astype(np.float32)
    anchor_sha = hashlib.sha256(W_anchor32.tobytes()).hexdigest()
    log(f'anchor fit: lam_base={lam_base:.12f} W_sha256={anchor_sha} matches_ref={anchor_sha == ANCHOR_W_SHA_REF}')
    del W_anchor32
    XtXv, Xtyv, d2v, nval = compute_val_stats()
    val_stats = (XtXv, Xtyv, d2v, nval)
    ridge_info, W_ridge32 = val_grid_search(XtX_tr, Xty_tr, lam_base, val_stats, store_per_lead=True)
    log(f"single valley grid: best_mult={ridge_info['best_mult']} best_lam={ridge_info['best_lam']:.9g} val_pooled_rmse={ridge_info['best_val_pooled_rmse']:.12f}")
    atomic_save_npy(XtX_tr, f'{A.cache_dir}/train_XtX.npy')
    atomic_save_npy(Xty_tr, f'{A.cache_dir}/train_Xty.npy')
    atomic_save_npy(XtXv, f'{A.cache_dir}/val_XtX.npy')
    atomic_save_npy(Xtyv, f'{A.cache_dir}/val_Xty.npy')
    atomic_save_npy(d2v, f'{A.cache_dir}/val_d2.npy')
    atomic_save_npy(nval, f'{A.cache_dir}/val_nval.npy')
    atomic_save_npy(W_ridge32, f'{A.cache_dir}/W_ridge32.npy')
    cache_meta = {'train_slots_file': cc.TRAIN_SLOTS_FILE, 'val_slots_file': cc.VAL_SLOTS_FILE, 'test_slots_file': cc.TEST_SLOTS_FILE, 'norm_file': cc.NORM_FILE, 'norm_sha256': norm_sha, 'n_valid_train_per_lead': [int(x) for x in ntr.tolist()], 'n_valid_val_per_lead': [int(x) for x in nval.tolist()], 'lam_base': lam_base, 'anchor_W_sha256_computed': anchor_sha, 'anchor_W_sha256_ref': ANCHOR_W_SHA_REF, 'anchor_W_sha256_match': bool(anchor_sha == ANCHOR_W_SHA_REF), 'ridge_val': to_jsonable(ridge_info), 'ridge_val_W_sha256': hashlib.sha256(W_ridge32.tobytes()).hexdigest(), 'elapsed_sec': None}
    E_p, E_r = eval_test_single(W_ridge32)
    atomic_save_npy(E_p, f'{A.cache_dir}/E_pangu_stage_single.npy')
    atomic_save_npy(E_r, f'{A.cache_dir}/E_single_stage_single.npy')
    atomic_save_npy(W_ridge32, f'{A.cache_dir}/W_ridge32.npy')
    per_p, pooled_p, sum_l_p = pool_stats(E_p)
    per_r, pooled_r, sum_l_r = pool_stats(E_r)
    red_r = (1.0 - pooled_r / pooled_p) * 100.0
    check = {'pangu_pooled_rmse_computed': pooled_p, 'ridge_pooled_rmse_computed': pooled_r, 'ridge_pooled_red_pct_computed': red_r, 'ridge_per_lead_rmse_computed': [float(x) for x in per_r], 'pangu_per_lead_rmse_computed': [float(x) for x in per_p]}
    if ref is not None:
        ref_p = ref['models']['pangu_backbone']
        ref_r = ref['models']['ridge_val']
        ref_sel = ref['anchor']['ridge_val_selection']
        ref_anchor = ref['anchor']['linear_anchor']
        check.update({'pangu_pooled_rmse_ref': float(ref_p['pooled_rmse_precise']), 'ridge_pooled_rmse_ref': float(ref_r['pooled_rmse_precise']), 'ridge_pooled_red_pct_ref': float(ref_r['pooled_red_pct_precise']), 'pangu_abs_diff': abs(pooled_p - float(ref_p['pooled_rmse_precise'])), 'ridge_abs_diff': abs(pooled_r - float(ref_r['pooled_rmse_precise'])), 'ridge_red_abs_diff_pp': abs(red_r - float(ref_r['pooled_red_pct_precise'])), 'round6_ridge_pooled_match': bool(round(pooled_r, 6) == round(float(ref_r['pooled_rmse_precise']), 6)), 'round3_red_match': bool(round(red_r, 3) == round(float(ref_r['pooled_red_pct_precise']), 3)), 'lam_base_ref': float(ref_anchor['lam']), 'lam_base_abs_diff': abs(lam_base - float(ref_anchor['lam'])), 'best_mult_ref': int(ref_sel['best_mult']), 'best_mult_match': bool(ridge_info['best_mult'] == int(ref_sel['best_mult'])), 'best_lam_ref': float(ref_sel['best_lam']), 'best_lam_abs_diff': abs(ridge_info['best_lam'] - float(ref_sel['best_lam'])), 'val_pooled_rmse_ref': float(ref_sel['best_val_pooled_rmse']), 'val_pooled_rmse_abs_diff': abs(ridge_info['best_val_pooled_rmse'] - float(ref_sel['best_val_pooled_rmse']))})
        check['pass'] = bool(check['pangu_abs_diff'] < 1e-06 and check['ridge_abs_diff'] < 1e-06 and check['round6_ridge_pooled_match'] and check['round3_red_match'] and check['best_mult_match'] and (check['val_pooled_rmse_abs_diff'] < 1e-06))
        log('SINGLE-RIDGE REPRODUCTION CHECK: ' + json.dumps({k: v for k, v in check.items() if k not in ('ridge_per_lead_rmse_computed', 'pangu_per_lead_rmse_computed')}, ensure_ascii=False))
        if not check['pass']:
            cache_meta['single_check'] = to_jsonable(check)
            cache_meta['elapsed_sec'] = round(time.time() - t0, 1)
            atomic_write_text(json.dumps(to_jsonable(cache_meta), indent=1), f'{A.cache_dir}/stage_single_meta.json')
            raise RuntimeError(f"single ridge does NOT reproduce eval_main ridge_val; computed={pooled_r:.12f} ref={ref_r['pooled_rmse_precise']:.12f} diff={check['ridge_abs_diff']:.3e}; stopping before bagging")
    else:
        log('SINGLE-RIDGE computed: ' + json.dumps(check, ensure_ascii=False))
        check['pass'] = True
        check['note'] = 'no reference json loaded'
    cache_meta['single_check'] = to_jsonable(check)
    cache_meta['elapsed_sec'] = round(time.time() - t0, 1)
    atomic_write_text(json.dumps(to_jsonable(cache_meta), indent=1), f'{A.cache_dir}/stage_single_meta.json')
    log(f"STAGE SINGLE DONE pass={check.get('pass')} elapsed={time.time() - t0:.1f}s ridge_pooled={pooled_r:.9f} red={red_r:+.3f}%")
    del XtX_tr, Xty_tr, XtXv, Xtyv, d2v, nval, W_ridge32, E_p, E_r
    gc.collect()
    return cache_meta

def make_bag_weights(mode, n_bags, seed):
    S = len(train_slots)
    Wmat = np.zeros((n_bags, S), dtype=np.float64)
    infos = []
    if mode == 'slot':
        rng = np.random.default_rng(seed)
        for b in range(n_bags):
            idx = rng.integers(0, S, size=S, dtype=np.int64)
            w = np.bincount(idx, minlength=S).astype(np.float64)
            assert int(w.sum()) == S
            Wmat[b] = w
            infos.append({'bag': b + 1, 'mode': 'slot_case_bootstrap', 'n_draws': int(S), 'n_unique': int((w > 0).sum()), 'max_weight': int(w.max()), 'min_weight': 0})
        method = 'case bootstrap over the 1024 train slots: each bag draws 1024 slot indices i.i.d. with replacement; weight[s]=multiplicity; weighted sufficient statistics equal the resampled fit'
    else:
        dates = [cc.slot_datetime(k, meta).date() for k in train_slots]
        dmin, dmax = (min(dates), max(dates))
        windows = []
        day = dmin
        last_start = dmax - dt.timedelta(days=6)
        if last_start < dmin:
            last_start = dmin
        while day <= last_start:
            idxs = np.asarray([j for j, dd in enumerate(dates) if day <= dd < day + dt.timedelta(days=7)], dtype=np.int64)
            if len(idxs) > 0:
                windows.append(idxs)
            day += dt.timedelta(days=1)
        assert len(windows) > 0
        sizes = np.asarray([len(w) for w in windows])
        rng = np.random.default_rng(seed)
        for b in range(n_bags):
            chunks = []
            total = 0
            while total < S:
                w_idx = int(rng.integers(0, len(windows)))
                chunks.append(windows[w_idx])
                total += len(windows[w_idx])
            chosen = np.concatenate(chunks)[:S]
            w = np.bincount(chosen, minlength=S).astype(np.float64)
            assert int(w.sum()) == S
            Wmat[b] = w
            infos.append({'bag': b + 1, 'mode': 'block7d_moving_block_bootstrap', 'n_draws': int(S), 'n_unique': int((w > 0).sum()), 'max_weight': int(w.max()), 'n_windows': len(windows), 'slots_per_window_mean': float(sizes.mean())})
        method = '7-calendar-day moving-block bootstrap over the train slots: overlapping [day, day+7) windows starting every calendar day over the train span; each bag draws windows with replacement until >=1024 slots then trims to 1024'
    return (Wmat, infos, method)

def compute_bag_stats(weights):
    K = weights.shape[0]
    S = len(train_slots)
    t0 = time.time()
    bag_XtX = np.zeros((K, RK, NP, F, F), dtype=np.float64)
    bag_Xty = np.zeros((K, RK, NP, F, 6), dtype=np.float64)
    tot_XtX = np.zeros((RK, NP, F, F), dtype=np.float64)
    tot_Xty = np.zeros((RK, NP, F, 6), dtype=np.float64)
    nvalid_uniq = np.zeros((K, RK), dtype=np.int64)
    nvalid_draws = np.zeros((K, RK), dtype=np.float64)
    tmpX = np.empty((NP, F, F), dtype=np.float64)
    tmpY = np.empty((NP, F, 6), dtype=np.float64)
    for s, k in enumerate(train_slots):
        k = int(k)
        bp = cc.background_path(k, meta)
        assert os.path.exists(bp), f'missing bg for bag stats: {bp}'
        raw = np.load(bp).astype(np.float64)
        bn = ((raw - mu64b) / sd64b).reshape(RK, 6, NP)
        b0 = bn[0]
        wcol = weights[:, s]
        nz = np.nonzero(wcol)[0]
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
            f13T = np.ascontiguousarray(features_13.T)
            XtX_s = f13T[:, :, None] * f13T[:, None, :]
            Xty_s = f13T[:, :, None] * D.T[:, None, :]
            tot_XtX[l] += XtX_s
            tot_Xty[l] += Xty_s
            for b in nz:
                w = wcol[b]
                if w == 0:
                    continue
                if w == 1.0:
                    np.add(bag_XtX[b, l], XtX_s, out=bag_XtX[b, l])
                    np.add(bag_Xty[b, l], Xty_s, out=bag_Xty[b, l])
                else:
                    np.multiply(XtX_s, w, out=tmpX)
                    np.add(bag_XtX[b, l], tmpX, out=bag_XtX[b, l])
                    np.multiply(Xty_s, w, out=tmpY)
                    np.add(bag_Xty[b, l], tmpY, out=bag_Xty[b, l])
                nvalid_uniq[b, l] += 1
                nvalid_draws[b, l] += w
        if (s + 1) % 64 == 0 or s + 1 == S:
            log(f'bag stats slot {s + 1}/{S} ({time.time() - t0:.0f}s)')
        del raw, bn, b0
    del tmpX, tmpY
    return (bag_XtX, bag_Xty, tot_XtX, tot_Xty, nvalid_uniq, nvalid_draws)

def make_boot_indices():
    B = int(A.B)
    n_test = len(test_slots)
    rng_slot = np.random.default_rng(int(A.rng))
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
    rng_blk = np.random.default_rng(int(A.rng))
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
    block_meta = {'B': B, 'rng_seed': int(A.rng), 'n_test_slots': n_test, 'method': 'moving block bootstrap over overlapping 7-calendar-day windows [day, day+7) starting on every calendar day inside the test span; each of B replicates draws windows with replacement until >=519 slots, then trims to 519', 'n_windows': len(windows), 'slots_per_window_min': int(sizes.min()), 'slots_per_window_mean': float(sizes.mean()), 'slots_per_window_max': int(sizes.max()), 'date_min': str(dmin), 'date_max': str(dmax)}
    return (idx_slot, idx_blk, block_meta)

def boot_summaries(E, pg_E, models, idx_mat):
    pg_lead = pg_E[idx_mat].mean(axis=1)
    pg_prim = np.sqrt(np.mean(pg_lead, axis=1))
    prim_by = {}
    summary = {}
    for m in models:
        lead = E[m][idx_mat].mean(axis=1)
        prim = np.sqrt(np.mean(lead, axis=1))
        leg = np.sqrt(np.sum(lead, axis=1))
        red = (1.0 - prim / pg_prim) * 100.0
        diff = prim - pg_prim
        prim_by[m] = prim
        summary[m] = {'pooled_rmse_ci95': [float(x) for x in np.percentile(prim, [2.5, 97.5])], 'pooled_red_pct_ci95': [float(x) for x in np.percentile(red, [2.5, 97.5])], 'boot_mean_red_pct': float(red.mean()), 'boot_median_red_pct': float(np.median(red)), 'paired_rmse_diff_vs_pangu_mean': float(diff.mean()), 'paired_rmse_diff_vs_pangu_ci95': [float(x) for x in np.percentile(diff, [2.5, 97.5])], 'significant_better_than_pangu': bool(np.percentile(diff, 97.5) < 0.0), 'sum_l_pooled_rmse_ci95': [float(x) for x in np.percentile(leg, [2.5, 97.5])]}
    paired = {}
    for i in range(len(models)):
        for j in range(len(models)):
            if i == j:
                continue
            a, b = (models[i], models[j])
            d_rmse = prim_by[a] - prim_by[b]
            d_red_pp = (prim_by[b] - prim_by[a]) / pg_prim * 100.0
            paired[f'{a}_vs_{b}'] = {'paired_pooled_rmse_diff_mean': float(d_rmse.mean()), 'paired_pooled_rmse_diff_ci95': [float(x) for x in np.percentile(d_rmse, [2.5, 97.5])], 'paired_reduction_diff_pp_mean': float(d_red_pp.mean()), 'paired_reduction_diff_pp_ci95': [float(x) for x in np.percentile(d_red_pp, [2.5, 97.5])], 'a_better_significant': bool(np.percentile(d_rmse, 97.5) < 0.0)}
    return (summary, paired, prim_by)

def run_bagged():
    log('=' * 78)
    log(f'STAGE BAGGED: mode={A.bag_mode} bags={A.bags} seed={A.seed} fixed_lam_variant={not A.no_fixed_lam}')
    t0 = time.time()
    meta_path = f'{A.cache_dir}/stage_single_meta.json'
    assert os.path.exists(meta_path), f'missing single stage cache {meta_path}; run --stage single first'
    single_meta = json.load(open(meta_path, 'r', encoding='utf-8'))
    _sc = dict(single_meta.get('single_check', {}))
    for _k in ('round6_ridge_pooled_match', 'round3_red_match', 'best_mult_match', 'pass'):
        if _k in _sc:
            _sc[_k] = bool(_sc[_k])
    single_meta['single_check'] = _sc
    assert single_meta.get('single_check', {}).get('pass') is True, 'single stage did not pass'
    lam_base_single = float(single_meta['lam_base'])
    best_mult_single = int(single_meta['ridge_val']['best_mult'])
    best_lam_single = float(single_meta['ridge_val']['best_lam'])
    W_ridge32 = np.load(f'{A.cache_dir}/W_ridge32.npy')
    E_p = np.load(f'{A.cache_dir}/E_pangu_stage_single.npy')
    E_single = np.load(f'{A.cache_dir}/E_single_stage_single.npy')
    val_XtXv = np.load(f'{A.cache_dir}/val_XtX.npy')
    val_Xtyv = np.load(f'{A.cache_dir}/val_Xty.npy')
    d2v = np.load(f'{A.cache_dir}/val_d2.npy')
    nval = np.load(f'{A.cache_dir}/val_nval.npy')
    val_stats = (val_XtXv, val_Xtyv, d2v, nval)
    train_XtX_mm = np.load(f'{A.cache_dir}/train_XtX.npy', mmap_mode='r')
    train_Xty_mm = np.load(f'{A.cache_dir}/train_Xty.npy', mmap_mode='r')
    weights, weight_infos, bag_method = make_bag_weights(A.bag_mode, int(A.bags), int(A.seed))
    log(f"bag weights built: mode={A.bag_mode} K={A.bags} seed={A.seed} unique_per_bag={[x['n_unique'] for x in weight_infos]} maxw={[x['max_weight'] for x in weight_infos]}")
    atomic_save_npy(weights, f'{A.cache_dir}/bag_weights_{A.bag_mode}_K{A.bags}_seed{A.seed}.npy')
    bag_XtX, bag_Xty, tot_XtX, tot_Xty, nvalid_uniq, nvalid_draws = compute_bag_stats(weights)
    log(f'bag stats pass done ({time.time() - t0:.0f}s)')
    max_rel_x, max_abs_x = (0.0, 0.0)
    for l in range(RK):
        ref_l = np.asarray(train_XtX_mm[l], dtype=np.float64)
        diff = tot_XtX[l] - ref_l
        dmax = float(np.abs(diff).max())
        rmax = float(np.abs(diff).max() / max(float(np.abs(ref_l).max()), 1e-30))
        max_abs_x = max(max_abs_x, dmax)
        max_rel_x = max(max_rel_x, rmax)
        ref_y = np.asarray(train_Xty_mm[l], dtype=np.float64)
        diffy = tot_Xty[l] - ref_y
        max_abs_y = float(np.abs(diffy).max())
        max_rel_y = float(np.abs(diffy).max() / max(float(np.abs(ref_y).max()), 1e-30))
        max_rel_x = max(max_rel_x, max_rel_y)
    stats_check = {'unweighted_sum_vs_exact_train_XtX_max_abs_diff': max_abs_x, 'unweighted_sum_vs_exact_train_XtX_max_rel_diff': max_rel_x, 'note': 'per-slot Gram accumulation order differs from the batched train GEMM; relative differences are pure float64 summation-order noise'}
    log('bag stats validation: ' + json.dumps(stats_check))
    assert max_rel_x < 1e-09, f'bag statistics accumulation mismatch: rel diff {max_rel_x}'
    del tot_XtX, tot_Xty, train_XtX_mm, train_Xty_mm
    gc.collect()
    bags_info = []
    n_bags = int(A.bags)
    W_sum_primary = np.zeros((RK, H, W, F, 6), dtype=np.float64)
    W_sum_fixed = np.zeros((RK, H, W, F, 6), dtype=np.float64)
    t_bag_solve = time.time()
    for b in range(n_bags):
        Xb = bag_XtX[b]
        Yb = bag_Xty[b]
        lam_base_b = ridge_lambda_base(Xb)
        info_b, Wb32 = val_grid_search(Xb, Yb, lam_base_b, val_stats, store_per_lead=False)
        W_sum_primary += Wb32.astype(np.float64)
        wsha = hashlib.sha256(Wb32.tobytes()).hexdigest()
        rec = {'bag': b + 1, 'lam_base_bag': float(lam_base_b), 'best_mult': int(info_b['best_mult']), 'best_lam': float(info_b['best_lam']), 'best_val_pooled_rmse': float(info_b['best_val_pooled_rmse']), 'val_grid_summary': [{'mult': g['mult'], 'lam': g['lam'], 'val_pooled_rmse': g['val_pooled_rmse']} for g in info_b['grid']], 'W_sha256': wsha, 'nonzero_slots': int(weight_infos[b]['n_unique']), 'max_weight': int(weight_infos[b]['max_weight']), 'n_valid_unique_per_lead': [int(x) for x in nvalid_uniq[b].tolist()], 'n_valid_draws_per_lead': [float(x) for x in nvalid_draws[b].tolist()]}
        if not A.no_fixed_lam:
            lam_fixed = best_lam_single
            Wf = np.linalg.solve(Xb + lam_fixed * EYE_F, Yb)
            assert np.isfinite(Wf).all()
            Wf32 = Wf.reshape(RK, H, W, F, 6).astype(np.float32)
            W_sum_fixed += Wf32.astype(np.float64)
            rec['fixed_lam'] = float(lam_fixed)
            rec['fixed_lam_W_sha256'] = hashlib.sha256(Wf32.tobytes()).hexdigest()
            del Wf, Wf32
        del Wb32
        bags_info.append(rec)
        log(f"bag {b + 1}/{n_bags}: lam_base={lam_base_b:.6f} mult={info_b['best_mult']} lam={info_b['best_lam']:.6f} val_rmse={info_b['best_val_pooled_rmse']:.6f} nz={rec['nonzero_slots']} maxw={rec['max_weight']} ({time.time() - t_bag_solve:.0f}s)")
    del bag_XtX, bag_Xty
    gc.collect()
    W_bagged_mean64 = W_sum_primary / float(n_bags)
    W_bagged_fixed_mean64 = W_sum_fixed / float(n_bags) if not A.no_fixed_lam else None
    log(f'bag solves done; ensemble W = mean_b(W_bag32); primary W_sha256={hashlib.sha256(W_bagged_mean64.tobytes()).hexdigest()[:16]}... ' + ('' if A.no_fixed_lam else f'fixedlam W_sha256={hashlib.sha256(W_bagged_fixed_mean64.tobytes()).hexdigest()[:16]}...'))
    n_test = len(test_slots)
    E_pangu_recheck = np.empty((n_test, RK), dtype=np.float64)
    E_s2 = np.empty((n_test, RK), dtype=np.float64)
    E_b = np.empty((n_test, RK), dtype=np.float64)
    E_bf = np.empty((n_test, RK), dtype=np.float64) if not A.no_fixed_lam else None
    W_single64 = W_ridge32.astype(np.float64)
    t_eval = time.time()
    for i, k in enumerate(test_slots):
        k = int(k)
        zpath = f'{cc.STAGE1_POOL}/slot_{k}.npz'
        z = np.load(zpath)
        background_forecast = z['bg6'].astype(np.float32)
        assert tuple(background_forecast.shape) == (RK, 6, H, W)
        tr_raw = np.stack([truth_raw_at(k + 1 + l, np.float32) for l in range(RK)], axis=0)
        tn32 = ((tr_raw - mu32b) / sd32b).astype(np.float32)
        truth64 = tn32.astype(np.float64)
        p32 = background_forecast.astype(np.float32)
        d = p32.astype(np.float64) - truth64
        E_pangu_recheck[i] = np.mean(d * d, axis=(1, 2, 3))
        b64 = background_forecast.astype(np.float64)
        b0_64 = b64[0]
        for name, W64, Earr in (('single', W_single64, E_s2), ('bagged', W_bagged_mean64, E_b), ('bagged_fixedlam', W_bagged_fixed_mean64, E_bf)):
            if W64 is None:
                continue
            R64 = np.empty((RK, 6, H, W), dtype=np.float64)
            for l in range(RK):
                features_13 = np.concatenate([b64[l], b64[l] - b0_64, ones13], axis=0)
                R64[l] = b64[l] + np.einsum('fhw,hwfc->chw', features_13, W64[l], optimize=True)
            r32 = R64.astype(np.float32)
            d = r32.astype(np.float64) - truth64
            Earr[i] = np.mean(d * d, axis=(1, 2, 3))
            del R64, r32
        if (i + 1) % 50 == 0 or i + 1 == n_test:
            log(f'bagged test eval {i + 1}/{n_test} ({time.time() - t_eval:.0f}s)')
    ep_diff = float(np.max(np.abs(E_pangu_recheck - E_p)))
    es_diff = float(np.max(np.abs(E_s2 - E_single)))
    log(f'test loop recheck: max|E_pangu diff|={ep_diff:.3e} max|E_single diff|={es_diff:.3e}')
    assert ep_diff == 0.0 and es_diff <= 1e-12, f'test loop recheck mismatch: {ep_diff}, {es_diff}'
    E = {'pangu_backbone': E_p, 'ridge_single': E_single, 'ridge_bagged': E_b}
    if not A.no_fixed_lam:
        E['ridge_bagged_fixedlam'] = E_bf
    models = list(E.keys())
    res_models = {}
    for m in models:
        per_lead, pooled, sum_l = pool_stats(E[m])
        pg_pooled = pool_stats(E['pangu_backbone'])[1]
        res_models[m] = {'pooled_rmse': pooled, 'pooled_rmse_round6': round(pooled, 6), 'pooled_red_pct': (1.0 - pooled / pg_pooled) * 100.0, 'pooled_red_pct_round3': round((1.0 - pooled / pg_pooled) * 100.0, 3), 'pooled_rmse_sum_l': sum_l, 'per_lead_rmse': [float(x) for x in per_lead], 'per_lead_red_pct': [float(x) for x in (1.0 - per_lead / pool_stats(E['pangu_backbone'])[0]) * 100.0]}
        log(f"result {m:24s} pooled={pooled:.9f} red={res_models[m]['pooled_red_pct']:+.3f}%")
    idx_slot, idx_blk, block_meta = make_boot_indices()
    boot_slot, paired_slot, prim_slot = boot_summaries(E, E['pangu_backbone'], models, idx_slot)
    boot_blk, paired_blk, prim_blk = boot_summaries(E, E['pangu_backbone'], models, idx_blk)
    for m in models:
        res_models[m]['boot_slot'] = boot_slot[m]
        res_models[m]['boot_block7d'] = boot_blk[m]
    boot_crosscheck = {}
    if ref is not None:
        rr = ref['models']['ridge_val']
        our_slot = boot_slot['ridge_single']
        our_blk = boot_blk['ridge_single']
        boot_crosscheck = {'slot_ci_max_abs_diff_vs_ref': float(max(abs(our_slot['pooled_red_pct_ci95'][0] - rr['boot_slot']['pooled_red_pct_ci95'][0]), abs(our_slot['pooled_red_pct_ci95'][1] - rr['boot_slot']['pooled_red_pct_ci95'][1]))), 'block7d_ci_max_abs_diff_vs_ref': float(max(abs(our_blk['pooled_red_pct_ci95'][0] - rr['boot_block7d']['pooled_red_pct_ci95'][0]), abs(our_blk['pooled_red_pct_ci95'][1] - rr['boot_block7d']['pooled_red_pct_ci95'][1]))), 'slot_boot_mean_red_pct_vs_ref': [our_slot['boot_mean_red_pct'], rr['boot_slot']['boot_mean_red_pct']], 'block7d_boot_mean_red_pct_vs_ref': [our_blk['boot_mean_red_pct'], rr['boot_block7d']['boot_mean_red_pct']]}
        log('bootstrap crosscheck vs eval_main ridge_val: ' + json.dumps(boot_crosscheck))
    ref_compare = {}
    if ref is not None:
        bag_pooled = res_models['ridge_bagged']['pooled_rmse']
        bag_red = res_models['ridge_bagged']['pooled_red_pct']
        for rm in ['pangu_backbone', 'linear_anchor', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade']:
            r = ref['models'][rm]
            rp = float(r['pooled_rmse_precise'])
            rr = float(r['pooled_red_pct_precise'])
            ref_compare[rm] = {'ref_pooled_rmse': rp, 'ref_pooled_red_pct': rr, 'ridge_bagged_minus_ref_rmse': bag_pooled - rp, 'ridge_bagged_minus_ref_red_pp': bag_red - rr}
            if 'ridge_bagged_fixedlam' in res_models:
                ref_compare[rm]['ridge_bagged_fixedlam_minus_ref_rmse'] = res_models['ridge_bagged_fixedlam']['pooled_rmse'] - rp
                ref_compare[rm]['ridge_bagged_fixedlam_minus_ref_red_pp'] = res_models['ridge_bagged_fixedlam']['pooled_red_pct'] - rr
        log('reference point comparisons: ' + json.dumps(ref_compare))
        s = res_models['ridge_single']
        ref_compare['_single_reproduction'] = {'our_pooled_rmse': s['pooled_rmse'], 'ref_pooled_rmse': float(ref['models']['ridge_val']['pooled_rmse_precise']), 'our_red_pct': s['pooled_red_pct'], 'ref_red_pct': float(ref['models']['ridge_val']['pooled_red_pct_precise']), 'abs_diff_rmse': abs(s['pooled_rmse'] - float(ref['models']['ridge_val']['pooled_rmse_precise'])), 'abs_diff_red_pp': abs(s['pooled_red_pct'] - float(ref['models']['ridge_val']['pooled_red_pct_precise']))}
        log('single reproduction within bagged stage: ' + json.dumps(ref_compare.get('_single_reproduction', {})))
    key_pairs = ['ridge_bagged_vs_ridge_single', 'ridge_single_vs_ridge_bagged', 'ridge_bagged_vs_pangu_backbone', 'ridge_single_vs_pangu_backbone']
    if 'ridge_bagged_fixedlam' in models:
        key_pairs += ['ridge_bagged_fixedlam_vs_ridge_single', 'ridge_bagged_fixedlam_vs_pangu_backbone', 'ridge_bagged_vs_ridge_bagged_fixedlam']
    selfcheck = {'single_pass_reproduction': bool(single_meta['single_check']['pass']), 'test_pangu_recheck_exact': bool(ep_diff == 0.0), 'test_single_recheck_le_1e-12': bool(es_diff <= 1e-12), 'bag_stats_unweighted_vs_exact_rel_diff_lt_1e-9': bool(max_rel_x < 1e-09), 'bag_weights_sum_matches_total': bool(np.allclose(weights.sum(axis=1), len(train_slots))), 'test_used_in_fit_or_selection': False, 'val_only_lambda_selection': True, 'all_E_finite': bool(all((np.isfinite(E[m]).all() for m in models))), 'all_models_finite': bool(all((np.isfinite(v['pooled_rmse']) for v in res_models.values())))}
    ridge_val_w_ref = ref['anchor'].get('ridge_val_W_sha256') if ref is not None else None
    ridge_val_w_match = bool(ridge_val_w_ref is not None and single_meta['ridge_val_W_sha256'] == ridge_val_w_ref)
    log(f"ridge_val W sha256 computed={single_meta['ridge_val_W_sha256']} ref={ridge_val_w_ref} match={ridge_val_w_match}")
    if 'ridge_bagged_fixedlam' in models:
        selfcheck['fixed_lam_uses_single_val_selected_lambda'] = bool(abs(best_lam_single - float(single_meta['ridge_val']['best_lam'])) < 1e-12)
    selfcheck['overall_pass'] = bool(selfcheck['single_pass_reproduction'] and selfcheck['test_pangu_recheck_exact'] and selfcheck['test_single_recheck_le_1e-12'] and selfcheck['bag_stats_unweighted_vs_exact_rel_diff_lt_1e-9'] and selfcheck['bag_weights_sum_matches_total'] and selfcheck['all_E_finite'] and selfcheck['all_models_finite'])
    result = {'task': 'bagged_ridge_main', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start, 1), 'host': os.uname().nodename, 'device': 'cpu', 'numpy': np.__version__, 'protocol': {'split': {'train': 1024, 'val': 428, 'test': 519, 'overlaps': 0, 'first_dt': splits['first_dt'], 'last_dt': splits['last_dt'], 'files': {'train': cc.TRAIN_SLOTS_FILE, 'val': cc.VAL_SLOTS_FILE, 'test': cc.TEST_SLOTS_FILE}}, 'normalization': {'file': cc.NORM_FILE, 'scope': norm.get('scope'), 'n_slots': norm.get('n_slots'), 'sha256': norm_sha, 'only_norm_used': 'norm_southwest_china.json'}, 'features': 'f13=[b_norm(6), b_norm-b0_norm(6), 1]', 'target': 'truth_norm - b_norm', 'prediction': 'L = b_norm + f13 @ W[l]', 'ridge_rule': 'lambda = mult * (1e-3 * mean(trace(XtX))/13)', 'val_lambda_grid_mult': MULTS, 'val_lambda_scope': 'val 428 slots ONLY; test 519 never read for fit/selection', 'test_error_domain': 'norm_southwest_china; e_l = mean over 6x121x121 of (pred_norm-truth_norm)^2; pooled = sqrt(mean_l mean_slots e_l)', 'test_eval_input': 'stage1_pool slot_k.npz bg6 (fp16->fp32), prediction rounded fp32 before error; identical to eval_main.py', 'bootstrap': {'slot': {'B': int(A.B), 'rng_seed': int(A.rng), 'method': 'paired slot bootstrap over 519 test slots'}, 'moving_block_7d': block_meta}}, 'single_ridge_reproduction': single_meta['single_check'], 'single_ridge_details': {'anchor_W_sha256_computed': single_meta['anchor_W_sha256_computed'], 'anchor_W_sha256_ref': single_meta['anchor_W_sha256_ref'], 'anchor_W_sha256_match': single_meta['anchor_W_sha256_match'], 'n_valid_train_per_lead': single_meta['n_valid_train_per_lead'], 'n_valid_val_per_lead': single_meta['n_valid_val_per_lead'], 'lam_base': single_meta['lam_base'], 'ridge_val': single_meta['ridge_val'], 'ridge_val_W_sha256': single_meta['ridge_val_W_sha256'], 'ridge_val_W_sha256_ref': ridge_val_w_ref, 'ridge_val_W_sha256_match': ridge_val_w_match}, 'bagging': {'mode': A.bag_mode, 'n_bags': int(A.bags), 'seed': int(A.seed), 'method': bag_method, 'lambda_rule_primary': 'per-bag lambda_b = mult_b * lam_base_b, lam_base_b = 1e-3*mean(trace(XtX_b))/13, mult_b selected ONLY on val 428 pooled RMSE over grid {1,3,10,30,100,300,1000,3000}; test 519 never used', 'lambda_rule_fixedlam': 'each bag uses the SAME absolute lambda selected on val 428 for the single full-train ridge (best_mult=30 * lam_base_full_train); test 519 never used', 'single_val_selected_best_mult': best_mult_single, 'single_val_selected_best_lam': best_lam_single, 'ensemble_prediction': 'field mean over bags = b_norm + f13 @ (mean_b W_b32); W averaged in float64 over float32-rounded per-bag matrices', 'weights_check': {'each_bag_weight_sum': int(weights.sum(axis=1)[0]), 'all_bags_sum_matches_total': bool(np.allclose(weights.sum(axis=1), len(train_slots)))}, 'bags': bags_info, 'stats_validation': stats_check}, 'results': {'metric_definition': {'per_lead_rmse': 'sqrt(mean_slots e_l)', 'pooled_rmse': 'sqrt(mean_l(mean_slots e_l)) [primary]', 'pooled_rmse_sum_l': 'sqrt(sum_l(mean_slots e_l)) [sum_l only]', 'reduction_pct': '(1 - model/pangu_backbone) * 100'}, 'pangu_pooled_rmse': res_models['pangu_backbone']['pooled_rmse'], 'models': res_models}, 'comparisons': {'paired_slot': paired_slot, 'paired_block7d': paired_blk, 'key_pairs_slot': {k: paired_slot[k] for k in key_pairs if k in paired_slot}, 'key_pairs_block7d': {k: paired_blk[k] for k in key_pairs if k in paired_blk}, 'point_vs_eval_main_reference': ref_compare, 'note': 'paired CIs are computed for the models re-evaluated in this script (pangu_backbone, ridge_single, ridge_bagged, ridge_bagged_fixedlam); comparisons with cascade_ens_field/blend_linear_cascade/linear_anchor use the point values from eval_main.json and are NOT recomputed (no paired CI for those).'}, 'bootstrap_crosscheck_vs_eval_main': boot_crosscheck, 'selfcheck': selfcheck, 'limitations': ['single bagging seed 20261223 and 10 bags; no seed-averaged bagging variance reported', 'bagging bootstrap is over train slots (case bootstrap); chronological autocorrelation is not otherwise adjusted in the bags', 'per-bag lambda selection varies across bags (val 428 only); fixed-lam variant is also reported', 'comparisons to cascade_ens_field and blend_linear_cascade use existing eval_main.json point estimates; their per-slot per-lead errors were not recomputed here', 'CPU-only; the sum_l pooled convention is reported in results but primary comparisons use sqrt(mean_l mean_slots e_l)']}
    result = to_jsonable(result)
    out_json = A.out
    out_txt = out_json[:-5] + '.txt' if out_json.endswith('.json') else out_json + '.txt'
    atomic_write_text(json.dumps(result, indent=1, ensure_ascii=False), out_json)
    log(f'wrote {out_json}')
    lines = []
    add = lines.append
    add('Bagged ridge baseline on southwest China 519 test slots (Table 1 protocol)')
    add(f"generated_at: {result['generated_at']}  elapsed_sec: {result['elapsed_sec']}  device: cpu  host: {result['host']}")
    add(f"split: train 1024 / val 428 / test 519; overlaps=0; strict chronological (test {splits['first_dt']['test']} .. {splits['last_dt']['test']})")
    add(f"normalization: norm_southwest_china.json ONLY sha256={norm_sha[:16]}... scope={norm.get('scope')}")
    add('features f13=[b_norm(6), b_norm-b0_norm(6), 1]; target=truth_norm-b_norm; pred=b_norm+f13@W[l]')
    add('')
    add('1) Single ridge reproduction (must match eval_main.py ridge_val):')
    sc = single_meta['single_check']
    add(f"  anchor W sha256 computed={single_meta['anchor_W_sha256_computed']}")
    add(f"  anchor W sha256 ref     ={single_meta['anchor_W_sha256_ref']}  match={single_meta['anchor_W_sha256_match']}")
    add(f"  ridge_val W sha256 computed={single_meta['ridge_val_W_sha256']}")
    add(f'  ridge_val W sha256 ref     ={ridge_val_w_ref}  match={ridge_val_w_match}')
    add(f"  lam_base={single_meta['lam_base']:.12f}  best_mult={single_meta['ridge_val']['best_mult']} best_lam={single_meta['ridge_val']['best_lam']:.9g} val_pooled_rmse={single_meta['ridge_val']['best_val_pooled_rmse']:.12f}")
    if 'ridge_pooled_rmse_ref' in sc:
        add(f"  test ridge_single: computed pooled={sc['ridge_pooled_rmse_computed']:.12f} ref={sc['ridge_pooled_rmse_ref']:.12f} abs_diff={sc['ridge_abs_diff']:.3e}")
        add(f"  test reduction   : computed={sc['ridge_pooled_red_pct_computed']:+.6f}% ref={sc['ridge_pooled_red_pct_ref']:+.6f}% abs_diff={sc['ridge_red_abs_diff_pp']:.3e}pp")
        add(f"  pangu pooled: computed={sc['pangu_pooled_rmse_computed']:.12f} ref={sc['pangu_pooled_rmse_ref']:.12f} abs_diff={sc['pangu_abs_diff']:.3e}")
        add(f"  round6 ridge pooled match={sc['round6_ridge_pooled_match']} round3 red match={sc['round3_red_match']} best_mult match={sc['best_mult_match']} val_rmse abs_diff={sc['val_pooled_rmse_abs_diff']:.3e} lam_base abs_diff={sc['lam_base_abs_diff']:.3e} pass={sc.get('pass')}")
    else:
        add(f"  computed pooled={sc['ridge_pooled_rmse_computed']:.12f} red={sc['ridge_pooled_red_pct_computed']:+.6f}%")
    add('')
    add(f'2) Bagging: mode={A.bag_mode} K={A.bags} seed={A.seed}')
    add(f'  method: {bag_method}')
    add('  lambda rule (PRIMARY ridge_bagged): per-bag lam_b = mult_b * (1e-3*mean(trace(XtX_b))/13),')
    add('    mult_b chosen ONLY on val 428 pooled RMSE grid {1,3,10,30,100,300,1000,3000}; test 519 never used.')
    add('  lambda rule (SECONDARY ridge_bagged_fixedlam): every bag uses the single-ridge val-selected')
    add(f'    absolute lambda = {best_lam_single:.9g} (mult {best_mult_single}); test 519 never used.')
    add('  ensemble field = mean_b (b_norm + f13 @ W_b) = b_norm + f13 @ mean_b(W_b32)')
    add(f"  {'bag':>4s} {'nz':>5s} {'maxw':>5s} {'lam_base':>12s} {'mult':>6s} {'lam':>12s} {'val_pooled_rmse':>16s}")
    for rec in bags_info:
        add(f"  {rec['bag']:4d} {rec['nonzero_slots']:5d} {rec['max_weight']:5d} {rec['lam_base_bag']:12.6f} {rec['best_mult']:6d} {rec['best_lam']:12.6f} {rec['best_val_pooled_rmse']:16.9f}")
    add(f"  bag stats validation: max_abs_diff={stats_check['unweighted_sum_vs_exact_train_XtX_max_abs_diff']:.3e} max_rel_diff={stats_check['unweighted_sum_vs_exact_train_XtX_max_rel_diff']:.3e} (summation order noise)")
    add('')
    add('3) Test-519 results (normalized RMSE, pooled = sqrt(mean_l mean_slots e_l)):')
    add(f"  {'model':24s} {'pooled_rmse':>14s} {'red_pct':>10s} {'slot_red_CI95':>24s} {'block7d_red_CI95':>24s}")

    def fmt_ci(v):
        return '[' + ','.join((f'{float(x):+.3f}' for x in v)) + ']'
    for m in models:
        r = res_models[m]
        add(f"  {m:24s} {r['pooled_rmse']:14.9f} {r['pooled_red_pct']:+9.3f}% {fmt_ci(r['boot_slot']['pooled_red_pct_ci95']):>24s} {fmt_ci(r['boot_block7d']['pooled_red_pct_ci95']):>24s}")
    add('')
    add('  per-lead RMSE (norm_southwest_china):')
    add('    lead ' + ''.join((f'{m:>26s}' for m in models)))
    for l in range(RK):
        add(f'    {l:2d}   ' + ''.join((f"{res_models[m]['per_lead_rmse'][l]:26.9f}" for m in models)))
    add('')
    add('  Reference eval_main.json point values (NOT recomputed):')
    if ref is not None:
        for rm in ['pangu_backbone', 'linear_anchor', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade']:
            rc = ref_compare[rm]
            add(f"    {rm:20s} pooled={rc['ref_pooled_rmse']:.9f} red={rc['ref_pooled_red_pct']:+8.3f}% | ridge_bagged - ref: rmse {rc['ridge_bagged_minus_ref_rmse']:+.9f} red {rc['ridge_bagged_minus_ref_red_pp']:+.3f}pp" + ('' if 'ridge_bagged_fixedlam_minus_ref_rmse' not in rc else f" | fixedlam - ref: rmse {rc['ridge_bagged_fixedlam_minus_ref_rmse']:+.9f} red {rc['ridge_bagged_fixedlam_minus_ref_red_pp']:+.3f}pp"))
    add('')
    add('4) Paired bootstrap comparisons (negative rmse_diff => first model better):')
    for proto, paired in (('slot', paired_slot), ('block7d', paired_blk)):
        add(f'  [{proto}]')
        for k in key_pairs:
            if k not in paired:
                continue
            p = paired[k]
            add(f"    {k:42s} d_rmse={p['paired_pooled_rmse_diff_mean']:+.9f} CI95=[{p['paired_pooled_rmse_diff_ci95'][0]:+.9f},{p['paired_pooled_rmse_diff_ci95'][1]:+.9f}] d_red={p['paired_reduction_diff_pp_mean']:+.3f}pp CI95=[{p['paired_reduction_diff_pp_ci95'][0]:+.3f},{p['paired_reduction_diff_pp_ci95'][1]:+.3f}] sig={p['a_better_significant']}")
    add('')
    add('5) Bootstrap crosscheck of replicated single ridge vs eval_main ridge_val:')
    add('  ' + json.dumps(boot_crosscheck))
    add('')
    add('6) Selfcheck:')
    for k, v in selfcheck.items():
        add(f'  {k}: {v}')
    add('')
    add('7) Limitations:')
    for x in result['limitations']:
        add(f'  - {x}')
    atomic_write_text('\n'.join(lines) + '\n', out_txt)
    log(f'wrote {out_txt}')
    log(f"BAGGED-RIDGE-MAIN-DONE pass={selfcheck['overall_pass']} single_ok={sc.get('pass')} bagged_red={res_models['ridge_bagged']['pooled_red_pct']:+.3f}% single_red={res_models['ridge_single']['pooled_red_pct']:+.3f}% elapsed={time.time() - t_start:.1f}s")
    assert selfcheck['overall_pass'], f'selfcheck failed: {selfcheck}'
    return result
if __name__ == '__main__':
    if A.stage == 'single':
        run_single()
    elif A.stage == 'bagged':
        run_bagged()
    else:
        run_single()
        run_bagged()
