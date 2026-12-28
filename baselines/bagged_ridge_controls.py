"""Evaluate ridge controls on the AIFS and Rocky Mountains splits.
Inputs: ERA5 archive, AIFS rollout arrays, split metadata, and profile pools.
Outputs: JSON and text summaries for the supporting ridge controls in Table 2."""
import argparse
import datetime as dt
import gc
import glob
import json
import os
import sys
import time
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
RK = 12
H = W = 121
NP = H * W
SEEDS = [1701, 2701, 3701]
MULTS = [1, 3, 10, 30, 100, 300, 1000, 3000]
FINAL = '/data/deltacast/era5_archive'
AIFS_DIR = '/data/deltacast/aifs_roll'
ARCO = '/data/deltacast/multibackbone/arco_2020'
AIFS_ADAPTATION = '/data/deltacast/multibackbone/aifs_adaptation'
DEC = f'{AIFS_ADAPTATION}/december_2020'
ROCKIES_ROOT = '/data/deltacast/rockies'
ALL_251_ADDITIONAL_ARCO_TAGS = {'20200214_00', '20200216_00', '20200218_00', '20200220_00', '20200222_00', '20200224_00', '20200226_00', '20200228_00', '20200318_00', '20200320_00', '20200322_00', '20200324_00', '20200326_00', '20200328_00', '20200330_00', '20200622_00', '20200624_00', '20200630_00'}
ap = argparse.ArgumentParser(description='Evaluate ridge controls on the AIFS and Rocky Mountains splits.')
ap.add_argument('--suites', default='full_year_2020,december_2020,rockies', help='comma-separated control names to evaluate')
ap.add_argument('--bags', type=int, default=10, help='number of bagged ridge members')
ap.add_argument('--bag-mode', choices=['slot', 'block3d', 'block7d'], default='slot', help='bagging unit: slot or block7d')
ap.add_argument('--lambda-mode', choices=['select', 'fixed_mult', 'fixed_lam'], default='select', help='ridge lambda selection mode')
ap.add_argument('--seed', type=int, default=20261223, help='random seed')
ap.add_argument('--B', type=int, default=1000, help='bootstrap resamples')
ap.add_argument('--rng', type=int, default=20261219, help='random seed')
ap.add_argument('--full-year-2020-split', choices=['complete_233', 'all_251'], default='complete_233', help='full-year 2020 split variant')
ap.add_argument('--out-dir', default='/data/deltacast/southwest_china/independent_seeds/ridge', help='output directory')
ap.add_argument('--tag', default='', help='output tag')
ap.add_argument('--threads', type=int, default=4, help='CPU thread count')
ap.add_argument('--no-sanity', action='store_true', help='skip sanity checks')
A = ap.parse_args()
B = int(A.B)
RNG_SEED = int(A.rng)
SUITES = [s.strip() for s in A.suites.split(',') if s.strip()]
os.makedirs(A.out_dir, exist_ok=True)

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)
meta = json.load(open(f'{FINAL}/meta_five_year.json'))
norm_five_year = json.load(open(f'{FINAL}/norm_five_year.json'))
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
CH = np.load(f'{FINAL}/all_data_five_year.npy', mmap_mode='r')
mu64 = np.asarray(norm_five_year['mu'], np.float64).reshape(6, 1, 1)
sd64 = np.asarray(norm_five_year['sd'], np.float64).reshape(6, 1, 1)
ONES = np.ones((1, NP), np.float64)
TRUTH_DEC = np.load(f'{DEC}/truth.npy', mmap_mode='r')
VALID_DEC = np.load(f'{DEC}/truth_valid.npy').astype(bool)
T_GRID_DEC = TRUTH_DEC.shape[0]
assert tuple(TRUTH_DEC.shape) == (T_GRID_DEC, 6, H, W)
START_DEC = dt.datetime(2020, 9, 1, 0)

def truth_at_five_year_frame(kl):
    if kl < 0 or kl >= T:
        return None
    d, p = divmod(kl, 4)
    d = min(d, N - 1)
    if str(mask[d]) != '1':
        return None
    a = np.asarray(CH[d, :, p], np.float64)
    if not np.isfinite(a).all():
        return None
    return a

def december_step_index(ds, hh):
    t = dt.datetime(int(ds[:4]), int(ds[4:6]), int(ds[6:8]), int(hh))
    d = (t - START_DEC).total_seconds()
    assert int(d) % 21600 == 0, (ds, hh, d)
    return int(d // 21600)

def truth_at_december_step(kd):
    if kd < 0 or kd >= T_GRID_DEC:
        return None
    if not VALID_DEC[kd]:
        return None
    a = np.asarray(TRUTH_DEC[kd], np.float64)
    if not np.isfinite(a).all():
        return None
    return a

def parse_tag(tag):
    if '_' in tag:
        ds, hh = tag.split('_')
        return (ds, int(hh))
    return (tag[:8], int(tag[8:10]))

def valid_roll(path):
    try:
        if not os.path.exists(path):
            return False
        return tuple(np.load(path, mmap_mode='r').shape) == (RK, 6, H, W)
    except Exception:
        return False

def collect_aifs_recs():
    recs = []
    for f in sorted(glob.glob(f'{AIFS_DIR}/aifs_roll_*.npy')):
        tag = os.path.basename(f)[len('aifs_roll_'):-4]
        ds, hh = parse_tag(tag)
        if not '20200901' <= ds <= '20201231':
            continue
        if ds not in days or hh not in hours:
            continue
        if not valid_roll(f):
            continue
        k = days.index(ds) * 4 + hours.index(hh)
        recs.append({'tag': f'{ds}{hh:02d}', 'ds': ds, 'hh': int(hh), 'k': int(k), 'kd': december_step_index(ds, hh), 'path': f})
    recs.sort(key=lambda r: r['k'])
    assert len(set((r['k'] for r in recs))) == len(recs)
    return recs

def collect_arco_recs(all_251=False):
    recs = []
    slots_path = f'{ARCO}/slots_jan_aug_2020.json'
    if not os.path.isfile(slots_path):
        return recs
    for s in json.load(open(slots_path)):
        init = dt.datetime.fromisoformat(s['init_iso'])
        tag = init.strftime('%Y%m%d_%H')
        if not all_251 and tag in ALL_251_ADDITIONAL_ARCO_TAGS:
            continue
        ds, hh = (tag[:8], int(tag[9:11]))
        if not '20200101' <= ds <= '20200831':
            continue
        cands = [f'{ARCO}/aifs_roll/aifs_roll_{tag}.npy', f"{ARCO}/aifs_roll/aifs_roll_{tag.replace('_', '')}.npy"]
        roll = next((p for p in cands if valid_roll(p)), None)
        background = f'{ARCO}/pangu_background/background_roll_{ds}_{hh:02d}.npy'
        if roll is None or not valid_roll(background):
            continue
        if ds not in days or hh not in hours:
            continue
        k = days.index(ds) * 4 + hours.index(hh)
        recs.append({'tag': f'{ds}{hh:02d}', 'ds': ds, 'hh': int(hh), 'k': int(k), 'path': roll, 'pangu_background': background})
    recs.sort(key=lambda r: r['k'])
    return recs

def weighted_linear_ridge_stats(recs, weights, truth_loader, background_loader, mu, sd, label):
    w = np.asarray(weights, np.float64)
    assert w.shape == (len(recs),) and (w >= 0).all() and (w.sum() > 0), label
    XtX = np.zeros((RK, NP, 13, 13), np.float64)
    Xty = np.zeros((RK, NP, 13, 6), np.float64)
    d2 = np.zeros(RK, np.float64)
    ntr = np.zeros(RK, np.float64)
    t0 = time.time()
    nsel = int((w > 0).sum())
    done = 0
    for i, rec in enumerate(recs):
        wi = float(w[i])
        if wi <= 0.0:
            continue
        raw = np.asarray(background_loader(rec), np.float64)
        background_norm = ((raw - mu[None]) / sd[None]).reshape(RK, 6, NP)
        b0 = background_norm[0]
        for l in range(RK):
            tr = truth_loader(rec, l)
            if tr is None:
                continue
            trn = (tr - mu) / sd
            D = trn.reshape(6, NP) - background_norm[l]
            features_13 = np.concatenate([background_norm[l], background_norm[l] - b0, ONES], axis=0)
            tX = np.einsum('fn,gn->nfg', features_13, features_13, optimize=True)
            tY = np.einsum('fn,cn->nfc', features_13, D, optimize=True)
            if wi == 1.0:
                XtX[l] += tX
                Xty[l] += tY
            else:
                XtX[l] += wi * tX
                Xty[l] += wi * tY
            d2[l] += wi * float(np.dot(D.ravel(), D.ravel()))
            ntr[l] += wi
        done += 1
        if done % 100 == 0 or done == nsel:
            log(f'  [{label}] weighted stats {done}/{nsel} ({time.time() - t0:.0f}s)')
    assert (ntr > 0).all(), f'empty lead in {label}: {ntr.tolist()}'
    lam_base = float(0.001 * np.trace(XtX, axis1=-2, axis2=-1).mean() / 13.0)
    return {'XtX': XtX, 'Xty': Xty, 'd2': d2, 'ntr': ntr, 'lam_base': lam_base}

def solve_w(stats, lam):
    A_ = stats['XtX'] + float(lam) * np.eye(13)[None, None]
    W = np.linalg.solve(A_, stats['Xty'])
    assert np.isfinite(W).all()
    return W

def eval_stats_mse(stats, W):
    mse = np.empty(RK, np.float64)
    for l in range(RK):
        tmp = np.einsum('nfg,ngc->nfc', stats['XtX'][l], W[l], optimize=True)
        sse = float(np.sum(tmp * W[l])) - 2.0 * float(np.sum(W[l] * stats['Xty'][l])) + float(stats['d2'][l])
        mse[l] = sse / (float(stats['ntr'][l]) * NP * 6.0)
    return mse

def ridge_search(train_stats, val_stats, tag, mults=MULTS, pooled_mode='sum_l'):
    grid = []
    best = None
    for mult in mults:
        lam = float(mult) * float(train_stats['lam_base'])
        W = solve_w(train_stats, lam)
        mse_l = eval_stats_mse(val_stats, W)
        rmse_l = np.sqrt(np.maximum(mse_l, 0.0))
        if pooled_mode == 'sum_l':
            pooled = float(np.sqrt(np.sum(mse_l)))
        else:
            pooled = float(np.sqrt(np.mean(mse_l)))
        grid.append({'mult': int(mult), 'lam': float(lam), 'val_pooled_rmse': pooled})
        if best is None or pooled < best[0]:
            best = (pooled, mult, lam)
    pval, mult, lam = best
    info = {'tag': tag, 'lam_base': float(train_stats['lam_base']), 'mults': list(mults), 'best_mult': int(mult), 'best_lam': float(lam), 'best_val_pooled_rmse': float(pval), 'grid': grid, 'train_valid_per_lead': [float(x) for x in train_stats['ntr'].tolist()], 'val_valid_per_lead': [float(x) for x in val_stats['ntr'].tolist()], 'selection_scope': 'lambda multiplier selected ONLY on val split RMSE; test never read'}
    return info

def lin_pred(background_norm, Wmat):
    out = np.empty((RK, 6, H, W), np.float64)
    for l in range(RK):
        b = background_norm[l]
        f = np.concatenate([b, b - background_norm[0], np.ones((1, H, W), np.float64)], axis=0)
        out[l] = b + np.einsum('fhw,hwfc->chw', f, Wmat[l].reshape(H, W, 13, 6), optimize=True)
    return out

def load_saved_el(path, tags_expected):
    z = np.load(path, allow_pickle=True)
    names = [str(x) for x in z['model_names']]
    tags = [str(x) for x in (z['tags'] if 'tags' in z.files else z['slots'])]
    assert set(tags) == set(tags_expected), (len(tags), len(tags_expected))
    idx = {t: i for i, t in enumerate(tags)}
    order = [idx[t] for t in tags_expected]
    E = {names[i]: np.asarray(z['e_l'][i], np.float64)[order] for i in range(len(names))}
    return E

def dts_from_tags(tags):
    return [dt.datetime.strptime(str(t), '%Y%m%d%H') for t in tags]

def make_slot_indices(n, B=B, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(B, n), dtype=np.int64)

def make_block_indices(dts, window_days, B=B, seed=RNG_SEED):
    n = len(dts)
    dmin, dmax = (min(dts), max(dts))
    windows = []
    day = dmin
    last_start = dmax - dt.timedelta(days=window_days - 1)
    if last_start < dmin:
        last_start = dmin
    while day <= last_start:
        idx = np.asarray([j for j, dd in enumerate(dts) if day <= dd < day + dt.timedelta(days=window_days)], dtype=np.int64)
        if len(idx) > 0:
            windows.append(idx)
        day += dt.timedelta(days=1)
    assert len(windows) > 0
    rng = np.random.default_rng(seed)
    mat = np.empty((B, n), dtype=np.int64)
    for b in range(B):
        chunks = []
        total = 0
        while total < n:
            w = windows[int(rng.integers(0, len(windows)))]
            chunks.append(w)
            total += len(w)
        mat[b] = np.concatenate(chunks)[:n]
    sizes = np.asarray([len(w) for w in windows])
    meta_w = {'B': int(B), 'rng_seed': int(seed), 'window_days': int(window_days), 'n_slots': int(n), 'n_windows': int(len(windows)), 'slots_per_window_min': int(sizes.min()), 'slots_per_window_mean': float(sizes.mean()), 'slots_per_window_max': int(sizes.max()), 'date_min': dmin.strftime('%Y-%m-%d'), 'date_max': dmax.strftime('%Y-%m-%d')}
    return (mat, meta_w)

def make_bag_weights(dts, mode, rng):
    n = len(dts)
    if mode == 'slot':
        idx = rng.integers(0, n, size=n)
    else:
        wd = 3 if mode == 'block3d' else 7
        dmin, dmax = (min(dts), max(dts))
        windows = []
        day = dmin
        last_start = dmax - dt.timedelta(days=wd - 1)
        if last_start < dmin:
            last_start = dmin
        while day <= last_start:
            idx_w = np.asarray([j for j, dd in enumerate(dts) if day <= dd < day + dt.timedelta(days=wd)], dtype=np.int64)
            if len(idx_w) > 0:
                windows.append(idx_w)
            day += dt.timedelta(days=1)
        chunks, total = ([], 0)
        while total < n:
            w = windows[int(rng.integers(0, len(windows)))]
            chunks.append(w)
            total += len(w)
        idx = np.concatenate(chunks)[:n]
    return np.bincount(idx, minlength=n).astype(np.float64)

def point_metrics(E, idx, models, pangu, aifs, pooled_mode='sum_l'):
    idx = np.asarray(idx, np.int64)
    per = {}
    for m in models:
        e = E[m][idx]
        assert np.isfinite(e).all(), f'non-finite E {m}'
        mse_l = e.mean(axis=0)
        pooled = float(np.sqrt(mse_l.sum())) if pooled_mode == 'sum_l' else float(np.sqrt(mse_l.mean()))
        per[m] = {'pooled_rmse': pooled, 'per_lead_rmse': [float(x) for x in np.sqrt(mse_l)]}
    pg = per[pangu]['pooled_rmse']
    aifs_ref = per[aifs]['pooled_rmse'] if aifs is not None else None
    for m in models:
        per[m]['redP_pct'] = float((1.0 - per[m]['pooled_rmse'] / pg) * 100.0)
        if aifs is not None:
            per[m]['redA_pct'] = float((1.0 - per[m]['pooled_rmse'] / aifs_ref) * 100.0)
    return per

def bootstrap_metrics(E, idx, models, pangu, aifs, idx_mat, pair_list, pooled_mode='sum_l'):
    idx = np.asarray(idx, np.int64)
    pt = point_metrics(E, idx, models, pangu, aifs, pooled_mode)

    def pooled_boot(m):
        e = E[m][idx][idx_mat].mean(axis=1)
        if pooled_mode == 'sum_l':
            return np.sqrt(e.sum(axis=1))
        return np.sqrt(np.mean(e, axis=1))
    pb = {m: pooled_boot(m) for m in models}
    pg = pb[pangu]
    aifs_ref = pb[aifs] if aifs is not None else None
    out_models = {}
    for m in models:
        d = pb[m]
        rec = {'point_pooled_rmse': pt[m]['pooled_rmse'], 'pooled_rmse_ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], 'point_redP_pct': pt[m]['redP_pct'], 'redP_pct_ci95': [float(np.percentile((1.0 - d / pg) * 100.0, 2.5)), float(np.percentile((1.0 - d / pg) * 100.0, 97.5))]}
        if aifs is not None:
            redA = (1.0 - d / aifs_ref) * 100.0
            rec['point_redA_pct'] = pt[m]['redA_pct']
            rec['redA_pct_ci95'] = [float(np.percentile(redA, 2.5)), float(np.percentile(redA, 97.5))]
        out_models[m] = rec
    paired = {}
    for a, b in pair_list:
        if a not in models or b not in models:
            continue
        da, db = (pb[a], pb[b])
        d_rmse = db - da
        d_redP = (1.0 - da / pg - (1.0 - db / pg)) * 100.0
        rec = {'convention': 'positive = first model better (lower RMSE / higher reduction)', 'delta_rmse_point': float(pt[b]['pooled_rmse'] - pt[a]['pooled_rmse']), 'delta_rmse_ci95': [float(np.percentile(d_rmse, 2.5)), float(np.percentile(d_rmse, 97.5))], 'delta_redP_pp_point': float(pt[a]['redP_pct'] - pt[b]['redP_pct']), 'delta_redP_pp_ci95': [float(np.percentile(d_redP, 2.5)), float(np.percentile(d_redP, 97.5))], 'a_better_significant': bool(np.percentile(d_rmse, 2.5) > 0.0), 'b_better_significant': bool(np.percentile(d_rmse, 97.5) < 0.0)}
        paired[f'{a}__vs__{b}'] = rec
    return {'models': out_models, 'paired': paired}

def protocol_block(E, idx, models, pangu, aifs, pair_list, tags, label, pooled_mode='sum_l'):
    dts = dts_from_tags([tags[i] for i in idx])
    out = {}
    mat_slot = make_slot_indices(len(idx), B=B, seed=RNG_SEED)
    out['slot'] = {'meta': {'B': B, 'rng_seed': RNG_SEED, 'method': 'paired slot bootstrap'}, **bootstrap_metrics(E, idx, models, pangu, aifs, mat_slot, pair_list, pooled_mode=pooled_mode)}
    for wd in (3, 7):
        mat, meta_w = make_block_indices(dts, wd, B=B, seed=RNG_SEED)
        out[f'block{wd}d'] = {'meta': meta_w, **bootstrap_metrics(E, idx, models, pangu, aifs, mat, pair_list, pooled_mode=pooled_mode)}
    log(f'  [{label}] bootstrap done (slot/block3d/block7d, B={B})')
    return out

def trim_info(tags, val_last_tag):
    dts = dts_from_tags(tags)
    vl = dt.datetime.strptime(val_last_tag, '%Y%m%d%H')
    boundary = vl + dt.timedelta(hours=72)
    dropped = [{'index': i, 'tag': tags[i], 'gap_hours': float((dts[i] - vl).total_seconds() / 3600.0)} for i in range(len(tags)) if dts[i] <= boundary]
    kept = [i for i in range(len(tags)) if dts[i] > boundary]
    return {'val_last_tag': val_last_tag, 'n_test_all': len(tags), 'n_dropped_within_72h': len(dropped), 'n_kept_strict_gt72h': len(kept), 'first_kept_tag': tags[kept[0]] if kept else None, 'dropped': dropped}

def fit_ensemble(train_recs, val_recs, truth_loader, background_loader, mu, sd, tag, pooled_mode='sum_l'):
    n = len(train_recs)
    t0 = time.time()
    log(f'[{tag}] full-train stats n={n}')
    tr_stats = weighted_linear_ridge_stats(train_recs, np.ones(n), truth_loader, background_loader, mu, sd, f'{tag} train')
    log(f"[{tag}] full-train stats done ({time.time() - t0:.0f}s) lam_base={tr_stats['lam_base']:.9g}")
    t1 = time.time()
    log(f'[{tag}] val stats n={len(val_recs)}')
    va_stats = weighted_linear_ridge_stats(val_recs, np.ones(len(val_recs)), truth_loader, background_loader, mu, sd, f'{tag} val')
    log(f'[{tag}] val stats done ({time.time() - t1:.0f}s)')
    single_info = ridge_search(tr_stats, va_stats, f'{tag}_single', pooled_mode=pooled_mode)
    W_single = solve_w(tr_stats, single_info['best_lam'])
    log(f"[{tag}] single ridge: best mult={single_info['best_mult']} lam={single_info['best_lam']:.9g} val_rmse={single_info['best_val_pooled_rmse']:.6f}")
    del tr_stats
    gc.collect()

    def rec_dt(r):
        if 'ds' in r and 'hh' in r:
            return dt.datetime.strptime(f"{r['ds']}{int(r['hh']):02d}", '%Y%m%d%H')
        return dt.datetime.strptime(str(r['tag']).replace('_', ''), '%Y%m%d%H')
    dts = [rec_dt(r) for r in train_recs]
    base_seed = int(A.seed)
    W_sum = np.zeros((RK, NP, 13, 6), np.float64)
    bags_meta = []
    t2 = time.time()
    for b in range(int(A.bags)):
        rng = np.random.default_rng(base_seed + 1009 * b)
        w = make_bag_weights(dts, A.bag_mode, rng)
        tb = time.time()
        stb = weighted_linear_ridge_stats(train_recs, w, truth_loader, background_loader, mu, sd, f'{tag} bag{b + 1}/{A.bags}')
        eff_n = float(w.sum())
        if A.lambda_mode == 'select':
            binfo = ridge_search(stb, va_stats, f'{tag}_bag{b + 1}', pooled_mode=pooled_mode)
            lam_used = float(binfo['best_lam'])
            Wb = solve_w(stb, lam_used)
            bm = binfo['best_mult']
            val_rmse = binfo['best_val_pooled_rmse']
        elif A.lambda_mode == 'fixed_mult':
            lam_used = float(single_info['best_mult']) * float(stb['lam_base'])
            Wb = solve_w(stb, lam_used)
            bm = int(single_info['best_mult'])
            val_rmse = None
        else:
            lam_used = float(single_info['best_lam'])
            Wb = solve_w(stb, lam_used)
            bm = int(single_info['best_mult'])
            val_rmse = None
        W_sum += Wb
        bags_meta.append({'bag': b + 1, 'seed': int(base_seed + 1009 * b), 'effective_n': eff_n, 'nonzero_slots': int((w > 0).sum()), 'max_weight': float(w.max()), 'lam_base': float(stb['lam_base']), 'mult': int(bm), 'lam': lam_used, 'val_pooled_rmse': val_rmse, 'seconds': round(time.time() - tb, 1)})
        log(f'[{tag}] bag {b + 1}/{A.bags} mode={A.bag_mode} lam={lam_used:.9g} mult={bm} nonzero={int((w > 0).sum())} maxw={int(w.max())} ({time.time() - tb:.0f}s)')
        del stb, Wb
        gc.collect()
    W_ens = W_sum / float(A.bags)
    del W_sum
    bag_info = {'bags': int(A.bags), 'bag_mode': A.bag_mode, 'lambda_mode': A.lambda_mode, 'seed_base': base_seed, 'base_seed_rule': 'seed_base + 1009 * bag_index', 'ensemble_w': 'equal mean of per-bag W; == mean of per-bag prediction fields for fixed test features', 'total_seconds': round(time.time() - t2, 1), 'per_bag': bags_meta, 'note': 'weighted sufficient statistics use per-slot multiplicity weights from bootstrap resampling; lambda grid mults=[1,3,10,30,100,300,1000,3000] relative to lam_base'}
    return (W_single, W_ens, single_info, bag_info)

def eval_ridge_on_test(recs, background_norm_loader, truth_norm_loader, Ws):
    E = {k: np.zeros((len(recs), RK), np.float64) for k in Ws}
    for i, rec in enumerate(recs):
        background_norm = background_norm_loader(rec)
        preds = {k: lin_pred(background_norm, W) for k, W in Ws.items()}
        for l in range(RK):
            trn = truth_norm_loader(rec, l)
            assert trn is not None, f'missing truth in slot {i} lead {l}'
            for k in Ws:
                E[k][i, l] = float(np.mean((preds[k][l] - trn) ** 2))
    assert all((np.isfinite(E[k]).all() for k in Ws))
    return E

def suite_full_2020_or_december_2020(name, pool_tag):
    log(f'=== SUITE {name} ===')
    aifs_recs = collect_aifs_recs()
    arco_recs = collect_arco_recs(all_251=A.full_year_2020_split == 'all_251')
    pool = sorted(arco_recs + aifs_recs, key=lambda r: r['k'])
    assert len(set((r['k'] for r in pool))) == len(pool), 'duplicate k in pool'
    if name == 'full_year_2020':
        train_recs = [r for r in pool if r['ds'] <= '20200630' or '20200901' <= r['ds'] <= '20201031']
        val_recs = [r for r in pool if '20201101' <= r['ds'] <= '20201130']
        expect_train = 251 if A.full_year_2020_split == 'all_251' else 233
    else:
        train_recs = [r for r in aifs_recs if r['ds'] <= '20201031']
        val_recs = [r for r in aifs_recs if '20201101' <= r['ds'] <= '20201130']
        expect_train = 205
    assert len(train_recs) == expect_train, (name, len(train_recs), expect_train)
    assert len(val_recs) == 83, (name, len(val_recs))
    log(f'[{name}] pool={len(pool)} arco={len(arco_recs)} aifs={len(aifs_recs)} train={len(train_recs)} val={len(val_recs)} split={A.full_year_2020_split}')
    splits_rock = json.load(open(f'{ROCKIES_ROOT}/data/splits.json'))
    test_tags = [str(x) for x in splits_rock['test']]
    assert len(test_tags) == 60
    test_recs = []
    for tag in test_tags:
        ds, hh = (tag[:8], int(tag[8:10]))
        path = f'{AIFS_DIR}/aifs_roll_{tag}.npy'
        assert valid_roll(path), f'missing test aifs roll {path}'
        test_recs.append({'tag': tag, 'ds': ds, 'hh': hh, 'kd': december_step_index(ds, hh), 'k': days.index(ds) * 4 + hours.index(hh), 'path': path})
    assert all((truth_at_december_step(r['kd'] + 1 + l) is not None for r in test_recs for l in range(RK)))
    assert test_tags[:3] == ['2020120106', '2020120112', '2020120118']
    idx57 = list(range(3, 60))

    def background_loader(rec):
        return np.load(rec['path'])

    def truth5_loader(rec, l):
        return truth_at_five_year_frame(rec['k'] + 1 + l)

    def background_norm_test(rec):
        raw = np.load(rec['path']).astype(np.float64)
        return (raw - mu64[None]) / sd64[None]

    def truth_dec_norm(rec, l):
        tr = truth_at_december_step(rec['kd'] + 1 + l)
        if tr is None:
            return None
        return (tr - mu64) / sd64
    W_single, W_ens, single_info, bag_info = fit_ensemble(train_recs, val_recs, truth5_loader, background_loader, mu64, sd64, name)
    E_ridge = eval_ridge_on_test(test_recs, background_norm_test, truth_dec_norm, {'ridge_single': W_single, 'ridge_bagged': W_ens})
    if name == 'full_year_2020':
        if A.full_year_2020_split == 'all_251':
            ref_path = '/data/deltacast/arco_2020_jan_aug/per_slot_totals_full_year_2020.npz'
        else:
            ref_path = f'{ARCO}/per_slot_totals_full_year_2020.npz'
        ref = load_saved_el(ref_path, test_tags)
    else:
        ref = load_saved_el(f'{AIFS_ADAPTATION}/december_2020/per_slot_totals.npz', test_tags)
    E = {m: ref[m] for m in ['pangu', 'linear_aifs', 'aifs_backbone', 'deltacast_aifs_stage1', 'deltacast_aifs_cascade'] if m in ref}
    E.update(E_ridge)
    models = ['pangu', 'linear_aifs', 'aifs_backbone', 'deltacast_aifs_stage1', 'deltacast_aifs_cascade', 'ridge_single', 'ridge_bagged']
    models = [m for m in models if m in E]
    pairs = [('ridge_bagged', 'ridge_single'), ('ridge_single', 'deltacast_aifs_cascade'), ('ridge_bagged', 'deltacast_aifs_cascade'), ('ridge_bagged', 'deltacast_aifs_stage1'), ('ridge_bagged', 'aifs_backbone'), ('ridge_bagged', 'linear_aifs'), ('ridge_bagged', 'pangu')]
    test60 = protocol_block(E, list(range(60)), models, 'pangu', 'aifs_backbone', pairs, test_tags, f'{name} test60', pooled_mode='sum_l')
    test57 = protocol_block(E, idx57, models, 'pangu', 'aifs_backbone', pairs, test_tags, f'{name} test57', pooled_mode='sum_l')
    if name == 'full_year_2020':
        trim = trim_info(test_tags, val_recs[-1]['ds'] + f"{val_recs[-1]['hh']:02d}")
    else:
        trim = trim_info(test_tags, val_recs[-1]['ds'] + f"{val_recs[-1]['hh']:02d}")
    if not A.no_sanity and name == 'full_year_2020' and (A.full_year_2020_split == 'complete_233'):
        exp = 0.5964756097824849
        got = test60['slot']['models']['ridge_single']['point_pooled_rmse']
        log(f'[full_year_2020] sanity single ridge test60 {got:.9f} vs complete_233 ref {exp:.9f} delta={got - exp:+.2e}')
        assert abs(got - exp) < 0.0001, (got, exp)
    if not A.no_sanity and name == 'december_2020':
        exp = 0.6071791958216688
        got = test60['slot']['models']['ridge_single']['point_pooled_rmse']
        log(f'[december_2020] sanity single ridge test60 {got:.9f} vs complete_233 ref {exp:.9f} delta={got - exp:+.2e}')
        assert abs(got - exp) < 0.0001, (got, exp)
    return {'split': {'train': len(train_recs), 'val': len(val_recs), 'test': 60, 'test57': 57, 'train_range': [train_recs[0]['ds'], train_recs[-1]['ds']], 'val_range': [val_recs[0]['ds'], val_recs[-1]['ds']], 'arco_slots': len(arco_recs), 'aifs_slots': len(aifs_recs), 'full_year_2020_split': A.full_year_2020_split if name == 'full_year_2020' else None}, 'ridge_single_selection': single_info, 'bagging': bag_info, 'test60': test60, 'test57': test57, 'trim': trim, 'models_included': models}

def suite_rockies_impl():
    log('=== SUITE rockies ===')
    R_START = dt.datetime(2020, 9, 1, 0)
    truth_r = np.load(f'{ROCKIES_ROOT}/data/truth.npy', mmap_mode='r')
    valid_r = np.load(f'{ROCKIES_ROOT}/data/truth_valid.npy').astype(bool)
    norm_r = json.load(open(f'{ROCKIES_ROOT}/data/norm.json'))
    splits_r = json.load(open(f'{ROCKIES_ROOT}/data/splits.json'))
    mu_r = np.asarray(norm_r['mu'], np.float64).reshape(6, 1, 1)
    sd_r = np.asarray(norm_r['sd'], np.float64).reshape(6, 1, 1)

    def r_k_of(s):
        t = dt.datetime.strptime(s, '%Y%m%d%H')
        return int((t - R_START).total_seconds() // 21600)

    def rockies_background_path(rec):
        t = R_START + dt.timedelta(hours=6 * int(rec['k']))
        return f'{ROCKIES_ROOT}/pangu_background/background_roll_{t:%Y%m%d}_{t:%H}.npy'

    def r_recs(tags):
        return [{'tag': s, 'k': int(r_k_of(s))} for s in tags]
    train_r = r_recs(splits_r['train'])
    val_r = r_recs(splits_r['val'])
    test_r = r_recs(splits_r['test'])
    assert (len(train_r), len(val_r), len(test_r)) == (186, 82, 60)
    log(f'[rockies] train={len(train_r)} val={len(val_r)} test={len(test_r)}')
    test_tags_r = [r['tag'] for r in test_r]
    assert test_tags_r[:3] == ['2020120106', '2020120112', '2020120118']

    def r_truth_loader(rec, l):
        idx = rec['k'] + 1 + l
        if idx < 0 or idx >= truth_r.shape[0] or (not valid_r[idx]):
            return None
        a = np.asarray(truth_r[idx], np.float64)
        if not np.isfinite(a).all():
            return None
        return a

    def rockies_background_loader(rec):
        return np.load(rockies_background_path(rec))

    def rockies_background_norm(rec):
        raw = np.load(rockies_background_path(rec)).astype(np.float64)
        return (raw - mu_r[None]) / sd_r[None]

    def r_truth_norm(rec, l):
        tr = r_truth_loader(rec, l)
        if tr is None:
            return None
        return (tr - mu_r) / sd_r
    W_single, W_ens, single_info, bag_info = fit_ensemble(train_r, val_r, r_truth_loader, rockies_background_loader, mu_r, sd_r, 'rockies', pooled_mode='mean_l')
    E_ridge = eval_ridge_on_test(test_r, rockies_background_norm, r_truth_norm, {'ridge_single': W_single, 'ridge_bagged': W_ens})
    E = E_ridge
    models = ['ridge_single', 'ridge_bagged']
    pairs = [('ridge_bagged', 'ridge_single')]
    test60 = protocol_block(E, list(range(60)), models, 'ridge_single', None, pairs, test_tags_r, 'rockies test60', pooled_mode='mean_l')
    test57 = protocol_block(E, list(range(3, 60)), models, 'ridge_single', None, pairs, test_tags_r, 'rockies test57', pooled_mode='mean_l')
    if not A.no_sanity:
        exp = 0.24956122866583444
        got = test60['slot']['models']['ridge_single']['point_pooled_rmse']
        log(f'[rockies] sanity single ridge test60 {got:.9f} vs complete_233 ref {exp:.9f} delta={got - exp:+.2e}')
        assert abs(got - exp) < 0.0001, (got, exp)
    return {'split': {'train': 186, 'val': 82, 'test': 60, 'test57': 57}, 'ridge_single_selection': single_info, 'bagging': bag_info, 'test60': test60, 'test57': test57, 'models_included': models, 'note': 'rockies reference-model E arrays are only stored as pooled per-slot RMSE in /data/deltacast/rockies/eval/per_slot_totals.npz (no per-lead e_l), so this run compares ridge_bagged vs ridge_single only; for cross-model comparison use /data/deltacast/ridge_boundary_trim.json rockies suite.'}

def main():
    t_start = time.time()
    if A.threads:
        os.environ.setdefault('OMP_NUM_THREADS', str(A.threads))
        os.environ.setdefault('MKL_NUM_THREADS', str(A.threads))
    log(f'start suites={SUITES} bags={A.bags} bag_mode={A.bag_mode} lambda_mode={A.lambda_mode} B={B} split={A.full_year_2020_split} out={A.out_dir}')
    assert A.bags >= 1
    res = {'task': 'bagged_ridge_controls', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'args': vars(A), 'protocol': {'device': 'cpu', 'reads': 'existing rollouts/truth/per_slot_totals only; no GPU', 'source_script': 'eval/eval_ridge_boundary_trim.py', 'ridge_family': 'f13 = [b_norm(6), b_norm - b0_norm(6), 1]; target truth_norm - b_norm; closed-form per-gridpoint ridge; lam = mult * 1e-3*mean(trace(XtX))/13', 'bagging': 'bootstrap training slots (slot or 3d/7d moving-block); weighted sufficient stats; per-bag lambda select or fixed; mean per-bag W == mean prediction field', 'lambda_selection': 'ONLY val split RMSE; test never read', 'bootstrap': f'paired slot / 3d / 7d moving-block bootstrap B={B} rng={RNG_SEED}'}, 'suites': {}}
    for s in SUITES:
        t0 = time.time()
        if s == 'full_year_2020':
            r = suite_full_2020_or_december_2020('full_year_2020', 'full_year_2020')
        elif s == 'december_2020':
            r = suite_full_2020_or_december_2020('december_2020', 'december_2020')
        elif s == 'rockies':
            r = suite_rockies_impl()
        else:
            raise SystemExit(f'unknown suite {s}')
        r['elapsed_sec'] = round(time.time() - t0, 1)
        res['suites'][s] = r
        log(f"[{s}] done in {r['elapsed_sec']}s")
    res['elapsed_sec'] = round(time.time() - t_start, 1)
    suffix = f'_{A.tag}' if A.tag else ''
    out_json = os.path.join(A.out_dir, f'bagged_ridge_controls{suffix}.json')
    out_txt = os.path.join(A.out_dir, f'bagged_ridge_controls{suffix}.txt')
    json.dump(res, open(out_json, 'w'), indent=1, ensure_ascii=False)
    log(f'wrote {out_json}')
    lines = []
    lines.append(f"bagged_ridge_controls: bags={A.bags} mode={A.bag_mode} lambda_mode={A.lambda_mode} B={B} split={A.full_year_2020_split} elapsed={res['elapsed_sec']}s")
    for s, T in res['suites'].items():
        lines.append('=' * 100)
        lines.append(f"SUITE {s} split={T['split']}")
        sel = T['ridge_single_selection']
        lines.append(f"single ridge: lam_base={sel['lam_base']:.9g} best_mult={sel['best_mult']} best_lam={sel['best_lam']:.9g} val_rmse={sel['best_val_pooled_rmse']:.6f}")
        background = T['bagging']
        lines.append(f"bagging: bags={background['bags']} mode={background['bag_mode']} lambda={background['lambda_mode']} seed={background['seed_base']} total_seconds={background['total_seconds']}")
        for b in background['per_bag']:
            lines.append(f"  bag{b['bag']:02d} eff_n={b['effective_n']:.0f} nonzero={b['nonzero_slots']} maxw={b['max_weight']:.0f} lam={b['lam']:.9g} mult={b['mult']} val_rmse={b['val_pooled_rmse']}")
        for sub in ('test60', 'test57'):
            S = T[sub]
            lines.append(f'-- {sub} point estimates (pooled RMSE, bootstrap 95% CI) --')
            for m in T['models_included']:
                mm = S['slot']['models'][m]
                ci = mm['pooled_rmse_ci95']
                lines.append(f"  {m:16s} {mm['point_pooled_rmse']:.6f} [{ci[0]:.6f},{ci[1]:.6f}] redP={mm['point_redP_pct']:+.3f}%")
            for k, pp in S['slot']['paired'].items():
                lines.append(f"  PAIR {k}: d_rmse={pp['delta_rmse_point']:+.6f} CI[{pp['delta_rmse_ci95'][0]:+.6f},{pp['delta_rmse_ci95'][1]:+.6f}] d_redP={pp['delta_redP_pp_point']:+.3f}pp sig_a={pp['a_better_significant']}")
    open(out_txt, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    log(f'wrote {out_txt}')
    log(f"BAGGED-RIDGE-CONTROLS-DONE elapsed={res['elapsed_sec']}s")
if __name__ == '__main__':
    main()
