"""Evaluate the per-gridpoint ridge baseline across the AIFS and Rocky Mountains splits and assess sensitivity to dropping test slots within 72 hours of the validation boundary.
Inputs: five-year archive, AIFS rollouts, split artifacts, and checkpoints.
Outputs: JSON and text summary for the supporting boundary-trim analysis."""
import argparse
import datetime as dt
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
B = 1000
SEED = 20261219
FINAL = '/data/deltacast/era5_archive'
AIFS_DIR = '/data/deltacast/aifs_roll'
ARCO = '/data/deltacast/multibackbone/arco_2020'
AIFS_ADAPTATION = '/data/deltacast/multibackbone/aifs_adaptation'
DEC = f'{AIFS_ADAPTATION}/december_2020'
ROCKIES_ROOT = '/data/deltacast/rockies'
ap = argparse.ArgumentParser(description='Evaluate the per-gridpoint ridge baseline across the AIFS and Rocky Mountains splits and assess sensitivity to dropping test slots within 72 hours of the validation boundary.')
ap.add_argument('--out-json', default='/data/deltacast/ridge_boundary_trim.json', help='output JSON file')
ap.add_argument('--out-txt', default='/data/deltacast/ridge_boundary_trim.txt', help='output text report')
ap.add_argument('--B', type=int, default=B, help='bootstrap resamples')
ap.add_argument('--rng', type=int, default=SEED, help='random seed')
A = ap.parse_args()
B = int(A.B)
SEED = int(A.rng)

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)
t_start = time.time()
meta = json.load(open(f'{FINAL}/meta_five_year.json'))
norm_five_year = json.load(open(f'{FINAL}/norm_five_year.json'))
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
CH = np.load(f'{FINAL}/all_data_five_year.npy', mmap_mode='r')
mu64 = np.asarray(norm_five_year['mu'], np.float64).reshape(6, 1, 1)
sd64 = np.asarray(norm_five_year['sd'], np.float64).reshape(6, 1, 1)
ONES = np.ones((1, NP), np.float64)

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
TRUTH_DEC = np.load(f'{DEC}/truth.npy', mmap_mode='r')
VALID_DEC = np.load(f'{DEC}/truth_valid.npy').astype(bool)
T_GRID_DEC = TRUTH_DEC.shape[0]
assert tuple(TRUTH_DEC.shape) == (T_GRID_DEC, 6, H, W)
START_DEC = dt.datetime(2020, 9, 1, 0)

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

def collect_arco_recs():
    recs = []
    slots_path = f'{ARCO}/slots_jan_aug_2020.json'
    if not os.path.isfile(slots_path):
        return recs
    for s in json.load(open(slots_path)):
        init = dt.datetime.fromisoformat(s['init_iso'])
        tag = init.strftime('%Y%m%d_%H')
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

def linear_ridge_stats(recs, truth_loader, background_loader, mu, sd, label):
    XtX = np.zeros((RK, NP, 13, 13), np.float64)
    Xty = np.zeros((RK, NP, 13, 6), np.float64)
    d2 = np.zeros(RK, np.float64)
    ntr = np.zeros(RK, np.int64)
    t0 = time.time()
    for i, rec in enumerate(recs):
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
            XtX[l] += np.einsum('fn,gn->nfg', features_13, features_13, optimize=True)
            Xty[l] += np.einsum('fn,cn->nfc', features_13, D, optimize=True)
            d2[l] += float(np.dot(D.ravel(), D.ravel()))
            ntr[l] += 1
        if (i + 1) % 50 == 0 or i + 1 == len(recs):
            log(f'  [{label}] stats {i + 1}/{len(recs)} ({time.time() - t0:.0f}s) ntr={ntr.tolist()}')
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

def ridge_search(train_stats, val_stats, tag, mults=MULTS, pooled_mode='mean_l'):
    grid = []
    best = None
    for mult in mults:
        lam = float(mult) * float(train_stats['lam_base'])
        W = solve_w(train_stats, lam)
        mse_l = eval_stats_mse(val_stats, W)
        rmse_l = np.sqrt(np.maximum(mse_l, 0.0))
        pooled = float(np.sqrt(np.sum(mse_l))) if pooled_mode == 'sum_l' else float(np.sqrt(np.mean(mse_l)))
        grid.append({'mult': int(mult), 'lam': float(lam), 'val_pooled_rmse': pooled, 'val_per_lead_rmse': [float(x) for x in rmse_l]})
        log(f'  [{tag}] mult={mult:5d} lam={lam:.9g} val_pooled_rmse={pooled:.6f}')
        if best is None or pooled < best[0]:
            best = (pooled, mult, lam, W)
    pval, mult, lam, W = best
    info = {'tag': tag, 'lam_base': float(train_stats['lam_base']), 'mults': list(mults), 'best_mult': int(mult), 'best_lam': float(lam), 'best_val_pooled_rmse': float(pval), 'grid': grid, 'train_valid_per_lead': [int(x) for x in train_stats['ntr'].tolist()], 'val_valid_per_lead': [int(x) for x in val_stats['ntr'].tolist()], 'selection_scope': 'lambda multiplier selected ONLY on val 83/82 RMSE; test never read'}
    return (W, info)

def lin_pred(background_norm, Wmat):
    out = np.empty((RK, 6, H, W), np.float64)
    for l in range(RK):
        b = background_norm[l]
        f = np.concatenate([b, b - background_norm[0], np.ones((1, H, W), np.float64)], axis=0)
        out[l] = b + np.einsum('fhw,hwfc->chw', f, Wmat[l].reshape(H, W, 13, 6), optimize=True)
    return out

def ridge_test_el(recs, background_norm_loader, truth_norm_loader, W, label):
    E = np.zeros((len(recs), RK), np.float64)
    for i, rec in enumerate(recs):
        background_norm = background_norm_loader(rec)
        pred = lin_pred(background_norm, W)
        for l in range(RK):
            trn = truth_norm_loader(rec, l)
            assert trn is not None, f'missing truth in {label} slot {i} lead {l}'
            E[i, l] = float(np.mean((pred[l] - trn) ** 2))
    assert np.isfinite(E).all()
    return E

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

def make_slot_indices(n, B=B, seed=SEED):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(B, n), dtype=np.int64)

def make_block_indices(dts, window_days, B=B, seed=SEED):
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

def point_metrics(E, idx, models, pangu, aifs, pooled_mode='mean_l'):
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

def bootstrap_metrics(E, idx, models, pangu, aifs, idx_mat, pair_list, pooled_mode='mean_l'):
    idx = np.asarray(idx, np.int64)
    pt = point_metrics(E, idx, models, pangu, aifs, pooled_mode=pooled_mode)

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
        rec = {'point_pooled_rmse': pt[m]['pooled_rmse'], 'pooled_rmse_ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], 'point_redP_pct': pt[m]['redP_pct']}
        redP = (1.0 - d / pg) * 100.0
        rec['redP_pct_ci95'] = [float(np.percentile(redP, 2.5)), float(np.percentile(redP, 97.5))]
        rec['boot_mean_redP_pct'] = float(redP.mean())
        rec['boot_median_redP_pct'] = float(np.median(redP))
        rec['boot_redP_mean_dev_pp'] = float(abs(redP.mean() - pt[m]['redP_pct']))
        rec['boot_redP_median_dev_pp'] = float(abs(np.median(redP) - pt[m]['redP_pct']))
        if aifs is not None:
            redA = (1.0 - d / aifs_ref) * 100.0
            rec['point_redA_pct'] = pt[m]['redA_pct']
            rec['redA_pct_ci95'] = [float(np.percentile(redA, 2.5)), float(np.percentile(redA, 97.5))]
            rec['boot_mean_redA_pct'] = float(redA.mean())
            rec['boot_median_redA_pct'] = float(np.median(redA))
            rec['boot_redA_mean_dev_pp'] = float(abs(redA.mean() - pt[m]['redA_pct']))
            rec['boot_redA_median_dev_pp'] = float(abs(np.median(redA) - pt[m]['redA_pct']))
        out_models[m] = rec
    paired = {}
    for a, b in pair_list:
        da, db = (pb[a], pb[b])
        d_rmse = db - da
        d_redP = (1.0 - da / pg - (1.0 - db / pg)) * 100.0
        rec = {'convention': 'positive = first model better (lower RMSE / higher reduction)', 'delta_rmse_point': float(pt[b]['pooled_rmse'] - pt[a]['pooled_rmse']), 'delta_rmse_ci95': [float(np.percentile(d_rmse, 2.5)), float(np.percentile(d_rmse, 97.5))], 'delta_redP_pp_point': float(pt[a]['redP_pct'] - pt[b]['redP_pct']), 'delta_redP_pp_ci95': [float(np.percentile(d_redP, 2.5)), float(np.percentile(d_redP, 97.5))], 'a_better_significant': bool(np.percentile(d_rmse, 2.5) > 0.0), 'b_better_significant': bool(np.percentile(d_rmse, 97.5) < 0.0)}
        if aifs is not None:
            d_redA = (1.0 - da / aifs_ref - (1.0 - db / aifs_ref)) * 100.0
            rec['delta_redA_pp_point'] = float(pt[a]['redA_pct'] - pt[b]['redA_pct'])
            rec['delta_redA_pp_ci95'] = [float(np.percentile(d_redA, 2.5)), float(np.percentile(d_redA, 97.5))]
        paired[f'{a}__vs__{b}'] = rec
    return {'models': out_models, 'paired': paired}

def protocol_block(E, idx, models, pangu, aifs, pair_list, tags, label, pooled_mode='mean_l'):
    dts = dts_from_tags([tags[i] for i in idx])
    out = {}
    mat_slot = make_slot_indices(len(idx), B=B, seed=SEED)
    out['slot'] = {'meta': {'B': B, 'rng_seed': SEED, 'method': 'paired slot bootstrap'}, **bootstrap_metrics(E, idx, models, pangu, aifs, mat_slot, pair_list, pooled_mode=pooled_mode)}
    for wd in (3, 7):
        mat, meta_w = make_block_indices(dts, wd, B=B, seed=SEED)
        out[f'block{wd}d'] = {'meta': meta_w, **bootstrap_metrics(E, idx, models, pangu, aifs, mat, pair_list, pooled_mode=pooled_mode)}
    log(f'  [{label}] bootstrap done (slot/block3d/block7d, B={B})')
    return out

def trim_info(tags, val_last_tag):
    dts = dts_from_tags(tags)
    vl = dt.datetime.strptime(val_last_tag, '%Y%m%d%H')
    boundary = vl + dt.timedelta(hours=72)
    dropped = [{'index': i, 'tag': tags[i], 'datetime': dts[i].strftime('%Y-%m-%d %H:%M'), 'gap_hours': float((dts[i] - vl).total_seconds() / 3600.0)} for i in range(len(tags)) if dts[i] <= boundary]
    kept = [i for i in range(len(tags)) if dts[i] > boundary]
    return {'val_last_tag': val_last_tag, 'val_last_dt': vl.strftime('%Y-%m-%d %H:%M'), 'plus72h_boundary': boundary.strftime('%Y-%m-%d %H:%M'), 'n_test_all': len(tags), 'n_dropped_within_72h': len(dropped), 'n_kept_strict_gt72h': len(kept), 'first_kept_tag': tags[kept[0]] if kept else None, 'dropped': dropped, 'note': 'test_57 = drop first 3 Dec-1 slots (2020120106/12/18) whose init is within 72h of val last'}
log('=== SUITE 1: AIFS full_year_2020 (233/83/60) ===')
aifs_recs = collect_aifs_recs()
arco_recs = collect_arco_recs()
pool = sorted(arco_recs + aifs_recs, key=lambda r: r['k'])
assert len(set((r['k'] for r in pool))) == len(pool), 'duplicate k in 2020 pool'
train_full = [r for r in pool if r['ds'] <= '20200630' or '20200901' <= r['ds'] <= '20201031']
val_full = [r for r in pool if '20201101' <= r['ds'] <= '20201130']
log(f'[full_year_2020] train={len(train_full)} val={len(val_full)} (arco={len(arco_recs)} aifs={len(aifs_recs)})')
assert len(train_full) == 233 and len(val_full) == 83, (len(train_full), len(val_full))
splits_rock = json.load(open(f'{ROCKIES_ROOT}/data/splits.json'))
test_tags = [str(x) for x in splits_rock['test']]
assert len(test_tags) == 60
test_recs = []
for tag in test_tags:
    ds, hh = (tag[:8], int(tag[8:10]))
    path = f'{AIFS_DIR}/aifs_roll_{tag}.npy'
    assert valid_roll(path), f'missing test aifs roll {path}'
    kd = december_step_index(ds, hh)
    k = days.index(ds) * 4 + hours.index(hh)
    test_recs.append({'tag': tag, 'ds': ds, 'hh': hh, 'kd': kd, 'k': k, 'path': path})
assert all((truth_at_december_step(r['kd'] + 1 + l) is not None for r in test_recs for l in range(RK)))
idx57 = list(range(3, 60))
assert test_tags[:3] == ['2020120106', '2020120112', '2020120118']
log(f'[full_year_2020] test n={len(test_recs)} range={test_tags[0]}..{test_tags[-1]}; test57 drops first 3')

def background_roll_loader(rec):
    return np.load(rec['path'])

def truth5_loader(rec, l):
    return truth_at_five_year_frame(rec['k'] + 1 + l)
tr_stats_f = linear_ridge_stats(train_full, truth5_loader, background_roll_loader, mu64, sd64, 'full_year_2020 train233')
va_stats_f = linear_ridge_stats(val_full, truth5_loader, background_roll_loader, mu64, sd64, 'full_year_2020 val83')
W_ridge_aifs, info_f = ridge_search(tr_stats_f, va_stats_f, 'full_year_2020', pooled_mode='sum_l')
log(f"[full_year_2020] ridge_val_aifs best mult={info_f['best_mult']} lam={info_f['best_lam']:.9g} val_pooled_rmse={info_f['best_val_pooled_rmse']:.6f}")
del tr_stats_f, va_stats_f

def background_norm_test_five_year(rec):
    raw = np.load(rec['path']).astype(np.float64)
    return (raw - mu64[None]) / sd64[None]

def truth_dec_norm(rec, l):
    tr = truth_at_december_step(rec['kd'] + 1 + l)
    if tr is None:
        return None
    return (tr - mu64) / sd64
E_ridge_f = ridge_test_el(test_recs, background_norm_test_five_year, truth_dec_norm, W_ridge_aifs, 'full_year_2020 ridge_val_aifs test')
E_f = load_saved_el(f'{ARCO}/per_slot_totals_full_year_2020.npz', test_tags)
E_f['ridge_val_aifs'] = E_ridge_f
models_f = ['ridge_val_aifs', 'deltacast_aifs_cascade', 'deltacast_aifs_stage1', 'aifs_backbone', 'pangu', 'linear_aifs']
pairs_f = [('deltacast_aifs_cascade', 'ridge_val_aifs'), ('ridge_val_aifs', 'aifs_backbone'), ('deltacast_aifs_cascade', 'aifs_backbone'), ('ridge_val_aifs', 'linear_aifs')]
res_f = {'split': {'train': 233, 'val': 83, 'test': 60, 'test57': 57, 'train_range': [train_full[0]['ds'], train_full[-1]['ds']], 'val_range': [val_full[0]['ds'], val_full[-1]['ds']]}, 'ridge_val_aifs_selection': info_f, 'test60': protocol_block(E_f, list(range(60)), models_f, 'pangu', 'aifs_backbone', pairs_f, test_tags, 'full_year_2020 test60', pooled_mode='sum_l'), 'test57': protocol_block(E_f, idx57, models_f, 'pangu', 'aifs_backbone', pairs_f, test_tags, 'full_year_2020 test57', pooled_mode='sum_l'), 'trim': trim_info(test_tags, val_full[-1]['ds'] + f"{val_full[-1]['hh']:02d}")}
log('[full_year_2020] done')
log('=== SUITE 2: AIFS december_2020 (205/83/60) ===')
train_dec = [r for r in aifs_recs if r['ds'] <= '20201031']
val_dec = [r for r in aifs_recs if '20201101' <= r['ds'] <= '20201130']
log(f'[december_2020] train={len(train_dec)} val={len(val_dec)}')
assert len(train_dec) == 205 and len(val_dec) == 83, (len(train_dec), len(val_dec))
tr_stats_d = linear_ridge_stats(train_dec, truth5_loader, background_roll_loader, mu64, sd64, 'december_2020 autumn_train')
va_stats_d = linear_ridge_stats(val_dec, truth5_loader, background_roll_loader, mu64, sd64, 'december_2020 val83')
W_ridge_dec, info_d = ridge_search(tr_stats_d, va_stats_d, 'december_2020', pooled_mode='sum_l')
log(f"[december_2020] ridge_val_aifs_dec2020 best mult={info_d['best_mult']} lam={info_d['best_lam']:.9g} val_pooled_rmse={info_d['best_val_pooled_rmse']:.6f}")
del tr_stats_d, va_stats_d
E_ridge_d = ridge_test_el(test_recs, background_norm_test_five_year, truth_dec_norm, W_ridge_dec, 'december_2020 ridge_val_aifs_dec2020 test')
E_d = load_saved_el(f'{AIFS_ADAPTATION}/december_2020/per_slot_totals.npz', test_tags)
E_d['ridge_val_aifs_dec2020'] = E_ridge_d
DD = np.zeros((60, RK), np.float64)
DT = np.zeros((60, RK), np.float64)
TT = np.zeros((60, RK), np.float64)
for i, rec in enumerate(test_recs):
    a = (np.load(rec['path']).astype(np.float64) - mu64[None]) / sd64[None]
    background_file_path = f"{DEC}/pangu_background/background_roll_{rec['ds']}_{rec['hh']:02d}.npy"
    p = (np.load(background_file_path).astype(np.float64) - mu64[None]) / sd64[None]
    for l in range(RK):
        tr = truth_at_december_step(rec['kd'] + 1 + l)
        t = (tr - mu64) / sd64
        D = p[l] - a[l]
        S = t - a[l]
        DD[i, l] = float(np.sum(D * D))
        DT[i, l] = float(np.sum(D * S))
        TT[i, l] = float(np.sum(S * S))
NORM6 = 6.0 * NP
E_raw50 = (0.25 * DD - DT + TT) / NORM6
e_p_check = (DD - 2.0 * DT + TT) / NORM6
e_a_check = TT / NORM6
diff_p = float(np.max(np.abs(e_p_check - E_d['pangu'])))
diff_a = float(np.max(np.abs(e_a_check - E_d['aifs_backbone'])))
log(f'[december_2020] raw field reproduction max|e_pangu diff|={diff_p:.3e} max|e_aifs diff|={diff_a:.3e}')
assert diff_p < 1e-05 and diff_a < 1e-05, (diff_p, diff_a)
w_global = float(np.clip(DT.sum() / DD.sum(), 0.0, 1.0))
w_leads = np.clip(DT.sum(axis=0) / DD.sum(axis=0), 0.0, 1.0)
E_oracle_global = (w_global * w_global * DD - 2.0 * w_global * DT + TT) / NORM6
E_oracle_leads = (w_leads[None, :] ** 2 * DD - 2.0 * w_leads[None, :] * DT + TT) / NORM6
E_oracle_slot = np.minimum(e_p_check, e_a_check)
E_d['raw_avg_pangu_aifs'] = E_raw50
E_d['oracle_avg_weights'] = E_oracle_global
E_d['oracle_avg_per_lead'] = E_oracle_leads
E_d['oracle_avg_per_slot'] = E_oracle_slot
log(f'[december_2020] oracle raw global weight w(pangu)={w_global:.4f}; per-lead weights={np.round(w_leads, 3).tolist()}')
models_d = ['raw_avg_pangu_aifs', 'oracle_avg_weights', 'oracle_avg_per_lead', 'oracle_avg_per_slot', 'ridge_val_aifs_dec2020', 'deltacast_aifs_stage1', 'avg_pangu_aifs', 'avg_pangu_aifs_stage1', 'deltacast_aifs_cascade', 'pangu', 'aifs_backbone']
pairs_d = [('ridge_val_aifs_dec2020', 'deltacast_aifs_stage1'), ('ridge_val_aifs_dec2020', 'avg_pangu_aifs'), ('ridge_val_aifs_dec2020', 'avg_pangu_aifs_stage1'), ('ridge_val_aifs_dec2020', 'raw_avg_pangu_aifs'), ('ridge_val_aifs_dec2020', 'oracle_avg_weights'), ('ridge_val_aifs_dec2020', 'deltacast_aifs_cascade'), ('avg_pangu_aifs', 'raw_avg_pangu_aifs'), ('avg_pangu_aifs_stage1', 'deltacast_aifs_stage1')]
res_d = {'split': {'train': 205, 'val': 83, 'test': 60, 'test57': 57, 'train_range': [train_dec[0]['ds'], train_dec[-1]['ds']], 'val_range': [val_dec[0]['ds'], val_dec[-1]['ds']]}, 'ridge_val_aifs_dec2020_selection': info_d, 'oracle_raw': {'global_weight_on_pangu': w_global, 'per_lead_weights_on_pangu': [float(x) for x in w_leads], 'note': 'raw_avg_pangu_aifs = 0.5*pangu_background + 0.5*aifs_backbone normalized fields; oracle_avg_weights = oracle global least-squares blend weight on test truth; oracle_avg_per_lead / oracle_avg_per_slot are stronger oracle diagnostics'}, 'test60': protocol_block(E_d, list(range(60)), models_d, 'pangu', 'aifs_backbone', pairs_d, test_tags, 'december_2020 test60', pooled_mode='sum_l'), 'test57': protocol_block(E_d, idx57, models_d, 'pangu', 'aifs_backbone', pairs_d, test_tags, 'december_2020 test57', pooled_mode='sum_l'), 'trim': trim_info(test_tags, val_dec[-1]['ds'] + f"{val_dec[-1]['hh']:02d}")}
log('[december_2020] done')
log('=== SUITE 3: Rockies full-year (186/82/60) ===')
import torch
import torch.nn as nn
torch.set_num_threads(8)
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
    out = []
    for s in tags:
        k = r_k_of(s)
        out.append({'tag': s, 'k': int(k)})
    return out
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
tr_stats_r = linear_ridge_stats(train_r, r_truth_loader, rockies_background_loader, mu_r, sd_r, 'rockies train186')
va_stats_r = linear_ridge_stats(val_r, r_truth_loader, rockies_background_loader, mu_r, sd_r, 'rockies val82')
W_ridge_r, info_r = ridge_search(tr_stats_r, va_stats_r, 'rockies')
log(f"[rockies] ridge_val_rockies best mult={info_r['best_mult']} lam={info_r['best_lam']:.9g} val_pooled_rmse={info_r['best_val_pooled_rmse']:.6f}")
del tr_stats_r, va_stats_r

class Head(nn.Module):

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))

    def forward(self, x):
        return self.net(x)
heads, hmeta = ({}, {})
for seed in SEEDS:
    p = f'{ROCKIES_ROOT}/ckpt/head_seed{seed}/checkpoint_best.pt'
    if not os.path.exists(p):
        p = f'{ROCKIES_ROOT}/ckpt/head_seed{seed}/checkpoint.pt'
    ck = torch.load(p, map_location='cpu', weights_only=False)
    h = Head(47)
    h.load_state_dict(ck['head'])
    h.eval()
    heads[seed] = h
    hmeta[seed] = {'profiles_mean': np.asarray(ck['profiles_mean'], np.float32), 'profiles_std': np.asarray(ck['profiles_std'], np.float32), 'land_mean': np.asarray(ck['land_mean'], np.float32), 'land_std': np.asarray(ck['land_std'], np.float32)}
zlin_r = np.load(f'{ROCKIES_ROOT}/eval/linear_weights.npz', allow_pickle=True)
W7_r = zlin_r['W7'].astype(np.float64)
W13_r = zlin_r['W13'].astype(np.float64)
W13_r_flat = W13_r.reshape(RK, NP, 13, 6)
models_r = ['pangu_backbone', 'stage1_only'] + [f'cascade_seed{s}' for s in SEEDS] + ['cascade_seedmean', 'cascade_ens_field', 'linear_b', 'linear_b_drift', 'blend_linear_cascade_ens', 'ridge_val_rockies']
E_r = {m: np.zeros((60, RK), np.float64) for m in models_r}
nlead_r = np.zeros((60, RK), bool)
t0 = time.time()
for i, rec in enumerate(test_r):
    k = rec['k']
    s = rec['tag']
    raw = np.load(rockies_background_path(rec)).astype(np.float64)
    background_norm = (raw - mu_r[None]) / sd_r[None]
    b0 = background_norm[0]
    z = np.load(f'{ROCKIES_ROOT}/stage1_pool/slot_{k}.npz')
    d1n = z['d1'].astype(np.float32)
    background_forecast_norm = z['bg6'].astype(np.float32)
    profiles_raw = np.load(f'{ROCKIES_ROOT}/data/profiles/profile_{s}.npy').astype(np.float32).reshape(26, H, W)
    b_land = np.load(f'{ROCKIES_ROOT}/data/land/land_{s}.npy').astype(np.float32)
    valid_m = np.isfinite(b_land).all(axis=0).astype(np.float32)
    tn_all = np.stack([(np.asarray(truth_r[k + 1 + l], np.float64) - mu_r) / sd_r for l in range(RK)])
    feats = {}
    for seed in SEEDS:
        mh = hmeta[seed]
        profiles = (profiles_raw - mh['profiles_mean'].reshape(26, 1, 1)) / mh['profiles_std'].reshape(26, 1, 1)
        bn = np.nan_to_num((np.nan_to_num(b_land) - mh['land_mean'].reshape(8, 1, 1)) / mh['land_std'].reshape(8, 1, 1), nan=0.0).astype(np.float32)
        feats[seed] = torch.from_numpy(np.concatenate([profiles, bn, valid_m[None]], axis=0)).float()
    ridge_pred = lin_pred(background_norm, W_ridge_r)
    for l in range(RK):
        trn = tn_all[l]
        if not (np.isfinite(trn).all() and valid_r[k + 1 + l]):
            continue
        nlead_r[i, l] = True
        preds = {}
        preds['pangu_backbone'] = background_norm[l]
        features_7 = np.concatenate([background_norm[l], np.ones((1, H, W))], axis=0)
        features_13 = np.concatenate([background_norm[l], background_norm[l] - b0, np.ones((1, H, W))], axis=0)
        preds['linear_b'] = background_norm[l] + np.einsum('fhw,hwfc->chw', features_7, W7_r[l], optimize=True)
        linear_b_prediction = background_norm[l] + np.einsum('fhw,hwfc->chw', features_13, W13_r_flat[l].reshape(H, W, 13, 6), optimize=True)
        preds['linear_b_drift'] = linear_b_prediction
        stage1_value = background_forecast_norm[l].astype(np.float64) + d1n[l].astype(np.float64)
        preds['stage1_only'] = stage1_value
        seed_preds = []
        for seed in SEEDS:
            x = torch.cat([torch.from_numpy(d1n[l])[None], torch.from_numpy(background_forecast_norm[l])[None], feats[seed][None]], dim=1).float()
            with torch.no_grad():
                d2 = heads[seed](x)[0].numpy()
            pr = stage1_value + d2.astype(np.float64)
            preds[f'cascade_seed{seed}'] = pr
            seed_preds.append(pr)
        ens = np.mean(seed_preds, axis=0)
        preds['cascade_ens_field'] = ens
        preds['blend_linear_cascade_ens'] = 0.5 * linear_b_prediction + 0.5 * ens
        preds['ridge_val_rockies'] = ridge_pred[l]
        for m in models_r:
            if m == 'cascade_seedmean':
                continue
            E_r[m][i, l] = float(np.mean((preds[m] - trn) ** 2))
        E_r['cascade_seedmean'][i, l] = float(np.mean([np.mean((p - trn) ** 2) for p in seed_preds]))
    if (i + 1) % 10 == 0:
        log(f'  [rockies] rollout {i + 1}/60 ({time.time() - t0:.0f}s)')
assert nlead_r.all(), 'Rockies test has invalid leads'
assert np.isfinite(np.stack([E_r[m] for m in models_r])).all()
pairs_r = [('ridge_val_rockies', 'linear_b_drift'), ('ridge_val_rockies', 'cascade_ens_field'), ('ridge_val_rockies', 'stage1_only'), ('ridge_val_rockies', 'pangu_backbone'), ('cascade_ens_field', 'pangu_backbone'), ('stage1_only', 'pangu_backbone'), ('cascade_ens_field', 'linear_b_drift'), ('blend_linear_cascade_ens', 'ridge_val_rockies')]
idx57_r = list(range(3, 60))
res_r = {'split': {'train': 186, 'val': 82, 'test': 60, 'test57': 57}, 'ridge_val_rockies_selection': info_r, 'test60': protocol_block(E_r, list(range(60)), models_r, 'pangu_backbone', None, pairs_r, test_tags_r, 'rockies test60'), 'test57': protocol_block(E_r, idx57_r, models_r, 'pangu_backbone', None, pairs_r, test_tags_r, 'rockies test57'), 'trim': trim_info(test_tags_r, splits_r['val'][-1])}
log('[rockies] done')
res = {'task': 'ridge_boundary_trim', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start, 1), 'protocol': {'device': 'cpu', 'reads': 'existing checkpoints/rollouts/truth/per_slot_totals only; no GPU, no training', 'ridge_family': 'f13 = [b_norm(6), b_norm - b0_norm(6), 1]; target truth_norm - b_norm; closed-form per-gridpoint ridge; lambda = mult * 1e-3*mean(trace(XtX))/13', 'mult_grid': MULTS, 'lambda_selection': 'ONLY val split RMSE (full_year_2020 val83 / december_2020 val83 / rockies val82); test 60/57 never used', 'metric': "pooled RMSE in each suite's normalized domain: full_year_2020/december_2020 use sqrt(sum_l mean_slots e_l) exactly like eval_aifs_multimodel.py / eval_aifs_december.py; rockies uses sqrt(mean_l mean_slots e_l) exactly like eval_rockies.py", 'redP': '(1 - model / pangu) * 100; redA: (1 - model / aifs_backbone) * 100 (AIFS suites only)', 'bootstrap': f'B={B} rng={SEED}; paired slot, 3-day and 7-day moving-block (windows [day, day+W) starting every calendar day; draw windows with replacement until >=n slots, trim to n)', 'test57': 'drop first 3 Dec-2020 test slots 2020120106/2020120112/2020120118 (all within 72h of val last 2020-11-30 18:00); next slot 2020120518 is >72h', 'raw_50_50': '0.5*pangu_background + 0.5*aifs_backbone in normalized space (december_2020 report)', 'oracle_raw': 'oracle global least-squares blend weight between pangu_background and aifs_backbone on test truth; clearly an oracle diagnostic (uses test truth)'}, 'full_year_2020': res_f, 'december_2020': res_d, 'rockies': res_r}
res['selfcheck'] = {'full_year_2020_train_val_test': [len(train_full), len(val_full), len(test_recs)], 'december_2020_train_val_test': [len(train_dec), len(val_dec), len(test_recs)], 'rockies_train_val_test': [len(train_r), len(val_r), len(test_r)], 'test57_slots_each_suite': 57, 'ridge_val_selected_on_val_only': True, 'december_2020_raw_field_reproduction_max_abs_diff': {'pangu': diff_p, 'aifs_backbone': diff_a}, 'all_models_finite': True, 'note': 'block bootstrap point-vs-boot mean/median deviations are reported per model/subset; small n=60 test57 block7d can show ~0.4-0.8pp edge-window centering bias while CIs remain anchored near the point estimates'}
json.dump(res, open(A.out_json, 'w'), indent=1, ensure_ascii=False)
log(f'wrote {A.out_json}')
lines = []

def add(x):
    lines.append(x)

def ci(v, nd=3, signed=True):
    if v is None:
        return 'NA'
    fmt = f'{{:+.{nd}f}}' if signed else f'{{:.{nd}f}}'
    return '[' + ','.join((fmt.format(float(x)) for x in v)) + ']'
suite_specs = [('full_year_2020', 'AIFS full_year_2020 (233/83/60)', res_f, models_f, 'aifs_backbone', pairs_f, test_tags), ('december_2020', 'AIFS december_2020 (205/83/60)', res_d, models_d, 'aifs_backbone', pairs_d, test_tags), ('rockies', 'Rockies full-year (186/82/60)', res_r, models_r, None, pairs_r, test_tags_r)]
for _key, _title, T, _models, _aifs, _pairs, _tags in suite_specs:
    add('=' * 118)
    add(_title)
    add('=' * 118)
    add(f"split: train={T['split']['train']} val={T['split']['val']} test={T['split']['test']} test57={T['split']['test57']}")
    sel_key = [k for k in T if k.endswith('_selection')][0]
    sel = T[sel_key]
    add(f"ridge selection (val only): lam_base={sel['lam_base']:.9g} best_mult={sel['best_mult']} best_lam={sel['best_lam']:.9g} val_pooled_rmse={sel['best_val_pooled_rmse']:.6f}")
    add('  val grid: ' + '  '.join((f"m{g['mult']}={g['val_pooled_rmse']:.6f}" for g in sel['grid'])))
    add(f"  train_valid_per_lead={sel['train_valid_per_lead']}")
    add(f"  val_valid_per_lead={sel['val_valid_per_lead']}")
    tr = T['trim']
    add(f"trim: val_last={tr['val_last_dt']} +72h={tr['plus72h_boundary']} n_dropped_within_72h={tr['n_dropped_within_72h']} first_kept={tr['first_kept_tag']}")
    add('  dropped slots: ' + ', '.join((f"{d['tag']}({d['gap_hours']:.0f}h)" for d in tr['dropped'])))
    if 'oracle_raw' in T:
        add(f"  raw baselines: global oracle weight on pangu={T['oracle_raw']['global_weight_on_pangu']:.4f}; per-lead={[round(x, 3) for x in T['oracle_raw']['per_lead_weights_on_pangu']]}")
    for sub in ('test60', 'test57'):
        S = T[sub]
        add('')
        add(f'-- {sub} point estimates --')
        add(f"  {'model':26s} {'pooled_RMSE':>12s} {'redP%':>9s} {'redA%':>9s}")
        for m in _models:
            mm = S['block7d']['models'][m]
            ra = f"{mm.get('point_redA_pct', float('nan')):+8.3f}" if _aifs is not None else f"{'NA':>8s}"
            add(f"  {m:26s} {mm['point_pooled_rmse']:12.6f} {mm['point_redP_pct']:+8.3f} {ra}")
        for proto in ('slot', 'block3d', 'block7d'):
            add(f'  [{sub} {proto}] model  pooled_CI95 | redP_CI95 | redA_CI95')
            for m in _models:
                mm = S[proto]['models'][m]
                ra = ci(mm.get('redA_pct_ci95')) if _aifs is not None else 'NA'
                dev = max(mm['boot_redP_mean_dev_pp'], mm['boot_redP_median_dev_pp'])
                add(f"    {m:26s} {ci(mm['pooled_rmse_ci95'], 6)} | {ci(mm['redP_pct_ci95'])} | {ra}  redP_dev(mean/med)={dev:.3f}pp")
            add(f'  [{sub} {proto}] paired comparisons (positive = first model better):')
            for pk in _pairs:
                pp = S[proto]['paired'][f'{pk[0]}__vs__{pk[1]}']
                add(f"    {pk[0]} vs {pk[1]}: d_rmse={pp['delta_rmse_point']:+.6f} CI{ci(pp['delta_rmse_ci95'], 6)} | d_redP={pp['delta_redP_pp_point']:+.3f}pp CI{ci(pp['delta_redP_pp_ci95'])} | sig={pp['a_better_significant']}")
        add('')
add(f"elapsed_sec={res['elapsed_sec']}")
open(A.out_txt, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
log(f'wrote {A.out_txt}')
log(f"RIDGE-BOUNDARY-TRIM-DONE elapsed={res['elapsed_sec']}s")
