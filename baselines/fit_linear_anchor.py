"""Fit the per-gridpoint Linear baseline (closed-form 13-feature map) and evaluate it on the chronological test set.
Inputs: five-year archive, split lists, and existing baseline summaries.
Outputs: linear_anchor.npz weight file and JSON summary; supplies the linear_anchor rows for Table 1."""
import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
FINAL = '/data/deltacast/era5_archive'
TAG = '_five_year'
BACKGROUND_DIR = '/data/deltacast/pangu_background'
SCRIPT_ROOT = '/root/deltacast'
OUTD = '/data/deltacast/linear'
LINEAR_REF_JSON = '/data/deltacast/baseline/linear_bias_reference.json'
RK = 12
NP = 121 * 121
F = 13
meta = json.load(open(f'{FINAL}/meta{TAG}.json'))
norm = json.load(open(f'{FINAL}/norm{TAG}.json'))
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
CH = np.load(f'{FINAL}/all_data{TAG}.npy', mmap_mode='r')
mu64 = np.asarray(norm['mu'], np.float64).reshape(6, 1, 1)
sd64 = np.asarray(norm['sd'], np.float64).reshape(6, 1, 1)

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

def load_slots(path):
    return [int(x) for x in json.load(open(path))]

def background_path(k):
    d, p = divmod(int(k), 4)
    return f'{BACKGROUND_DIR}/background_roll_{days[d]}_{int(hours[p]):02d}.npy'

def load_background(k):
    return np.load(background_path(k)).astype(np.float64)

def truth_at(k, l):
    kl = int(k) + 1 + l
    if kl >= T:
        return None
    d, p = divmod(kl, 4)
    d = min(d, N - 1)
    if mask[d] != '1':
        return None
    a = np.asarray(CH[d, :, p], np.float64)
    if not np.isfinite(a).all():
        return None
    return a

def fit_shard(slots):
    XtX = np.zeros((RK, NP, F, F), np.float64)
    Xty = np.zeros((RK, NP, F, 6), np.float64)
    ntr = np.zeros(RK, np.int64)
    missing_background = 0
    ones = np.ones((1, NP), np.float64)
    for si, k in enumerate(slots):
        bp = background_path(k)
        if not os.path.exists(bp):
            missing_background += 1
            continue
        background = load_background(k)
        background_norm = (background - mu64[None]) / sd64[None]
        b0 = background_norm[0]
        for l in range(RK):
            tr = truth_at(k, l)
            if tr is None:
                continue
            trn = (tr - mu64) / sd64
            b = background_norm[l]
            fb = b.reshape(6, NP)
            features_13 = np.concatenate([fb, (b - b0).reshape(6, NP), ones], axis=0)
            dn = (trn - b).reshape(6, NP)
            XtX[l] += np.einsum('fn,gn->nfg', features_13, features_13, optimize=True)
            Xty[l] += np.einsum('fn,cn->nfc', features_13, dn, optimize=True)
            ntr[l] += 1
        if (si + 1) % 100 == 0:
            log(f'  worker {os.getpid()}: {si + 1}/{len(slots)}')
    return (XtX, Xty, ntr, missing_background)

def solve_ridge(XtX, Xty, Fdim=F):
    lam = 0.001 * np.trace(XtX, axis1=-2, axis2=-1).mean() / Fdim
    A = XtX + lam * np.eye(Fdim)[None, None]
    W = np.linalg.solve(A, Xty)
    return (W.reshape(RK, 121, 121, Fdim, 6), float(lam))

def fit_anchor(train_slots, workers):
    t0 = time.time()
    if workers <= 1:
        XtX, Xty, ntr, missing_background = fit_shard(train_slots)
    else:
        chunks = [train_slots[i::workers] for i in range(workers)]
        log(f'fit: workers={workers} chunks={[len(c) for c in chunks]}')
        ctx = mp.get_context('fork')
        XtX = Xty = None
        ntr = np.zeros(RK, np.int64)
        missing_background = 0
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = [ex.submit(fit_shard, ch) for ch in chunks]
            done = 0
            for fut in as_completed(futs):
                XtX_p, Xty_p, ntr_p, mb_p = fut.result()
                if XtX is None:
                    XtX = XtX_p.copy()
                    Xty = Xty_p.copy()
                else:
                    XtX += XtX_p
                    Xty += Xty_p
                ntr += ntr_p
                missing_background += mb_p
                done += 1
                log(f'fit: shard {done}/{len(chunks)} done ({time.time() - t0:.0f}s)')
                del XtX_p, Xty_p
    log(f'fit: accumulation done ({time.time() - t0:.0f}s); ntr={ntr.tolist()} missing_bg={missing_background}')
    W, lam = solve_ridge(XtX, Xty, F)
    log(f'fit: solved lam13={lam:.12f} (total {time.time() - t0:.0f}s)')
    return (W, lam, ntr, int(missing_background), time.time() - t0)

def eval_anchor(slots, W64, tag):
    t0 = time.time()
    n = len(slots)
    e_pg = np.full((n, RK), np.nan, np.float64)
    e_an = np.full((n, RK), np.nan, np.float64)
    nvalid = 0
    for i, k in enumerate(slots):
        bp = background_path(k)
        if not os.path.exists(bp):
            continue
        background = load_background(k)
        background_norm = (background - mu64[None]) / sd64[None]
        b0 = background_norm[0]
        for l in range(RK):
            tr = truth_at(k, l)
            if tr is None:
                continue
            trn = (tr - mu64) / sd64
            b = background_norm[l]
            features_13 = np.concatenate([b, b - b0, np.ones((1, 121, 121), np.float64)], axis=0)
            pred13 = b + np.einsum('fhw,hwfc->chw', features_13, W64[l])
            e_pg[i, l] = float(((b - trn) ** 2).mean())
            e_an[i, l] = float(((pred13 - trn) ** 2).mean())
            nvalid += 1
        if (i + 1) % 100 == 0:
            el = time.time() - t0
            log(f'  [{tag}] eval {i + 1}/{n} ({el:.0f}s, eta {(n - i - 1) * el / (i + 1):.0f}s)')
    log(f'  [{tag}] eval done ({time.time() - t0:.0f}s); valid_pairs={nvalid}/{n * RK}')
    return (summarize_errors(e_pg, e_an, nvalid, n), e_pg, e_an)

def summarize_errors(e_pg, e_an, nvalid, n):
    valid = ~np.isnan(e_pg)
    cnt = valid.sum(0)
    p_lead = np.sqrt(np.nansum(e_pg, axis=0) / np.maximum(cnt, 1))
    a_lead = np.sqrt(np.nansum(e_an, axis=0) / np.maximum(cnt, 1))
    p_pool = float(np.sqrt((p_lead ** 2).sum()))
    a_pool = float(np.sqrt((a_lead ** 2).sum()))
    a_red = (1.0 - a_pool / p_pool) * 100.0
    a_lead_red = (1.0 - a_lead / np.maximum(p_lead, 1e-30)) * 100.0
    return {'n_slots': int(n), 'n_valid_pairs': int(nvalid), 'n_total_pairs': int(n * RK), 'valid_per_lead': [int(x) for x in cnt], 'pangu_pooled_rmse': round(p_pool, 6), 'pangu_pooled_rmse_precise': float(p_pool), 'pangu_per_lead_rmse': [round(float(x), 6) for x in p_lead], 'anchor_pooled_rmse': round(a_pool, 6), 'anchor_pooled_rmse_precise': float(a_pool), 'anchor_pooled_red_pct': round(float(a_red), 3), 'anchor_pooled_red_pct_precise': float(a_red), 'anchor_per_lead_rmse': [round(float(x), 6) for x in a_lead], 'anchor_per_lead_red_pct': [round(float(x), 3) for x in a_lead_red], 'all12_leads_positive': bool(np.all(a_lead_red > 0))}

def main():
    ap = argparse.ArgumentParser(description='Fit the per-gridpoint Linear baseline (closed-form 13-feature map) and evaluate it on the chronological test set.')
    ap.add_argument('--train-slots-file', default=f'{SCRIPT_ROOT}/slots_train.json', help='training slot list JSON file')
    ap.add_argument('--val-slots-file', default=f'{SCRIPT_ROOT}/slots_val.json', help='validation slot list JSON file')
    ap.add_argument('--test-slots-file', default=f'{SCRIPT_ROOT}/slots_test.json', help='test slot list JSON file')
    ap.add_argument('--out', default=f'{OUTD}/linear_anchor.npz', help='output file path')
    ap.add_argument('--selfcheck-json', default=f'{OUTD}/anchor_selfcheck.json', help='self-check JSON file')
    ap.add_argument('--workers', type=int, default=8, help='worker process count')
    ap.add_argument('--skip-eval', action='store_true', help='fit only, skip evaluation')
    A = ap.parse_args()
    os.makedirs(os.path.dirname(A.out), exist_ok=True)
    train_slots = load_slots(A.train_slots_file)
    val_slots = load_slots(A.val_slots_file)
    test_slots = load_slots(A.test_slots_file)
    assert len(train_slots) > 0 and len(set(train_slots)) == len(train_slots)
    assert len(val_slots) > 0 and len(set(val_slots)) == len(val_slots)
    assert len(set(train_slots) & set(val_slots)) == 0, 'train/val overlap'
    assert len(set(train_slots) & set(test_slots)) == 0, 'train/test overlap'
    assert len(set(val_slots) & set(test_slots)) == 0, 'val/test overlap'
    log(f'anchor fit split: train={len(train_slots)} ({A.train_slots_file}) | val={len(val_slots)} ({A.val_slots_file}) | test={len(test_slots)} ({A.test_slots_file}) | overlaps=0')
    log('anchor fitting uses ONLY the train list above (val/test never used for fitting)')
    W64, lam, ntr, missing_background, fit_secs = fit_anchor(train_slots, A.workers)
    W32 = W64.astype(np.float32)
    assert W32.shape == (RK, 121, 121, F, 6), W32.shape
    assert np.isfinite(W32).all()
    np.savez(A.out, W=W32, lam=np.float64(lam), train_slots_file=np.array(A.train_slots_file), n_train_slots=np.int64(len(train_slots)), n_train_valid_per_lead=ntr.astype(np.int64), missing_background=np.int64(missing_background), ridge_rule=np.array('lambda = 1e-3 * mean(trace(XtX)) / 13'), features=np.array('f13=[b_norm(6), b_norm-b0_norm(6), 1]'), target=np.array('truth_norm - b_norm'), W_dtype=np.array('float32'), created=np.array(time.strftime('%Y-%m-%d %H:%M:%S')), source_fit_rule=np.array('linear 13-feature anchor fit (13-feature ridge)'))
    log(f'wrote anchor -> {A.out} (W {W32.shape} float32, lam={lam:.12f}, fit {fit_secs:.0f}s)')
    if A.skip_eval:
        log('skip-eval set: no selfcheck written; do not start training until selfcheck passes')
        return
    W_use = W32.astype(np.float64)
    val_stats, _, _ = eval_anchor(val_slots, W_use, 'val')
    test_stats, _, _ = eval_anchor(test_slots, W_use, 'test')
    lin_ref = json.load(open(LINEAR_REF_JSON))
    linear_reference_test = lin_ref['subsets']['519']['models']
    ref_pg = linear_reference_test['pangu']
    ref_lin = linear_reference_test['linear_b_drift']
    ours_p_pool = test_stats['pangu_pooled_rmse_precise']
    ours_p_lead = np.array(test_stats['pangu_per_lead_rmse'], np.float64)
    ref_p_pool = float(ref_pg['pooled_rmse'])
    ref_p_lead = np.array(ref_pg['per_lead_rmse'], np.float64)
    pool_diff = abs(ours_p_pool - ref_p_pool)
    lead_max_diff = float(np.max(np.abs(ours_p_lead - ref_p_lead)))
    pass_pangu = bool(pool_diff <= 1e-06 and lead_max_diff <= 1e-06)
    sc = {'pangu_test': {'ours_pooled_rmse': round(ours_p_pool, 6), 'ours_pooled_rmse_precise': ours_p_pool, 'ref_pooled_rmse': ref_p_pool, 'abs_diff_pooled': float(pool_diff), 'ours_per_lead_rmse': test_stats['pangu_per_lead_rmse'], 'ref_per_lead_rmse': ref_pg['per_lead_rmse'], 'per_lead_max_abs_diff': lead_max_diff, 'tolerance': 1e-06, 'pass': bool(pass_pangu)}, 'anchor_only_vs_linear_b_drift_reference': {'note': 'REFERENCE ONLY (not a pass condition): reference linear_b_drift 0.757524 / 5.954% was fitted on the random linear_pangu-slot split; this anchor is fitted on the chronological 1024-slot train split.', 'ours_anchor_test_pooled_rmse': test_stats['anchor_pooled_rmse'], 'ref_linear_b_drift_pooled_rmse': ref_lin['pooled_rmse'], 'delta_rmse': round(float(test_stats['anchor_pooled_rmse_precise'] - ref_lin['pooled_rmse']), 6), 'ours_anchor_test_pooled_red_pct': test_stats['anchor_pooled_red_pct'], 'ref_linear_b_drift_pooled_red_pct': ref_lin['pooled_red_pct'], 'delta_red_pp': round(float(test_stats['anchor_pooled_red_pct_precise'] - ref_lin['pooled_red_pct']), 3)}, 'anchor_only_val': {'pooled_rmse': val_stats['anchor_pooled_rmse'], 'pooled_red_pct': val_stats['anchor_pooled_red_pct'], 'pangu_pooled_rmse': val_stats['pangu_pooled_rmse']}, 'anchor_only_test': {'pooled_rmse': test_stats['anchor_pooled_rmse'], 'pooled_red_pct': test_stats['anchor_pooled_red_pct'], 'pangu_pooled_rmse': test_stats['pangu_pooled_rmse']}}
    res = {'task': 'fit_linear_anchor_chronological', 'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'splits': {'train_slots_file': A.train_slots_file, 'n_train_slots': int(len(train_slots)), 'val_slots_file': A.val_slots_file, 'n_val_slots': int(len(val_slots)), 'test_slots_file': A.test_slots_file, 'n_test_slots': int(len(test_slots)), 'overlap_train_val': 0, 'overlap_train_test': 0, 'overlap_val_test': 0, 'note': 'strict chronological 3-way split; anchor fitted on train only; val/test excluded from fitting'}, 'anchor': {'file': A.out, 'W_shape': list(W32.shape), 'W_dtype': 'float32', 'lam': float(lam), 'ridge_rule': 'lambda = 1e-3 * mean(trace(XtX)) / 13 (linear 13-feature)', 'features': 'f13=[b_norm(6), b_norm-b0_norm(6), 1]', 'target': 'truth_norm - b_norm', 'prediction': 'L = b_norm + f13 @ W[l]', 'n_train_slots': int(len(train_slots)), 'n_train_valid_per_lead': [int(x) for x in ntr], 'missing_bg': int(missing_background), 'fit_seconds': round(float(fit_secs), 1)}, 'baselines': {'val': val_stats, 'test': test_stats}, 'selfcheck_vs_linear_ref': sc, 'pass_pangu_reproduction': bool(pass_pangu)}
    os.makedirs(os.path.dirname(A.selfcheck_json), exist_ok=True)
    with open(A.selfcheck_json, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    log(f'wrote selfcheck -> {A.selfcheck_json}')
    log(f'SELFCHECK Pangu 519: ours={ours_p_pool:.9f} ref={ref_p_pool:.6f} abs_diff={pool_diff:.3e} per_lead_max_abs_diff={lead_max_diff:.3e} pass={pass_pangu}')
    log(f"BASELINE anchor-only val: pooled={val_stats['anchor_pooled_rmse']:.6f} red={val_stats['anchor_pooled_red_pct']:+.3f}% (pangu={val_stats['pangu_pooled_rmse']:.6f})")
    log(f"BASELINE anchor-only test: pooled={test_stats['anchor_pooled_rmse']:.6f} red={test_stats['anchor_pooled_red_pct']:+.3f}% (pangu={test_stats['pangu_pooled_rmse']:.6f})")
    log(f"REFERENCE only: reference linear_b_drift (random split) = {ref_lin['pooled_rmse']:.6f} / {ref_lin['pooled_red_pct']:+.3f}%")
    if not pass_pangu:
        raise SystemExit('FATAL: Pangu 519 self-check failed (must reproduce reference 0.805483 +/-1e-6 and per-lead); stopping.')
    log('ANCHOR-SELFCHECK-PASS')
if __name__ == '__main__':
    main()
