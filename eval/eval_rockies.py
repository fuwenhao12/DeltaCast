"""Evaluate the two-stage models on the 2020 Rocky Mountains dataset.
Inputs: Rocky Mountains splits, Stage-1 pools, checkpoints, and background forecasts.
Outputs: JSON metrics and tables; produces the Rocky Mountains results in Table 2."""
import argparse
import datetime as dt
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
ROCKIES_ROOT = '/data/deltacast/rockies_2020'
DATA = f'{ROCKIES_ROOT}/data'
BACKGROUND_DIR = f'{ROCKIES_ROOT}/pangu_background'
STAGE1_POOL_DIR = f'{ROCKIES_ROOT}/stage1_pool'
OUT = f'{ROCKIES_ROOT}/eval'
START = dt.datetime(2020, 1, 1, 18, 0)
RK = 12
NP = 121 * 121

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def k_of(s):
    t = dt.datetime.strptime(s, '%Y%m%d%H')
    return int((t - START).total_seconds() // 21600)

def tag_of(k):
    return (START + dt.timedelta(hours=6 * int(k))).strftime('%Y%m%d%H')

def background_path(k):
    t = START + dt.timedelta(hours=6 * int(k))
    return f'{BACKGROUND_DIR}/background_roll_{t:%Y%m%d}_{t:%H}.npy'

class Head(nn.Module):

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))

    def forward(self, x):
        return self.net(x)

def fit_linear(train_slots, truth, mu, sd):
    XtX7 = np.zeros((RK, NP, 7, 7), np.float64)
    Xty7 = np.zeros((RK, NP, 7, 6), np.float64)
    XtX13 = np.zeros((RK, NP, 13, 13), np.float64)
    Xty13 = np.zeros((RK, NP, 13, 6), np.float64)
    ntr = np.zeros(RK, np.int64)
    ones = np.ones((1, NP), np.float64)
    t0 = time.time()
    for si, k in enumerate(train_slots):
        background = np.load(background_path(k)).astype(np.float64)
        background_norm = (background - mu[None]) / sd[None]
        b0 = background_norm[0]
        for l in range(RK):
            tr = truth[k + 1 + l].astype(np.float64)
            if not np.isfinite(tr).all():
                continue
            trn = (tr - mu) / sd
            b = background_norm[l]
            fb = b.reshape(6, NP)
            dn = (trn - b).reshape(6, NP)
            features_7 = np.concatenate([fb, ones], axis=0)
            features_13 = np.concatenate([fb, (b - b0).reshape(6, NP), ones], axis=0)
            XtX7[l] += np.einsum('fn,gn->nfg', features_7, features_7, optimize=True)
            Xty7[l] += np.einsum('fn,cn->nfc', features_7, dn, optimize=True)
            XtX13[l] += np.einsum('fn,gn->nfg', features_13, features_13, optimize=True)
            Xty13[l] += np.einsum('fn,cn->nfc', features_13, dn, optimize=True)
            ntr[l] += 1
        if (si + 1) % 30 == 0:
            log(f'  linear fit {si + 1}/{len(train_slots)} ({time.time() - t0:.1f}s)')
    W7 = np.empty((RK, 121, 121, 7, 6), np.float32)
    W13 = np.empty((RK, 121, 121, 13, 6), np.float32)
    for l in range(RK):
        lam7 = 0.001 * np.trace(XtX7[l], axis1=-2, axis2=-1).mean() / 7
        A7 = XtX7[l] + lam7 * np.eye(7)[None]
        W7[l] = np.linalg.solve(A7, Xty7[l]).reshape(121, 121, 7, 6).astype(np.float32)
        lam13 = 0.001 * np.trace(XtX13[l], axis1=-2, axis2=-1).mean() / 13
        A13 = XtX13[l] + lam13 * np.eye(13)[None]
        W13[l] = np.linalg.solve(A13, Xty13[l]).reshape(121, 121, 13, 6).astype(np.float32)
    log(f'  linear fit done ntr_per_lead={ntr.tolist()}')
    return (W7, W13, ntr, (float(lam7), float(lam13)))

def main():
    ap = argparse.ArgumentParser(description='Evaluate the two-stage models on the 2020 Rocky Mountains dataset.')
    ap.add_argument('--out', default=OUT, help='output file path')
    ap.add_argument('--seeds', nargs='+', type=int, default=[1701, 2701, 3701], help='seed ids matching pools, heads, checkpoints')
    ap.add_argument('--B', type=int, default=1000, help='bootstrap resamples')
    ap.add_argument('--rng', type=int, default=20261219, help='random seed')
    ap.add_argument('--threads', type=int, default=8, help='CPU thread count')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    B = args.B
    t_all = time.time()
    truth = np.load(f'{DATA}/truth.npy', mmap_mode='r')
    valid = np.load(f'{DATA}/truth_valid.npy')
    norm = json.load(open(f'{DATA}/norm.json'))
    splits = json.load(open(f'{DATA}/splits.json'))
    rep = json.load(open(f'{DATA}/data_report.json'))
    mu = np.asarray(norm['mu'], np.float64).reshape(6, 1, 1)
    sd = np.asarray(norm['sd'], np.float64).reshape(6, 1, 1)
    train_slots = [k_of(s) for s in splits['train']]
    val_slots = [k_of(s) for s in splits['val']]
    test_slots = [k_of(s) for s in splits['test']]
    log(f'n train={len(train_slots)} val={len(val_slots)} test={len(test_slots)}')
    W7, W13, ntr_lin, lams = fit_linear(train_slots, truth, mu, sd)
    np.savez_compressed(f'{args.out}/linear_weights.npz', W7=W7, W13=W13, lam=lams, ntr=ntr_lin)
    log(f'saved linear weights lam={lams}')
    heads = {}
    for seed in args.seeds:
        p = f'{ROCKIES_ROOT}/ckpt/head_seed{seed}/checkpoint_best.pt'
        if not os.path.exists(p):
            p = f'{ROCKIES_ROOT}/ckpt/head_seed{seed}/checkpoint.pt'
        ck = torch.load(p, map_location='cpu', weights_only=False)
        h = Head(47)
        h.load_state_dict(ck['head'])
        h.eval()
        heads[seed] = h
        heads['meta', seed] = {'profiles_mean': np.asarray(ck['profiles_mean'], np.float32), 'profiles_std': np.asarray(ck['profiles_std'], np.float32), 'land_mean': np.asarray(ck['land_mean'], np.float32), 'land_std': np.asarray(ck['land_std'], np.float32), 'best_val': float(ck.get('best_val', np.nan))}
        log(f"head seed {seed} loaded {p} best_val={ck.get('best_val')}")
    models = ['pangu_backbone', 'stage1_only'] + [f'cascade_seed{s}' for s in args.seeds] + ['cascade_seedmean', 'cascade_ens_field', 'linear_b', 'linear_b_drift', 'blend_linear_cascade_ens']
    e = {m: np.zeros((len(test_slots), RK), np.float64) for m in models}
    nlead = np.zeros((len(test_slots), RK), bool)
    slots_meta = []
    for i, k in enumerate(test_slots):
        s = tag_of(k)
        raw = np.load(background_path(k)).astype(np.float64)
        background_norm = (raw - mu) / sd
        b0 = background_norm[0]
        z = np.load(f'{STAGE1_POOL_DIR}/slot_{k}.npz')
        d1n = z['d1'].astype(np.float32)
        background_forecast_norm = z['bg6'].astype(np.float32)
        profiles_raw = np.load(f'{DATA}/profiles/profile_{s}.npy').astype(np.float32).reshape(26, 121, 121)
        b = np.load(f'{DATA}/land/land_{s}.npy').astype(np.float32)
        valid_m = np.isfinite(b).all(axis=0).astype(np.float32)
        tn_all = np.stack([(truth[k + 1 + l].astype(np.float64) - mu) / sd for l in range(RK)])
        feats = {}
        for seed in args.seeds:
            m = heads['meta', seed]
            profiles = (profiles_raw - m['profiles_mean'].reshape(26, 1, 1)) / m['profiles_std'].reshape(26, 1, 1)
            bn = np.nan_to_num((np.nan_to_num(b) - m['land_mean'].reshape(8, 1, 1)) / m['land_std'].reshape(8, 1, 1), nan=0.0).astype(np.float32)
            feats[seed] = torch.from_numpy(np.concatenate([profiles, bn, valid_m[None]], axis=0)).float()
        for l in range(RK):
            trn = tn_all[l]
            if not (np.isfinite(trn).all() and valid[k + 1 + l]):
                continue
            nlead[i, l] = True
            preds = {}
            preds['pangu_backbone'] = background_norm[l]
            features_7 = np.concatenate([background_norm[l], np.ones((1, 121, 121))], axis=0)
            features_13 = np.concatenate([background_norm[l], background_norm[l] - b0, np.ones((1, 121, 121))], axis=0).astype(np.float64)
            preds['linear_b'] = background_norm[l] + np.einsum('fhw,hwfc->chw', features_7, W7[l].astype(np.float64))
            linear_b_prediction = background_norm[l] + np.einsum('fhw,hwfc->chw', features_13, W13[l].astype(np.float64))
            preds['linear_b_drift'] = linear_b_prediction
            stage1_value = background_forecast_norm[l].astype(np.float64) + d1n[l].astype(np.float64)
            preds['stage1_only'] = stage1_value
            seed_preds = []
            for seed in args.seeds:
                x = torch.cat([torch.from_numpy(d1n[l])[None], torch.from_numpy(background_forecast_norm[l])[None], feats[seed][None]], dim=1).float()
                with torch.no_grad():
                    d2 = heads[seed](x)[0].numpy()
                pr = stage1_value + d2.astype(np.float64)
                preds[f'cascade_seed{seed}'] = pr
                seed_preds.append(pr)
            ens = np.mean(seed_preds, axis=0)
            preds['cascade_ens_field'] = ens
            preds['blend_linear_cascade_ens'] = 0.5 * linear_b_prediction + 0.5 * ens
            for m in models:
                if m == 'cascade_seedmean':
                    continue
                e[m][i, l] = float(np.mean((preds[m] - trn) ** 2))
            e['cascade_seedmean'][i, l] = float(np.mean([np.mean((p - trn) ** 2) for p in seed_preds]))
        slots_meta.append({'tag': s, 'k': k, 'date': s[:8]})
        if (i + 1) % 10 == 0:
            log(f'test eval {i + 1}/{len(test_slots)} ({time.time() - t_all:.0f}s)')
    valid_pairs = nlead.astype(np.float64)

    def stats(m, idx=None):
        if idx is None:
            idx = np.arange(len(test_slots))
        v = nlead[idx]
        nl = v.sum(axis=0).astype(np.float64)
        el = np.where(v, e[m][idx], 0.0).sum(axis=0) / np.maximum(nl, 1)
        rmse_l = np.sqrt(el)
        pooled = float(np.sqrt(el.mean()))
        return (pooled, rmse_l, nl)
    p_pool, p_lead, n_per = stats('pangu_backbone')
    out_models = {}
    out_red = {'pangu_backbone': 0.0}
    for m in models:
        pool, lead, _ = stats(m)
        red = (1 - pool / p_pool) * 100
        out_red[m] = float(red)
        red_l = (1 - lead / np.maximum(p_lead, 1e-30)) * 100
        out_models[m] = {'pooled_rmse': round(pool, 6), 'per_lead_rmse': [round(float(x), 6) for x in lead], 'pooled_red_pct': round(float(red), 3), 'per_lead_red_pct': [round(float(x), 3) for x in red_l], 'all12_leads_positive': bool(np.all(red_l > 0))}
    months = sorted(set((s['date'][:6] for s in slots_meta)))
    monthly = {}
    for mo in months:
        idx = np.array([i for i, s in enumerate(slots_meta) if s['date'][:6] == mo], np.int64)
        base, _, _ = stats('pangu_backbone', idx)
        row = {'n': int(len(idx))}
        for m in models:
            pool, _, _ = stats(m, idx)
            row[m] = {'pooled_rmse': round(pool, 6), 'red_pct': round(float((1 - pool / base) * 100), 3)}
        monthly[mo] = row
    per_slot = {}
    for m in models:
        el = np.where(nlead, e[m], 0.0).sum(axis=1) / np.maximum(nlead.sum(axis=1), 1)
        per_slot[m] = np.sqrt(el).astype(np.float64)
    np.savez_compressed(f'{args.out}/per_slot_totals.npz', slots=np.array([s['tag'] for s in slots_meta]), **{f'slot_rmse_{m}': per_slot[m] for m in models})
    rng = np.random.default_rng(args.rng)
    n = len(test_slots)
    idx_b = rng.integers(0, n, size=(B, n))
    boot_pooled = {}
    for m in models:
        eb = e[m][idx_b]
        vb = nlead[idx_b]
        elb = np.where(vb, eb, 0.0).sum(axis=1) / np.maximum(vb.sum(axis=1), 1)
        boot_pooled[m] = np.sqrt(elb.mean(axis=1))
    red_boot = {m: (1 - boot_pooled[m] / boot_pooled['pangu_backbone']) * 100 for m in models}
    ci = {}
    for m in models:
        if m == 'pangu_backbone':
            continue
        ci[m] = {'red_pct': out_models[m]['pooled_red_pct'], 'ci95': [round(float(np.quantile(red_boot[m], 0.025)), 3), round(float(np.quantile(red_boot[m], 0.975)), 3)], 'ci_width_pp': round(float(np.quantile(red_boot[m], 0.975) - np.quantile(red_boot[m], 0.025)), 3), 'sig_pos': bool(np.quantile(red_boot[m], 0.025) > 0)}
    pairs = [('cascade_ens_field', 'pangu_backbone'), ('cascade_seedmean', 'pangu_backbone'), ('stage1_only', 'pangu_backbone'), ('linear_b_drift', 'pangu_backbone'), ('linear_b', 'pangu_backbone'), ('blend_linear_cascade_ens', 'pangu_backbone'), ('cascade_ens_field', 'stage1_only'), ('cascade_ens_field', 'linear_b_drift'), ('blend_linear_cascade_ens', 'linear_b_drift'), ('blend_linear_cascade_ens', 'cascade_ens_field'), ('blend_linear_cascade_ens', 'stage1_only'), ('linear_b_drift', 'stage1_only'), ('cascade_ens_field', 'cascade_seedmean')] + [(f'cascade_seed{s}', 'pangu_backbone') for s in args.seeds]
    comp = {}
    for a, b in pairs:
        dr = red_boot[a] - red_boot[b]
        d_rmse = boot_pooled[b] - boot_pooled[a]
        key = f'{a}__vs__{b}'
        comp[key] = {'d_red_pp': round(float(out_red.get(a, 0.0) - out_red.get(b, 0.0)), 3), 'd_red_ci95': [round(float(np.quantile(dr, 0.025)), 3), round(float(np.quantile(dr, 0.975)), 3)], 'd_rmse': round(float(np.quantile(d_rmse, 0.5)), 6), 'd_rmse_ci95': [round(float(np.quantile(d_rmse, 0.025)), 6), round(float(np.quantile(d_rmse, 0.975)), 6)], 'sig_pos': bool(np.quantile(dr, 0.025) > 0), 'sig_neg': bool(np.quantile(dr, 0.975) < 0)}
    verdict = {'n_test': int(n), 'n_per_lead': n_per.tolist(), 'cascade_ens_gt0_and_sig_vs_backbone': bool(ci['cascade_ens_field']['sig_pos']), 'blend_gt0_and_sig_vs_backbone': bool(ci['blend_linear_cascade_ens']['sig_pos']), 'cascade_ens_vs_linear_sig_pos': bool(comp['cascade_ens_field__vs__linear_b_drift']['sig_pos']), 'blend_vs_linear_sig_pos': bool(comp['blend_linear_cascade_ens__vs__linear_b_drift']['sig_pos']), 'cascade_ens_vs_stage1_sig_pos': bool(comp['cascade_ens_field__vs__stage1_only']['sig_pos']), 'blend_vs_cascade_ens_sig_pos': bool(comp['blend_linear_cascade_ens__vs__cascade_ens_field']['sig_pos']), 'ci_width_pp_cascade_ens': ci['cascade_ens_field']['ci_width_pp'], 'ci_width_pp_blend': ci['blend_linear_cascade_ens']['ci_width_pp'], 'note': 'full-year evaluation, small n=60 test slots (Dec 2020); report CI widths, do not overclaim'}
    result = {'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'script': 'eval/eval_rockies.py', 'protocol': {'region': rep['region'], 'timeline': rep['timeline'], 'norm': norm, 'land': {'available': rep['land_available'], 'missing': rep['land_missing'], 'handling': 'missing vars NaN->0 (zero channel + valid mask=0 everywhere); 47-channel shape preserved'}, 'slots': {'train': len(train_slots), 'val': len(val_slots), 'test': len(test_slots), 'train_all': rep['slots']['train_all'], 'val_all': rep['slots']['val_all'], 'test_all': rep['slots']['test_all'], 'drops': {'train': [(d['tag'], d['drop']) for d in splits['train_dropped']], 'val': [(d['tag'], d['drop']) for d in splits['val_dropped']], 'test': [(d['tag'], d['drop']) for d in splits['test_dropped']]}, 'intersections': {'train_val': 0, 'train_test': 0, 'val_test': 0}}, 'metric': 'normalized domain; e_l=mean_{6x121x121}(pred-truth)^2; pooled=sqrt(mean_l mean_slots e_l)', 'bootstrap': {'B': B, 'rng': args.rng, 'unit': 'slot paired'}, 'linear': {'def': 'reference 7/13-feature linear ridge closed-form per-gridpoint ridge; lambda=1e-3*mean(trace(XtX))/F', 'train_slots': len(train_slots), 'ntr_per_lead': ntr_lin.tolist(), 'lam7': lams[0], 'lam13': lams[1]}, 'stage1_pool': 'precomputed from stage1 checkpoint with window_bottleneck=True'}, 'models': out_models, 'ci95_vs_pangu': ci, 'paired_comparisons': comp, 'monthly': monthly, 'per_slot_summary': {m: {'mean': round(float(per_slot[m].mean()), 6), 'std': round(float(per_slot[m].std()), 6), 'min': round(float(per_slot[m].min()), 6), 'max': round(float(per_slot[m].max()), 6)} for m in models}, 'verdict_flags': verdict, 'slots': slots_meta, 'elapsed_s': round(time.time() - t_all, 1)}
    json.dump(result, open(f'{args.out}/eval_rockies.json', 'w'), indent=1)
    L = []
    L.append('=' * 96)
    L.append('Rockies full-year evaluation (eval_rockies.py)')
    L.append('=' * 96)
    L.append(f"generated {result['generated']}  n_test={n}  test={splits['test'][0]}..{splits['test'][-1]}")
    L.append(f"train={len(train_slots)} (from {rep['slots']['train_all']})  val={len(val_slots)} (from {rep['slots']['val_all']})  test={len(test_slots)} (from {rep['slots']['test_all']})")
    L.append('land limitation: 4/8 land vars missing (stl3,stl4,swvl3,swvl4); zero+mask fallback; 47ch preserved')
    L.append(f'linear fit train_slots={len(train_slots)} lam7={lams[0]:.6e} lam13={lams[1]:.6e}')
    L.append('')
    L.append(f"{'model':30s} {'pooled':>9s} {'red%':>8s} {'CI95(red%)':>20s} {'all12+':>7s}")
    for m in models:
        if m == 'pangu_backbone':
            L.append(f"{m:30s} {p_pool:9.6f} {0.0:+8.3f} {'[0.000,0.000]':>20s} {'-':>7s}")
        else:
            c = ci[m]
            L.append(f"{m:30s} {out_models[m]['pooled_rmse']:9.6f} {out_models[m]['pooled_red_pct']:+8.3f} [{c['ci95'][0]:+8.3f},{c['ci95'][1]:+8.3f}] {str(out_models[m]['all12_leads_positive']):>7s}")
    L.append('')
    L.append('PER-LEAD RMSE')
    L.append('lead  ' + ' '.join((f'{m[:16]:>16s}' for m in ['pangu_backbone', 'stage1_only', 'cascade_ens_field', 'linear_b_drift', 'blend_linear_cascade_ens'])))
    for l in range(RK):
        L.append(f'{6 * (l + 1):4d}h ' + ' '.join((f"{out_models[m]['per_lead_rmse'][l]:16.6f}" for m in ['pangu_backbone', 'stage1_only', 'cascade_ens_field', 'linear_b_drift', 'blend_linear_cascade_ens'])))
    L.append('')
    L.append('PAIRED SLOT BOOTSTRAP (B=1000, rng=20261219; positive = first model better)')
    for kk, vv in comp.items():
        L.append(f"  {kk:55s} d_red={vv['d_red_pp']:+7.3f}pp CI[{vv['d_red_ci95'][0]:+7.3f},{vv['d_red_ci95'][1]:+7.3f}] sig_pos={vv['sig_pos']}")
    L.append('')
    L.append('MONTHLY:')
    for mo, row in monthly.items():
        L.append(f"  {mo} n={row['n']} " + ' '.join((f"{m}={row[m]['red_pct']:+.2f}%" for m in ['stage1_only', 'cascade_ens_field', 'linear_b_drift', 'blend_linear_cascade_ens'])))
    L.append('')
    L.append('VERDICT FLAGS: ' + json.dumps(verdict))
    L.append(f'caution: n_test={len(test_slots)} small; CI widths reported; full-year only, NOT main-model result.')
    open(f'{args.out}/eval_rockies.txt', 'w').write('\n'.join(L) + '\n')
    log('EVAL-DONE -> ' + f'{args.out}/eval_rockies.json|txt')
if __name__ == '__main__':
    main()
