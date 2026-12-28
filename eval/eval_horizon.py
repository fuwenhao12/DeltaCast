"""Evaluate forecast-skill metrics grouped by lead time.
Inputs: split files, Stage-1 pools, and model checkpoints.
Outputs: JSON and text horizon tables for the supporting Appendix analysis."""
import argparse
import datetime as dt
import json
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
H = W = 121
SEEDS = [1701, 2701, 3701]
CIN = 47
MODEL_ORDER = ['pangu_backbone', 'stage1_only', 'cascade_seed1701', 'cascade_seed2701', 'cascade_seed3701', 'cascade_ens_field']
SUBSETS = {'leads_6_48': {'lead_indices': list(range(0, 8)), 'lead_hours': [6 * (l + 1) for l in range(0, 8)], 'definition': 'lead index 0..7 (+6..+48 h)'}, 'leads_54_72': {'lead_indices': list(range(8, 12)), 'lead_hours': [6 * (l + 1) for l in range(8, 12)], 'definition': 'lead index 8..11 (+54..+72 h)'}, 'leads_all': {'lead_indices': list(range(0, 12)), 'lead_hours': [6 * (l + 1) for l in range(0, 12)], 'definition': 'lead index 0..11 (+6..+72 h)'}}
EXPECTED_ALL_POOLED = {'pangu_backbone': 0.23021472332859327, 'stage1_only': 0.2308667379866902, 'cascade_seed1701': 0.21731419176992686}
SELFCHECK_TOL = 1e-06
ap = argparse.ArgumentParser(description='Evaluate forecast-skill metrics grouped by lead time.')
ap.add_argument('--out', default=f'{cc.DATA_ROOT}/eval_horizon.json', help='output file path')
ap.add_argument('--ref', default=f'{cc.DATA_ROOT}/ablation/eval_head_ablation.json', help='reference file or directory')
ap.add_argument('--threads', type=int, default=8, help='CPU thread count')
A = ap.parse_args()
torch.set_num_threads(max(1, min(8, int(A.threads))))

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)
t_start = time.time()
log(f'eval_horizon start pid={os.getpid()} host={os.uname().nodename} threads={torch.get_num_threads()} torch={torch.__version__}')
splits = cc.validate_splits()
meta = splits['meta']
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
train_slots = splits['train']
val_slots = splits['val']
test_slots = splits['test']
n_test = len(test_slots)
assert len(train_slots) == 1024 and len(val_slots) == 428 and (n_test == 519)
norm = cc.ensure_norm()
norm_sha = cc.sha256_file(cc.NORM_FILE)
CH = np.load(cc.ALL_DATA, mmap_mode='r')
mu32 = np.asarray(norm['mu'], dtype=np.float32).reshape(6, 1, 1)
sd32 = np.asarray(norm['sd'], dtype=np.float32).reshape(6, 1, 1)
mu32b = mu32[None]
sd32b = sd32[None]
log(f'splits PASS train=1024 val=428 test=519 norm={cc.NORM_FILE} sha256={norm_sha}')
log(f'hour cadence head={[int(x) for x in hours[:4]]}')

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

class Head(nn.Module):

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))

    def forward(self, x):
        return self.net(x)

def load_head(seed, path):
    assert os.path.isfile(path), f'missing checkpoint: {path}'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    assert int(ck.get('seed', -1)) == seed, f"seed mismatch in {path}: {ck.get('seed')} vs {seed}"
    assert str(ck.get('ablation', 'none')) == 'none', f"ablation mismatch in {path}: {ck.get('ablation', 'none')} vs none"
    assert int(ck.get('cin', -1)) == CIN, f"cin mismatch in {path}: {ck.get('cin')} vs {CIN}"
    assert int(ck.get('n_train_slots_used', -1)) == 1024, f'train slot count mismatch in {path}'
    assert int(ck.get('n_val_slots_used', -1)) == 428, f'val slot count mismatch in {path}'
    assert int(ck.get('train_limit', 0)) == 0, f'train_limit non-zero in {path}'
    assert ck.get('test_slots_used') is False, f'checkpoint says test slots were used: {path}'
    assert str(ck.get('norm_sha256', '')) == norm_sha, f'norm sha256 mismatch in {path}'
    assert os.path.abspath(str(ck.get('norm_file', ''))) == os.path.abspath(cc.NORM_FILE), f"norm file mismatch in {path}: {ck.get('norm_file')}"
    assert os.path.abspath(str(ck.get('train_slots_file', ''))) == os.path.abspath(cc.TRAIN_SLOTS_FILE), f"train slots file mismatch in {path}: {ck.get('train_slots_file')}"
    assert os.path.abspath(str(ck.get('val_slots_file', ''))) == os.path.abspath(cc.VAL_SLOTS_FILE), f"val slots file mismatch in {path}: {ck.get('val_slots_file')}"
    state = ck.get('head', ck.get('best_state'))
    assert isinstance(state, dict), f'missing head state in {path}'
    head = Head(CIN)
    head.load_state_dict(state)
    head.eval()
    profiles_mean = np.asarray(ck['profiles_mean'], dtype=np.float32).reshape(26, 1, 1)
    profiles_std = np.asarray(ck['profiles_std'], dtype=np.float32).reshape(26, 1, 1)
    land_mean = np.asarray(ck['land_mean'], dtype=np.float32).reshape(8, 1, 1)
    land_std = np.asarray(ck['land_std'], dtype=np.float32).reshape(8, 1, 1)
    for arr in (profiles_mean, profiles_std, land_mean, land_std):
        assert np.isfinite(arr).all(), f'non-finite input stats in {path}'
    assert (profiles_std > 0).all() and (land_std > 0).all(), f'non-positive input std in {path}'
    info = {'checkpoint': os.path.abspath(path), 'sha256': cc.sha256_file(path), 'seed': seed, 'cin': CIN, 'ablation': 'none', 'best_val': float(ck['best_val']) if ck.get('best_val') is not None else None, 'best_ep': int(ck['best_ep']) if ck.get('best_ep') is not None else None, 'epoch': int(ck['epoch']) if ck.get('epoch') is not None else None}
    log(f"checkpoint OK model=cascade_seed{seed} cin={CIN} path={path} best_val={info['best_val']} best_ep={info['best_ep']}")
    return {'head': head, 'stats': {'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': land_mean, 'land_std': land_std}, 'info': info}
heads = {}
head_stats = {}
head_info = {}
for s in SEEDS:
    path = f'{cc.CKPT_ROOT}/head_seed{s}/checkpoint.pt'
    cfg = load_head(s, path)
    heads[s] = cfg['head']
    head_stats[s] = cfg['stats']
    head_info[str(s)] = cfg['info']
E = {name: np.zeros((n_test, RK), dtype=np.float64) for name in MODEL_ORDER}
t_loop = time.time()
with torch.inference_mode():
    for i, k in enumerate(test_slots):
        k = int(k)
        d, p = divmod(k, 4)
        ds = days[d]
        hh = f'{int(hours[p]):02d}'
        with np.load(f'{cc.STAGE1_POOL}/slot_{k}.npz') as z:
            assert tuple(z['d1'].shape) == (RK, 6, H, W) and tuple(z['bg6'].shape) == (RK, 6, H, W)
            d1 = z['d1'].astype(np.float32)
            background_forecast = z['bg6'].astype(np.float32)
        assert np.isfinite(d1).all() and np.isfinite(background_forecast).all(), f'non-finite stage1 pool slot {k}'
        stage1_pred = (background_forecast + d1).astype(np.float32)
        tr_raw = np.stack([truth_raw_at(k + 1 + l, np.float32) for l in range(RK)], axis=0)
        tn32 = ((tr_raw - mu32b) / sd32b).astype(np.float32)
        truth64 = tn32.astype(np.float64)
        for name, pred in (('pangu_backbone', background_forecast), ('stage1_only', stage1_pred)):
            dn64 = pred.astype(np.float64) - truth64
            E[name][i] = np.mean(dn64 * dn64, axis=(1, 2, 3))
        profiles_raw = np.load(cc.profiles_path(k, meta)).astype(np.float32).reshape(26, H, W)
        b_raw, valid_land = land_at(ds, hh)
        d1_t = torch.from_numpy(d1)
        background_tensor = torch.from_numpy(background_forecast)
        cascade_preds = {}
        for s in SEEDS:
            st = head_stats[s]
            profiles_normalized = ((profiles_raw - st['profiles_mean']) / st['profiles_std']).astype(np.float32)
            bn = np.nan_to_num((np.nan_to_num(b_raw) - st['land_mean']) / st['land_std'], nan=0.0).astype(np.float32)
            land_in = np.concatenate([bn, valid_land[None]], axis=0).astype(np.float32)
            profiles_tensor = torch.from_numpy(profiles_normalized)[None].expand(RK, 26, H, W)
            land_t = torch.from_numpy(land_in)[None].expand(RK, 9, H, W)
            x = torch.cat([d1_t, background_tensor, profiles_tensor, land_t], dim=1)
            assert tuple(x.shape) == (RK, CIN, H, W), (s, tuple(x.shape))
            out = heads[s](x)
            assert tuple(out.shape) == (RK, 6, H, W) and bool(torch.isfinite(out).all()), f'invalid output from cascade_seed{s}'
            pred = (stage1_pred + out.numpy()).astype(np.float32)
            cascade_preds[s] = pred
            dn64 = pred.astype(np.float64) - truth64
            E[f'cascade_seed{s}'][i] = np.mean(dn64 * dn64, axis=(1, 2, 3))
        ens = ((cascade_preds[1701] + cascade_preds[2701] + cascade_preds[3701]) / 3.0).astype(np.float32)
        assert ens.dtype == np.float32
        dn64 = ens.astype(np.float64) - truth64
        E['cascade_ens_field'][i] = np.mean(dn64 * dn64, axis=(1, 2, 3))
        if (i + 1) % 25 == 0 or i + 1 == n_test:
            el = time.time() - t_loop
            log(f'test horizon eval {i + 1}/{n_test} ({el:.0f}s, eta {(n_test - i - 1) * el / (i + 1):.0f}s)')
        del d1, background_forecast, tr_raw, tn32, truth64, cascade_preds, ens
assert np.isfinite(np.stack([E[name] for name in MODEL_ORDER])).all(), 'non-finite core errors'
log(f'test loop done elapsed={time.time() - t_loop:.0f}s')
all_leads = SUBSETS['leads_all']['lead_indices']
selfcheck = {'tolerance': SELFCHECK_TOL, 'subset': 'leads_all', 'reference_file': os.path.abspath(A.ref) if os.path.isfile(A.ref) else None, 'reference_file_sha256': cc.sha256_file(A.ref) if os.path.isfile(A.ref) else None, 'expected_pooled_rmse': dict(EXPECTED_ALL_POOLED), 'computed_pooled_rmse': {}, 'abs_diff': {}, 'passed': True, 'rows': {}}
for name, exp in EXPECTED_ALL_POOLED.items():
    comp = float(np.sqrt(np.mean(E[name][:, all_leads])))
    diff = abs(comp - exp)
    ok = diff <= SELFCHECK_TOL
    selfcheck['computed_pooled_rmse'][name] = comp
    selfcheck['abs_diff'][name] = diff
    selfcheck['rows'][name] = {'expected_pooled_rmse': exp, 'computed_pooled_rmse': comp, 'abs_diff': diff, 'passed': bool(ok)}
    selfcheck['passed'] = bool(selfcheck['passed'] and ok)
    log(f'selfcheck {name}: computed={comp:.17g} expected={exp:.17g} abs_diff={diff:.3e} passed={ok}')
if not selfcheck['passed']:
    log('SELFCHECK FAILED: leads_all pooled_rmse mismatch beyond tolerance; exiting nonzero')
    sys.exit(1)
log('selfcheck PASS: leads_all pooled_rmse pangu_backbone / stage1_only / cascade_seed1701')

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
idx_slot, idx_blk, block_meta = make_boot_indices()
boot_lead_blk = {name: E[name][idx_blk].mean(axis=1) for name in MODEL_ORDER}

def boot_summary(lead_map, lead_indices):
    pg_prim = np.sqrt(np.mean(lead_map['pangu_backbone'][:, lead_indices], axis=1))
    summary = {}
    for name in MODEL_ORDER:
        prim = np.sqrt(np.mean(lead_map[name][:, lead_indices], axis=1))
        red = (1.0 - prim / pg_prim) * 100.0
        diff = prim - pg_prim
        summary[name] = {'pooled_rmse_ci95': [float(x) for x in np.percentile(prim, [2.5, 97.5])], 'red_pct_ci95': [float(x) for x in np.percentile(red, [2.5, 97.5])], 'paired_diff_vs_pangu_mean': float(diff.mean()), 'paired_diff_vs_pangu_ci95': [float(x) for x in np.percentile(diff, [2.5, 97.5])], 'significant_better_than_pangu': bool(np.percentile(diff, 97.5) < 0.0)}
    return summary
boot_blk = {sub: boot_summary(boot_lead_blk, spec['lead_indices']) for sub, spec in SUBSETS.items()}
log(f"moving-block bootstrap done B={block_meta['B']} seed={block_meta['rng_seed']} windows={block_meta['n_windows']}")
models_json = {}
for name in MODEL_ORDER:
    models_json[name] = {}
    for sub, spec in SUBSETS.items():
        leads = spec['lead_indices']
        pooled = float(np.sqrt(np.mean(E[name][:, leads])))
        pg_pooled = float(np.sqrt(np.mean(E['pangu_backbone'][:, leads])))
        red = float((1.0 - pooled / pg_pooled) * 100.0)
        b = boot_blk[sub][name]
        models_json[name][sub] = {'pooled_rmse': pooled, 'red_pct': red, 'pooled_rmse_ci95': b['pooled_rmse_ci95'], 'red_pct_ci95': b['red_pct_ci95'], 'paired_diff_vs_pangu_mean': b['paired_diff_vs_pangu_mean'], 'paired_diff_vs_pangu_ci95': b['paired_diff_vs_pangu_ci95'], 'significant_better_than_pangu': b['significant_better_than_pangu']}
reference_crosscheck = {'reference_file': selfcheck['reference_file'], 'reference_file_sha256': selfcheck['reference_file_sha256'], 'rows': {}, 'passed': True}
if os.path.isfile(A.ref):
    with open(A.ref, 'r', encoding='utf-8') as f:
        ref = json.load(f)
    ref_map = {'pangu_backbone': 'pangu_backbone', 'stage1_only': 'stage1_only', 'cascade_seed1701': 'main_seed1701'}
    for name, refname in ref_map.items():
        rr = ref['models'][refname]
        row = models_json[name]['leads_all']
        ref_red_ci = [float(x) for x in rr['boot_block7d']['pooled_red_pct_ci95']]
        ref_rmse_ci = [float(x) for x in rr['boot_block7d']['pooled_rmse_ci95']]
        diffs = {'pooled_rmse': abs(row['pooled_rmse'] - float(rr['pooled_rmse'])), 'red_pct': abs(row['red_pct'] - float(rr['pooled_red_pct'])), 'red_pct_ci95_max': max((abs(a - b) for a, b in zip(row['red_pct_ci95'], ref_red_ci))), 'pooled_rmse_ci95_max': max((abs(a - b) for a, b in zip(row['pooled_rmse_ci95'], ref_rmse_ci)))}
        ok = all((v <= 1e-06 for v in diffs.values()))
        reference_crosscheck['rows'][name] = {'reference_model': refname, 'reference_pooled_rmse': float(rr['pooled_rmse']), 'computed_pooled_rmse': row['pooled_rmse'], 'reference_red_pct': float(rr['pooled_red_pct']), 'computed_red_pct': row['red_pct'], 'reference_boot_block7d_red_pct_ci95': ref_red_ci, 'computed_boot_block7d_red_pct_ci95': row['red_pct_ci95'], 'reference_boot_block7d_pooled_rmse_ci95': ref_rmse_ci, 'computed_boot_block7d_pooled_rmse_ci95': row['pooled_rmse_ci95'], 'abs_diffs': diffs, 'passed': bool(ok)}
        reference_crosscheck['passed'] = bool(reference_crosscheck['passed'] and ok)
    log(f"reference cross-check passed={reference_crosscheck['passed']} file={A.ref} sha256={selfcheck['reference_file_sha256']}")
    if not reference_crosscheck['passed']:
        log('WARNING: reference cross-check mismatch (see json selfcheck/reference_crosscheck)')
sanity = {'note': 'approximate reference values only; not used for pass/fail; computed values are authoritative', 'cascade_ens_field': {'leads_6_48': {'computed_red_pct': models_json['cascade_ens_field']['leads_6_48']['red_pct'], 'approx_ref_red_pct': 6.49}, 'leads_54_72': {'computed_red_pct': models_json['cascade_ens_field']['leads_54_72']['red_pct'], 'approx_ref_red_pct': 7.52}}}
log(f"SANITY cascade_ens_field red%: 6-48h={sanity['cascade_ens_field']['leads_6_48']['computed_red_pct']:+.4f} (approx ref ~+6.49), 54-72h={sanity['cascade_ens_field']['leads_54_72']['computed_red_pct']:+.4f} (approx ref ~+7.52)")
res = {'task': 'eval_horizon', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start, 1), 'device': 'cpu', 'host': os.uname().nodename, 'torch': torch.__version__, 'threads': int(torch.get_num_threads()), 'splits': {'train_slots_file': splits['train_file'], 'val_slots_file': splits['val_file'], 'test_slots_file': splits['test_file'], 'sizes': splits['sizes'], 'overlaps': splits['overlaps'], 'first_dt': splits['first_dt'], 'last_dt': splits['last_dt']}, 'norm': {'file': cc.NORM_FILE, 'scope': norm.get('scope'), 'n_slots': norm.get('n_slots'), 'sha256': norm_sha, 'only_norm_used': 'norm_southwest_china.json'}, 'heads': head_info, 'heads_note': 'All three cascade heads loaded from cc.CKPT_ROOT/head_seed{seed}/checkpoint.pt with seed / ablation=none / cin=47 / 1024 train-428 val slots / test_slots_used=False / norm sha256 / train and val slot-file lineage checks', 'subsets': SUBSETS, 'models': models_json, 'bootstrap': {'B': 1000, 'rng_seed': 20261219, 'n_test_slots': n_test, 'method': 'paired moving-block bootstrap over overlapping 7-calendar-day windows; for each replicate per_lead_mse = mean over drawn slots of E[i,l]; subset pooled_rmse = sqrt(mean_{l in subset} per_lead_mse); red_pct = (1 - model/pangu)*100 with identical block indices for all models', 'moving_block_7d': block_meta, 'note': 'pooled_rmse_ci95 / red_pct_ci95 / paired_diff_vs_pangu_* in models.<name>.<subset> use this bootstrap'}, 'selfcheck': {**selfcheck, 'reference_crosscheck': reference_crosscheck}, 'sanity': sanity}
os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
tmp = A.out + '.tmp'
with open(tmp, 'w', encoding='utf-8') as f:
    json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)
    f.write('\n')
os.replace(tmp, A.out)
print('subset          model             pooled_rmse    red%       red% CI95                paired_diff_vs_pangu')
for sub in ('leads_6_48', 'leads_54_72', 'leads_all'):
    for name in MODEL_ORDER:
        row = models_json[name][sub]
        ci = row['red_pct_ci95']
        dci = row['paired_diff_vs_pangu_ci95']
        print(f"{sub:<15s} {name:<17s} {row['pooled_rmse']:.9f} {row['red_pct']:+8.3f} [{ci[0]:+8.3f}, {ci[1]:+8.3f}]  {row['paired_diff_vs_pangu_mean']:+.9f} [{dci[0]:+.9f}, {dci[1]:+.9f}]")
log(f"EVAL-HORIZON-519-DONE out={A.out} elapsed={res['elapsed_sec']:.1f}s")
