"""Evaluate three-seed no-profile head ablation models and paired deltas.
Inputs: ablation checkpoints, Stage-1 pools, and split files.
Outputs: JSON and text report for the supporting no-profile seed analysis."""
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
FULL_CIN = 47
NO_PROFILES_CIN = 21
MODEL_ORDER = ['pangu_backbone', 'stage1_only', 'full_seed1701', 'full_seed2701', 'full_seed3701', 'no_profiles_seedeed1701', 'no_profiles_seedeed2701', 'no_profiles_seedeed3701', 'full_ens', 'no_profiles_ens']
EXPECTED_REFERENCE = {'pangu_backbone': 0.23021472332859327, 'stage1_only': 0.2308667379866902, 'full_seed1701': 0.21731419176992686, 'no_profiles_seedeed1701': 0.21586467105703389, 'full_ens': 0.21413022584720784}
ap = argparse.ArgumentParser(description='Evaluate three-seed no-profile head ablation models and paired deltas.')
ap.add_argument('--out', default='/data/deltacast/southwest_china/ablation/eval_head_ablation_no_profiles.json', help='output file path')
ap.add_argument('--ablation-dir', default='/data/deltacast/southwest_china/ablation', help='ablation output directory')
ap.add_argument('--ref', default='/data/deltacast/southwest_china/eval_main.json', help='reference file or directory')
A = ap.parse_args()
torch.set_num_threads(max(1, min(16, os.cpu_count() or 1)))

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

class Head(nn.Module):

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))

    def forward(self, x):
        return self.net(x)
t_start = time.time()
log(f'eval_no_profiles_seeds_test start pid={os.getpid()} host={os.uname().nodename} threads={torch.get_num_threads()} torch={torch.__version__}')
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

def load_head(model_name, seed, arm, cin, path):
    assert os.path.isfile(path), f'missing checkpoint: {path}'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    assert int(ck.get('seed', -1)) == seed, f"seed mismatch in {path}: {ck.get('seed')} vs {seed}"
    assert str(ck.get('ablation', 'none')) == arm, f"ablation mismatch in {path}: {ck.get('ablation', 'none')} vs {arm}"
    assert int(ck.get('cin', -1)) == cin, f"cin mismatch in {path}: {ck.get('cin')} vs {cin}"
    assert int(ck.get('n_train_slots_used', -1)) == 1024, f'train slot count mismatch in {path}'
    assert int(ck.get('n_val_slots_used', -1)) == 428, f'val slot count mismatch in {path}'
    assert ck.get('test_slots_used') is False, f'checkpoint says test slots were used: {path}'
    assert str(ck.get('norm_sha256', '')) == norm_sha, f'norm sha256 mismatch in {path}'
    assert os.path.abspath(str(ck.get('train_slots_file', ''))) == os.path.abspath(cc.TRAIN_SLOTS_FILE), f"train slots file mismatch in {path}: {ck.get('train_slots_file')}"
    assert os.path.abspath(str(ck.get('val_slots_file', ''))) == os.path.abspath(cc.VAL_SLOTS_FILE), f"val slots file mismatch in {path}: {ck.get('val_slots_file')}"
    state = ck.get('head', ck.get('best_state'))
    assert isinstance(state, dict), f'missing head state in {path}'
    head = Head(cin)
    head.load_state_dict(state)
    head.eval()
    profiles_mean = np.asarray(ck['profiles_mean'], dtype=np.float32).reshape(26, 1, 1)
    profiles_std = np.asarray(ck['profiles_std'], dtype=np.float32).reshape(26, 1, 1)
    land_mean = np.asarray(ck['land_mean'], dtype=np.float32).reshape(8, 1, 1)
    land_std = np.asarray(ck['land_std'], dtype=np.float32).reshape(8, 1, 1)
    for arr in (profiles_mean, profiles_std, land_mean, land_std):
        assert np.isfinite(arr).all(), f'non-finite input stats in {path}'
    assert (profiles_std > 0).all() and (land_std > 0).all(), f'non-positive input std in {path}'
    info = {'head': head, 'stats': {'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': land_mean, 'land_std': land_std}, 'variant': arm, 'cin': cin, 'seed': seed, 'checkpoint': path}
    log(f'checkpoint OK model={model_name} seed={seed} arm={arm} cin={cin} path={path}')
    return info
head_specs = {}
for seed in SEEDS:
    head_specs[f'full_s{seed}'] = (seed, 'none', FULL_CIN, os.path.join(cc.CKPT_ROOT, f'head_seed{seed}', 'checkpoint.pt'))
    head_specs[f'no_profiles_seed{seed}'] = (seed, 'no_profiles', NO_PROFILES_CIN, os.path.join(A.ablation_dir, f'head_no_profiles_seed{seed}', 'checkpoint.pt'))
heads = {name: load_head(name, seed, arm, cin, path) for name, (seed, arm, cin, path) in head_specs.items()}

def build_x(d1_t, background_tensor, profiles_raw, b_raw, valid_land, st, arm):
    profiles_normalized = ((profiles_raw - st['profiles_mean']) / st['profiles_std']).astype(np.float32)
    bn = np.nan_to_num((np.nan_to_num(b_raw) - st['land_mean']) / st['land_std'], nan=0.0).astype(np.float32)
    land_in = np.concatenate([bn, valid_land[None]], axis=0).astype(np.float32)
    profiles_tensor = torch.from_numpy(profiles_normalized)[None].expand(RK, 26, H, W)
    land_t = torch.from_numpy(land_in)[None].expand(RK, 9, H, W)
    if arm == 'no_profiles':
        x = torch.cat([d1_t, background_tensor, land_t], dim=1)
    else:
        x = torch.cat([d1_t, background_tensor, profiles_tensor, land_t], dim=1)
    return x
E = {name: np.zeros((n_test, RK), dtype=np.float64) for name in MODEL_ORDER}
t_loop = time.time()
with torch.inference_mode():
    for i, k in enumerate(test_slots):
        k = int(k)
        d, p = divmod(k, 4)
        ds = days[d]
        hh = f'{int(hours[p]):02d}'
        z = np.load(f'{cc.STAGE1_POOL}/slot_{k}.npz')
        d1 = z['d1'].astype(np.float32)
        background_forecast = z['bg6'].astype(np.float32)
        assert tuple(d1.shape) == (RK, 6, H, W) and tuple(background_forecast.shape) == (RK, 6, H, W)
        assert np.isfinite(d1).all() and np.isfinite(background_forecast).all(), f'non-finite stage1 pool slot {k}'
        stage1_pred = (background_forecast + d1).astype(np.float32)
        tr_raw = np.stack([truth_raw_at(k + 1 + l, np.float32) for l in range(RK)], axis=0)
        tn32 = ((tr_raw - mu32b) / sd32b).astype(np.float32)
        truth64 = tn32.astype(np.float64)
        for name, pred in (('pangu_backbone', background_forecast), ('stage1_only', stage1_pred)):
            dn64 = pred.astype(np.float64) - truth64
            E[name][i] = np.mean(dn64 * dn64, axis=(1, 2, 3))
        profiles_raw = np.load(cc.profiles_path(k, meta)).astype(np.float32).reshape(26, 121, 121)
        b_raw, valid_land = land_at(ds, hh)
        d1_t = torch.from_numpy(d1)
        background_tensor = torch.from_numpy(background_forecast)
        full_preds = {}
        no_profiles_predictions = {}
        for seed in SEEDS:
            full_name = f'full_s{seed}'
            cfg = heads[full_name]
            x = build_x(d1_t, background_tensor, profiles_raw, b_raw, valid_land, cfg['stats'], cfg['variant'])
            assert tuple(x.shape) == (RK, cfg['cin'], H, W), (full_name, tuple(x.shape), cfg['cin'])
            out = cfg['head'](x)
            assert tuple(out.shape) == (RK, 6, H, W) and bool(torch.isfinite(out).all()), f'invalid output from {full_name}'
            pred = (stage1_pred + out.numpy()).astype(np.float32)
            full_preds[seed] = pred
            dn64 = pred.astype(np.float64) - truth64
            E[full_name][i] = np.mean(dn64 * dn64, axis=(1, 2, 3))
            no_profiles_name = f'no_profiles_seed{seed}'
            cfg = heads[no_profiles_name]
            x = build_x(d1_t, background_tensor, profiles_raw, b_raw, valid_land, cfg['stats'], cfg['variant'])
            assert tuple(x.shape) == (RK, cfg['cin'], H, W), (no_profiles_name, tuple(x.shape), cfg['cin'])
            out = cfg['head'](x)
            assert tuple(out.shape) == (RK, 6, H, W) and bool(torch.isfinite(out).all()), f'invalid output from {no_profiles_name}'
            pred = (stage1_pred + out.numpy()).astype(np.float32)
            no_profiles_predictions[seed] = pred
            dn64 = pred.astype(np.float64) - truth64
            E[no_profiles_name][i] = np.mean(dn64 * dn64, axis=(1, 2, 3))
        full_ens = ((full_preds[1701] + full_preds[2701] + full_preds[3701]) / 3.0).astype(np.float32)
        no_profiles_ens = ((no_profiles_predictions[1701] + no_profiles_predictions[2701] + no_profiles_predictions[3701]) / 3.0).astype(np.float32)
        for name, pred in (('full_ens', full_ens), ('no_profiles_ens', no_profiles_ens)):
            dn64 = pred.astype(np.float64) - truth64
            E[name][i] = np.mean(dn64 * dn64, axis=(1, 2, 3))
        if (i + 1) % 25 == 0 or i + 1 == n_test:
            el = time.time() - t_loop
            log(f'test eval {i + 1}/{n_test} ({el:.0f}s, eta {(n_test - i - 1) * el / (i + 1):.0f}s)')
        del z, d1, background_forecast, tr_raw, tn32, truth64, full_preds, no_profiles_predictions
assert np.isfinite(np.stack([E[name] for name in MODEL_ORDER])).all(), 'non-finite core errors'
log(f'test loop done elapsed={time.time() - t_loop:.0f}s')

def core_summary(e):
    assert e.shape == (n_test, RK) and np.isfinite(e).all()
    per = np.sqrt(np.mean(e, axis=0))
    pooled = float(np.sqrt(np.mean(per ** 2)))
    return {'per_lead_rmse': per, 'pooled_rmse': pooled}
base_sum = {name: core_summary(E[name]) for name in MODEL_ORDER}
pg_pooled = base_sum['pangu_backbone']['pooled_rmse']
pg_per = base_sum['pangu_backbone']['per_lead_rmse']
for name in MODEL_ORDER:
    row = base_sum[name]
    row['pooled_red_pct'] = (1.0 - row['pooled_rmse'] / pg_pooled) * 100.0
    row['per_lead_red_pct'] = (1.0 - row['per_lead_rmse'] / pg_per) * 100.0
with open(A.ref, 'r', encoding='utf-8') as f:
    ref = json.load(f)
ref_map = {'pangu_backbone': 'pangu_backbone', 'stage1_only': 'stage1_only', 'full_seed1701': 'cascade_seed1701', 'full_ens': 'cascade_ens_field'}
reference_check = {}
reference_failures = []
for name, expected in EXPECTED_REFERENCE.items():
    computed = float(base_sum[name]['pooled_rmse'])
    abs_diff = abs(computed - expected)
    passed = abs_diff < 1e-06
    entry = {'expected': expected, 'computed': computed, 'abs_diff': abs_diff, 'passed': bool(passed)}
    if name in ref_map:
        ref_name = ref_map[name]
        entry['reference_model'] = ref_name
        try:
            ref_val = float(ref['models'][ref_name]['pooled_rmse_precise'])
            entry['reference_json_value'] = ref_val
        except Exception:
            pass
    reference_check[name] = entry
    if not passed:
        reference_failures.append((name, computed, expected, abs_diff))
if reference_failures:
    for name, computed, expected, abs_diff in reference_failures:
        log(f'REFERENCE_CHECK_FAIL model={name} computed={computed} expected={expected} abs_diff={abs_diff}')
    raise SystemExit(f'FATAL: reference check failed for {[x[0] for x in reference_failures]}')
log(f"reference check PASS: {', '.join(EXPECTED_REFERENCE.keys())}")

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

def boot_arrays(idx_mat):
    pg_lead = E['pangu_backbone'][idx_mat].mean(axis=1)
    pg_prim = np.sqrt(np.mean(pg_lead, axis=1))
    prim_by = {}
    red_by = {}
    for name in MODEL_ORDER:
        lead = E[name][idx_mat].mean(axis=1)
        prim = np.sqrt(np.mean(lead, axis=1))
        prim_by[name] = prim
        red_by[name] = (1.0 - prim / pg_prim) * 100.0
    return (prim_by, red_by)

def delta_summary(point, boot):
    return {'delta_pp_point': float(point), 'delta_pp_boot_mean': float(boot.mean()), 'delta_pp_boot_median': float(np.median(boot)), 'delta_pp_ci95': [float(x) for x in np.percentile(boot, [2.5, 97.5])]}
_idx_slot, idx_blk, block_meta = make_boot_indices()
prim_by, red_by = boot_arrays(idx_blk)
model_rows = {}
for name in MODEL_ORDER:
    row = base_sum[name]
    prim_boot = prim_by[name]
    red_boot = red_by[name]
    rmse_ci = [float(x) for x in np.percentile(prim_boot, [2.5, 97.5])]
    red_ci = [float(x) for x in np.percentile(red_boot, [2.5, 97.5])]
    model_rows[name] = {'pooled_rmse': float(row['pooled_rmse']), 'pooled_red_pct': float(row['pooled_red_pct']), 'pooled_rmse_ci95': rmse_ci, 'pooled_red_pct_ci95': red_ci, 'per_lead_rmse': [float(x) for x in row['per_lead_rmse']], 'per_lead_red_pct': [float(x) for x in row['per_lead_red_pct']], 'boot_block7d': {'pooled_rmse_ci95': rmse_ci, 'pooled_red_pct_ci95': red_ci, 'boot_mean_red_pct': float(red_boot.mean()), 'boot_median_red_pct': float(np.median(red_boot))}}
seed_deltas = {}
seed_delta_boot = {}
for seed in SEEDS:
    full_name = f'full_s{seed}'
    no_profiles_name = f'no_profiles_seed{seed}'
    point = float(base_sum[no_profiles_name]['pooled_red_pct'] - base_sum[full_name]['pooled_red_pct'])
    boot = red_by[no_profiles_name] - red_by[full_name]
    seed_delta_boot[seed] = boot
    seed_deltas[str(seed)] = {'full_model': full_name, 'no_profiles_model': no_profiles_name, **delta_summary(point, boot)}
mean_point = float(np.mean([seed_deltas[str(s)]['delta_pp_point'] for s in SEEDS]))
mean_boot = np.mean(np.stack([seed_delta_boot[s] for s in SEEDS], axis=0), axis=0)
mean_three_delta = {'seeds': [int(s) for s in SEEDS], 'note': 'point = mean of the three seed point deltas; bootstrap = per-replicate mean of the three paired seed deltas', **delta_summary(mean_point, mean_boot)}
ensemble_point = float(base_sum['no_profiles_ens']['pooled_red_pct'] - base_sum['full_ens']['pooled_red_pct'])
ensemble_boot = red_by['no_profiles_ens'] - red_by['full_ens']
ensemble_delta = {'full_model': 'full_ens', 'no_profiles_model': 'no_profiles_ens', 'note': 'ensemble red_no_profiles_ens - red_full_ens in percentage points', **delta_summary(ensemble_point, ensemble_boot)}
res = {'task': 'eval_no_profiles_seeds_test', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start, 1), 'device': 'cpu', 'host': os.uname().nodename, 'torch': torch.__version__, 'splits': {'train_slots_file': splits['train_file'], 'val_slots_file': splits['val_file'], 'test_slots_file': splits['test_file'], 'sizes': splits['sizes'], 'overlaps': splits['overlaps'], 'first_dt': splits['first_dt'], 'last_dt': splits['last_dt']}, 'norm': {'file': cc.NORM_FILE, 'scope': norm.get('scope'), 'n_slots': norm.get('n_slots'), 'sha256': norm_sha, 'only_norm_used': 'norm_southwest_china.json'}, 'reference_check': reference_check, 'models': model_rows, 'seed_deltas': seed_deltas, 'mean_three_seeds_delta': mean_three_delta, 'ensemble_delta': ensemble_delta, 'bootstrap': {'paired_block7d': block_meta, 'note': 'all models and delta summaries use the same paired block7d resampled slot indices'}}
os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
tmp = A.out + '.tmp'
with open(tmp, 'w', encoding='utf-8') as f:
    json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)
    f.write('\n')
os.replace(tmp, A.out)
print('model             pooled_rmse  red%    block7d red CI95', flush=True)
for name in MODEL_ORDER:
    row = model_rows[name]
    ci = row['boot_block7d']['pooled_red_pct_ci95']
    print(f"{name:<16s} {row['pooled_rmse']:.9f} {row['pooled_red_pct']:7.3f} [{ci[0]:7.3f}, {ci[1]:7.3f}]", flush=True)
print('seed_delta(no_profiles-full, pp)  point    boot_mean  CI95', flush=True)
for seed in SEEDS:
    d = seed_deltas[str(seed)]
    ci = d['delta_pp_ci95']
    print(f"seed {seed}                {d['delta_pp_point']:+8.3f} {d['delta_pp_boot_mean']:+8.3f} [{ci[0]:+7.3f}, {ci[1]:+7.3f}]", flush=True)
ci = mean_three_delta['delta_pp_ci95']
print(f"mean_three_seeds          {mean_three_delta['delta_pp_point']:+8.3f} {mean_three_delta['delta_pp_boot_mean']:+8.3f} [{ci[0]:+7.3f}, {ci[1]:+7.3f}]", flush=True)
ci = ensemble_delta['delta_pp_ci95']
print(f"ensemble(no_profiles-full)       {ensemble_delta['delta_pp_point']:+8.3f} {ensemble_delta['delta_pp_boot_mean']:+8.3f} [{ci[0]:+7.3f}, {ci[1]:+7.3f}]", flush=True)
log(f"EVAL-HEAD-ABLATION-SEEDS-DONE out={A.out} elapsed={res['elapsed_sec']:.1f}s")
