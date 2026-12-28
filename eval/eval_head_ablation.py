"""Evaluate head architecture ablations without the profile channels, the land-surface inputs, the availability mask, or the zero-initialized output layer.
Inputs: split files, Stage-1 pools, and ablation checkpoints.
Outputs: JSON and text summary for the supporting head ablation analysis."""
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
ap = argparse.ArgumentParser(description='Evaluate head architecture ablations without the profile channels, the land-surface inputs, the availability mask, or the zero-initialized output layer.')
ap.add_argument('--out', default='/data/deltacast/southwest_china/ablation/eval_head_ablation.json', help='output file path')
ap.add_argument('--ablation-dir', default='/data/deltacast/southwest_china/ablation', help='ablation output directory')
ap.add_argument('--main-ckpt', default='/data/deltacast/southwest_china/ckpt/head_seed1701/checkpoint.pt', help='main model checkpoint')
ap.add_argument('--ref', default='/data/deltacast/southwest_china/eval_main.json', help='reference file or directory')
A = ap.parse_args()
torch.set_num_threads(max(1, min(16, os.cpu_count() or 1)))
MODEL_ORDER = ['pangu_backbone', 'stage1_only', 'main_seed1701', 'abl_no_profiles', 'abl_noland', 'abl_nomask', 'abl_nozero']
ABL_CIN = {'none': 47, 'no_profiles': 21, 'noland': 38, 'nomask': 46, 'nozero': 47}

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

class Head(nn.Module):

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))

    def forward(self, x):
        return self.net(x)
t_start = time.time()
log(f'eval_head_ablation start pid={os.getpid()} host={os.uname().nodename} threads={torch.get_num_threads()} torch={torch.__version__}')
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

def load_head(model_name, arm, cin, path):
    assert os.path.isfile(path), f'missing checkpoint: {path}'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    assert int(ck.get('seed', -1)) == 1701, f"seed mismatch in {path}: {ck.get('seed')}"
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
    info = {'head': head, 'stats': {'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': land_mean, 'land_std': land_std}, 'variant': arm, 'cin': cin, 'checkpoint': path}
    log(f'checkpoint OK model={model_name} arm={arm} cin={cin} path={path}')
    return info
head_specs = {'main_seed1701': ('none', 47, A.main_ckpt), 'abl_no_profiles': ('no_profiles', 21, os.path.join(A.ablation_dir, 'head_no_profiles_seedeed1701', 'checkpoint.pt')), 'abl_noland': ('noland', 38, os.path.join(A.ablation_dir, 'head_noland_seed1701', 'checkpoint.pt')), 'abl_nomask': ('nomask', 46, os.path.join(A.ablation_dir, 'head_nomask_seed1701', 'checkpoint.pt')), 'abl_nozero': ('nozero', 47, os.path.join(A.ablation_dir, 'head_nozero_seed1701', 'checkpoint.pt'))}
heads = {name: load_head(name, arm, cin, path) for name, (arm, cin, path) in head_specs.items()}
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
        for name, cfg in heads.items():
            st = cfg['stats']
            profiles_normalized = ((profiles_raw - st['profiles_mean']) / st['profiles_std']).astype(np.float32)
            bn = np.nan_to_num((np.nan_to_num(b_raw) - st['land_mean']) / st['land_std'], nan=0.0).astype(np.float32)
            land_in = np.concatenate([bn, valid_land[None]], axis=0).astype(np.float32)
            profiles_tensor = torch.from_numpy(profiles_normalized)[None].expand(RK, 26, 121, 121)
            land_t = torch.from_numpy(land_in)[None].expand(RK, 9, 121, 121)
            bn_t = torch.from_numpy(bn)[None].expand(RK, 8, 121, 121)
            arm = cfg['variant']
            cin = cfg['cin']
            if arm == 'no_profiles':
                x = torch.cat([d1_t, background_tensor, land_t], dim=1)
            elif arm == 'noland':
                x = torch.cat([d1_t, background_tensor, profiles_tensor], dim=1)
            elif arm == 'nomask':
                x = torch.cat([d1_t, background_tensor, profiles_tensor, bn_t], dim=1)
            else:
                x = torch.cat([d1_t, background_tensor, profiles_tensor, land_t], dim=1)
            assert tuple(x.shape) == (RK, cin, 121, 121), (name, tuple(x.shape), cin)
            out = cfg['head'](x)
            assert tuple(out.shape) == (RK, 6, H, W) and bool(torch.isfinite(out).all()), f'invalid output from {name}'
            pred = (stage1_pred + out.numpy()).astype(np.float32)
            dn64 = pred.astype(np.float64) - truth64
            E[name][i] = np.mean(dn64 * dn64, axis=(1, 2, 3))
        if (i + 1) % 25 == 0 or i + 1 == n_test:
            el = time.time() - t_loop
            log(f'test eval {i + 1}/{n_test} ({el:.0f}s, eta {(n_test - i - 1) * el / (i + 1):.0f}s)')
        del z, d1, background_forecast, tr_raw, tn32, truth64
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
ref_map = {'pangu_backbone': 'pangu_backbone', 'stage1_only': 'stage1_only', 'main_seed1701': 'cascade_seed1701'}
expected_ref_pooled = {'pangu_backbone': 0.23021472332859327, 'stage1_only': 0.2308667379866902, 'cascade_seed1701': 0.21731419176992686}
reference_check = {}
for model_name, ref_name in ref_map.items():
    ref_row = ref['models'][ref_name]
    ref_pooled = float(ref_row['pooled_rmse_precise'])
    ref_red = float(ref_row['pooled_red_pct_precise'])
    computed_pooled = float(base_sum[model_name]['pooled_rmse'])
    computed_red = float(base_sum[model_name]['pooled_red_pct'])
    assert abs(ref_pooled - expected_ref_pooled[ref_name]) < 1e-06, f'reference pooled RMSE unexpected for {ref_name}: {ref_pooled}'
    pooled_diff = abs(computed_pooled - ref_pooled)
    red_diff = abs(computed_red - ref_red)
    assert pooled_diff < 1e-06, f'reference pooled RMSE mismatch for {ref_name}: computed={computed_pooled} ref={ref_pooled}'
    assert red_diff < 0.001, f'reference reduction mismatch for {ref_name}: computed={computed_red} ref={ref_red}'
    reference_check[model_name] = {'reference_model': ref_name, 'reference_pooled_rmse_precise': ref_pooled, 'computed_pooled_rmse': computed_pooled, 'pooled_abs_diff': pooled_diff, 'reference_red_pct_precise': ref_red, 'computed_red_pct': computed_red, 'red_abs_diff_pp': red_diff, 'passed': True}
log('reference check PASS: pangu_backbone, stage1_only, cascade_seed1701')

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
    pg_lead = E['pangu_backbone'][idx_mat].mean(axis=1)
    pg_prim = np.sqrt(np.mean(pg_lead, axis=1))
    main_lead = E['main_seed1701'][idx_mat].mean(axis=1)
    main_prim = np.sqrt(np.mean(main_lead, axis=1))
    summary = {}
    for name in MODEL_ORDER:
        lead = E[name][idx_mat].mean(axis=1)
        prim = np.sqrt(np.mean(lead, axis=1))
        red = (1.0 - prim / pg_prim) * 100.0
        diff_pangu = prim - pg_prim
        diff_main = prim - main_prim
        red_delta_main = (main_prim - prim) / pg_prim * 100.0
        summary[name] = {'pooled_rmse_ci95': [float(x) for x in np.percentile(prim, [2.5, 97.5])], 'pooled_red_pct_ci95': [float(x) for x in np.percentile(red, [2.5, 97.5])], 'paired_rmse_diff_vs_pangu_mean': float(diff_pangu.mean()), 'paired_rmse_diff_vs_pangu_ci95': [float(x) for x in np.percentile(diff_pangu, [2.5, 97.5])], 'significant_better_than_pangu': bool(np.percentile(diff_pangu, 97.5) < 0.0), 'paired_rmse_diff_vs_main_mean': float(diff_main.mean()), 'paired_rmse_diff_vs_main_ci95': [float(x) for x in np.percentile(diff_main, [2.5, 97.5])], 'paired_red_delta_pp_vs_main_mean': float(red_delta_main.mean()), 'paired_red_delta_pp_vs_main_ci95': [float(x) for x in np.percentile(red_delta_main, [2.5, 97.5])]}
    return summary
idx_slot, idx_blk, block_meta = make_boot_indices()
boot_slot = boot_protocol(idx_slot)
boot_blk = boot_protocol(idx_blk)
model_rows = {}
for name in MODEL_ORDER:
    row = base_sum[name]
    model_rows[name] = {'pooled_rmse': float(row['pooled_rmse']), 'pooled_red_pct': float(row['pooled_red_pct']), 'per_lead_rmse': [float(x) for x in row['per_lead_rmse']], 'per_lead_red_pct': [float(x) for x in row['per_lead_red_pct']], 'boot_block7d': boot_blk[name], 'boot_slot': boot_slot[name]}
res = {'task': 'eval_head_ablation', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start, 1), 'device': 'cpu', 'host': os.uname().nodename, 'splits': {'train_slots_file': splits['train_file'], 'val_slots_file': splits['val_file'], 'test_slots_file': splits['test_file'], 'sizes': splits['sizes'], 'overlaps': splits['overlaps'], 'first_dt': splits['first_dt'], 'last_dt': splits['last_dt']}, 'norm': {'file': cc.NORM_FILE, 'scope': norm.get('scope'), 'n_slots': norm.get('n_slots'), 'sha256': norm_sha, 'only_norm_used': 'norm_southwest_china.json'}, 'reference_check': reference_check, 'models': model_rows, 'bootstrap': {'paired_slot': {'B': 1000, 'rng_seed': 20261219, 'method': 'paired bootstrap resampling the 519 test slots with replacement; identical indices for all models'}, 'moving_block_7d': block_meta}}
os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
tmp = A.out + '.tmp'
with open(tmp, 'w', encoding='utf-8') as f:
    json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)
    f.write('\n')
os.replace(tmp, A.out)
print('model             pooled_rmse  red%    block7d red CI               delta red vs main (pp) CI')
for name in MODEL_ORDER:
    row = model_rows[name]
    block_ci = row['boot_block7d']['pooled_red_pct_ci95']
    delta = row['boot_block7d']['paired_red_delta_pp_vs_main_mean']
    delta_ci = row['boot_block7d']['paired_red_delta_pp_vs_main_ci95']
    print(f"{name:<16s} {row['pooled_rmse']:.9f} {row['pooled_red_pct']:7.3f} [{block_ci[0]:7.3f}, {block_ci[1]:7.3f}] {delta:+8.3f} [{delta_ci[0]:+8.3f}, {delta_ci[1]:+8.3f}]")
log(f"EVAL-ABLATION-519-DONE out={A.out} elapsed={res['elapsed_sec']:.1f}s")
