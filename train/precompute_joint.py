"""Precompute Stage-1 outputs, head inputs, and targets for joint training.
Inputs: checkpoint, split files, and five-year archive.
Outputs: per-slot NPZ precomputation pool."""
import argparse
import datetime as dt
import json
import os
import sys
import time
import numpy as np
import torch
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
import common as cc
import joint_common as jc
from barrier_backbone import BarrierBackbone
from terrain_backbone import WindowAttentionBlock
RK = 12
JOINT_POOL_ROOT = '/data/deltacast/southwest_china/joint_pools'
POOL_ROOT = '/data/deltacast/joint_pools'
ap = argparse.ArgumentParser(description='Precompute Stage-1 outputs, head inputs, and targets for joint training.')
ap.add_argument('--seed', type=int, default=1701, help='random seed')
ap.add_argument('--checkpoint', default='', help='checkpoint file to load')
ap.add_argument('--out-dir', default='', help='output directory')
ap.add_argument('--limit', type=int, default=0, help='limit number of processed slots')
ap.add_argument('--cpu', action='store_true', help='run on CPU')
A = ap.parse_args()
if not A.checkpoint:
    A.checkpoint = f'{JOINT_POOL_ROOT}/ckpt/joint_s{A.seed}/checkpoint.pt'
if not A.out_dir:
    A.out_dir = f'{POOL_ROOT}/joint_s{A.seed}'
DEV = 'cpu' if A.cpu else 'cuda' if torch.cuda.is_available() else 'cpu'

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

def atomic_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
log(f'precompute_joint start pid={os.getpid()} torch={torch.__version__} cuda={torch.cuda.is_available()} dev={DEV} seed={A.seed}')
splits = cc.validate_splits()
meta = splits['meta']
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
norm = cc.ensure_norm(verbose=False)
CH = np.load(cc.ALL_DATA, mmap_mode='r')
mu = torch.tensor(norm['mu'], dtype=torch.float32, device=DEV).view(6, 1, 1)
sd = torch.tensor(norm['sd'], dtype=torch.float32, device=DEV).view(6, 1, 1)
static_np, static_hash = cc.build_static_terrain(splits['train'], meta, CH)
STATIC = torch.from_numpy(static_np[None]).to(DEV)
LUT = torch.from_numpy(np.load(cc.LUT_PATH)).to(DEV)
assert tuple(LUT.shape) == (16, 121, 121), tuple(LUT.shape)
assert os.path.exists(A.checkpoint), f'missing joint checkpoint: {A.checkpoint}'
ckpt_sha = cc.sha256_file(A.checkpoint)
norm_sha = cc.sha256_file(cc.NORM_FILE)
ck = torch.load(A.checkpoint, map_location='cpu', weights_only=False)
assert ck.get('init') == 'random_from_scratch', f"checkpoint init is not random_from_scratch: {ck.get('init')}"
assert ck.get('window_bottleneck') is True, 'checkpoint window_bottleneck is not True'
assert ck.get('train_window_bottleneck') is True, 'checkpoint train_window_bottleneck is not True'
assert ck.get('precompute_window_bottleneck') is True, 'checkpoint precompute_window_bottleneck is not True'
assert os.path.abspath(str(ck.get('norm_file', ''))) == os.path.abspath(cc.NORM_FILE), f"checkpoint norm_file mismatch: {ck.get('norm_file')}"
if ck.get('norm_sha256'):
    assert str(ck['norm_sha256']) == norm_sha, 'checkpoint norm_sha256 mismatch'
assert int(ck.get('n_train_slots_used', -1)) == 1024, f"checkpoint n_train_slots_used={ck.get('n_train_slots_used')}"
assert int(ck.get('train_limit', 0)) == 0, f"checkpoint has train_limit={ck.get('train_limit')}"
if ck.get('static_hash'):
    assert str(ck['static_hash']) == static_hash, 'checkpoint static_hash != recomputed train-only static terrain'
if 'params_total' in ck:
    assert int(ck['params_total']) == jc.EXPECTED_TOTAL_PARAMS, f"checkpoint params_total={ck.get('params_total')}"
stage1_state = ck.get('stage1') or ck.get('best_stage1')
hd_state = ck.get('head') or ck.get('best_head')
assert stage1_state is not None and hd_state is not None, 'joint checkpoint must contain stage1 and head state_dicts'
model = BarrierBackbone(LUT, 'S', history_steps=4, state_channels=6, global_channels=12, static_channels=3, terrain_feature_channels=6, width=128, heads=8, use_sfilm=True, use_terrain_features=False, use_enc1_attn=False, window_bottleneck=True, up_bilinear=True, binned_bins=0, use_lead_film=True).to(DEV)
assert model.window_bottleneck is True and isinstance(model.enc2[-1], WindowAttentionBlock)
model._mu, model._sd = (mu, sd)
missing, unexpected = model.load_state_dict(stage1_state, strict=True)
assert len(missing) == 0 and len(unexpected) == 0, (list(missing)[:5], list(unexpected)[:5])
head = jc.build_head_model().to(DEV)
missing_h, unexpected_h = head.load_state_dict(hd_state, strict=True)
assert len(missing_h) == 0 and len(unexpected_h) == 0, (list(missing_h)[:5], list(unexpected_h)[:5])
stage1_params, hd_params, tot_params = jc.assert_param_counts(model, head)
model.eval()
head.eval()
log(f"loaded joint ckpt={A.checkpoint} sha256={ckpt_sha[:16]}... init={ck.get('init')} best_step={ck.get('best_step')} best_val={ck.get('best_val')} window_bottleneck=True strict=True stage1_params={stage1_params} head_params={hd_params} params_total={tot_params}")
log(f'norm_southwest_china sha256={norm_sha[:16]}... static_hash={static_hash[:16]}...')
t_stats = time.time()
head_stats = jc.compute_head_stats(splits['train'], meta)
profiles_mean, profiles_std = (head_stats['profiles_mean'], head_stats['profiles_std'])
land_mean, land_std = (head_stats['land_mean'], head_stats['land_std'])
log(f"head stats computed on FULL {len(splits['train'])} train slots only: land_mean[0]={land_mean[0]:.4f} land_std[0]={land_std[0]:.4f} profiles_mean[0]={profiles_mean[0]:.6g} profiles_std[0]={profiles_std[0]:.6g} elapsed={time.time() - t_stats:.1f}s")

def static_features_tensor(k):
    return torch.from_numpy(jc.static_features_np(k, meta, head_stats)).to(DEV)

def normalized_frame(k):
    d, p = divmod(int(k), 4)
    return (torch.from_numpy(np.ascontiguousarray(CH[d, :, p])).to(DEV).float() - mu) / sd

def directional_barrier_from_wind(u_n, v_n, q_n):
    u_m = float((u_n * sd[1] + mu[1]).mean())
    v_m = float((v_n * sd[2] + mu[2]).mean())
    theta = float(np.arctan2(-u_m, -v_m)) % (2 * np.pi)
    pos = theta * 180.0 / np.pi / 22.5
    k0 = int(pos) % 16
    k1 = (k0 + 1) % 16
    w = pos - int(pos)
    bar = LUT[k0] * (1 - w) + LUT[k1] * w
    s_m = float(torch.sqrt((u_n * sd[1] + mu[1]) ** 2 + (v_n * sd[2] + mu[2]) ** 2).mean())
    sn = float(np.tanh(s_m / 15.0))
    directional_barrier = (bar * sn)[None]
    return (directional_barrier, directional_barrier * q_n[None])
all_slots = sorted(set(splits['train']) | set(splits['val']) | set(splits['test']))
assert len(all_slots) == 1971, len(all_slots)
split_of = {}
for k in splits['train']:
    split_of[k] = 'train'
for k in splits['val']:
    split_of[k] = 'val'
for k in splits['test']:
    split_of[k] = 'test'
candidates_all = []
hist_skipped = []
for k in all_slots:
    if not all((cc.valid_kl(k + d, meta, CH) for d in (-3, -2, -1, 0))):
        hist_skipped.append(int(k))
        continue
    bp = cc.background_path(k, meta)
    if not os.path.exists(bp):
        raise SystemExit(f'FATAL: missing bg file for slot {k}: {bp}')
    candidates_all.append(int(k))
log(f'slots union={len(all_slots)} candidates(history-valid)={len(candidates_all)} history_skipped={len(hist_skipped)} {hist_skipped[:20]}')
lead_flags = {k: [cc.valid_kl(k + 1 + l, meta, CH) for l in range(RK)] for k in candidates_all}
valid_pair_counts = {sp: [sum((1 for k in candidates_all if split_of[k] == sp and lead_flags[k][l])) for l in range(RK)] for sp in ('train', 'val', 'test')}
log(f"valid target pairs per lead: train={valid_pair_counts['train']} val={valid_pair_counts['val']} test={valid_pair_counts['test']}")
candidates = candidates_all[:A.limit] if A.limit and A.limit > 0 else list(candidates_all)
if A.limit and A.limit > 0:
    log(f'LIMIT: using first {len(candidates)} of {len(candidates_all)} candidates: {candidates}')
out_dir = A.out_dir
os.makedirs(out_dir, exist_ok=True)
COVERAGE_FILE = os.path.join(out_dir, 'precompute_coverage.json')

def existing_ok(path):
    if not os.path.exists(path):
        return False
    try:
        z = np.load(path)
        ok = 'd1' in z.files and 'bg6' in z.files and ('val' in z.files) and (tuple(z['d1'].shape) == (RK, 6, 121, 121)) and (tuple(z['bg6'].shape) == (RK, 6, 121, 121)) and (z['d1'].dtype == np.float16) and (z['bg6'].dtype == np.float16)
        z.close()
        return bool(ok)
    except Exception:
        return False
pending = []
n_existing = 0
for k in candidates:
    outp = os.path.join(out_dir, f'slot_{k}.npz')
    if existing_ok(outp):
        n_existing += 1
    else:
        pending.append(k)
log(f'idempotent scan: existing={n_existing} pending={len(pending)} out_dir={out_dir}')
t_start = time.time()
n_done = 0
with torch.inference_mode():
    for k in pending:
        outp = os.path.join(out_dir, f'slot_{k}.npz')
        w0 = torch.stack([normalized_frame(k + d) for d in (-3, -2, -1, 0)])[None]
        background_path = cc.background_path(k, meta)
        background_forecast = (torch.from_numpy(np.load(background_path)).to(DEV).float() - mu[None]) / sd[None]
        assert tuple(background_forecast.shape) == (RK, 6, 121, 121), tuple(background_forecast.shape)
        background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
        directional_barriers, directional_barriers_moisture = list(zip(*[directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(RK)]))
        base35 = static_features_tensor(k)
        res = jc.rollout_joint(model, head, w0, background_forecast, background_with_drift, directional_barriers, directional_barriers_moisture, STATIC, base35, lead_flags[k], RK)
        d1 = res['d1s']
        assert tuple(d1.shape) == (RK, 6, 121, 121), tuple(d1.shape)
        assert bool(torch.isfinite(d1).all()) and bool(torch.isfinite(background_forecast).all()), f'non-finite slot {k}'
        tmp = os.path.join(out_dir, f'slot_{k}.tmp.npz')
        final = os.path.join(out_dir, f'slot_{k}.npz')
        np.savez(tmp, d1=d1.half().cpu().numpy(), background_forecast=background_forecast.half().cpu().numpy(), val=np.uint8(1 if split_of[k] == 'val' else 0))
        os.replace(tmp, final)
        n_done += 1
        if n_done % 25 == 0 or n_done == len(pending):
            el = time.time() - t_start
            log(f'precompute {n_done}/{len(pending)} ({el / n_done:.2f}s/slot, eta {(len(pending) - n_done) * el / n_done / 60:.1f}min)')
files_ok = sum((1 for k in candidates if existing_ok(os.path.join(out_dir, f'slot_{k}.npz'))))
assert files_ok == len(candidates), f'coverage failure: {files_ok}/{len(candidates)}'
if not (A.limit and A.limit > 0):
    assert files_ok == len(candidates_all) == 1971, f'full coverage failure: {files_ok}/{len(candidates_all)}'
coverage = {'task': 'precompute_joint', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'checkpoint': os.path.abspath(A.checkpoint), 'checkpoint_sha256': ckpt_sha, 'norm_file': cc.NORM_FILE, 'norm_sha256': norm_sha, 'norm_scope': norm.get('scope'), 'static_hash': static_hash, 'init': ck.get('init'), 'best_step': ck.get('best_step'), 'best_val': ck.get('best_val'), 'params_total': int(tot_params), 'window_bottleneck': True, 'train_window_bottleneck': True, 'precompute_window_bottleneck': True, 'out_dir': os.path.abspath(out_dir), 'slots_union': len(all_slots), 'candidates_history_valid': len(candidates_all), 'history_skipped': hist_skipped, 'limit': int(A.limit), 'n_candidates_this_run': len(candidates), 'files_ok': files_ok, 'n_existing_at_start': n_existing, 'n_computed': n_done, 'split_sizes': splits['sizes'], 'split_files': {'train': splits['train_file'], 'val': splits['val_file'], 'test': splits['test_file']}, 'valid_target_pairs_per_lead': valid_pair_counts, 'dtype': 'float16', 'keys': ['d1', 'bg6', 'val'], 'shape': [RK, 6, 121, 121], 'd1_definition': 'final - background_at_lead = (background_at_lead + inc + head(x)) - background_at_lead (= inc + head(x))', 'elapsed_sec': round(time.time() - t_start, 1)}
atomic_json(coverage, COVERAGE_FILE)
log(f'coverage -> {COVERAGE_FILE} files_ok={files_ok}/{len(candidates)} computed={n_done} existing={n_existing} skipped_history={len(hist_skipped)}')
log(f'PRECOMPUTE-JOINT-DONE files={files_ok} out_dir={out_dir} elapsed={time.time() - t_start:.0f}s')
