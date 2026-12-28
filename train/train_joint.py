"""Train the two-stage Stage-1 and head model jointly from scratch.
Inputs: split files, five-year archive, static features, and configuration.
Outputs: joint checkpoint and training logs."""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
import common as cc
import joint_common as jc
from losses import variant_loss
RK_TRAIN = 8
RK_FULL = 12
WIDTH = 128
BATCH_DEFAULT = 4
JOINT_POOL_ROOT = '/data/deltacast/southwest_china/joint_pools'
POOL_ROOT = '/data/deltacast/joint_pools'
ap = argparse.ArgumentParser(description='Train the two-stage Stage-1 and head model jointly from scratch.')
ap.add_argument('--seed', type=int, default=1701, help='random seed')
ap.add_argument('--steps', type=int, default=12000, help='training steps')
ap.add_argument('--batch', type=int, default=BATCH_DEFAULT, help='mini-batch size')
ap.add_argument('--lr-head', type=float, default=0.0001, help='learning rate for head parameters')
ap.add_argument('--lr-rest', type=float, default=1e-05, help='learning rate for backbone parameters')
ap.add_argument('--lr-headnet', type=float, default=0.0003, help='learning rate for head network')
ap.add_argument('--val-every', type=int, default=500, help='validate every N epochs')
ap.add_argument('--val-limit', type=int, default=0, help='limit validation slots')
ap.add_argument('--train-limit', type=int, default=0, help='limit training slots')
ap.add_argument('--out', default='', help='output file path')
ap.add_argument('--resume', action='store_true', help='resume from existing checkpoint')
ap.add_argument('--no-resume', action='store_true', help='disable resume from existing output')
ap.add_argument('--cpu', action='store_true', help='run on CPU')
ap.add_argument('--quick-run', action='store_true', help='run a reduced quick evaluation')
A = ap.parse_args()
if not A.out:
    A.out = f'{JOINT_POOL_ROOT}/ckpt/joint_s{A.seed}'
DEV = 'cpu' if A.cpu else 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = int(A.seed)

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

def state_to_cpu(state):
    return {k: v.detach().cpu().clone() for k, v in state.items()}

def atomic_save(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)
log(f'train_joint start pid={os.getpid()} torch={torch.__version__} cuda={torch.cuda.is_available()} dev={DEV} seed={SEED} steps={A.steps}')
splits = cc.validate_splits()
meta = splits['meta']
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
norm = cc.ensure_norm()
CH = np.load(cc.ALL_DATA, mmap_mode='r')
train_slots_full = list(splits['train'])
val_slots_full = list(splits['val'])
for k in train_slots_full:
    assert all((cc.valid_kl(k + d, meta, CH) for d in (-3, -2, -1, 0))), f'invalid train history slot {k}'
    assert all((cc.valid_kl(k + 1 + l, meta, CH) for l in range(RK_TRAIN))), f'train slot {k} lacks valid target for leads 0..{RK_TRAIN - 1}'
for k in val_slots_full:
    assert all((cc.valid_kl(k + d, meta, CH) for d in (-3, -2, -1, 0))), f'invalid val history slot {k}'
log(f"split ready train_file_n=1024 train_rollout_leads={RK_TRAIN} valid_ALL=True; val_file_n=428; test_file_n=519 (test never used); norm={cc.NORM_FILE} scope={norm.get('scope')}")
train_slots = train_slots_full[:A.train_limit] if A.train_limit > 0 else list(train_slots_full)
val_slots = val_slots_full[:A.val_limit] if A.val_limit > 0 else list(val_slots_full)
val_use_slots = val_slots_full[:A.val_limit] if A.val_limit > 0 else list(val_slots_full)
assert len(train_slots) > 0 and len(val_use_slots) > 0
if A.train_limit > 0:
    log(f'LIMIT train-limit={A.train_limit}: using {len(train_slots)} train slots (stats/lineage remain full 1024)')
vals = []
stride = max(1, len(train_slots_full) // 2000)
for k in train_slots_full[::stride]:
    d, p = divmod(int(k), 4)
    a = np.asarray(CH[d, 0, p], dtype=np.float32).ravel()
    a = a[np.isfinite(a)]
    vals.append(a)
thr = float(np.quantile(np.concatenate(vals), 0.9))
del vals
log(f't850 P90 threshold={thr:.4f} (from {len(train_slots_full)} train slots only)')
static_np, static_hash = cc.build_static_terrain(train_slots_full, meta, CH)
mu = torch.tensor(norm['mu'], dtype=torch.float32, device=DEV).view(6, 1, 1)
sd = torch.tensor(norm['sd'], dtype=torch.float32, device=DEV).view(6, 1, 1)
STATIC = torch.from_numpy(static_np[None]).to(DEV)
LUT = torch.from_numpy(np.load(cc.LUT_PATH)).to(DEV)
assert tuple(LUT.shape) == (16, 121, 121), tuple(LUT.shape)
BACKGROUND_CACHE = {}

def load_background(k):
    k = int(k)
    if k in BACKGROUND_CACHE:
        return BACKGROUND_CACHE[k]
    p = cc.background_path(k, meta)
    assert os.path.exists(p), f'missing bg file {p}'
    raw = torch.from_numpy(np.load(p)).to(DEV).float()
    assert tuple(raw.shape) == (RK_FULL, 6, 121, 121), tuple(raw.shape)
    x = (raw - mu[None]) / sd[None]
    BACKGROUND_CACHE[k] = x
    return x

def X(k):
    k = int(k)
    d, p = divmod(k, 4)
    raw = torch.from_numpy(np.ascontiguousarray(CH[d, :, p])).to(DEV).float()
    return (raw - mu) / sd

def Xd(k):
    k = int(k)
    d, p = divmod(k, 4)
    return torch.from_numpy(np.ascontiguousarray(CH[d, :, p])).to(DEV).float()

def load_history(k):
    return torch.stack([X(k + d) for d in (-3, -2, -1, 0)])[None]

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
t_stats = time.time()
head_stats = jc.compute_head_stats(train_slots_full, meta)
profiles_mean, profiles_std = (head_stats['profiles_mean'], head_stats['profiles_std'])
land_mean, land_std = (head_stats['land_mean'], head_stats['land_std'])
log(f'stats computed on FULL {len(train_slots_full)} train slots only: land_mean[0]={land_mean[0]:.4f} land_std[0]={land_std[0]:.4f} profiles_mean[0]={profiles_mean[0]:.6g} profiles_std[0]={profiles_std[0]:.6g} elapsed={time.time() - t_stats:.1f}s')

def static_features_tensor(k):
    return torch.from_numpy(jc.static_features_np(k, meta, head_stats)).to(DEV)
model, head = jc.build_joint_models(SEED, LUT, mu, sd, DEV)
stage1_params, hd_params, tot_params = jc.param_counts(model, head)
log(f'torch.manual_seed({SEED}) called BEFORE stage1 and head construction; init=random_from_scratch (random initialization); window_bottleneck=True; enc2_last={type(model.enc2[-1]).__name__}; stage1_params={stage1_params} head_params={hd_params} params_total={tot_params} (expected {jc.EXPECTED_STAGE1_PARAMS}+{jc.EXPECTED_HEAD_PARAMS}={jc.EXPECTED_TOTAL_PARAMS})')
assert tot_params == 3767158 and tot_params == jc.EXPECTED_TOTAL_PARAMS
if A.quick_run:
    model.eval()
    head.eval()
    sk = int(train_slots[0])
    w0 = load_history(sk)
    background_forecast = load_background(sk)
    background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
    directional_barriers, directional_barriers_moisture = list(zip(*[directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(RK_FULL)]))
    base35 = static_features_tensor(sk)
    flags = [cc.valid_kl(sk + 1 + l, meta, CH) for l in range(RK_FULL)]
    with torch.inference_mode():
        st0 = jc.joint_lead_step(model, head, w0, background_forecast, background_with_drift, directional_barriers, directional_barriers_moisture, STATIC, base35, 0)
        out_j = jc.rollout_joint(model, head, w0, background_forecast, background_with_drift, directional_barriers, directional_barriers_moisture, STATIC, base35, flags, RK_FULL)
        out_stage1 = jc.rollout_stage1_only(model, w0, background_forecast, background_with_drift, directional_barriers, directional_barriers_moisture, STATIC, flags, RK_FULL)
    final_shape = tuple(st0['final'].shape)
    assert final_shape == (1, 6, 121, 121), final_shape
    assert tuple(out_j['finals'].shape) == (RK_FULL, 6, 121, 121), tuple(out_j['finals'].shape)
    assert bool(torch.isfinite(out_j['finals']).all()), 'non-finite quick-run final'
    h_absmax = float(out_j['hs'].abs().max())
    own_diff = float((out_j['finals'] - out_j['nfs']).abs().max())
    stage1_diff = float((out_j['finals'] - out_stage1['nfs']).abs().max())
    log(f'JOINT-QUICK-RUN-OK slot={sk} seed={SEED} dev={DEV} stage1_params={stage1_params} head_params={hd_params} params_total={tot_params} final_shape={final_shape} h_absmax={h_absmax:.6e} final_vs_stage1_own_absmax={own_diff:.6e} joint_vs_stage1_rollout_absmax={stage1_diff:.6e} leads_valid={[int(bool(x)) for x in flags]}')
    assert h_absmax == 0.0, f'G1: zero-init head h not zero: {h_absmax}'
    assert stage1_diff <= 1e-06, f'G1: joint final vs stage1 rollout diff {stage1_diff}'
    sys.exit(0)
pg_head, pg_rest = ([], [])
for n_, p_ in model.named_parameters():
    if 'pgg' in n_ or 'prob_proj' in n_ or 'global' in n_ or ('increment_head' in n_):
        pg_head.append(p_)
    else:
        pg_rest.append(p_)
pg_headnet = list(head.parameters())
opt = torch.optim.AdamW([{'params': pg_head, 'lr': A.lr_head, 'weight_decay': 0.01}, {'params': pg_rest, 'lr': A.lr_rest, 'weight_decay': 0.01}, {'params': pg_headnet, 'lr': A.lr_headnet, 'weight_decay': 1e-05}])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=A.steps)
log(f'opt AdamW lr_stage1_head={A.lr_head} lr_stage1_rest={A.lr_rest} lr_headnet={A.lr_headnet} wd_stage1=0.01 wd_headnet=1e-5 sched=Cosine(T_max={A.steps}) stage1_head_params={sum((p.numel() for p in pg_head))} stage1_rest_params={sum((p.numel() for p in pg_rest))} headnet_params={sum((p.numel() for p in pg_headnet))}')
OUTDIR = A.out
CKPT = os.path.join(OUTDIR, 'checkpoint.pt')
RESUME = os.path.join(OUTDIR, 'resume.pt')
norm_sha = cc.sha256_file(cc.NORM_FILE)

def common_meta():
    return {'task': 'joint_two_level', 'variant': 'joint_S_plus_Head47', 'seed': SEED, 'steps': int(A.steps), 'init': 'random_from_scratch', 'base_checkpoint': None, 'window_bottleneck': True, 'train_window_bottleneck': True, 'precompute_window_bottleneck': True, 'norm_file': cc.NORM_FILE, 'norm_scope': norm.get('scope'), 'norm_sha256': norm_sha, 'train_slots_file': splits['train_file'], 'val_slots_file': splits['val_file'], 'test_slots_file': splits['test_file'], 'test_slots_used': False, 'n_train_slots_file': 1024, 'n_train_slots_used': len(train_slots), 'n_val_slots_file': 428, 'n_val_slots_used': len(val_use_slots), 'train_limit': int(A.train_limit), 'val_limit': int(A.val_limit), 'static_hash': static_hash, 'thr_t850_p90': float(thr), 'stage1_params': int(stage1_params), 'head_params': int(hd_params), 'params_total': int(tot_params), 'hyperparams': {'history_steps': 4, 'state_channels': 6, 'global_channels': 12, 'static_channels': 3, 'terrain_feature_channels': 6, 'width': WIDTH, 'heads': 8, 'use_sfilm': True, 'use_terrain_features': False, 'use_enc1_attn': False, 'window_bottleneck': True, 'up_bilinear': True, 'binned_bins': 0, 'use_lead_film': True, 'head_cin': jc.CIN, 'head_arch': 'Conv(47,64,3)-GELU-Conv(64,128,3)-GELU-Conv(128,128,3)-GELU-Conv(128,6,3)', 'head_zero_init_last': True, 'batch': int(A.batch), 'lr_stage1_head': float(A.lr_head), 'lr_stage1_rest': float(A.lr_rest), 'lr_headnet': float(A.lr_headnet), 'optimizer': 'AdamW', 'wd_stage1': 0.01, 'wd_headnet': 1e-05, 'scheduler': 'CosineAnnealingLR', 'T_max': int(A.steps), 'rk_train': RK_TRAIN, 'rk_eval': RK_FULL, 'clip_grad_norm': 1.0, 'loss': 'L_stage1 + L_head', 'loss_stage1': '0.4*(lead0_variant_loss+pen) + 0.6*sum_l w_l*(variant_loss+pen), w_l prop. 1+0.5*l', 'loss_head': '0.4*smooth_l1(final_0,X(k+1)) + 0.6*sum_l w_l*smooth_l1(final_l,X(k+1+l)), beta=1.0', 'penalty': '0.01*relu(|increment|-4).mean()', 'rollout_train': '8 leads; history window updated with Stage-1 output stage1=background_at_lead+inc', 'head_input': '[inc(6), background_at_lead(6), profiles_norm(26), land_norm(8), valid_land(1)]', 'profiles_land_stats': 'full 1024 train slots only (same as train_head.py)', 'selection_metric': 'val 12-lead joint rollout pooled=sqrt(sum_l mean_slots((final-truth)^2))'}, 'recipe': 'Joint two-level training from random init: Stage-1 S arm (random) + Head(47) (zero-init last conv); ONLY 1024 chronological train slots; val 428 monitors/selects best checkpoint.pt; test 519 never touched; norm_southwest_china only; window_bottleneck=True.'}
val_flags = {k: [cc.valid_kl(k + 1 + l, meta, CH) for l in range(RK_FULL)] for k in val_slots}

def evaluate_val(slots_for_val):
    model.eval()
    head.eval()
    t0 = time.time()
    n = len(slots_for_val)
    e = np.full((n, RK_FULL), np.nan, np.float64)
    with torch.inference_mode():
        for i, k in enumerate(slots_for_val):
            wf = load_history(k)
            background_forecast = load_background(k)
            background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
            directional_barriers, directional_barriers_moisture = list(zip(*[directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(RK_FULL)]))
            base35 = static_features_tensor(k)
            res = jc.rollout_joint(model, head, wf, background_forecast, background_with_drift, directional_barriers, directional_barriers_moisture, STATIC, base35, val_flags[k], RK_FULL)
            finals = res['finals']
            for l in range(RK_FULL):
                if val_flags[k][l]:
                    tn = X(int(k) + 1 + l)
                    e[i, l] = float(((finals[l] - tn) ** 2).mean().double().cpu())
            if (i + 1) % 100 == 0:
                el = time.time() - t0
                log(f'  val rollout {i + 1}/{n} ({el:.0f}s, eta {(n - i - 1) * el / (i + 1):.0f}s)')
    valid = ~np.isnan(e)
    cnt = valid.sum(0)
    per = np.sqrt(np.nansum(e, axis=0) / np.maximum(cnt, 1))
    pooled = float(np.sqrt((per ** 2).sum()))
    log(f'  VAL n={n} valid_pairs={int(valid.sum())}/{n * RK_FULL} pooled(sum_l)={pooled:.6f} per_lead={np.round(per, 4).tolist()} elapsed={time.time() - t0:.0f}s')
    return (pooled, per, int(valid.sum()))
best_val = 1000000000.0
best_step = -1
best_per_lead = None
best_state_stage1 = None
best_state_head = None
start_step = 0
rng_s = np.random.default_rng(SEED)
if os.path.exists(RESUME) and (not A.no_resume):
    st = torch.load(RESUME, map_location='cpu', weights_only=False)
    assert int(st.get('seed', -1)) == SEED, f"resume seed mismatch: {st.get('seed')} vs {SEED}"
    prev_steps = int(st.get('steps', -1))
    assert int(A.steps) >= prev_steps, f'resume steps regression: {prev_steps} vs {A.steps}'
    assert int(st.get('n_train_slots', len(train_slots))) == len(train_slots), 'resume train slot count mismatch'
    assert int(st.get('n_val_slots', len(val_slots))) == len(val_slots), 'resume val slot count mismatch'
    model.load_state_dict(st['stage1'])
    head.load_state_dict(st['head'])
    opt.load_state_dict(st['opt'])
    sched.load_state_dict(st['sch'])
    if prev_steps != int(A.steps):
        sched.T_max = int(A.steps)
        log(f'resume steps extended {prev_steps} -> {A.steps}: set sched.T_max={A.steps}')
    rng_s.bit_generator.state = st['rng_state']
    best_val = float(st['best_val'])
    best_step = int(st.get('best_step', -1))
    best_per_lead = st.get('best_val_per_lead')
    best_state_stage1 = st.get('best_state_stage1')
    best_state_head = st.get('best_state_head')
    start_step = int(st['step']) + 1
    log(f"resumed from {RESUME} step={st['step']} -> start_step={start_step} best_val={best_val:.6f} best_step={best_step} steps={prev_steps}->{A.steps}")
elif A.resume:
    log('--resume set but resume.pt does not exist; starting fresh')
else:
    log('no resume.pt; starting fresh from random init')
if os.path.exists(CKPT):
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    if float(ck.get('best_val', 1000000000.0)) < best_val - 1e-12:
        best_val = float(ck['best_val'])
        best_step = int(ck.get('best_step', -1))
        best_per_lead = ck.get('best_val_per_lead')
        best_state_stage1 = ck.get('stage1') or ck.get('best_stage1')
        best_state_head = ck.get('head') or ck.get('best_head')
        log(f'reconciled best_state from newer {CKPT}: best_val={best_val:.6f} best_step={best_step}')
w_l = torch.tensor([1.0 + 0.5 * l for l in range(RK_TRAIN)], device=DEV)
w_l = w_l / w_l.sum()
losses = []
losses_stage1 = []
losses_hd = []
t0 = time.time()
t_step_sum = 0.0
n_step_run = 0
model.train()
head.train()
for step in range(start_step, A.steps):
    t_step = time.time()
    ks = rng_s.choice(train_slots, size=min(A.batch, len(train_slots)))
    opt.zero_grad(set_to_none=True)
    total = 0.0
    total_stage1 = 0.0
    tot_hd = 0.0
    for k in ks:
        k = int(k)
        hist = load_history(k)
        background_forecast = load_background(k)
        background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
        directional_barriers, directional_barriers_moisture = list(zip(*[directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(RK_FULL)]))
        base35 = static_features_tensor(k)
        bl6 = background_forecast[0]
        pl = model(hist, background_with_drift[0][None], STATIC, lead=0, directional_barrier=directional_barriers[0][None], directional_barrier_moisture=directional_barriers_moisture[0][None])
        ev1 = (Xd(k + 1)[0] > thr).float()[None, None].repeat(1, 4, 1, 1)
        pen1 = 0.01 * torch.relu(pl['increment'].abs() - 4.0).mean()
        l_tot = 0.4 * (variant_loss(pl, X(k + 1)[None] - bl6[None], ev1) + pen1)
        w = hist
        lrs = 0.0
        l_head = 0.0
        for l in range(RK_TRAIN):
            st_o = jc.joint_lead_step(model, head, w, background_forecast, background_with_drift, directional_barriers, directional_barriers_moisture, STATIC, base35, l)
            pl = st_o['pl']
            bl6 = st_o['background_at_lead']
            evl = (Xd(k + 1 + l)[0] > thr).float()[None, None].repeat(1, 4, 1, 1)
            pen = 0.01 * torch.relu(pl['increment'].abs() - 4.0).mean()
            lrs = lrs + w_l[l] * (variant_loss(pl, X(k + 1 + l)[None] - bl6[None], evl) + pen)
            hl = F.smooth_l1_loss(st_o['final'], X(k + 1 + l)[None], beta=1.0)
            if l == 0:
                l_head = l_head + 0.4 * hl
            l_head = l_head + 0.6 * w_l[l] * hl
            stage1_value = st_o['stage1']
            w = torch.cat([w[:, 1:], stage1_value[:, None]], dim=1)
        slot_stage1 = l_tot + 0.6 * lrs
        total = total + (slot_stage1 + l_head)
        total_stage1 += float(slot_stage1.detach())
        tot_hd += float(l_head.detach())
    total = total / len(ks)
    total.backward()
    torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
    opt.step()
    sched.step()
    step_dt = time.time() - t_step
    t_step_sum += step_dt
    n_step_run += 1
    loss_v = float(total.item())
    if not math.isfinite(loss_v):
        raise SystemExit(f'FATAL: non-finite training loss at step {step}: {loss_v}')
    losses.append(loss_v)
    losses_stage1.append(total_stage1 / len(ks))
    losses_hd.append(tot_hd / len(ks))
    if (step + 1) % 100 == 0 or step + 1 == A.steps:
        log(f"step {step + 1}/{A.steps} loss(50) {np.mean(losses[-50:]):.4f} loss_stage1(50) {np.mean(losses_stage1[-50:]):.4f} loss_head(50) {np.mean(losses_hd[-50:]):.4f} it/s {(step + 1 - start_step) / max(time.time() - t0, 1e-09):.2f} sec/step {step_dt:.3f} lr_rest={opt.param_groups[1]['lr']:.3e} lr_headnet={opt.param_groups[2]['lr']:.3e}")
    if (step + 1) % A.val_every == 0 or step + 1 == A.steps:
        v, per, vn = evaluate_val(val_use_slots)
        model.train()
        head.train()
        improved = v < best_val - 1e-06
        if improved:
            best_val = float(v)
            best_step = int(step)
            best_per_lead = [float(x) for x in per]
            best_state_stage1 = state_to_cpu(model.state_dict())
            best_state_head = state_to_cpu(head.state_dict())
            payload = common_meta()
            payload.update({'stage1': best_state_stage1, 'head': best_state_head, 'best_stage1_state': best_state_stage1, 'best_head_state': best_state_head, 'step': int(step), 'best_val': float(best_val), 'best_step': int(best_step), 'best_val_per_lead': best_per_lead, 'val_valid_pairs': int(vn), 'val_metric': 'pooled=sqrt(sum_l mean_slots(e_l)) on val, 12-lead joint rollout final=b+inc+h, norm_southwest_china', 'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': land_mean, 'land_std': land_std})
            atomic_save(payload, CKPT)
            log(f'NEW BEST step={step} val={v:.6f} -> {CKPT}')
        else:
            log(f'val step={step} pooled={v:.6f} best={best_val:.6f} best_step={best_step}')
        resume_payload = {'stage1': state_to_cpu(model.state_dict()), 'head': state_to_cpu(head.state_dict()), 'opt': opt.state_dict(), 'sch': sched.state_dict(), 'rng_state': rng_s.bit_generator.state, 'step': int(step), 'best_val': float(best_val), 'best_step': int(best_step), 'best_val_per_lead': best_per_lead, 'best_state_stage1': best_state_stage1, 'best_state_head': best_state_head, 'seed': SEED, 'steps': int(A.steps), 'n_train_slots': len(train_slots), 'n_val_slots': len(val_use_slots), 'val_loss': float(v)}
        atomic_save(resume_payload, RESUME)
        log(f'saved resume step={step} -> {RESUME}')
if not os.path.exists(CKPT):
    raise SystemExit('FATAL: no checkpoint.pt was written')
log(f'train-only timing: steps_run={n_step_run} avg_step={t_step_sum / max(n_step_run, 1):.3f}s')
if DEV.startswith('cuda'):
    log(f'cuda max_mem_alloc={torch.cuda.max_memory_allocated() / 2 ** 30:.2f}GiB reserved={torch.cuda.max_memory_reserved() / 2 ** 30:.2f}GiB')
log(f'BEST checkpoint -> {CKPT} best_val={best_val:.6f} best_step={best_step} seed={SEED}')
log(f'JOINT-TRAIN-DONE elapsed={time.time() - t0:.0f}s')
