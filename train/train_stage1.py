"""Train the first-stage corrector on the chronological southwest China split.
Inputs: split files, five-year archive, static features, and configuration.
Outputs: Stage-1 checkpoint and training logs."""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
import common as cc
from barrier_backbone import BarrierBackbone
from terrain_backbone import WindowAttentionBlock
from losses import variant_loss
RK_TRAIN = 8
RK_FULL = 12
WIDTH = 128
BATCH_DEFAULT = 4
ap = argparse.ArgumentParser(description='Train the first-stage corrector on the chronological southwest China split.')
ap.add_argument('--seed', type=int, default=1701, help='random seed')
ap.add_argument('--steps', type=int, default=8000, help='training steps')
ap.add_argument('--batch', type=int, default=BATCH_DEFAULT, help='mini-batch size')
ap.add_argument('--lr-head', type=float, default=0.0001, help='learning rate for head parameters')
ap.add_argument('--lr-rest', type=float, default=1e-05, help='learning rate for backbone parameters')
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
    A.out = f'{cc.CKPT_ROOT}/stage1_seed{A.seed}'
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
log(f'train_stage1 start pid={os.getpid()} torch={torch.__version__} cuda={torch.cuda.is_available()} dev={DEV} seed={SEED} steps={A.steps}')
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

def build_model():
    m = BarrierBackbone(LUT, 'S', history_steps=4, state_channels=6, global_channels=12, static_channels=3, terrain_feature_channels=6, width=WIDTH, heads=8, use_sfilm=True, use_terrain_features=False, use_enc1_attn=False, window_bottleneck=True, up_bilinear=True, binned_bins=0, use_lead_film=True)
    assert m.window_bottleneck is True, 'window_bottleneck must be True'
    assert isinstance(m.enc2[-1], WindowAttentionBlock), 'enc2 attention is not WindowAttentionBlock'
    m._mu, m._sd = (mu, sd)
    return m
torch.manual_seed(SEED)
model = build_model().to(DEV)
log(f'torch.manual_seed({SEED}) called BEFORE model construction; init=random_from_scratch (random initialization); window_bottleneck=True; enc2_last={type(model.enc2[-1]).__name__}; params={sum((p.numel() for p in model.parameters())) / 1000000.0:.2f}M')
if A.quick_run:
    model.eval()
    sk = train_slots[0]
    w0 = load_history(sk)
    background_forecast = load_background(sk)
    background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
    directional_barriers, directional_barriers_moisture = list(zip(*[directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(RK_FULL)]))
    with torch.inference_mode():
        pl = model(w0, background_with_drift[0][None], STATIC, lead=0, directional_barrier=directional_barriers[0][None], directional_barrier_moisture=directional_barriers_moisture[0][None])
    inc = pl['increment']
    assert tuple(inc.shape) == (1, 6, 121, 121), tuple(inc.shape)
    assert bool(torch.isfinite(inc).all()), 'non-finite quick-run increment'
    log(f'STAGE1-QUICK-RUN-OK slot={sk} dev={DEV} window_bottleneck=True init=random_from_scratch inc_shape={tuple(inc.shape)} inc_absmean={float(inc.abs().mean()):.6f}')
    sys.exit(0)
pg_head, pg_rest = ([], [])
for n_, p_ in model.named_parameters():
    if 'pgg' in n_ or 'prob_proj' in n_ or 'global' in n_ or ('increment_head' in n_):
        pg_head.append(p_)
    else:
        pg_rest.append(p_)
opt = torch.optim.AdamW([{'params': pg_head, 'lr': A.lr_head}, {'params': pg_rest, 'lr': A.lr_rest}], weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=A.steps)
log(f'opt AdamW lr_head={A.lr_head} lr_rest={A.lr_rest} wd=0.01 sched=Cosine(T_max={A.steps}) head_params={sum((p.numel() for p in pg_head))} rest_params={sum((p.numel() for p in pg_rest))}')
OUTDIR = A.out
CKPT = os.path.join(OUTDIR, 'checkpoint.pt')
CKPT_BEST = os.path.join(OUTDIR, 'checkpoint_best.pt')
RESUME = os.path.join(OUTDIR, 'resume.pt')
norm_sha = cc.sha256_file(cc.NORM_FILE)

def common_meta():
    return {'variant': 'S', 'seed': SEED, 'steps': int(A.steps), 'init': 'random_from_scratch', 'base_checkpoint': None, 'window_bottleneck': True, 'train_window_bottleneck': True, 'precompute_window_bottleneck': True, 'static_attention_mismatch_fixed': True, 'norm_file': cc.NORM_FILE, 'norm_scope': norm.get('scope'), 'norm_sha256': norm_sha, 'train_slots_file': splits['train_file'], 'val_slots_file': splits['val_file'], 'test_slots_file': splits['test_file'], 'test_slots_used': False, 'n_train_slots_file': 1024, 'n_train_slots_used': len(train_slots), 'n_val_slots_file': 428, 'n_val_slots_used': len(val_use_slots), 'train_limit': int(A.train_limit), 'val_limit': int(A.val_limit), 'static_hash': static_hash, 'thr_t850_p90': float(thr), 'hyperparams': {'history_steps': 4, 'state_channels': 6, 'global_channels': 12, 'static_channels': 3, 'terrain_feature_channels': 6, 'width': WIDTH, 'heads': 8, 'use_sfilm': True, 'use_terrain_features': False, 'use_enc1_attn': False, 'window_bottleneck': True, 'up_bilinear': True, 'binned_bins': 0, 'use_lead_film': True, 'batch': int(A.batch), 'lr_head': float(A.lr_head), 'lr_rest': float(A.lr_rest), 'optimizer': 'AdamW', 'weight_decay': 0.01, 'scheduler': 'CosineAnnealingLR', 'T_max': int(A.steps), 'rk_train': RK_TRAIN, 'rk_eval': RK_FULL, 'clip_grad_norm': 1.0, 'loss': '0.4*(lead0_variant_loss+pen) + 0.6*sum_l w_l*(variant_loss+pen), w_l prop. 1+0.5*l', 'penalty': '0.01*relu(|increment|-4).mean()'}, 'recipe': 'Stage-1 S arm from random init; ONLY 1024 chronological train slots are trained; val 428 is monitor/best-selection only; norm_southwest_china only; window_bottleneck=True in both training and precompute; checkpoint.pt stores best val-428 state atomically.'}
val_flags = {k: [cc.valid_kl(k + 1 + l, meta, CH) for l in range(RK_FULL)] for k in val_slots}

def evaluate_val(slots_for_val):
    model.eval()
    t0 = time.time()
    n = len(slots_for_val)
    e = np.full((n, RK_FULL), np.nan, np.float64)
    with torch.inference_mode():
        for i, k in enumerate(slots_for_val):
            wf = load_history(k)
            background_forecast = load_background(k)
            background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
            directional_barriers, directional_barriers_moisture = list(zip(*[directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(RK_FULL)]))
            for l in range(RK_FULL):
                kl = int(k) + 1 + l
                if val_flags[k][l]:
                    pl = model(wf, background_with_drift[min(l, 11)][None], STATIC, lead=l, directional_barrier=directional_barriers[min(l, 11)][None], directional_barrier_moisture=directional_barriers_moisture[min(l, 11)][None])
                    inc = pl['increment'].float()
                    if inc.dim() == 4:
                        inc = inc[0]
                    nf = background_forecast[min(l, 11)] + inc
                    tn = X(kl)
                    e[i, l] = float(((nf - tn) ** 2).mean().double().cpu())
                else:
                    nf = background_forecast[min(l, 11)]
                wf = torch.cat([wf[:, 1:], nf[None, None]], dim=1)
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
best_state = None
start_step = 0
rng_s = np.random.default_rng(SEED)
if os.path.exists(RESUME) and (not A.no_resume):
    st = torch.load(RESUME, map_location='cpu', weights_only=False)
    assert int(st.get('seed', -1)) == SEED, f"resume seed mismatch: {st.get('seed')} vs {SEED}"
    assert int(st.get('steps', -1)) == int(A.steps), f"resume steps mismatch: {st.get('steps')} vs {A.steps}"
    assert int(st.get('n_train_slots', len(train_slots))) == len(train_slots), 'resume train slot count mismatch'
    assert int(st.get('n_val_slots', len(val_slots))) == len(val_slots), 'resume val slot count mismatch'
    model.load_state_dict(st['model'])
    opt.load_state_dict(st['opt'])
    sched.load_state_dict(st['sch'])
    rng_s.bit_generator.state = st['rng_state']
    best_val = float(st['best_val'])
    best_step = int(st.get('best_step', -1))
    best_per_lead = st.get('best_val_per_lead')
    best_state = st.get('best_state')
    start_step = int(st['step']) + 1
    log(f"resumed from {RESUME} step={st['step']} -> start_step={start_step} best_val={best_val:.6f} best_step={best_step}")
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
        best_state = ck.get('best_state') or ck.get('model')
        log(f'reconciled best_state from newer {CKPT}: best_val={best_val:.6f} best_step={best_step}')
w_l = torch.tensor([1.0 + 0.5 * l for l in range(RK_TRAIN)], device=DEV)
w_l = w_l / w_l.sum()
losses = []
t0 = time.time()
model.train()
for step in range(start_step, A.steps):
    ks = rng_s.choice(train_slots, size=min(A.batch, len(train_slots)))
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for k in ks:
        k = int(k)
        hist = load_history(k)
        background_forecast = load_background(k)
        background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
        directional_barriers, directional_barriers_moisture = list(zip(*[directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(RK_FULL)]))
        bl6 = background_forecast[0]
        pl = model(hist, background_with_drift[0][None], STATIC, lead=0, directional_barrier=directional_barriers[0][None], directional_barrier_moisture=directional_barriers_moisture[0][None])
        ev1 = (Xd(k + 1)[0] > thr).float()[None, None].repeat(1, 4, 1, 1)
        pen1 = 0.01 * torch.relu(pl['increment'].abs() - 4.0).mean()
        l_tot = 0.4 * (variant_loss(pl, X(k + 1)[None] - bl6[None], ev1) + pen1)
        w = hist
        lrs = 0.0
        for l in range(RK_TRAIN):
            bl6 = background_forecast[min(l, 11)]
            pl = model(w, background_with_drift[min(l, 11)][None], STATIC, lead=l, directional_barrier=directional_barriers[min(l, 11)][None], directional_barrier_moisture=directional_barriers_moisture[min(l, 11)][None])
            evl = (Xd(k + 1 + l)[0] > thr).float()[None, None].repeat(1, 4, 1, 1)
            pen = 0.01 * torch.relu(pl['increment'].abs() - 4.0).mean()
            lrs = lrs + w_l[l] * (variant_loss(pl, X(k + 1 + l)[None] - bl6[None], evl) + pen)
            nf = bl6 + pl['increment'].float()
            w = torch.cat([w[:, 1:], nf[:, None]], dim=1)
        total = total + (l_tot + 0.6 * lrs)
    total = total / len(ks)
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    losses.append(float(total.item()))
    if (step + 1) % 100 == 0 or step + 1 == A.steps:
        log(f"step {step + 1}/{A.steps} loss(50) {np.mean(losses[-50:]):.4f} it/s {(step + 1 - start_step) / max(time.time() - t0, 1e-09):.2f} lr_rest={opt.param_groups[1]['lr']:.3e}")
    if (step + 1) % A.val_every == 0 or step + 1 == A.steps:
        v, per, vn = evaluate_val(val_use_slots)
        model.train()
        improved = v < best_val - 1e-06
        if improved:
            best_val = float(v)
            best_step = int(step)
            best_per_lead = [float(x) for x in per]
            best_state = state_to_cpu(model.state_dict())
            payload = common_meta()
            payload.update({'model': best_state, 'best_state': best_state, 'step': int(step), 'best_val': float(best_val), 'best_step': int(best_step), 'best_val_per_lead': best_per_lead, 'val_valid_pairs': int(vn), 'val_metric': 'pooled=sqrt(sum_l mean_slots(e_l)) on val, norm_southwest_china'})
            atomic_save(payload, CKPT)
            atomic_save(payload, CKPT_BEST)
            log(f'NEW BEST step={step} val={v:.6f} -> {CKPT} (and checkpoint_best.pt)')
        else:
            log(f'val step={step} pooled={v:.6f} best={best_val:.6f} best_step={best_step}')
        resume_payload = {'model': state_to_cpu(model.state_dict()), 'opt': opt.state_dict(), 'sch': sched.state_dict(), 'rng_state': rng_s.bit_generator.state, 'step': int(step), 'best_val': float(best_val), 'best_step': int(best_step), 'best_val_per_lead': best_per_lead, 'best_state': best_state, 'seed': SEED, 'steps': int(A.steps), 'n_train_slots': len(train_slots), 'n_val_slots': len(val_use_slots)}
        atomic_save(resume_payload, RESUME)
        log(f'saved resume step={step} -> {RESUME}')
if not os.path.exists(CKPT):
    raise SystemExit('FATAL: no checkpoint.pt was written')
log(f'BEST checkpoint -> {CKPT} best_val={best_val:.6f} best_step={best_step} seed={SEED}')
log(f'STAGE1-TRAIN-DONE elapsed={time.time() - t0:.0f}s')
