"""Train residual heads for the no-profile, no-land, no-mask, and no-zero ablations.
Inputs: Stage-1 pool, split files, normalization, and ablation choice.
Outputs: ablation head checkpoint and training logs."""
import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import common as cc
RK = 12
BATCH = 8
VAL_BATCH = 16
PATIENCE = 30
LVARS = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
ap = argparse.ArgumentParser(description='Train residual heads for the no-profile, no-land, no-mask, and no-zero ablations.')
ap.add_argument('--seed', type=int, default=1701, help='random seed')
ap.add_argument('--epochs', type=int, default=400, help='number of training epochs')
ap.add_argument('--outdir', default='', help='output directory')
ap.add_argument('--ablation', choices=['none', 'no_profiles', 'noland', 'nomask', 'nozero'], default='none', help='head ablation variant to run')
ap.add_argument('--train-slots-file', default=cc.TRAIN_SLOTS_FILE, help='training slot list JSON file')
ap.add_argument('--val-slots-file', default=cc.VAL_SLOTS_FILE, help='validation slot list JSON file')
ap.add_argument('--stage1-dir', default=cc.STAGE1_POOL, help='Stage-1 precomputed pool directory')
ap.add_argument('--norm-file', default=cc.NORM_FILE, help='normalization statistics file')
ap.add_argument('--limit-train', type=int, default=0, help='limit training slots')
ap.add_argument('--limit-val', type=int, default=0, help='limit validation slots')
ap.add_argument('--cpu', action='store_true', help='run on CPU')
ap.add_argument('--resume', action='store_true', help='resume from existing checkpoint')
ap.add_argument('--no-resume', action='store_true', help='disable resume from existing output')
A = ap.parse_args()
ABL = str(A.ablation)
ABL_CIN = {'none': 47, 'no_profiles': 21, 'noland': 38, 'nomask': 46, 'nozero': 47}
CIN = ABL_CIN[ABL]
if not A.outdir:
    A.outdir = f'{cc.DATA_ROOT}/ablation/head_{ABL}_seed{A.seed}'
DEV = 'cpu' if A.cpu else 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = int(A.seed)
OUTDIR = A.outdir
CKPT = os.path.join(OUTDIR, 'checkpoint.pt')
CKPT_BEST = os.path.join(OUTDIR, 'checkpoint_best.pt')
CKPT_FINAL = os.path.join(OUTDIR, 'checkpoint_final.pt')
RESUME = os.path.join(OUTDIR, 'resume.pt')
os.makedirs(OUTDIR, exist_ok=True)

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

def state_to_cpu(state):
    return {k: v.detach().cpu().clone() for k, v in state.items()}

def atomic_save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)
log(f'train_head_ablation start pid={os.getpid()} host={os.uname().nodename} threads={torch.get_num_threads()} torch={torch.__version__} cuda={torch.cuda.is_available()} dev={DEV} seed={SEED} epochs={A.epochs} ablation={ABL} cin={CIN} outdir={OUTDIR}')
meta = cc.load_meta()
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
CH = np.load(cc.ALL_DATA, mmap_mode='r')
train_all = cc.load_slots(A.train_slots_file)
val_all = cc.load_slots(A.val_slots_file)
assert len(train_all) == 1024, f'train slot file must contain 1024 slots, got {len(train_all)}'
assert len(val_all) == 428, f'val slot file must contain 428 slots, got {len(val_all)}'
assert len(set(train_all) & set(val_all)) == 0, 'train/val overlap'
assert max((cc.slot_datetime(k, meta) for k in train_all)) < min((cc.slot_datetime(k, meta) for k in val_all)), 'train/val time order violated'
log(f'split validated: train_file_n={len(train_all)} val_file_n={len(val_all)} overlap=0 strict_time_order=True; test 519 NOT LOADED')
log(f'train_slots_file={A.train_slots_file}')
log(f'val_slots_file={A.val_slots_file}')
if os.path.abspath(A.norm_file) == os.path.abspath(cc.NORM_FILE):
    norm = cc.ensure_norm(verbose=False)
else:
    with open(A.norm_file, 'r', encoding='utf-8') as f:
        norm = json.load(f)
    cc._validate_norm_object(norm, require_scope=True)
log(f"norm_file={A.norm_file} scope={norm.get('scope')} n_slots={norm.get('n_slots')}")
norm_mu32 = np.asarray(norm['mu'], dtype=np.float32).reshape(6, 1, 1)
norm_sd32 = np.asarray(norm['sd'], dtype=np.float32).reshape(6, 1, 1)
LAND_MM = {y: [np.load(f'{cc.LAND}/{v}_{y}.npy', mmap_mode='r') for v in LVARS] for y in range(2016, 2021)}

def land_day_index(ds):
    y = int(ds[:4])
    doy = (dt.date(y, int(ds[4:6]), int(ds[6:8])) - dt.date(y, 1, 1)).days
    return (y, doy)

def land_raw(ds, hh):
    y, doy = land_day_index(ds)
    idx = doy * 4 + int(hh) // 6
    ms = LAND_MM.get(y)
    if ms is None:
        return (np.full((8, 121, 121), np.nan, 'float32'), np.zeros((121, 121), 'float32'))
    blocks = [np.array(m[idx], 'float32') if idx < m.shape[0] else np.full((121, 121), np.nan, 'float32') for m in ms]
    b = np.stack(blocks)
    return (b, np.isfinite(b).all(axis=0).astype('float32'))

def valid_kl(kl):
    return cc.valid_kl(kl, meta, CH)

def truth_n_np(kl):
    kl = int(kl)
    d, p = divmod(kl, 4)
    raw = np.asarray(CH[d, :, p], dtype=np.float32)
    return ((raw - norm_mu32) / norm_sd32).astype(np.float32)

def truth_ch_n(kl, ch):
    kl = int(kl)
    d, p = divmod(kl, 4)
    raw = np.asarray(CH[d, ch, p], dtype=np.float32)
    return (raw - float(norm_mu32[ch, 0, 0])) / float(norm_sd32[ch, 0, 0])
profile_sum = np.zeros(26, dtype=np.float64)
profile_sum_sq = np.zeros(26, dtype=np.float64)
profile_count = 0
for k in train_all:
    a = np.load(cc.profiles_path(k, meta)).astype(np.float32).reshape(26, -1)
    profile_sum += a.sum(axis=1, dtype=np.float64)
    profile_sum_sq += np.square(a, dtype=np.float64).sum(axis=1)
    profile_count += a.shape[1]
assert profile_count > 0
mean64 = profile_sum / profile_count
std64 = np.sqrt(np.maximum(profile_sum_sq / profile_count - mean64 * mean64, 1e-12))
profiles_mean = mean64.astype(np.float32)
profiles_std = std64.astype(np.float32)
assert np.isfinite(profiles_mean).all() and np.isfinite(profiles_std).all() and (profiles_std > 0).all()
lm_s = np.zeros(8, dtype=np.float64)
lm_q = np.zeros(8, dtype=np.float64)
lm_n = np.zeros(8, dtype=np.float64)
for k in train_all:
    d = min(int(k) // 4, N - 1)
    hh = ('00', '06', '12', '18')[int(k) % 4]
    a, _ = land_raw(days[d], hh)
    fin = np.isfinite(a)
    a0 = np.where(fin, a, 0.0).astype(np.float64)
    lm_s += a0.sum(axis=(1, 2))
    lm_q += np.square(a0).sum(axis=(1, 2))
    lm_n += fin.sum(axis=(1, 2))
assert (lm_n > 0).all()
land_mean64 = lm_s / np.maximum(lm_n, 1.0)
land_std64 = np.sqrt(np.maximum(lm_q / np.maximum(lm_n, 1.0) - land_mean64 ** 2, 1e-12))
land_mean = land_mean64.astype(np.float32)
land_std = land_std64.astype(np.float32)
log(f'stats computed on FULL {len(train_all)} train slots only: land_mean[0]={land_mean[0]:.4f} land_std[0]={land_std[0]:.4f} profiles_mean[0]={profiles_mean[0]:.6g} profiles_std[0]={profiles_std[0]:.6g}')
train_pairs_all = [(k, l) for k in train_all for l in range(RK) if valid_kl(k + 1 + l)]
assert len(train_pairs_all) > 0
target_counts = Counter((k + 1 + l for k, l in train_pairs_all))
s0 = q0 = s3 = q3 = 0.0
n_tot = 0
for kl, cnt in sorted(target_counts.items()):
    a0 = truth_ch_n(kl, 0).astype(np.float64)
    a3 = truth_ch_n(kl, 3).astype(np.float64)
    s0 += cnt * float(a0.sum())
    q0 += cnt * float(np.square(a0).sum())
    s3 += cnt * float(a3.sum())
    q3 += cnt * float(np.square(a3).sum())
    n_tot += cnt * a0.size
m0 = s0 / n_tot
sd0 = math.sqrt(max((q0 - s0 * s0 / n_tot) / (n_tot - 1), 0.0))
m3 = s3 / n_tot
sd3 = math.sqrt(max((q3 - s3 * s3 / n_tot) / (n_tot - 1), 0.0))
thr_t = float(m0 + 2.0 * sd0)
thr_q = float(m3 + 2.0 * sd3)
log(f'tail thresholds from FULL 1024 train slots: pairs={len(train_pairs_all)} unique_targets={len(target_counts)} t850_mean={m0:.6f} std={sd0:.6f} thr={thr_t:.6f} | q850_mean={m3:.6f} std={sd3:.6f} thr={thr_q:.6f}; elements={n_tot}')
train_slots = train_all[:A.limit_train] if A.limit_train > 0 else list(train_all)
val_slots = val_all[:A.limit_val] if A.limit_val > 0 else list(val_all)
assert len(train_slots) > 0 and len(val_slots) > 0
assert len(set(train_slots) & set(val_slots)) == 0
for k in train_slots + val_slots:
    sp = os.path.join(A.stage1_dir, f'slot_{k}.npz')
    assert os.path.exists(sp), f'missing stage1 slot: {sp}'
    assert os.path.exists(cc.profiles_path(k, meta)), f'missing profiles: {cc.profiles_path(k, meta)}'
train_pairs = [(k, l) for k in train_slots for l in range(RK) if valid_kl(k + 1 + l)]
val_pairs = [(k, l) for k in val_slots for l in range(RK) if valid_kl(k + 1 + l)]
assert len(train_pairs) > 0 and len(val_pairs) > 0
log(f'selected train_slots={len(train_slots)} train_pairs={len(train_pairs)} | val_slots={len(val_slots)} val_pairs={len(val_pairs)} | limit_train={A.limit_train} limit_val={A.limit_val}')
profiles_mean3 = profiles_mean.reshape(26, 1, 1)
profiles_std3 = profiles_std.reshape(26, 1, 1)
land_mean3 = land_mean.reshape(8, 1, 1)
land_std3 = land_std.reshape(8, 1, 1)

def build_pair_cache(pairs, tag, dtype, dev):
    n = len(pairs)
    elem = torch.empty((), dtype=dtype).element_size()
    x_bytes = n * CIN * 121 * 121 * elem
    y_bytes = n * 6 * 121 * 121 * elem
    log(f'[{tag}] allocating pair cache on {dev}: pairs={n} dtype={dtype} X={x_bytes / 2 ** 30:.2f}GiB Y={y_bytes / 2 ** 30:.2f}GiB')
    Xc = torch.empty((n, CIN, 121, 121), dtype=dtype, device=dev)
    Yc = torch.empty((n, 6, 121, 121), dtype=dtype, device=dev)
    Wc = torch.empty((n,), dtype=torch.float32, device=dev)
    byk = defaultdict(list)
    for idx, (k, l) in enumerate(pairs):
        byk[int(k)].append((idx, int(l)))
    t0 = time.time()
    for si, (k, items) in enumerate(byk.items()):
        z = np.load(os.path.join(A.stage1_dir, f'slot_{k}.npz'))
        d1 = z['d1']
        background_forecast = z['bg6']
        assert tuple(d1.shape) == (RK, 6, 121, 121) and d1.dtype == np.float16, (k, d1.shape, d1.dtype)
        assert tuple(background_forecast.shape) == (RK, 6, 121, 121) and background_forecast.dtype == np.float16, (k, background_forecast.shape, background_forecast.dtype)
        d, p = divmod(k, 4)
        profiles_raw = np.load(cc.profiles_path(k, meta)).astype(np.float32).reshape(26, 121, 121)
        profiles_norm = ((profiles_raw - profiles_mean3) / profiles_std3).astype(np.float32)
        b_raw, valid_land = land_raw(days[d], f'{int(hours[p]):02d}')
        bn = np.nan_to_num((np.nan_to_num(b_raw) - land_mean3) / land_std3, nan=0.0).astype(np.float32)
        land_in = np.concatenate([bn, valid_land[None]], axis=0).astype(np.float32)
        if ABL == 'no_profiles':
            additional = land_in
        elif ABL == 'noland':
            additional = profiles_norm
        elif ABL == 'nomask':
            additional = np.concatenate([profiles_norm, bn], axis=0).astype(np.float32)
        else:
            additional = np.concatenate([profiles_norm, land_in], axis=0).astype(np.float32)
        base = torch.from_numpy(additional.astype(np.float32))
        for idx, l in items:
            d1l = torch.from_numpy(d1[l].astype(np.float32))
            background_lead = torch.from_numpy(background_forecast[l].astype(np.float32))
            x = torch.cat([d1l, background_lead, base], dim=0)
            assert tuple(x.shape) == (CIN, 121, 121), tuple(x.shape)
            tn = torch.from_numpy(truth_n_np(k + 1 + l))
            y = tn - (d1l + background_lead)
            Xc[idx].copy_(x)
            Yc[idx].copy_(y)
            w = 1.0
            if float(tn[0].mean()) > thr_t:
                w += 3.0
            if float(tn[3].mean()) > thr_q:
                w += 3.0
            Wc[idx] = w
        if (si + 1) % 100 == 0 or si + 1 == len(byk):
            el = time.time() - t0
            log(f'[{tag}] cache build slots {si + 1}/{len(byk)} ({el:.0f}s) pairs_ready={sum((len(v) for v in list(byk.values())[:si + 1]))}')
        del z, d1, background_forecast, base
    log(f'[{tag}] pair cache built pairs={n} bytes={(x_bytes + y_bytes) / 2 ** 30:.2f}GiB elapsed={time.time() - t0:.0f}s')
    return (Xc, Yc, Wc)
X_train, Y_train, W_train = build_pair_cache(train_pairs, 'train', torch.float16, DEV)
X_val, Y_val, W_val = build_pair_cache(val_pairs, 'val', torch.float32, 'cpu')
log(f'cache policy: train X/Y dtype=float16 dev={DEV} W_train dtype=float32 dev={DEV} (cast to fp32 per train batch); val X/Y/W dtype=float32 dev=cpu (moved to {DEV} per val batch, VAL_BATCH={VAL_BATCH})')
if DEV.startswith('cuda'):
    torch.cuda.synchronize()
    log(f'cuda memory after pair caches: allocated={torch.cuda.memory_allocated() / 2 ** 30:.2f}GiB reserved={torch.cuda.memory_reserved() / 2 ** 30:.2f}GiB')
norm_sha = cc.sha256_file(A.norm_file)

class Head(nn.Module):

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))
        if ABL != 'nozero':
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)

def common_meta():
    return {'cin': CIN, 'seed': SEED, 'ablation': ABL, 'epochs': int(A.epochs), 'T_max': int(A.epochs), 'batch': BATCH, 'patience': PATIENCE, 'train_slots_file': A.train_slots_file, 'val_slots_file': A.val_slots_file, 'n_train_slots_file': 1024, 'n_val_slots_file': 428, 'n_train_slots_used': len(train_slots), 'n_val_slots_used': len(val_slots), 'n_train_pairs': len(train_pairs), 'n_val_pairs': len(val_pairs), 'train_limit': int(A.limit_train), 'limit_val': int(A.limit_val), 'stage1_dir': A.stage1_dir, 'stage1_ckpt': cc.STAGE1_CKPT, 'norm_file': A.norm_file, 'norm_sha256': norm_sha, 'norm_scope': norm.get('scope'), 'norm_n_slots': norm.get('n_slots'), 'stats_scope': 'profiles_mean/std, land_mean/std, tail thresholds: ONLY full 1024 train slots', 'tail_thr_t850': float(thr_t), 'tail_thr_q850': float(thr_q), 'tail_weights': 'w=1+3 if mean(tn[t850])>thr_t; +3 if mean(tn[q850])>thr_q', 'loss': 'weighted smooth_l1 (beta=1) over normalized residual truth-(bg+d1)', 'optimizer': 'AdamW lr=3e-4 wd=1e-5', 'scheduler': 'CosineAnnealingLR T_max=epochs', 'zero_init_last': bool(ABL != 'nozero'), 'cpu_forced': bool(A.cpu), 'test_slots_used': False, 'test_slots_loaded': False, 'protocol_rules': 'train=1024 chronological, val=428 chronological, no test use; norm_southwest_china only; stats/tail thresholds train-only; seed before Head; checkpoint.pt/checkpoint_best.pt = best val; checkpoint_final.pt separate'}
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
head = Head(CIN).to(DEV)
opt = torch.optim.AdamW(head.parameters(), lr=0.0003, weight_decay=1e-05)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=A.epochs)
log(f'torch.manual_seed({SEED}) called BEFORE Head({CIN}) construction; ablation={ABL} head_params={sum((p.numel() for p in head.parameters()))} cin={CIN} dev={DEV}')
log(f'opt=AdamW lr=3e-4 wd=1e-5 sched=CosineAnnealingLR(T_max=epochs) batch={BATCH} val_batch={VAL_BATCH} clip=1.0')
best_val = 1000000000.0
pat = 0
best_ep = -1
best_state = None
start_ep = 0
if os.path.exists(RESUME) and (not A.no_resume):
    st = torch.load(RESUME, map_location='cpu', weights_only=False)
    assert int(st.get('seed', -1)) == SEED, f"resume seed mismatch: {st.get('seed')} vs {SEED}"
    assert int(st.get('cin', CIN)) == CIN, 'resume cin mismatch'
    assert str(st.get('ablation', 'none')) == ABL
    assert int(st.get('T_max', A.epochs)) == int(A.epochs), 'resume T_max mismatch'
    assert int(st.get('n_train_pairs', len(train_pairs))) == len(train_pairs), 'resume train pair count mismatch'
    assert int(st.get('n_val_pairs', len(val_pairs))) == len(val_pairs), 'resume val pair count mismatch'
    head.load_state_dict(st['head'])
    opt.load_state_dict(st['opt'])
    sch.load_state_dict(st['sch'])
    rng.bit_generator.state = st['rng_state']
    best_val = float(st['best_val'])
    pat = int(st.get('pat', 0))
    best_state = st.get('best_state')
    best_ep = int(st.get('best_ep', -1))
    start_ep = int(st['ep']) + 1
    log(f"resumed {RESUME}: ep={st['ep']} -> start_ep={start_ep} best_val={best_val:.6f} best_ep={best_ep} pat={pat} best_state_present={best_state is not None}")
elif A.resume:
    log('--resume set but resume.pt absent; starting fresh')
for ckp in (CKPT_BEST, CKPT):
    if os.path.exists(ckp):
        ck = torch.load(ckp, map_location='cpu', weights_only=False)
        if best_state is None or float(ck.get('best_val', 1000000000.0)) < best_val - 1e-12:
            best_val = float(ck.get('best_val', 1000000000.0))
            best_ep = int(ck.get('best_ep', ck.get('epoch', -1)))
            best_state = ck.get('best_state') or ck.get('head')
            log(f'reconciled best_state from {ckp}: best_val={best_val:.6f} best_ep={best_ep}')

def evaluate_val():
    head.eval()
    tot = 0.0
    wsum = 0.0
    with torch.inference_mode():
        for i in range(0, len(val_pairs), VAL_BATCH):
            idx = torch.arange(i, min(i + VAL_BATCH, len(val_pairs)), dtype=torch.long)
            xb = X_val[idx].to(DEV, dtype=torch.float32)
            yb = Y_val[idx].to(DEV, dtype=torch.float32)
            wb = W_val[idx].to(DEV)
            per = F.smooth_l1_loss(head(xb), yb, reduction='none').mean(dim=(1, 2, 3))
            tot += float((per * wb).sum().double().cpu())
            wsum += float(wb.sum().double().cpu())
            del xb, yb, wb, per
    if DEV.startswith('cuda'):
        torch.cuda.empty_cache()
    head.train()
    return tot / max(wsum, 1e-12)
assert A.epochs > 0, 'epochs must be positive'
last_val = None
last_ep = start_ep - 1
for ep in range(start_ep, A.epochs):
    head.train()
    order = rng.permutation(len(train_pairs))
    tot_sum = 0.0
    wsum = 0.0
    t_ep = time.time()
    nb = (len(train_pairs) + BATCH - 1) // BATCH
    for bi, i in enumerate(range(0, len(train_pairs), BATCH)):
        idx = torch.as_tensor(order[i:i + BATCH], dtype=torch.long)
        xb = X_train[idx].to(DEV, dtype=torch.float32)
        yb = Y_train[idx].to(DEV, dtype=torch.float32)
        wb = W_train[idx].to(DEV)
        pred = head(xb)
        per = F.smooth_l1_loss(pred, yb, reduction='none').mean(dim=(1, 2, 3))
        wb_sum = wb.sum()
        loss = (per * wb).sum() / wb_sum
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        tot_sum += float((per.detach() * wb).sum().double().cpu())
        wsum += float(wb_sum.double().cpu())
        if (bi + 1) % 200 == 0 or bi + 1 == nb:
            el = time.time() - t_ep
            log(f"ep {ep} batch {bi + 1}/{nb} ({el:.0f}s, eta {(nb - bi - 1) * el / (bi + 1):.0f}s) loss {tot_sum / max(wsum, 1e-12):.6f} lr {opt.param_groups[0]['lr']:.3e}")
        del xb, yb, wb, pred, per, loss
    sch.step()
    train_loss = tot_sum / max(wsum, 1e-12)
    v = evaluate_val()
    if not math.isfinite(v):
        raise SystemExit(f'FATAL: non-finite val loss at ep {ep}: {v}')
    last_val = float(v)
    last_ep = int(ep)
    improved = v < best_val - 1e-06
    if improved:
        best_val = float(v)
        pat = 0
        best_ep = int(ep)
        best_state = state_to_cpu(head.state_dict())
        payload = common_meta()
        payload.update({'head': best_state, 'best_state': best_state, 'epoch': int(ep), 'best_ep': int(best_ep), 'best_val': float(best_val), 'val_loss': float(v), 'train_loss': float(train_loss), 'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': land_mean, 'land_std': land_std, 'tail_thr_t850': float(thr_t), 'tail_thr_q850': float(thr_q)})
        atomic_save(payload, CKPT)
        atomic_save(payload, CKPT_BEST)
    else:
        pat += 1
    log(f"ep {ep} train_loss {train_loss:.6f} val_loss {v:.6f} lr {opt.param_groups[0]['lr']:.3e} best_val {best_val:.6f} best_ep {best_ep} pat {pat} improved {int(improved)} ep_time {time.time() - t_ep:.0f}s")
    save_now = (ep + 1) % 10 == 0 or ep == A.epochs - 1 or (not improved and pat >= PATIENCE)
    if save_now:
        resume_payload = {'head': state_to_cpu(head.state_dict()), 'opt': opt.state_dict(), 'sch': sch.state_dict(), 'rng_state': rng.bit_generator.state, 'best_val': float(best_val), 'best_ep': int(best_ep), 'best_state': best_state, 'pat': int(pat), 'ep': int(ep), 'seed': SEED, 'cin': CIN, 'ablation': ABL, 'T_max': int(A.epochs), 'epochs': int(A.epochs), 'n_train_pairs': len(train_pairs), 'n_val_pairs': len(val_pairs), 'val_loss': float(v)}
        atomic_save(resume_payload, RESUME)
        log(f'saved resume ep {ep} -> {RESUME}')
    if not improved and pat >= PATIENCE:
        log(f'early stop ep {ep} (patience={PATIENCE})')
        break
if not os.path.exists(CKPT) or not os.path.exists(CKPT_BEST):
    raise SystemExit(f'FATAL: best checkpoint files missing: {CKPT} / {CKPT_BEST}')
final_state = state_to_cpu(head.state_dict())
final_payload = common_meta()
final_payload.update({'head': final_state, 'final_state': final_state, 'epoch': int(last_ep), 'best_ep': int(best_ep), 'best_val': float(best_val), 'final_val': None if last_val is None else float(last_val), 'is_best': False, 'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': land_mean, 'land_std': land_std, 'tail_thr_t850': float(thr_t), 'tail_thr_q850': float(thr_q)})
atomic_save(final_payload, CKPT_FINAL)
log(f'BEST checkpoints kept untouched: {CKPT} and {CKPT_BEST} best_val={best_val:.6f} best_ep={best_ep}')
log(f'separate final checkpoint -> {CKPT_FINAL} ep={last_ep} final_val={last_val}')
log(f'HEAD-TRAIN-DONE seed={SEED} best_val={best_val:.6f} best_ep={best_ep} outdir={OUTDIR}')
