"""Train the 47-channel single-stage model from scratch.
Inputs: split files, archives, static features, and configuration.
Outputs: single-stage checkpoint and training logs."""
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
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
import common as cc
from single_stage_model import SingleStageModel
RK_TRAIN = 8
RK_FULL = 12
IN_CH = 47
OUT_CH = 6
H = 121
W = 121
LVARS = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
ap = argparse.ArgumentParser(description='Train the 47-channel single-stage model from scratch.')
ap.add_argument('--seed', type=int, default=1701, help='random seed')
ap.add_argument('--steps', type=int, default=8000, help='training steps')
ap.add_argument('--batch', type=int, default=4, help='mini-batch size')
ap.add_argument('--lr-head', type=float, default=0.0001, help='learning rate for head parameters')
ap.add_argument('--lr-rest', type=float, default=1e-05, help='learning rate for backbone parameters')
ap.add_argument('--val-every', type=int, default=500, help='validate every N epochs')
ap.add_argument('--val-batch', type=int, default=64, help='validation batch size')
ap.add_argument('--width', type=int, default=136, help='model width')
ap.add_argument('--heads', type=int, default=8, help='head checkpoints, one per seed')
ap.add_argument('--out', default='', help='output file path')
ap.add_argument('--resume', action='store_true', help='resume from existing checkpoint')
ap.add_argument('--no-resume', action='store_true', help='disable resume from existing output')
ap.add_argument('--cpu', action='store_true', help='run on CPU')
ap.add_argument('--bench-steps', type=int, default=0, help='run N steps and one validation, then exit')
ap.add_argument('--bench-skip-val', action='store_true', help='skip validation pass during benchmark')
ap.add_argument('--profile-step', action='store_true', help='log per-phase step timing')
ap.add_argument('--gpu-cache', action=argparse.BooleanOptionalAction, default=True, help='keep train and validation caches on GPU')
A = ap.parse_args()
if not A.out:
    A.out = f'/data/deltacast/southwest_china/single_stage_direct/ckpt_seed{A.seed}'
DEV = 'cpu' if A.cpu else 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = int(A.seed)
OUTDIR = A.out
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
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)

def atomic_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
log(f'train_single_stage_47ch start pid={os.getpid()} host={os.uname().nodename} torch={torch.__version__} cuda={torch.cuda.is_available()} dev={DEV} seed={SEED} steps={A.steps} batch={A.batch} width={A.width} heads={A.heads} val_batch={A.val_batch} out={OUTDIR}')
meta = cc.load_meta()
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N_days = len(days)
T = N_days * 4
train_all = cc.load_slots(cc.TRAIN_SLOTS_FILE)
val_all = cc.load_slots(cc.VAL_SLOTS_FILE)
assert len(train_all) == 1024, f'train slot file must contain 1024 slots, got {len(train_all)}'
assert len(val_all) == 428, f'val slot file must contain 428 slots, got {len(val_all)}'
assert len(set(train_all) & set(val_all)) == 0, 'train/val overlap'
assert max((cc.slot_datetime(k, meta) for k in train_all)) < min((cc.slot_datetime(k, meta) for k in val_all)), 'train/val time order violated'
log(f'split validated: train_file_n={len(train_all)} val_file_n={len(val_all)} overlap=0 strict_time_order=True; test 519 NOT LOADED')
log(f'train_slots_file={cc.TRAIN_SLOTS_FILE} sha256={cc.sha256_file(cc.TRAIN_SLOTS_FILE)[:16]}...')
log(f'val_slots_file={cc.VAL_SLOTS_FILE} sha256={cc.sha256_file(cc.VAL_SLOTS_FILE)[:16]}...')
norm = cc.ensure_norm(verbose=False)
assert int(norm.get('n_slots', -1)) == 1024 and norm.get('scope') == cc.NORM_SCOPE
assert os.path.abspath(cc.NORM_FILE).endswith('southwest_china/norm_southwest_china.json')
norm_sha = cc.sha256_file(cc.NORM_FILE)
log(f"norm={cc.NORM_FILE} scope={norm.get('scope')} n_slots={norm.get('n_slots')} sha256={norm_sha[:16]}...")
mu32 = np.asarray(norm['mu'], dtype=np.float32).reshape(6, 1, 1)
sd32 = np.asarray(norm['sd'], dtype=np.float32).reshape(6, 1, 1)
mu64 = np.asarray(norm['mu'], dtype=np.float64).reshape(6, 1, 1)
sd64 = np.asarray(norm['sd'], dtype=np.float64).reshape(6, 1, 1)
CH = np.load(cc.ALL_DATA, mmap_mode='r')
static_np, static_hash = cc.build_static_terrain(train_all, meta, CH)
log(f'static_feature_cache loaded/verified from 1024 train slots only: hash={static_hash[:16]}... used_as_model_input=False (exact 47-ch arm); used_for_lineage+terrain_strata=True')
COVERAGE_FILE = f'{cc.DATA_ROOT}/precompute_coverage.json'
assert os.path.exists(COVERAGE_FILE), f'missing coverage: {COVERAGE_FILE}'
with open(COVERAGE_FILE, 'r', encoding='utf-8') as f:
    cov = json.load(f)
assert cov.get('files_ok') == 1971 and cov.get('candidates_history_valid') == 1971
assert cov.get('split_sizes') == {'train': 1024, 'val': 428, 'test': 519}
cov_valid = cov.get('valid_target_pairs_per_lead')
assert cov_valid is not None and cov_valid['train'][:RK_TRAIN] == [1024] * RK_TRAIN
assert cov_valid['val'] is not None
if os.path.exists(cc.STAGE1_CKPT):
    stage1_sha = cc.sha256_file(cc.STAGE1_CKPT)
    assert cov.get('checkpoint_sha256') == stage1_sha, 'precompute coverage Stage-1 sha mismatch'
    assert cov.get('norm_sha256') == norm_sha, 'precompute coverage norm sha mismatch'
    stage1_checkpoint = torch.load(cc.STAGE1_CKPT, map_location='cpu', weights_only=False)
    assert stage1_checkpoint.get('window_bottleneck') is True
    assert os.path.abspath(str(stage1_checkpoint.get('norm_file', ''))) == os.path.abspath(cc.NORM_FILE)
    if stage1_checkpoint.get('static_hash'):
        assert str(stage1_checkpoint['static_hash']) == static_hash, 'static terrain hash != Stage-1 static_hash'
    stage1_train_threshold = float(stage1_checkpoint.get('thr_t850_p90', float('nan')))
else:
    stage1_train_threshold = float('nan')
log(f"lineage:  stage1_pool coverage files_ok=1971 candidates=1971 stage1_ckpt={('present' if os.path.exists(cc.STAGE1_CKPT) else 'absent')}")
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
t0_stats = time.time()
profile_sum = np.zeros(26, dtype=np.float64)
profile_sum_sq = np.zeros(26, dtype=np.float64)
profile_count = 0
lm_s = np.zeros(8, dtype=np.float64)
lm_q = np.zeros(8, dtype=np.float64)
lm_n = np.zeros(8, dtype=np.float64)
for si, k in enumerate(train_all):
    profile_values = np.load(cc.profiles_path(k, meta)).astype(np.float32).reshape(26, -1)
    profile_sum += profile_values.sum(axis=1, dtype=np.float64)
    profile_sum_sq += np.square(profile_values, dtype=np.float64).sum(axis=1)
    profile_count += profile_values.shape[1]
    d = min(int(k) // 4, N_days - 1)
    hh = ('00', '06', '12', '18')[int(k) % 4]
    a_l, _ = land_raw(days[d], hh)
    fin = np.isfinite(a_l)
    a0 = np.where(fin, a_l, 0.0).astype(np.float64)
    lm_s += a0.sum(axis=(1, 2))
    lm_q += np.square(a0).sum(axis=(1, 2))
    lm_n += fin.sum(axis=(1, 2))
    if (si + 1) % 256 == 0 or si + 1 == len(train_all):
        log(f'stats pass {si + 1}/{len(train_all)} ({time.time() - t0_stats:.0f}s)')
assert profile_count > 0 and (lm_n > 0).all()
profiles_mean64 = profile_sum / profile_count
profiles_std64 = np.sqrt(np.maximum(profile_sum_sq / profile_count - profiles_mean64 * profiles_mean64, 1e-12))
profiles_mean = profiles_mean64.astype(np.float32)
profiles_std = profiles_std64.astype(np.float32)
land_mean64 = lm_s / np.maximum(lm_n, 1.0)
land_std64 = np.sqrt(np.maximum(lm_q / np.maximum(lm_n, 1.0) - land_mean64 ** 2, 1e-12))
land_mean = land_mean64.astype(np.float32)
land_std = land_std64.astype(np.float32)
assert np.isfinite(profiles_mean).all() and np.isfinite(profiles_std).all() and (profiles_std > 0).all()
assert np.isfinite(land_mean).all() and np.isfinite(land_std).all() and (land_std > 0).all()
log(f'train-only stats ({len(train_all)} slots, {time.time() - t0_stats:.0f}s): land_mean[0]={land_mean[0]:.4f} land_std[0]={land_std[0]:.4f} profiles_mean[0]={profiles_mean[0]:.6g} profiles_std[0]={profiles_std[0]:.6g}')
head_meta_path = f'{cc.CKPT_ROOT}/head_seed{SEED}/checkpoint.pt'
if os.path.exists(head_meta_path):
    hck = torch.load(head_meta_path, map_location='cpu', weights_only=False)
    for name, arr in (('profiles_mean', profiles_mean), ('profiles_std', profiles_std), ('land_mean', land_mean), ('land_std', land_std)):
        if name in hck:
            diff = float(np.max(np.abs(np.asarray(hck[name], dtype=np.float32) - arr)))
            log(f'head_seed{SEED} stats check {name}: max_abs_diff={diff:.3e}')
            assert diff < 1e-05, f'stats mismatch vs head_seed{SEED} {name}: {diff}'
vals = []
stride = max(1, len(train_all) // 2000)
for k in train_all[::stride]:
    d, p = divmod(int(k), 4)
    a = np.asarray(CH[d, 0, p], dtype=np.float32).ravel()
    a = a[np.isfinite(a)]
    vals.append(a)
thr = float(np.quantile(np.concatenate(vals), 0.9))
del vals
if math.isfinite(stage1_train_threshold):
    log(f'tail t850 P90 threshold={thr:.4f} vs stage1_ckpt thr_t850_p90={stage1_train_threshold:.4f} abs_diff={abs(thr - stage1_train_threshold):.3e}')
    assert abs(thr - stage1_train_threshold) < 0.0001, 'tail threshold != Stage-1 threshold'
else:
    log(f'tail t850 P90 threshold={thr:.4f} (from 1024 train slots only)')
t0_vf = time.time()
val_flags = [[bool(cc.valid_kl(int(k) + 1 + l, meta, CH)) for l in range(RK_FULL)] for k in val_all]
val_valid_per_lead = [int(sum((flags[l] for flags in val_flags))) for l in range(RK_FULL)]
assert val_valid_per_lead == [int(x) for x in cov_valid['val']], (val_valid_per_lead, cov_valid['val'])
assert sum(val_valid_per_lead) == 5096, sum(val_valid_per_lead)
log(f'val_flags built ({time.time() - t0_vf:.0f}s): valid_pairs={sum(val_valid_per_lead)}/5136 per_lead={val_valid_per_lead}')
profiles_mean3 = profiles_mean.reshape(26, 1, 1)
profiles_std3 = profiles_std.reshape(26, 1, 1)
land_mean3 = land_mean.reshape(8, 1, 1)
land_std3 = land_std.reshape(8, 1, 1)
STATIC_FEATURES_TRAIN = torch.empty((len(train_all), 35, H, W), dtype=torch.float32)
BACKGROUND_TRAIN = torch.empty((len(train_all), RK_FULL, 6, H, W), dtype=torch.float16)
TGT_TRAIN = torch.empty((len(train_all), RK_TRAIN, 6, H, W), dtype=torch.float32)
EXT_TRAIN = torch.empty((len(train_all), RK_TRAIN, H, W), dtype=torch.bool)
STATIC_FEATURES_VAL = torch.empty((len(val_all), 35, H, W), dtype=torch.float32)
BACKGROUND_VAL = torch.empty((len(val_all), RK_FULL, 6, H, W), dtype=torch.float16)
TGT_VAL = torch.empty((len(val_all), RK_FULL, 6, H, W), dtype=torch.float32)

def static_features_for_slot(k):
    d, p = divmod(int(k), 4)
    ds = days[d]
    hh = f'{int(hours[p]):02d}'
    profiles_raw = np.load(cc.profiles_path(k, meta)).astype(np.float32).reshape(26, H, W)
    profiles_normalized = ((profiles_raw - profiles_mean3) / profiles_std3).astype(np.float32)
    b_raw, valid_land = land_raw(ds, hh)
    bn = np.nan_to_num((np.nan_to_num(b_raw) - land_mean3) / land_std3, nan=0.0).astype(np.float32)
    return np.concatenate([profiles_normalized, bn, valid_land[None]], axis=0).astype(np.float32)
t0_cache = time.time()
for si, k in enumerate(train_all):
    k = int(k)
    STATIC_FEATURES_TRAIN[si].copy_(torch.from_numpy(static_features_for_slot(k)))
    zp = os.path.join(cc.STAGE1_POOL, f'slot_{k}.npz')
    assert os.path.exists(zp), f'missing stage1 pool slot {zp}'
    with np.load(zp) as z:
        background = z['bg6']
        assert tuple(background.shape) == (RK_FULL, 6, H, W) and background.dtype == np.float16
        BACKGROUND_TRAIN[si].copy_(torch.from_numpy(background))
    for l in range(RK_TRAIN):
        kl = k + 1 + l
        d, p = divmod(kl, 4)
        d = min(d, N_days - 1)
        assert str(mask[d]) == '1', f'train target mask invalid kl={kl}'
        raw = np.asarray(CH[d, :, p], dtype=np.float32)
        assert np.isfinite(raw).all(), f'non-finite train target kl={kl}'
        tn = ((raw - mu32) / sd32).astype(np.float32)
        TGT_TRAIN[si, l].copy_(torch.from_numpy(tn))
        EXT_TRAIN[si, l].copy_(torch.from_numpy(raw[0] > thr))
    if (si + 1) % 128 == 0 or si + 1 == len(train_all):
        log(f'train cache {si + 1}/{len(train_all)} ({time.time() - t0_cache:.0f}s)')
t0_cache_v = time.time()
for si, k in enumerate(val_all):
    k = int(k)
    STATIC_FEATURES_VAL[si].copy_(torch.from_numpy(static_features_for_slot(k)))
    zp = os.path.join(cc.STAGE1_POOL, f'slot_{k}.npz')
    assert os.path.exists(zp), f'missing stage1 pool slot {zp}'
    with np.load(zp) as z:
        background = z['bg6']
        assert tuple(background.shape) == (RK_FULL, 6, H, W) and background.dtype == np.float16
        BACKGROUND_VAL[si].copy_(torch.from_numpy(background))
    for l in range(RK_FULL):
        if val_flags[si][l]:
            kl = k + 1 + l
            d, p = divmod(kl, 4)
            d = min(d, N_days - 1)
            raw = np.asarray(CH[d, :, p], dtype=np.float32)
            assert np.isfinite(raw).all(), f'non-finite val target kl={kl}'
            TGT_VAL[si, l].copy_(torch.from_numpy(((raw - mu32) / sd32).astype(np.float32)))
        else:
            TGT_VAL[si, l].zero_()
    if (si + 1) % 128 == 0 or si + 1 == len(val_all):
        log(f'val cache {si + 1}/{len(val_all)} ({time.time() - t0_cache_v:.0f}s)')
log(f'caches built: train static_features={tuple(STATIC_FEATURES_TRAIN.shape)} bg6={tuple(BACKGROUND_TRAIN.shape)} tgt={tuple(TGT_TRAIN.shape)} ext={tuple(EXT_TRAIN.shape)} | val static_features={tuple(STATIC_FEATURES_VAL.shape)} bg6={tuple(BACKGROUND_VAL.shape)} tgt={tuple(TGT_VAL.shape)}; elapsed={time.time() - t0_cache:.0f}+{time.time() - t0_cache_v:.0f}s')
_GPU_CACHE = False
_BACKGROUND_TRAIN_GPU = _STATIC_FEATURES_TRAIN_GPU = _BACKGROUND_VAL_GPU = _STATIC_FEATURES_VAL_GPU = None
if DEV.startswith('cuda') and A.gpu_cache:
    t_mv = time.time()
    _STATIC_FEATURES_TRAIN_GPU = STATIC_FEATURES_TRAIN.to(DEV)
    _BACKGROUND_TRAIN_GPU = BACKGROUND_TRAIN.to(DEV)
    _STATIC_FEATURES_VAL_GPU = STATIC_FEATURES_VAL.to(DEV)
    _BACKGROUND_VAL_GPU = BACKGROUND_VAL.to(DEV)
    del STATIC_FEATURES_TRAIN, BACKGROUND_TRAIN, STATIC_FEATURES_VAL, BACKGROUND_VAL
    _GPU_CACHE = True
    torch.cuda.synchronize()
    log(f'GPU input caches moved: train_static_features={tuple(_STATIC_FEATURES_TRAIN_GPU.shape)} train_bg6={tuple(_BACKGROUND_TRAIN_GPU.shape)} val_static_features={tuple(_STATIC_FEATURES_VAL_GPU.shape)} val_bg6={tuple(_BACKGROUND_VAL_GPU.shape)} ({time.time() - t_mv:.1f}s); cuda allocated={torch.cuda.memory_allocated() / 2 ** 30:.2f}GiB reserved={torch.cuda.memory_reserved() / 2 ** 30:.2f}GiB')
torch.manual_seed(SEED)
model = SingleStageModel(in_ch=IN_CH, out_ch=OUT_CH, width=A.width, heads=A.heads, window_bottleneck=True, up_bilinear=True).to(DEV)
params = sum((p.numel() for p in model.parameters()))
log(f'torch.manual_seed({SEED}) called BEFORE SingleStageModel construction; init=random_from_scratch (random initialization); window_bottleneck=True; enc2_last={type(model.enc2[-1]).__name__}; in_ch={IN_CH} width={A.width} heads={A.heads} params={params} ({params / 1000000.0:.3f}M); zero_init_increment_head=True')
assert 3500000 <= params <= 3700000, f'param count outside ~3.5-3.7M target: {params}'
log(f'parameter matching: two-stage total = 3,511,664 (Stage-1) + 255,494 (head) = 3,767,158; single-stage = {params} ({params / 3767158 * 100:.1f}% of two-stage, diff={params - 3767158:+d})')
pg_head, pg_rest = ([], [])
for n_, p_ in model.named_parameters():
    if 'pgg' in n_ or 'prob_proj' in n_ or 'global' in n_ or ('increment_head' in n_):
        pg_head.append(p_)
    else:
        pg_rest.append(p_)
opt = torch.optim.AdamW([{'params': pg_head, 'lr': A.lr_head}, {'params': pg_rest, 'lr': A.lr_rest}], weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=A.steps)
log(f"opt AdamW lr_head={A.lr_head} lr_rest={A.lr_rest} wd=0.01 sched=Cosine(T_max={A.steps}) head_params={sum((p.numel() for p in pg_head))} rest_params={sum((p.numel() for p in pg_rest))} head_names={[n for n, _ in model.named_parameters() if 'global' in n or 'increment_head' in n]}")
if DEV.startswith('cuda'):
    torch.cuda.synchronize()
    log(f'cuda memory after model/data: allocated={torch.cuda.memory_allocated() / 2 ** 30:.2f}GiB reserved={torch.cuda.memory_reserved() / 2 ** 30:.2f}GiB')

def common_meta():
    return {'task': 'single_stage_47ch_direct_residual', 'variant': 'SINGLE_STAGE_47CH_DIRECT', 'seed': SEED, 'steps': int(A.steps), 'init': 'random_from_scratch', 'base_checkpoint': None, 'window_bottleneck': True, 'in_ch': IN_CH, 'out_ch': OUT_CH, 'width': int(A.width), 'heads': int(A.heads), 'params': int(params), 'model_class': 'SingleStageModel', 'architecture': 'TerrainBackbone ResidualConvBlock/WindowAttentionBlock backbone; dual 47->width stem (3x3 dynamic + 1x1 global_proj); no terrain/S-FiLM/lead-FiLM/directional barrier branch; width widened 128->136 solely to match two-stage parameter budget; zero-init increment_head', 'input_spec': 'per lead l: Z_47=[b_l(6), b_l-b_0(6), profiles_norm(26), land_norm(8), mask(1)] in norm_southwest_china space; b_l from stage1_pool bg6; no Stage-1 residual delta1', 'target_spec': 'truth_norm(k+1+l) - b_l; prediction = b_l + net(Z_47)_l', 'static_used_as_input': False, 'static_loaded_for_lineage_and_strata': True, 'norm_file': cc.NORM_FILE, 'norm_scope': norm.get('scope'), 'norm_sha256': norm_sha, 'train_slots_file': cc.TRAIN_SLOTS_FILE, 'val_slots_file': cc.VAL_SLOTS_FILE, 'test_slots_file': cc.TEST_SLOTS_FILE, 'test_slots_used': False, 'test_slots_loaded': False, 'n_train_slots_file': 1024, 'n_train_slots_used': len(train_all), 'n_val_slots_file': 428, 'n_val_slots_used': len(val_all), 'static_hash': static_hash, 'thr_t850_p90': float(thr), 'profiles_stats_scope': 'mean/std over full 1024 train slots only (same as train_head.py)', 'land_stats_scope': 'finite pixels over full 1024 train slots only (same as train_head.py)', 'stage1_pool_coverage_file': COVERAGE_FILE, 'hyperparams': {'in_ch': IN_CH, 'out_ch': OUT_CH, 'width': int(A.width), 'heads': int(A.heads), 'window_bottleneck': True, 'up_bilinear': True, 'use_enc1_attn': False, 'use_sfilm': False, 'terrain_branch': False, 'use_directional_barrier': False, 'use_lead_film': False, 'dual_stem': True, 'state_channels': OUT_CH, 'batch': int(A.batch), 'lr_head': float(A.lr_head), 'lr_rest': float(A.lr_rest), 'optimizer': 'AdamW', 'weight_decay': 0.01, 'scheduler': 'CosineAnnealingLR', 'T_max': int(A.steps), 'rk_train': RK_TRAIN, 'rk_eval': RK_FULL, 'clip_grad_norm': 1.0, 'loss': '0.4*lead0 + 0.6*sum_l w_l*lead_l; lead = variant_loss + penalty; w_l prop. 1+0.5*l normalized', 'variant_loss': 'smooth_l1 + 0.1*(dx_l1+dy_l1) + 0.5*extreme_bce + 0.05*log_sigma_nll', 'penalty': '0.01*relu(|increment|-4).mean()', 'zero_init_increment_head': True}, 'recipe': 'Single-stage 47-ch direct-residual baseline aligned to train_stage1.py: 1024 chronological train slots only; val 428 monitored/selected only; test 519 never loaded; norm_southwest_china only; train-only profiles/land/tail stats; 8000 steps, batch 4, leads 0..7, Stage-1 variant_loss+smooth_l1 weighting, AdamW; best val checkpoint.pt/checkpoint_best.pt kept atomically'}
w_l = torch.tensor([1.0 + 0.5 * l for l in range(RK_TRAIN)], dtype=torch.float32, device=DEV)
w_l = w_l / w_l.sum()

def per_item_loss(out, tgt_inc, ext_tgt):
    inc = out['increment']
    continuous = F.smooth_l1_loss(inc, tgt_inc, reduction='none').mean(dim=(1, 2, 3))
    gx = F.l1_loss(torch.diff(inc, dim=-1), torch.diff(tgt_inc, dim=-1), reduction='none').mean(dim=(1, 2, 3))
    gy = F.l1_loss(torch.diff(inc, dim=-2), torch.diff(tgt_inc, dim=-2), reduction='none').mean(dim=(1, 2, 3))
    ext_t = ext_tgt[:, None, :, :].expand(-1, out['extreme_logits'].shape[1], -1, -1)
    extreme = F.binary_cross_entropy_with_logits(out['extreme_logits'], ext_t, reduction='none').mean(dim=(1, 2, 3))
    sigma = out['log_sigma'].exp()
    nll = (0.5 * ((inc - tgt_inc) / sigma) ** 2 + out['log_sigma']).mean(dim=(1, 2, 3))
    pen = 0.01 * torch.relu(inc.abs() - 4.0).mean(dim=(1, 2, 3))
    return continuous + 0.1 * (gx + gy) + 0.5 * extreme + 0.05 * nll + pen

def make_batch(idxs):
    if _GPU_CACHE:
        idx_cpu = torch.as_tensor(idxs, dtype=torch.long)
        idx_dev = idx_cpu.to(DEV)
        background = _BACKGROUND_TRAIN_GPU.index_select(0, idx_dev)
        background_lead = background[:, :RK_TRAIN].float()
        background_lead0 = background[:, :1].float()
        st = _STATIC_FEATURES_TRAIN_GPU.index_select(0, idx_dev).unsqueeze(1).expand(-1, RK_TRAIN, -1, -1, -1)
        z = torch.cat([background_lead, background_lead - background_lead0, st], dim=2).reshape(len(idxs) * RK_TRAIN, IN_CH, H, W)
        tgt = TGT_TRAIN.index_select(0, idx_cpu).to(DEV, dtype=torch.float32).reshape(len(idxs) * RK_TRAIN, OUT_CH, H, W)
        tgt_inc = tgt - z[:, :6]
        ext_t = EXT_TRAIN.index_select(0, idx_cpu).reshape(len(idxs) * RK_TRAIN, H, W).to(DEV, dtype=torch.float32)
        return (z, tgt_inc, ext_t)
    idx_t = torch.as_tensor(idxs, dtype=torch.long)
    background = BACKGROUND_TRAIN.index_select(0, idx_t)
    background_lead = background[:, :RK_TRAIN].float()
    background_lead0 = background[:, :1].float()
    trend = background_lead - background_lead0
    st = STATIC_FEATURES_TRAIN.index_select(0, idx_t).unsqueeze(1).expand(-1, RK_TRAIN, -1, -1, -1)
    z = torch.cat([background_lead, trend, st], dim=2).reshape(len(idxs) * RK_TRAIN, IN_CH, H, W)
    tgt = TGT_TRAIN.index_select(0, idx_t).float()
    tgt_inc = (tgt - background_lead).reshape(len(idxs) * RK_TRAIN, OUT_CH, H, W)
    ext_t = EXT_TRAIN.index_select(0, idx_t).reshape(len(idxs) * RK_TRAIN, H, W).to(DEV, dtype=torch.float32)
    z = z.to(DEV, dtype=torch.float32)
    tgt_inc = tgt_inc.to(DEV, dtype=torch.float32)
    return (z, tgt_inc, ext_t)

def train_step_with_loss(idxs, profile=False):
    t0 = time.time()
    z, tgt_inc, ext_t = make_batch(idxs)
    if DEV.startswith('cuda'):
        torch.cuda.synchronize()
    t1 = time.time()
    out = model(z)
    if DEV.startswith('cuda'):
        torch.cuda.synchronize()
    t2 = time.time()
    item_loss = per_item_loss(out, tgt_inc, ext_t).reshape(len(idxs), RK_TRAIN)
    sample_loss = 0.4 * item_loss[:, 0] + 0.6 * (item_loss * w_l[None, :]).sum(dim=1)
    loss = sample_loss.mean()
    val = float(loss.detach().cpu())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    if DEV.startswith('cuda'):
        torch.cuda.synchronize()
    t3 = time.time()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if DEV.startswith('cuda'):
        torch.cuda.synchronize()
    t4 = time.time()
    if profile:
        log(f'  profile: make_batch={t1 - t0:.3f}s forward={t2 - t1:.3f}s backward={t3 - t2:.3f}s opt={t4 - t3:.3f}s total={t4 - t0:.3f}s')
    return val
val_pair_si = []
val_pair_li = []
for i in range(len(val_all)):
    for l in range(RK_FULL):
        if val_flags[i][l]:
            val_pair_si.append(i)
            val_pair_li.append(l)
val_pair_si = np.asarray(val_pair_si, dtype=np.int64)
val_pair_li = np.asarray(val_pair_li, dtype=np.int64)
assert len(val_pair_si) == 5096

@torch.inference_mode()
def evaluate_val():
    model.eval()
    t0 = time.time()
    n = len(val_all)
    e = np.full((n, RK_FULL), np.nan, np.float64)
    n_pairs = len(val_pair_si)
    for st in range(0, n_pairs, A.val_batch):
        en = min(st + A.val_batch, n_pairs)
        si_cpu = torch.as_tensor(val_pair_si[st:en], dtype=torch.long)
        li_cpu = torch.as_tensor(val_pair_li[st:en], dtype=torch.long)
        if _GPU_CACHE:
            si = si_cpu.to(DEV)
            li = li_cpu.to(DEV)
            background_lead = _BACKGROUND_VAL_GPU[si, li].float()
            background_lead0 = _BACKGROUND_VAL_GPU[si, 0].float()
            st35 = _STATIC_FEATURES_VAL_GPU.index_select(0, si)
            z = torch.cat([background_lead, background_lead - background_lead0, st35], dim=1)
            tgt = TGT_VAL[si_cpu, li_cpu].to(DEV, dtype=torch.float32)
        else:
            background_lead = BACKGROUND_VAL[si_cpu, li_cpu].float()
            background_lead0 = BACKGROUND_VAL[si_cpu, 0].float()
            st35 = STATIC_FEATURES_VAL[si_cpu]
            z = torch.cat([background_lead, background_lead - background_lead0, st35], dim=1).to(DEV, dtype=torch.float32)
            tgt = TGT_VAL[si_cpu, li_cpu].to(DEV, dtype=torch.float32)
        inc = model(z)['increment']
        pred = z[:, :6] + inc
        mse = ((pred - tgt) ** 2).mean(dim=(1, 2, 3)).double().cpu().numpy()
        e[val_pair_si[st:en], val_pair_li[st:en]] = mse
        del z, tgt, inc, pred, mse
    if DEV.startswith('cuda'):
        torch.cuda.empty_cache()
    valid = ~np.isnan(e)
    cnt = valid.sum(0)
    per = np.sqrt(np.nansum(e, axis=0) / np.maximum(cnt, 1))
    pooled = float(np.sqrt((per ** 2).sum()))
    log(f'  VAL n={n} valid_pairs={int(valid.sum())}/{n * RK_FULL} pooled(sum_l)={pooled:.6f} per_lead={np.round(per, 4).tolist()} elapsed={time.time() - t0:.0f}s')
    model.train()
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
    assert int(st.get('in_ch', -1)) == IN_CH, 'resume in_ch mismatch'
    assert int(st.get('width', -1)) == int(A.width), 'resume width mismatch'
    assert int(st.get('n_train_slots', len(train_all))) == len(train_all), 'resume train slot count mismatch'
    assert int(st.get('n_val_slots', len(val_all))) == len(val_all), 'resume val slot count mismatch'
    model.load_state_dict(st['model'])
    opt.load_state_dict(st['opt'])
    sched.load_state_dict(st['sch'])
    rng_s.bit_generator.state = st['rng_state']
    best_val = float(st['best_val'])
    best_step = int(st.get('best_step', -1))
    best_per_lead = st.get('best_val_per_lead')
    best_state = st.get('best_state')
    start_step = int(st['step']) + 1
    log(f"resumed from {RESUME} step={st['step']} -> start_step={start_step} best_val={best_val:.6f} best_step={best_step} best_state_present={best_state is not None}")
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
if A.bench_steps > 0:
    model.train()
    if DEV.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    bench_times = []
    for bi in range(A.bench_steps):
        t_b = time.time()
        idxs = rng_s.choice(len(train_all), size=min(A.batch, len(train_all)))
        lv = train_step_with_loss(idxs, profile=A.profile_step)
        if DEV.startswith('cuda'):
            torch.cuda.synchronize()
        dt_b = time.time() - t_b
        bench_times.append(dt_b)
        log(f"bench step {bi + 1}/{A.bench_steps} loss={lv:.6f} step_time={dt_b:.3f}s mem_alloc={(torch.cuda.memory_allocated() / 2 ** 30 if DEV.startswith('cuda') else 0):.2f}GiB mem_reserved={(torch.cuda.memory_reserved() / 2 ** 30 if DEV.startswith('cuda') else 0):.2f}GiB peak_alloc={(torch.cuda.max_memory_allocated() / 2 ** 30 if DEV.startswith('cuda') else 0):.2f}GiB peak_reserved={(torch.cuda.max_memory_reserved() / 2 ** 30 if DEV.startswith('cuda') else 0):.2f}GiB")
    t_v = time.time()
    if A.bench_skip_val:
        v, per, vn = (float('nan'), None, 0)
        dt_v = 0.0
        log('bench skip val requested')
    else:
        v, per, vn = evaluate_val()
        dt_v = time.time() - t_v
    mean_step = float(np.mean(bench_times[1:] if len(bench_times) > 1 else bench_times))
    est_train_min = A.steps * mean_step / 60.0
    est_eval_min = A.steps // A.val_every * dt_v / 60.0
    peak_alloc = torch.cuda.max_memory_allocated() / 2 ** 30 if DEV.startswith('cuda') else 0.0
    peak_reserved = torch.cuda.max_memory_reserved() / 2 ** 30 if DEV.startswith('cuda') else 0.0
    log(f'BENCH-OK steps={A.bench_steps} mean_step_s={mean_step:.3f} val_once_s={dt_v:.1f} val_pooled={v:.6f} val_pairs={vn} peak_alloc={peak_alloc:.2f}GiB peak_reserved={peak_reserved:.2f}GiB within_25GB={peak_alloc < 25.0} est_train_only={est_train_min:.1f}min est_val_total={est_eval_min:.1f}min est_total={est_train_min + est_eval_min:.1f}min')
    sys.exit(0 if peak_alloc < 25.0 else 2)
log(f'training start: step {start_step} -> {A.steps}; losses logged as 50-step moving mean; val every {A.val_every}; batch={A.batch} leads={RK_TRAIN} w_l={np.round(w_l.cpu().numpy(), 5).tolist()}')
losses = []
t_start = time.time()
model.train()
for step in range(start_step, A.steps):
    idxs = rng_s.choice(len(train_all), size=min(A.batch, len(train_all)))
    lv = train_step_with_loss(idxs)
    losses.append(lv)
    do_log = step + 1 <= 100 and (step + 1) % 10 == 0 or (step + 1) % 100 == 0 or step + 1 == A.steps
    if do_log:
        if DEV.startswith('cuda'):
            torch.cuda.synchronize()
        el = time.time() - t_start
        n_done = step + 1 - start_step
        rate = n_done / max(el, 1e-09)
        rem = A.steps - (step + 1)
        log(f"step {step + 1}/{A.steps} loss50={np.mean(losses[-50:]):.6f} it/s={rate:.2f} elapsed={el:.0f}s eta={rem / max(rate, 1e-09):.0f}s lr_rest={opt.param_groups[1]['lr']:.3e} mem_alloc={(torch.cuda.memory_allocated() / 2 ** 30 if DEV.startswith('cuda') else 0):.2f}GiB peak_alloc={(torch.cuda.max_memory_allocated() / 2 ** 30 if DEV.startswith('cuda') else 0):.2f}GiB")
    if (step + 1) % A.val_every == 0 or step + 1 == A.steps:
        v, per, vn = evaluate_val()
        model.train()
        improved = v < best_val - 1e-06
        if improved:
            best_val = float(v)
            best_step = int(step)
            best_per_lead = [float(x) for x in per]
            best_state = state_to_cpu(model.state_dict())
            payload = common_meta()
            payload.update({'model': best_state, 'best_state': best_state, 'step': int(step), 'best_val': float(best_val), 'best_step': int(best_step), 'best_val_per_lead': best_per_lead, 'val_valid_pairs': int(vn), 'val_metric': 'pooled(sum_l)=sqrt(sum_l mean_slots(e_l)) on val, norm_southwest_china', 'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': land_mean, 'land_std': land_std})
            atomic_save(payload, CKPT)
            atomic_save(payload, CKPT_BEST)
            log(f'NEW BEST step={step} val={v:.6f} -> {CKPT} (and checkpoint_best.pt)')
        else:
            log(f'val step={step} pooled={v:.6f} best={best_val:.6f} best_step={best_step}')
        resume_payload = {'model': state_to_cpu(model.state_dict()), 'opt': opt.state_dict(), 'sch': sched.state_dict(), 'rng_state': rng_s.bit_generator.state, 'step': int(step), 'best_val': float(best_val), 'best_step': int(best_step), 'best_val_per_lead': best_per_lead, 'best_state': best_state, 'seed': SEED, 'steps': int(A.steps), 'in_ch': IN_CH, 'width': int(A.width), 'n_train_slots': len(train_all), 'n_val_slots': len(val_all), 'val_loss': float(v)}
        atomic_save(resume_payload, RESUME)
        log(f'saved resume step={step} -> {RESUME}')
if not os.path.exists(CKPT):
    raise SystemExit('FATAL: no checkpoint.pt was written')
if not os.path.exists(CKPT_BEST):
    raise SystemExit('FATAL: no checkpoint_best.pt was written')
final_state = state_to_cpu(model.state_dict())
final_payload = common_meta()
final_payload.update({'model': final_state, 'final_state': final_state, 'step': int(A.steps - 1), 'best_step': int(best_step), 'best_val': float(best_val), 'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': land_mean, 'land_std': land_std, 'is_best': False})
atomic_save(final_payload, CKPT_FINAL)
log(f'BEST checkpoints kept untouched: {CKPT} and {CKPT_BEST} best_val={best_val:.6f} best_step={best_step}')
log(f'separate final checkpoint -> {CKPT_FINAL} step={A.steps - 1}')
log(f'SINGLE-STAGE-TRAIN-DONE seed={SEED} steps={A.steps} best_val={best_val:.6f} best_step={best_step} params={params} out={OUTDIR} elapsed={time.time() - t_start:.0f}s')
