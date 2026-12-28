"""Evaluate three-seed single-stage models and their ensemble predictions.
Inputs: split files, single-stage checkpoints, and the linear_anchor.npz weight file.
Outputs: eval_single_stage_seeds.json and text report for the seed analysis."""
import argparse
import copy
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
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train'))
import common as cc
from single_stage_model import SingleStageModel
RK = 12
CIN = 47
H = W = 121
CELLS = H * W
N_PIXELS = CELLS
VAR_NAMES = cc.CHANNELS
VAR_UNITS = ['K', 'm/s', 'm/s', 'g/kg', 'm2/s2', 'm2/s2']
VAR_SCALE = np.asarray([1.0, 1.0, 1.0, 1000.0, 1.0, 1.0], dtype=np.float64)
COVERAGE_FILE = f'{cc.DATA_ROOT}/precompute_coverage.json'
DEFAULT_CKPTS = [f'{cc.DATA_ROOT}/single_stage_direct/ckpt_seed1701/checkpoint.pt', f'{cc.DATA_ROOT}/independent_seeds/single_stage_direct/ckpt_seed2701/checkpoint.pt', f'{cc.DATA_ROOT}/independent_seeds/single_stage_direct/ckpt_seed3701/checkpoint.pt']
ap = argparse.ArgumentParser(description='Evaluate three-seed single-stage models and their ensemble predictions.')
ap.add_argument('--out', default=f'{cc.DATA_ROOT}/independent_seeds/eval/eval_single_stage_seeds.json', help='output file path')
ap.add_argument('--single-ckpt', action='append', default=None, help='single-stage checkpoint file, repeatable')
ap.add_argument('--anchor-file', default='/data/deltacast/linear/linear_anchor.npz', help='linear baseline weight file (linear_anchor.npz)')
ap.add_argument('--baseline-eval-json', default=f'{cc.DATA_ROOT}/single_stage_direct/eval_single_stage.json', help='reference single-stage evaluation JSON')
ap.add_argument('--cpu', action='store_true', help='run on CPU')
ap.add_argument('--limit-slots', type=int, default=0, help='evaluate first N slots only (0 = all)')
A = ap.parse_args()
torch.set_num_threads(max(1, min(16, os.cpu_count() or 1)))
if A.cpu:
    DEV = 'cpu'
else:
    DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEV == 'cuda' and (not torch.cuda.is_available()):
    raise SystemExit('CUDA requested but not available')
if A.limit_slots < 0 or A.limit_slots > 519:
    raise SystemExit(f'--limit-slots must be in [0,519], got {A.limit_slots}')

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj

def atomic_write_text(text, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(text)
    os.replace(tmp, path)
t_start_all = time.time()
log(f'eval_single_stage_seeds start pid={os.getpid()} host={os.uname().nodename} device={DEV} threads={torch.get_num_threads()} torch={torch.__version__} cuda_visible={torch.cuda.is_available()} limit_slots={A.limit_slots}')
splits = cc.validate_splits()
meta = splits['meta']
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
train_slots = splits['train']
val_slots = splits['val']
test_slots_all = splits['test']
assert len(train_slots) == 1024 and len(val_slots) == 428 and (len(test_slots_all) == 519)
if A.limit_slots > 0:
    test_slots = test_slots_all[:A.limit_slots]
else:
    test_slots = test_slots_all
n_test = len(test_slots)
norm = cc.ensure_norm()
assert os.path.abspath(cc.NORM_FILE).endswith('southwest_china/norm_southwest_china.json')
norm_sha = cc.sha256_file(cc.NORM_FILE)
CH = np.load(cc.ALL_DATA, mmap_mode='r')
mu32 = np.asarray(norm['mu'], dtype=np.float32).reshape(6, 1, 1)
sd32 = np.asarray(norm['sd'], dtype=np.float32).reshape(6, 1, 1)
mu64 = np.asarray(norm['mu'], dtype=np.float64).reshape(6, 1, 1)
sd64 = np.asarray(norm['sd'], dtype=np.float64).reshape(6, 1, 1)
mu32b = mu32[None]
sd32b = sd32[None]
mu64b = mu64[None]
sd64b = sd64[None]
log(f"splits PASS train=1024 val=428 test=519 (subset n={n_test}); norm={cc.NORM_FILE} scope={norm.get('scope')} sha256={norm_sha[:16]}...")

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

def check_stage1_lineage():
    assert os.path.exists(cc.STAGE1_CKPT), f'missing Stage-1 checkpoint: {cc.STAGE1_CKPT}'
    sha = cc.sha256_file(cc.STAGE1_CKPT)
    ck = torch.load(cc.STAGE1_CKPT, map_location='cpu', weights_only=False)
    assert ck.get('init') == 'random_from_scratch', f"Stage-1 init={ck.get('init')}"
    assert ck.get('window_bottleneck') is True and ck.get('train_window_bottleneck') is True
    assert ck.get('precompute_window_bottleneck') is True
    assert os.path.abspath(str(ck.get('norm_file', ''))) == os.path.abspath(cc.NORM_FILE)
    if ck.get('norm_sha256'):
        assert str(ck['norm_sha256']) == norm_sha, 'Stage-1 norm sha mismatch'
    assert int(ck.get('n_train_slots_used', -1)) == 1024 and int(ck.get('train_limit', 0)) == 0
    assert os.path.exists(COVERAGE_FILE), f'missing precompute coverage: {COVERAGE_FILE}'
    with open(COVERAGE_FILE, 'r', encoding='utf-8') as f:
        cov = json.load(f)
    assert cov.get('checkpoint_sha256') == sha, 'precompute coverage checkpoint sha mismatch'
    assert cov.get('norm_sha256') == norm_sha, 'precompute coverage norm sha mismatch'
    assert cov.get('window_bottleneck') is True and cov.get('init') == 'random_from_scratch'
    assert int(cov.get('candidates_history_valid', -1)) == 1971 and int(cov.get('files_ok', -1)) == 1971
    assert cov.get('split_sizes') == {'train': 1024, 'val': 428, 'test': 519}
    return {'checkpoint': cc.STAGE1_CKPT, 'checkpoint_sha256': sha, 'init': ck.get('init'), 'window_bottleneck': True, 'norm_file': ck.get('norm_file'), 'best_val': ck.get('best_val'), 'best_step': ck.get('best_step'), 'static_hash': ck.get('static_hash'), 'coverage_file': COVERAGE_FILE, 'coverage_sha256': cc.sha256_file(COVERAGE_FILE), 'coverage_files_ok': int(cov['files_ok']), 'coverage_candidates': int(cov['candidates_history_valid'])}

def load_single_stage(path, expected_seed=None):
    assert os.path.exists(path), f'missing single-stage checkpoint: {path}'
    sha = cc.sha256_file(path)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    seed = int(ck.get('seed', -1))
    assert seed > 0, f"single-stage seed missing/invalid in {path}: {ck.get('seed')}"
    if expected_seed is not None:
        assert seed == int(expected_seed), f'single-stage seed mismatch {path}: {seed} != {expected_seed}'
    assert int(ck.get('in_ch', -1)) == CIN, f"single-stage in_ch mismatch: {ck.get('in_ch')}"
    assert int(ck.get('width', -1)) == 136, f"single-stage width mismatch: {ck.get('width')}"
    assert int(ck.get('heads', 8)) == 8, f"single-stage heads mismatch: {ck.get('heads')}"
    assert ck.get('window_bottleneck') is True, 'single-stage window_bottleneck not True'
    assert ck.get('init') == 'random_from_scratch', f"single-stage init={ck.get('init')}"
    assert ck.get('test_slots_used') is False and ck.get('test_slots_loaded') is False, 'single-stage checkpoint says test slots were used/loaded'
    assert os.path.abspath(str(ck.get('train_slots_file', ''))) == os.path.abspath(cc.TRAIN_SLOTS_FILE)
    assert os.path.abspath(str(ck.get('val_slots_file', ''))) == os.path.abspath(cc.VAL_SLOTS_FILE)
    assert int(ck.get('n_train_slots_used', -1)) == 1024, ck.get('n_train_slots_used')
    assert int(ck.get('n_val_slots_used', -1)) == 428, ck.get('n_val_slots_used')
    assert os.path.abspath(str(ck.get('norm_file', ''))) == os.path.abspath(cc.NORM_FILE)
    if ck.get('norm_sha256'):
        assert str(ck['norm_sha256']) == norm_sha, 'single-stage norm sha mismatch'
    state = ck.get('best_state') or ck.get('model')
    assert state is not None, 'single-stage checkpoint has neither best_state nor model'
    m = SingleStageModel(in_ch=CIN, out_ch=6, width=int(ck.get('width', 136)), heads=int(ck.get('heads', 8)), window_bottleneck=True, up_bilinear=True).to(DEV)
    m.load_state_dict(state, strict=True)
    m.eval()
    params = sum((p_.numel() for p_ in m.parameters()))
    assert params == int(ck.get('params', params)), (params, ck.get('params'))
    stats = {'profiles_mean': np.asarray(ck['profiles_mean'], dtype=np.float32).reshape(26, 1, 1), 'profiles_std': np.asarray(ck['profiles_std'], dtype=np.float32).reshape(26, 1, 1), 'land_mean': np.asarray(ck['land_mean'], dtype=np.float32).reshape(8, 1, 1), 'land_std': np.asarray(ck['land_std'], dtype=np.float32).reshape(8, 1, 1)}
    for k, arr in stats.items():
        assert np.isfinite(arr).all(), f'single-stage {k} non-finite'
        if k.endswith('_std'):
            assert (arr > 0).all(), f'single-stage {k} non-positive'
    info = {'checkpoint': path, 'sha256': sha, 'seed': seed, 'best_val': ck.get('best_val'), 'best_step': ck.get('best_step'), 'params': int(params), 'in_ch': CIN, 'out_ch': 6, 'width': int(ck.get('width', 136)), 'heads': int(ck.get('heads', 8)), 'init': ck.get('init'), 'window_bottleneck': True, 'zero_init_increment_head': bool(ck.get('hyperparams', {}).get('zero_init_increment_head', False)), 'input_spec': ck.get('input_spec'), 'target_spec': ck.get('target_spec'), 'norm_file': ck.get('norm_file'), 'norm_sha256': ck.get('norm_sha256'), 'train_slots_file': ck.get('train_slots_file'), 'val_slots_file': ck.get('val_slots_file'), 'n_train_slots_used': ck.get('n_train_slots_used'), 'n_val_slots_used': ck.get('n_val_slots_used'), 'test_slots_used': ck.get('test_slots_used'), 'test_slots_loaded': ck.get('test_slots_loaded')}
    log(f"single_stage lineage OK: seed={seed} {path} sha256={sha[:16]}... best_val={ck.get('best_val')} best_step={ck.get('best_step')} params={params}")
    return {'model': m, 'stats': stats, 'info': info, 'path': path, 'seed': seed}
ckpt_paths = list(A.single_ckpt) if A.single_ckpt else list(DEFAULT_CKPTS)
if not ckpt_paths:
    raise SystemExit('no single-stage checkpoints given')
stages = {}
for p in ckpt_paths:
    st = load_single_stage(p)
    if st['seed'] in stages:
        raise SystemExit(f"duplicate single-stage seed {st['seed']}: {p} and {stages[st['seed']]['path']}")
    stages[st['seed']] = st
SEEDS = list(stages.keys())
SINGLE_SEED_MODE = len(SEEDS) == 1
SEED_ROW = {s: f'single_stage_47ch' if SINGLE_SEED_MODE else f'single_stage_s{s}' for s in SEEDS}
ENS_ROW = 'single_stage_ens_field'
MODELS = ['pangu_backbone'] + [SEED_ROW[s] for s in SEEDS]
if not SINGLE_SEED_MODE:
    MODELS.append(ENS_ROW)
stage1_info = check_stage1_lineage()
log(f"Stage-1 lineage OK: sha={stage1_info['checkpoint_sha256'][:16]}... init={stage1_info['init']} coverage={stage1_info['coverage_files_ok']}/1971; single-stage seeds={SEEDS} rows={MODELS}")
static_np, static_hash = cc.build_static_terrain(train_slots, meta, CH)
dem_flat = static_np[0].astype(np.float64).ravel()
dem_order = np.argsort(dem_flat, kind='mergesort')
n_third = N_PIXELS // 3
mask_low_flat = np.zeros(N_PIXELS, dtype=bool)
mask_high_flat = np.zeros(N_PIXELS, dtype=bool)
mask_low_flat[dem_order[:n_third]] = True
mask_high_flat[dem_order[-n_third:]] = True
mask_low = mask_low_flat.reshape(H, W)
mask_high = mask_high_flat.reshape(H, W)
terrain_ctx = {'static_source': 'common.build_static_terrain (1024 train slots only, z1000 proxy)', 'static_hash': static_hash, 'n_grid_points': N_PIXELS, 'high_elevation_definition': 'top 1/3 static DEM grid points (highest values)', 'low_elevation_definition': 'bottom 1/3 static DEM grid points (lowest values, basin proxy)', 'high_pixels': int(n_third), 'low_pixels': int(n_third), 'excluded_middle_pixels': int(N_PIXELS - 2 * n_third), 'dem_high_min': float(dem_flat[dem_order[-n_third]]), 'dem_low_max': float(dem_flat[dem_order[n_third - 1]]), 'metric': 'normalized-domain MSE over all evaluation slots x 12 leads x 6 channels x mask pixels; reduction% vs pangu_backbone'}
log(f"terrain masks: high top-{n_third} DEM>={terrain_ctx['dem_high_min']:.4f}, low bottom-{n_third} DEM<={terrain_ctx['dem_low_max']:.4f}, middle excluded={N_PIXELS - 2 * n_third}")
clim_sum = np.zeros((12, 6, H, W), dtype=np.float64)
clim_cnt = np.zeros(12, dtype=np.int64)
for k in train_slots:
    d, p = divmod(int(k), 4)
    mon = cc.slot_datetime(k, meta).month - 1
    raw = np.asarray(CH[d, :, p], dtype=np.float64)
    clim_sum[mon] += raw
    clim_cnt[mon] += 1
assert (clim_cnt > 0).all(), f'missing calendar month in train slots: {clim_cnt.tolist()}'
clim_raw = (clim_sum / clim_cnt[:, None, None, None]).astype(np.float32)
clim_norm = ((clim_raw - mu32b) / sd32b).astype(np.float32)
clim_ctx = {'scope': "monthly raw physical climatology computed ONLY from the 1024 train slots' init frames", 'month_counts': [int(x) for x in clim_cnt.tolist()], 'keyed_by': 'calendar month of the valid target time (truth/forecast anomaly = field - clim[month])', 'acc_definition': 'Per variable and lead: Pearson correlation over all evaluation slots x 121 x 121 pixels between pred anomaly and truth anomaly; pooled ACC over all leads also reported.'}
log(f'calibration clim from 1024 train init frames: month_counts={clim_cnt.tolist()}')
del clim_sum, clim_raw
n_test_full = len(test_slots_all)
total_cells = n_test_full * RK * CELLS
buf_t = np.empty(total_cells, dtype=np.float32)
buf_q = np.empty(total_cells, dtype=np.float32)
buf_w = np.empty(total_cells, dtype=np.float32)
pos = 0
t_thr = time.time()
for si, k in enumerate(test_slots_all):
    for l in range(RK):
        raw = truth_raw_at(int(k) + 1 + l, np.float32)
        buf_t[pos:pos + CELLS] = raw[0].ravel()
        buf_q[pos:pos + CELLS] = raw[3].ravel()
        u = raw[1]
        v = raw[2]
        buf_w[pos:pos + CELLS] = np.sqrt(u * u + v * v).ravel()
        pos += CELLS
    if (si + 1) % 100 == 0:
        log(f'tail-threshold truth prepass {si + 1}/{n_test_full} ({time.time() - t_thr:.0f}s)')
assert pos == total_cells
THR_T_P95 = float(np.quantile(buf_t, 0.95))
THR_T_P5 = float(np.quantile(buf_t, 0.05))
THR_Q_P90 = float(np.quantile(buf_q, 0.9))
THR_W_P90 = float(np.quantile(buf_w, 0.9))
del buf_t, buf_q, buf_w
tail_ctx = {'scope': 'thresholds from ALL evaluation-period physical truth values: 519 slots x 12 leads x 121 x 121 pixels', 't850_warm_P95': {'units': 'K', 'quantile': 0.95, 'threshold': THR_T_P95, 'rule': 'truth t850 > P95'}, 't850_cold_P5': {'units': 'K', 'quantile': 0.05, 'threshold': THR_T_P5, 'rule': 'truth t850 < P5'}, 'q850_wet_P90': {'units': 'g/kg', 'quantile': 0.9, 'threshold': THR_Q_P90 * 1000.0, 'rule': 'truth q850 > P90'}, 'wind850_P90': {'units': 'm/s', 'quantile': 0.9, 'threshold': THR_W_P90, 'rule': 'truth sqrt(u850^2+v850^2) > P90'}, 'pooling': 'same-weight mask pooling over all masked (slot, lead, pixel) cells; no additional weighting'}
log(f'tail thresholds: t850 P95={THR_T_P95:.3f}K P5={THR_T_P5:.3f}K | q850 P90={THR_Q_P90 * 1000:.4f}g/kg | wind850 P90={THR_W_P90:.3f}m/s')
EVENTS = ['t850_warm_P95', 't850_cold_P5', 'q850_wet_P90', 'wind850_P90']
WIN = np.outer(np.hanning(H), np.hanning(W)).astype(np.float32)
ky = np.fft.fftfreq(H)[:, None]
kx = np.fft.rfftfreq(W)[None, :]
KRAD = np.sqrt(ky * ky + kx * kx)
HF_KMIN = 0.25
HF_MASK = KRAD >= HF_KMIN
assert HF_MASK.any()
psd_ctx = {'method': '2D Hann-windowed periodogram of each physical field after spatial-mean removal; rfft2 power summed over radial high-frequency mask', 'band_definition': f'radial wavenumber k >= {HF_KMIN} cycles/grid-step (wavelength <= {1.0 / HF_KMIN:.1f} grid points)', 'k_min': HF_KMIN, 'k_max': float(KRAD.max()), 'hf_frequency_bins': int(HF_MASK.sum()), 'retention_ratio': 'sum of predicted high-frequency power / sum of truth high-frequency power, per variable/lead and pooled over leads'}
E = {m: np.zeros((n_test, RK), dtype=np.float64) for m in MODELS}
PHYS_SQ_SLOT = {m: np.zeros((n_test, RK, 6), dtype=np.float64) for m in MODELS}
PHYS_BIAS_SLOT = {m: np.zeros((n_test, RK, 6), dtype=np.float64) for m in MODELS}
STD_SUM_SLOT = {m: np.zeros((n_test, RK, 6), dtype=np.float64) for m in MODELS}
STD_SQ_SLOT = {m: np.zeros((n_test, RK, 6), dtype=np.float64) for m in MODELS}
ACC_SUM_SLOT = {m: np.zeros((n_test, RK, 6), dtype=np.float64) for m in MODELS}
ACC_SQ_SLOT = {m: np.zeros((n_test, RK, 6), dtype=np.float64) for m in MODELS}
ACC_AP_AT_SLOT = {m: np.zeros((n_test, RK, 6), dtype=np.float64) for m in MODELS}
PSD_SLOT = {m: np.zeros((n_test, RK, 6), dtype=np.float64) for m in MODELS}
REGION_HIGH_SLOT = {m: np.zeros((n_test, RK), dtype=np.float64) for m in MODELS}
REGION_LOW_SLOT = {m: np.zeros((n_test, RK), dtype=np.float64) for m in MODELS}
TAIL_SQ_SLOT = {m: {ev: np.zeros((n_test, RK), dtype=np.float64) for ev in EVENTS} for m in MODELS}
TAIL_BIAS_SLOT = {m: {ev: np.zeros((n_test, RK), dtype=np.float64) for ev in EVENTS} for m in MODELS}
TRUTH_STD_SUM_SLOT = np.zeros((n_test, RK, 6), dtype=np.float64)
TRUTH_STD_SQ_SLOT = np.zeros((n_test, RK, 6), dtype=np.float64)
TRUTH_ACC_SUM_SLOT = np.zeros((n_test, RK, 6), dtype=np.float64)
TRUTH_ACC_SQ_SLOT = np.zeros((n_test, RK, 6), dtype=np.float64)
TRUTblend_linear_panguSD_SLOT = np.zeros((n_test, RK, 6), dtype=np.float64)
TAIL_CNT_SLOT = {ev: np.zeros((n_test, RK), dtype=np.int64) for ev in EVENTS}
SD_SCALE = sd64[:, 0, 0] * VAR_SCALE
SD_SCALE_SQ = SD_SCALE ** 2

def psd_hf(fields_phys):
    arr = fields_phys.astype(np.float32, copy=False)
    arr = arr - arr.mean(axis=(2, 3), keepdims=True)
    F = np.fft.rfft2(arr * WIN, axes=(2, 3))
    P = F.real * F.real + F.imag * F.imag
    return P[:, :, HF_MASK].sum(axis=-1).astype(np.float64) / float(CELLS * CELLS)

def acc_tail_slot(name, ev, diff, mask, slot_i):
    sq_acc = TAIL_SQ_SLOT[name][ev]
    b_acc = TAIL_BIAS_SLOT[name][ev]
    for l in range(RK):
        ml = mask[l]
        if ml.any():
            v = diff[l][ml].astype(np.float64)
            sq_acc[slot_i, l] = float(np.dot(v, v))
            b_acc[slot_i, l] = float(v.sum())
t_loop = time.time()
with torch.inference_mode():
    for i, k in enumerate(test_slots):
        k = int(k)
        d, p = divmod(k, 4)
        ds = days[d]
        hh = f'{int(hours[p]):02d}'
        zpath = os.path.join(cc.STAGE1_POOL, f'slot_{k}.npz')
        assert os.path.exists(zpath), f'missing stage1 slot: {zpath}'
        z = np.load(zpath)
        assert tuple(z['d1'].shape) == (RK, 6, H, W) and tuple(z['bg6'].shape) == (RK, 6, H, W)
        d1 = z['d1'].astype(np.float32)
        background_forecast = z['bg6'].astype(np.float32)
        assert np.isfinite(d1).all() and np.isfinite(background_forecast).all(), f'non-finite stage1 pool slot {k}'
        tr_raw = np.stack([truth_raw_at(k + 1 + l, np.float32) for l in range(RK)], axis=0)
        tn32 = ((tr_raw - mu32b) / sd32b).astype(np.float32)
        truth64 = tn32.astype(np.float64)
        c_slot = np.empty((RK, 6, H, W), dtype=np.float32)
        for l in range(RK):
            mon = cc.slot_datetime(k + 1 + l, meta).month - 1
            c_slot[l] = clim_norm[mon]
        c64 = c_slot.astype(np.float64)
        at64 = truth64 - c64
        TRUTH_STD_SUM_SLOT[i] = truth64.sum(axis=(2, 3))
        TRUTH_STD_SQ_SLOT[i] = (truth64 * truth64).sum(axis=(2, 3))
        TRUTH_ACC_SUM_SLOT[i] = at64.sum(axis=(2, 3))
        TRUTH_ACC_SQ_SLOT[i] = (at64 * at64).sum(axis=(2, 3))
        TRUTblend_linear_panguSD_SLOT[i] = psd_hf(tr_raw)
        truth_wind = np.sqrt(tr_raw[:, 1] * tr_raw[:, 1] + tr_raw[:, 2] * tr_raw[:, 2]).astype(np.float32)
        ev_masks = {'t850_warm_P95': tr_raw[:, 0] > THR_T_P95, 't850_cold_P5': tr_raw[:, 0] < THR_T_P5, 'q850_wet_P90': tr_raw[:, 3] > THR_Q_P90, 'wind850_P90': truth_wind > THR_W_P90}
        for ev in EVENTS:
            TAIL_CNT_SLOT[ev][i] = ev_masks[ev].sum(axis=(1, 2), dtype=np.int64)
        preds = {'pangu_backbone': background_forecast.astype(np.float32)}
        profiles_raw = np.load(cc.profiles_path(k, meta)).astype(np.float32).reshape(26, H, W)
        b_raw, valid_land = land_at(ds, hh)
        background_tensor_float32 = torch.from_numpy(background_forecast)
        trend_s = background_tensor_float32 - background_tensor_float32[:1]
        for s in SEEDS:
            st_s = stages[s]['stats']
            profiles_norm_tensor = ((profiles_raw - st_s['profiles_mean']) / st_s['profiles_std']).astype(np.float32)
            bn_s = np.nan_to_num((np.nan_to_num(b_raw) - st_s['land_mean']) / st_s['land_std'], nan=0.0).astype(np.float32)
            land_in_s = np.concatenate([bn_s, valid_land[None]], axis=0).astype(np.float32)
            profiles_tensor_s = torch.from_numpy(profiles_norm_tensor)[None].expand(RK, 26, H, W)
            land_t_s = torch.from_numpy(land_in_s)[None].expand(RK, 9, H, W)
            z47 = torch.cat([background_tensor_float32, trend_s, profiles_tensor_s, land_t_s], dim=1)
            assert tuple(z47.shape) == (RK, CIN, H, W), tuple(z47.shape)
            single_out = stages[s]['model'](z47.to(DEV))
            single_inc = single_out['increment'].float().cpu().numpy()
            assert tuple(single_inc.shape) == (RK, 6, H, W) and np.isfinite(single_inc).all()
            preds[SEED_ROW[s]] = (background_forecast + single_inc).astype(np.float32)
        if not SINGLE_SEED_MODE:
            ens = np.mean(np.stack([preds[SEED_ROW[s]] for s in SEEDS], axis=0), axis=0).astype(np.float32)
            assert tuple(ens.shape) == (RK, 6, H, W) and np.isfinite(ens).all()
            preds[ENS_ROW] = ens
        for name in MODELS:
            pred = preds[name]
            pred64 = pred.astype(np.float64)
            dn64 = pred64 - truth64
            sqdn = dn64 * dn64
            E[name][i] = np.mean(sqdn, axis=(1, 2, 3))
            PHYS_SQ_SLOT[name][i] = sqdn.sum(axis=(2, 3)) * SD_SCALE_SQ
            PHYS_BIAS_SLOT[name][i] = dn64.sum(axis=(2, 3)) * SD_SCALE
            STD_SUM_SLOT[name][i] = pred64.sum(axis=(2, 3))
            STD_SQ_SLOT[name][i] = (pred64 * pred64).sum(axis=(2, 3))
            ap64 = pred64 - c64
            ACC_SUM_SLOT[name][i] = ap64.sum(axis=(2, 3))
            ACC_SQ_SLOT[name][i] = (ap64 * ap64).sum(axis=(2, 3))
            ACC_AP_AT_SLOT[name][i] = (ap64 * at64).sum(axis=(2, 3))
            REGION_HIGH_SLOT[name][i] = sqdn[:, :, mask_high].sum(axis=(1, 2))
            REGION_LOW_SLOT[name][i] = sqdn[:, :, mask_low].sum(axis=(1, 2))
            pred_phys = (pred * sd32b + mu32b).astype(np.float32)
            PSD_SLOT[name][i] = psd_hf(pred_phys)
            d_t = pred_phys[:, 0] - tr_raw[:, 0]
            acc_tail_slot(name, 't850_warm_P95', d_t, ev_masks['t850_warm_P95'], i)
            acc_tail_slot(name, 't850_cold_P5', d_t, ev_masks['t850_cold_P5'], i)
            d_q = (pred_phys[:, 3] - tr_raw[:, 3]) * np.float32(1000.0)
            acc_tail_slot(name, 'q850_wet_P90', d_q, ev_masks['q850_wet_P90'], i)
            pred_wind = np.sqrt(pred_phys[:, 1] * pred_phys[:, 1] + pred_phys[:, 2] * pred_phys[:, 2]).astype(np.float32)
            acc_tail_slot(name, 'wind850_P90', pred_wind - truth_wind, ev_masks['wind850_P90'], i)
        if (i + 1) % 25 == 0 or i + 1 == n_test:
            el = time.time() - t_loop
            log(f'test eval {i + 1}/{n_test} ({el:.0f}s, eta {(n_test - i - 1) * el / (i + 1):.0f}s)')
        del z, d1, background_forecast, tr_raw, tn32, truth64, c_slot, c64, at64, z47, single_out, single_inc, preds
assert np.isfinite(np.stack([E[m] for m in MODELS])).all(), 'non-finite core errors'
log(f'test loop done elapsed={time.time() - t_loop:.0f}s')
if DEV.startswith('cuda'):
    torch.cuda.empty_cache()
idx_all = np.arange(n_test, dtype=np.int64)
dates_all = [cc.slot_datetime(k, meta).date() for k in test_slots]
PAIRS = [(SEED_ROW[s], 'pangu_backbone') for s in SEEDS]
if not SINGLE_SEED_MODE:
    PAIRS.append((ENS_ROW, 'pangu_backbone'))
    for s in SEEDS:
        PAIRS.append((ENS_ROW, SEED_ROW[s]))

def core_summary_sub(Emat):
    assert Emat.ndim == 2 and Emat.shape[1] == RK and np.isfinite(Emat).all()
    per = np.sqrt(np.mean(Emat, axis=0))
    pooled_primary = float(np.sqrt(np.mean(per ** 2)))
    pooled_sum_l = float(np.sqrt(np.sum(per ** 2)))
    return {'per_lead_rmse': per, 'pooled_primary': pooled_primary, 'pooled_sum_l': pooled_sum_l, 'per_slot_total_rmse': np.sqrt(np.sum(Emat, axis=1))}

def make_boot_indices_sub(n_sub, dates_sub, tag):
    B = 1000
    rng_slot = np.random.default_rng(20261219)
    idx_slot = rng_slot.integers(0, n_sub, size=(B, n_sub), dtype=np.int32)
    dmin, dmax = (min(dates_sub), max(dates_sub))
    windows = []
    day = dmin
    last_start = dmax - dt.timedelta(days=6)
    if last_start < dmin:
        last_start = dmin
    while day <= last_start:
        idxs = np.asarray([j for j, dd in enumerate(dates_sub) if day <= dd < day + dt.timedelta(days=7)], dtype=np.int32)
        if len(idxs) > 0:
            windows.append(idxs)
        day += dt.timedelta(days=1)
    assert len(windows) > 0
    rng_blk = np.random.default_rng(20261219)
    idx_blk = np.empty((B, n_sub), dtype=np.int32)
    for b in range(B):
        chunks = []
        total = 0
        while total < n_sub:
            w = windows[int(rng_blk.integers(0, len(windows)))]
            chunks.append(w)
            total += len(w)
        idx_blk[b] = np.concatenate(chunks)[:n_sub]
    sizes = np.asarray([len(w) for w in windows])
    meta_blk = {'B': B, 'rng_seed': 20261219, 'n_test_slots': int(n_sub), 'method': 'moving block bootstrap over overlapping 7-calendar-day windows [day, day+7) starting on every calendar day inside the test span; each of B replicates draws windows with replacement until >=n_slots slots, then trims to n_slots', 'n_windows': len(windows), 'slots_per_window_min': int(sizes.min()), 'slots_per_window_mean': float(sizes.mean()), 'slots_per_window_max': int(sizes.max()), 'date_min': str(dmin), 'date_max': str(dmax), 'subset_tag': tag}
    return (idx_slot, idx_blk, meta_blk)

def boot_protocol_sub(E_sub, idx_mat):
    B = idx_mat.shape[0]
    pg_mse = E_sub['pangu_backbone'][idx_mat].mean(axis=1)
    pg_prim = np.sqrt(np.mean(pg_mse, axis=1))
    pg_leg = np.sqrt(np.sum(pg_mse, axis=1))
    prim_by = {}
    summary = {}
    for m in MODELS:
        lead_mse = E_sub[m][idx_mat].mean(axis=1)
        prim = np.sqrt(np.mean(lead_mse, axis=1))
        leg = np.sqrt(np.sum(lead_mse, axis=1))
        red = (1.0 - prim / pg_prim) * 100.0
        diff = prim - pg_prim
        prim_by[m] = prim
        summary[m] = {'pooled_rmse_ci95': [float(x) for x in np.percentile(prim, [2.5, 97.5])], 'pooled_red_pct_ci95': [float(x) for x in np.percentile(red, [2.5, 97.5])], 'paired_rmse_diff_vs_pangu_mean': float(diff.mean()), 'paired_rmse_diff_vs_pangu_ci95': [float(x) for x in np.percentile(diff, [2.5, 97.5])], 'significant_better_than_pangu': bool(np.percentile(diff, 97.5) < 0.0), 'sum_l_pooled_rmse_ci95': [float(x) for x in np.percentile(leg, [2.5, 97.5])]}
    paired = {}
    for a, b in PAIRS:
        d_rmse = prim_by[a] - prim_by[b]
        d_red_pp = (prim_by[b] - prim_by[a]) / pg_prim * 100.0
        paired[f'{a}_vs_{b}'] = {'paired_pooled_rmse_diff_mean': float(d_rmse.mean()), 'paired_pooled_rmse_diff_ci95': [float(x) for x in np.percentile(d_rmse, [2.5, 97.5])], 'paired_reduction_diff_pp_mean': float(d_red_pp.mean()), 'paired_reduction_diff_pp_ci95': [float(x) for x in np.percentile(d_red_pp, [2.5, 97.5])], 'a_better_significant': bool(np.percentile(d_rmse, 97.5) < 0.0)}
    return (summary, paired)

def combine_nested(vals):
    first = vals[0]
    if isinstance(first, dict):
        return {k: combine_nested([v[k] for v in vals]) for k in first}
    if isinstance(first, np.ndarray):
        return np.mean(np.stack(vals, axis=0), axis=0)
    return float(np.mean(vals))

def build_phys_models_subset(idx):
    idx = np.asarray(idx, dtype=np.int64)
    n_sub = len(idx)
    n_l = n_sub * CELLS
    n_all = n_sub * RK * CELLS
    n_high = n_sub * RK * 6 * int(mask_high.sum())
    n_low = n_sub * RK * 6 * int(mask_low.sum())
    t_std_s = TRUTH_STD_SUM_SLOT[idx].sum(axis=0)
    t_std_q = TRUTH_STD_SQ_SLOT[idx].sum(axis=0)
    t_acc_s = TRUTH_ACC_SUM_SLOT[idx].sum(axis=0)
    t_acc_q = TRUTH_ACC_SQ_SLOT[idx].sum(axis=0)
    t_psd = TRUTblend_linear_panguSD_SLOT[idx].sum(axis=0)
    tail_cnt = {ev: TAIL_CNT_SLOT[ev][idx].sum(axis=0) for ev in EVENTS}
    out = {}
    for m in MODELS:
        psq = PHYS_SQ_SLOT[m][idx].sum(axis=0)
        pbias = PHYS_BIAS_SLOT[m][idx].sum(axis=0)
        ssum = STD_SUM_SLOT[m][idx].sum(axis=0)
        ssq = STD_SQ_SLOT[m][idx].sum(axis=0)
        asum = ACC_SUM_SLOT[m][idx].sum(axis=0)
        asq = ACC_SQ_SLOT[m][idx].sum(axis=0)
        aap = ACC_AP_AT_SLOT[m][idx].sum(axis=0)
        psd = PSD_SLOT[m][idx].sum(axis=0)
        rmse_l = np.sqrt(psq / n_l).T
        bias_l = (pbias / n_l).T
        rmse_pool = np.sqrt(psq.sum(axis=0) / n_all)
        bias_pool = pbias.sum(axis=0) / n_all
        mp = ssum / n_l
        vp = np.maximum(ssq / n_l - mp * mp, 0.0)
        mt = t_std_s / n_l
        vt = np.maximum(t_std_q / n_l - mt * mt, 1e-30)
        sr_l = np.sqrt(vp / vt).T
        mp_all = ssum.sum(axis=0) / n_all
        vp_all = np.maximum(ssq.sum(axis=0) / n_all - mp_all * mp_all, 0.0)
        mt_all = t_std_s.sum(axis=0) / n_all
        vt_all = np.maximum(t_std_q.sum(axis=0) / n_all - mt_all * mt_all, 1e-30)
        sr_pool = np.sqrt(vp_all / vt_all)
        cov = aap - asum * t_acc_s / n_l
        apv = np.maximum(asq - asum ** 2 / n_l, 0.0)
        atv = np.maximum(t_acc_q - t_acc_s ** 2 / n_l, 0.0)
        acc_l = (cov / np.sqrt(np.maximum(apv * atv, 1e-30))).T
        ap_at_all = aap.sum(axis=0)
        ap_sum_all = asum.sum(axis=0)
        ap_sq_all = asq.sum(axis=0)
        at_sum_all = t_acc_s.sum(axis=0)
        at_sq_all = t_acc_q.sum(axis=0)
        cov_all = ap_at_all - ap_sum_all * at_sum_all / n_all
        vp_all_acc = np.maximum(ap_sq_all - ap_sum_all ** 2 / n_all, 0.0)
        vt_all_acc = np.maximum(at_sq_all - at_sum_all ** 2 / n_all, 0.0)
        acc_pool = cov_all / np.sqrt(np.maximum(vp_all_acc * vt_all_acc, 1e-30))
        psd_l = (psd / np.maximum(t_psd, 1e-30)).T
        psd_pool = psd.sum(axis=0) / np.maximum(t_psd.sum(axis=0), 1e-30)
        entry = {'by_variable': {}, 'extreme_tails': {}, 'terrain': {}}
        for ci, var in enumerate(VAR_NAMES):
            entry['by_variable'][var] = {'rmse_by_lead': rmse_l[ci], 'rmse_pooled': float(rmse_pool[ci]), 'bias_by_lead': bias_l[ci], 'bias_pooled': float(bias_pool[ci]), 'acc_by_lead': acc_l[ci], 'acc_pooled': float(acc_pool[ci]), 'std_ratio_by_lead': sr_l[ci], 'std_ratio_pooled': float(sr_pool[ci]), 'psd_hf_retention_by_lead': psd_l[ci], 'psd_hf_retention_pooled': float(psd_pool[ci])}
        for ev in EVENTS:
            cnt = tail_cnt[ev].astype(np.float64)
            tot = float(cnt.sum())
            tsq = TAIL_SQ_SLOT[m][ev][idx].sum(axis=0)
            tbi = TAIL_BIAS_SLOT[m][ev][idx].sum(axis=0)
            entry['extreme_tails'][ev] = {'rmse_by_lead': np.sqrt(tsq / np.maximum(cnt, 1.0)), 'bias_by_lead': tbi / np.maximum(cnt, 1.0), 'rmse_pooled': float(np.sqrt(tsq.sum() / max(tot, 1.0))), 'bias_pooled': float(tbi.sum() / max(tot, 1.0))}
        pg_hi = float(np.sqrt(REGION_HIGH_SLOT['pangu_backbone'][idx].sum() / n_high))
        pg_lo = float(np.sqrt(REGION_LOW_SLOT['pangu_backbone'][idx].sum() / n_low))
        rmse_hi = float(np.sqrt(REGION_HIGH_SLOT[m][idx].sum() / n_high))
        rmse_lo = float(np.sqrt(REGION_LOW_SLOT[m][idx].sum() / n_low))
        entry['terrain']['high_elevation'] = {'rmse_norm': rmse_hi, 'red_pct_vs_pangu': (1.0 - rmse_hi / pg_hi) * 100.0}
        entry['terrain']['low_elevation'] = {'rmse_norm': rmse_lo, 'red_pct_vs_pangu': (1.0 - rmse_lo / pg_lo) * 100.0}
        out[m] = entry
    count_meta = {'per_lead': n_l, 'all_12_leads': n_all, 'n_test_slots': int(n_sub), 'high_cells': n_high, 'low_cells': n_low, 'high_pixels': int(mask_high.sum()), 'low_pixels': int(mask_low.sum())}
    return (out, tail_cnt, count_meta)

def make_phys_ctx_subset(n_sub, tail_cnt, count_meta):
    clim_sub = dict(clim_ctx)
    clim_sub['acc_definition'] = f'Per variable and lead: Pearson correlation over all {n_sub} evaluation slots x 121 x 121 pixels between pred anomaly and truth anomaly; pooled ACC over all leads also reported.'
    terrain_sub = dict(terrain_ctx)
    terrain_sub['metric'] = f'normalized-domain MSE over all {n_sub} evaluation slots x 12 leads x 6 channels x mask pixels; reduction% vs pangu_backbone'
    return {'units': {v: u for v, u in zip(VAR_NAMES, VAR_UNITS)}, 'variable_order': VAR_NAMES, 'q850_note': 'q850 reported in g/kg (raw kg/kg multiplied by 1000)', 'cell_counts': count_meta, 'rmse_definition': f'per-lead RMSE = sqrt(mean over {n_sub} slots x 121 x 121 pixels of squared physical error); pooled = sqrt(mean over all leads, slots, pixels)', 'bias_definition': 'mean(pred - truth) in physical units over the same cell set', 'std_ratio_definition': f'pooled std(pred)/std(truth) per variable over all {n_sub} slots x 12 leads x pixels (computed in normalized domain; affine unit scaling cancels identically in the ratio)', 'acc': clim_sub, 'psd_high_frequency': psd_ctx, 'extreme_tails': tail_ctx, 'tail_counts_by_lead': {ev: [int(x) for x in tail_cnt[ev].tolist()] for ev in EVENTS}, 'tail_counts_pooled': {ev: int(tail_cnt[ev].sum()) for ev in EVENTS}, 'terrain': terrain_sub, 'ensemble_note': 'single_stage_ens_field is an equal-weight linear average of the per-seed single-stage prediction fields in norm_southwest_china space (same bg6 background + per-seed increment)'}

def round_nested(obj, nd=6):
    if isinstance(obj, dict):
        return {k: round_nested(v, nd) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return np.round(obj.astype(np.float64), nd).tolist()
    if isinstance(obj, (list, tuple)):
        return [round_nested(v, nd) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), nd)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj

def all_finite_nested(obj):
    if isinstance(obj, dict):
        return all((all_finite_nested(v) for v in obj.values()))
    if isinstance(obj, (list, tuple)):
        return all((all_finite_nested(v) for v in obj))
    if isinstance(obj, np.ndarray):
        return bool(np.isfinite(obj).all())
    if isinstance(obj, (np.floating, float)):
        return bool(math.isfinite(float(obj)))
    return True

def headline_of(r):
    return {'pooled_rmse': r['pooled_rmse'], 'pooled_red_pct': r['pooled_red_pct'], 'pooled_rmse_sum_l': r['pooled_rmse_sum_l'], 'pooled_red_pct_sum_l': r['pooled_red_pct_sum_l'], 'boot_slot_red_ci95': r['boot_slot']['pooled_red_pct_ci95'], 'boot_block7d_red_ci95': r['boot_block7d']['pooled_red_pct_ci95'], 'boot_block7d_paired_rmse_diff_ci95': r['boot_block7d']['paired_rmse_diff_vs_pangu_ci95']}

def build_eval_payload(tag, idx, slots_sub, dates_sub):
    idx = np.asarray(idx, dtype=np.int64)
    n_sub = len(idx)
    E_sub = {m: E[m][idx] for m in MODELS}
    base = {m: core_summary_sub(E_sub[m]) for m in MODELS}
    PG = base['pangu_backbone']
    for m in MODELS:
        base[m]['pooled_red_pct'] = (1.0 - base[m]['pooled_primary'] / PG['pooled_primary']) * 100.0
        base[m]['per_lead_red_pct'] = (1.0 - base[m]['per_lead_rmse'] / PG['per_lead_rmse']) * 100.0
    ALL_ROWS = {m: base[m] for m in MODELS}
    idx_slot_mat, idx_blk_mat, block_meta = make_boot_indices_sub(n_sub, dates_sub, tag)
    boot_slot, paired_slot = boot_protocol_sub(E_sub, idx_slot_mat)
    boot_blk, paired_blk = boot_protocol_sub(E_sub, idx_blk_mat)
    log(f"[{tag}] bootstraps done: n={n_sub} slot B={idx_slot_mat.shape[0]} rng=20261219; block7d windows={block_meta['n_windows']} mean_slots={block_meta['slots_per_window_mean']:.2f} dates={block_meta['date_min']}..{block_meta['date_max']}")
    phys_models, tail_cnt, count_meta = build_phys_models_subset(idx)
    phys_ctx = make_phys_ctx_subset(n_sub, tail_cnt, count_meta)
    model_rows = {}
    for name, row in ALL_ROWS.items():
        d = {'pooled_rmse': round(float(row['pooled_primary']), 6), 'pooled_rmse_precise': float(row['pooled_primary']), 'pooled_red_pct': round(float(row['pooled_red_pct']), 3), 'pooled_red_pct_precise': float(row['pooled_red_pct']), 'per_lead_rmse': [round(float(x), 6) for x in row['per_lead_rmse']], 'per_lead_rmse_precise': [float(x) for x in row['per_lead_rmse']], 'per_lead_red_pct': [round(float(x), 3) for x in row['per_lead_red_pct']], 'pooled_rmse_sum_l': round(float(row['pooled_sum_l']), 6), 'pooled_rmse_sum_l_precise': float(row['pooled_sum_l']), 'pooled_red_pct_sum_l': round((1.0 - row['pooled_sum_l'] / PG['pooled_sum_l']) * 100.0, 3), 'boot_slot': boot_slot[name], 'boot_block7d': boot_blk[name], 'per_slot_total_rmse': [round(float(x), 6) for x in row['per_slot_total_rmse']], 'per_slot_n_leads': [RK] * n_sub}
        model_rows[name] = d
    headline = {name: headline_of(model_rows[name]) for name in MODELS}
    payload = {'tag': tag, 'n': int(n_sub), 'slots': [int(k) for k in slots_sub], 'first_dt': cc.slot_datetime(slots_sub[0], meta).strftime('%Y-%m-%d %H:%M'), 'last_dt': cc.slot_datetime(slots_sub[-1], meta).strftime('%Y-%m-%d %H:%M'), 'pangu_pooled_rmse': model_rows['pangu_backbone']['pooled_rmse'], 'models': model_rows, 'physical_metrics_context': phys_ctx, 'physical_metrics': {'models': round_nested(phys_models, 6)}, 'bootstrap': {'paired_slot': {'B': 1000, 'rng_seed': 20261219, 'method': 'paired bootstrap resampling the test slots with replacement; identical indices for all models', 'double_square_fixed': True}, 'moving_block_7d': block_meta, 'paired_comparisons_slot': paired_slot, 'paired_comparisons_block7d': paired_blk, 'note': 'CIs use corrected formula: lead_mse=E[m][idx].mean(axis=1); prim=sqrt(mean_l(lead_mse)); leg=sqrt(sum_l(lead_mse)).'}, 'headline': headline}
    return (payload, phys_models, base)
test_payload, PHYS_TEST, test_base = build_eval_payload('test' if A.limit_slots == 0 else f'test_subset_first{A.limit_slots}', idx_all, test_slots, dates_all)
payload_511 = None
if A.limit_slots == 0:
    idx_511 = np.arange(4, n_test - 4, dtype=np.int64)
    slots_511 = [int(test_slots[i]) for i in idx_511]
    dates_511 = [cc.slot_datetime(k, meta).date() for k in slots_511]
    assert len(idx_511) == 511, len(idx_511)
    payload_511, PHYS_511, base_511 = build_eval_payload('test_511_boundary', idx_511, slots_511, dates_511)
baseline_crosscheck = {'file': A.baseline_eval_json, 'available': False, 'pass': True, 'checked_full_test': bool(A.limit_slots == 0)}
ref_single_expected = None
if os.path.exists(A.baseline_eval_json) and A.limit_slots == 0:
    with open(A.baseline_eval_json, 'r', encoding='utf-8') as f:
        bj = json.load(f)
    details = {}
    maxdiff = 0.0
    ref_models = {'pangu_backbone': 'pangu_backbone'}
    if 1701 in SEEDS:
        ref_models[SEED_ROW[1701]] = 'single_stage_47ch'
    for cur_key, ref_key in ref_models.items():
        rm = bj.get('models', {}).get(ref_key)
        if rm is None:
            continue
        ref = float(rm['pooled_rmse_precise'])
        cur = float(test_payload['models'][cur_key]['pooled_rmse_precise'])
        ad = abs(cur - ref)
        maxdiff = max(maxdiff, ad)
        details[cur_key] = {'reference_model_key': ref_key, 'reference_pooled_rmse': ref, 'recomputed_pooled_rmse': cur, 'abs_diff': ad, 'reference_pooled_red_pct': rm.get('pooled_red_pct'), 'recomputed_pooled_red_pct': test_payload['models'][cur_key]['pooled_red_pct']}
    if 1701 in SEEDS:
        ref_single_expected = bj.get('models', {}).get('single_stage_47ch', {}).get('pooled_rmse_precise')
    pass_ck = bool(not details or maxdiff < 0.0002)
    baseline_crosscheck = {'file': A.baseline_eval_json, 'available': bool(details), 'models': details, 'max_abs_diff_pooled_rmse': float(maxdiff), 'pass': pass_ck, 'checked_full_test': True, 'note': 'pangu_backbone and (when seed 1701 is loaded) single_stage_47ch point RMSE are cross-checked against eval_single_stage.json'}
    log(f'baseline crosscheck vs {A.baseline_eval_json}: models={list(details)} max_abs_diff={maxdiff:.3e} pass={pass_ck}')
else:
    log(f'baseline crosscheck skipped (missing file or subset mode): {A.baseline_eval_json}')
selfcheck = {'splits_zero_overlap_strict_order': True, 'evaluated_slots_is_expected': bool(A.limit_slots == 0 and n_test == 519), 'stage1_random_init_window_true': bool(stage1_info['init'] == 'random_from_scratch' and stage1_info['window_bottleneck'] is True), 'single_stage_ckpts_random_init_param_match': bool(all((st['info']['init'] == 'random_from_scratch' and st['info']['params'] == 3628320 and (st['info']['in_ch'] == 47) and (st['info']['width'] == 136) and (st['info']['test_slots_used'] is False) and (st['info']['test_slots_loaded'] is False) for st in stages.values()))), 'single_stage_seeds': [int(s) for s in SEEDS], 'single_stage_ensemble_is_equal_weight_field_mean': bool(SINGLE_SEED_MODE or len(SEEDS) >= 2), 'pool_coverage_1971': bool(stage1_info['coverage_files_ok'] == 1971 and stage1_info['coverage_candidates'] == 1971), 'all_core_errors_finite': bool(np.isfinite(np.stack([E[m] for m in MODELS])).all()), 'all_physical_metrics_finite': bool(all_finite_nested(PHYS_TEST) and (payload_511 is None or all_finite_nested(PHYS_511))), 'pangu_reduction_zero': bool(abs(test_payload['models']['pangu_backbone']['pooled_red_pct_precise']) < 1e-09), 'bootstrap_ci_finite': bool(all_finite_nested({m: test_payload['models'][m]['boot_slot'] for m in MODELS}) and all_finite_nested({m: test_payload['models'][m]['boot_block7d'] for m in MODELS})), 'baseline_point_crosscheck_pass': bool(baseline_crosscheck['pass']), 'baseline_point_crosscheck_applicable': bool(baseline_crosscheck.get('available')), 'limit_slots': int(A.limit_slots), 'full_test_eval': bool(A.limit_slots == 0)}
for s in SEEDS:
    selfcheck[f'single_stage_s{s}_red_pct'] = test_payload['models'][SEED_ROW[s]]['pooled_red_pct']
    selfcheck[f'single_stage_s{s}_red_ci95_slot'] = test_payload['models'][SEED_ROW[s]]['boot_slot']['pooled_red_pct_ci95']
    selfcheck[f'single_stage_s{s}_red_ci95_block7d'] = test_payload['models'][SEED_ROW[s]]['boot_block7d']['pooled_red_pct_ci95']
if not SINGLE_SEED_MODE:
    selfcheck['single_stage_ens_field_red_pct'] = test_payload['models'][ENS_ROW]['pooled_red_pct']
    selfcheck['single_stage_ens_field_red_ci95_slot'] = test_payload['models'][ENS_ROW]['boot_slot']['pooled_red_pct_ci95']
    selfcheck['single_stage_ens_field_red_ci95_block7d'] = test_payload['models'][ENS_ROW]['boot_block7d']['pooled_red_pct_ci95']
if A.limit_slots == 0:
    selfcheck['overall_pass'] = bool(selfcheck['evaluated_slots_is_expected'] and selfcheck['stage1_random_init_window_true'] and selfcheck['single_stage_ckpts_random_init_param_match'] and selfcheck['pool_coverage_1971'] and selfcheck['all_core_errors_finite'] and selfcheck['all_physical_metrics_finite'] and selfcheck['pangu_reduction_zero'] and selfcheck['bootstrap_ci_finite'] and selfcheck['baseline_point_crosscheck_pass'])
else:
    selfcheck['overall_pass'] = bool(selfcheck['all_core_errors_finite'] and selfcheck['single_stage_ckpts_random_init_param_match'] and selfcheck['bootstrap_ci_finite'])
res = {'task': 'eval_single_stage_seeds', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start_all, 1), 'device': DEV, 'host': os.uname().nodename, 'torch': torch.__version__, 'splits': {'train_slots_file': splits['train_file'], 'val_slots_file': splits['val_file'], 'test_slots_file': splits['test_file'], 'sizes': splits['sizes'], 'overlaps': splits['overlaps'], 'first_dt': splits['first_dt'], 'last_dt': splits['last_dt']}, 'normalization': {'file': cc.NORM_FILE, 'scope': norm.get('scope'), 'n_slots': norm.get('n_slots'), 'sha256': norm_sha, 'only_norm_used': 'norm_southwest_china.json'}, 'stage1': stage1_info, 'single_stage_models': {str(s): stages[s]['info'] for s in SEEDS}, 'ensemble_definition': 'single_stage_ens_field = (1/3) * sum_s single_stage_seed_s prediction fields in norm_southwest_china domain; equal weight per seed; predicted field = bg6 + increment_s. When only one --single-ckpt is provided, the single-stage row is named single_stage_47ch (compatible with eval_single_stage.json) and no ensemble row is emitted.', 'metric_definition': {'e_l': 'mean over 6 channels x 121 x 121 of (pred_norm - truth_norm)^2, norm_southwest_china domain', 'per_lead_rmse': 'sqrt(mean over slots of e_l)', 'pooled_primary': 'sqrt(mean_l(mean_slots(e_l)))  [task spec]', 'pooled_rmse_sum_l': 'sqrt(sum_l(mean_slots(e_l)))  [sum_l convention; = sqrt(12)*primary here]', 'reduction_pct': '(1 - model/pangu_backbone) * 100 using the same pooled definition', 'single_stage_47ch': 'pred = b_l + SingleStageModel(Z_47)_l; Z_47=[b_l(6), b_l-b_0(6), profiles_norm(26), land_norm(8), mask(1)]; no Stage-1 delta1'}, 'bootstrap_correction': {'double_square_bug_fixed': True, 'corrected_formula': 'lead_mse=E[m][idx].mean(axis=1); prim=sqrt(mean_l(lead_mse)); leg=sqrt(sum_l(lead_mse))'}, 'test': test_payload, 'test_511_boundary': payload_511, 'test_n': int(n_test), 'test_511_boundary_n': int(len(idx_511)) if payload_511 is not None else None, 'pangu_pooled_rmse': test_payload['pangu_pooled_rmse'], 'models': test_payload['models'], 'physical_metrics_context': test_payload['physical_metrics_context'], 'physical_metrics': test_payload['physical_metrics'], 'bootstrap': test_payload['bootstrap'], 'headline': test_payload['headline'], 'baseline_crosscheck': baseline_crosscheck, 'selfcheck': selfcheck, 'quick_run_subset': bool(A.limit_slots > 0), 'limit_slots': int(A.limit_slots)}
res = to_jsonable(res)
out_json = A.out
out_txt = out_json[:-5] + '.txt' if out_json.endswith('.json') else out_json + '.txt'
atomic_write_text(json.dumps(res, indent=1, ensure_ascii=False), out_json)
log(f'wrote {out_json}')
if not selfcheck['overall_pass']:
    log(f'WARNING selfcheck overall_pass=False (quick_run subset={A.limit_slots > 0}); continuing to render txt')

def fmt_ci(v, nd=3, signed=True):
    if v is None:
        return 'NA'
    fmt = f'{{:+.{nd}f}}' if signed else f'{{:.{nd}f}}'
    return '[' + ','.join((fmt.format(float(x)) for x in v)) + ']'

def render_subset_txt(payload, title, key_models):
    lines = []
    add = lines.append
    add('')
    add('=' * 120)
    add(f"{title}  (n={payload['n']}, first={payload['first_dt']}, last={payload['last_dt']})")
    add('=' * 120)
    add('Core pooled table (norm_southwest_china domain)')
    add('  pooled_primary = sqrt(mean_l(mean_slots(e_l))) [task spec]')
    add('  pooled_sum_l  = sqrt(sum_l(mean_slots(e_l)))  [sum_l; = sqrt(12)*primary here]')
    add(f"  {'model':24s} {'pooled':>9s} {'sum_l':>9s} {'red_pct':>9s}  {'slot_red_CI95%':<22s} {'block7d_red_CI95%':<22s} {'block7d_diff_rmse_CI95':<24s}")
    for name in payload['models']:
        r = payload['models'][name]
        add(f"  {name:24s} {r['pooled_rmse']:9.6f} {r['pooled_rmse_sum_l']:9.6f} {r['pooled_red_pct']:+8.3f}%  {fmt_ci(r['boot_slot']['pooled_red_pct_ci95']):<22s} {fmt_ci(r['boot_block7d']['pooled_red_pct_ci95']):<22s} {fmt_ci(r['boot_block7d']['paired_rmse_diff_vs_pangu_ci95'], 4):<24s}")
    add('')
    add('Corrected bootstrap protocols (no double-square; identical to eval_single_stage.py):')
    add(f"  slot: B={payload['bootstrap']['paired_slot']['B']} rng={payload['bootstrap']['paired_slot']['rng_seed']} {payload['bootstrap']['paired_slot']['method']}")
    bm = payload['bootstrap']['moving_block_7d']
    add(f"  block7d: B={bm['B']} rng={bm['rng_seed']} windows={bm['n_windows']} slots/window mean={bm['slots_per_window_mean']:.2f} range={bm['slots_per_window_min']}..{bm['slots_per_window_max']} dates={bm['date_min']}..{bm['date_max']}")
    for proto, pairs in (('slot', payload['bootstrap']['paired_comparisons_slot']), ('block7d', payload['bootstrap']['paired_comparisons_block7d'])):
        for pname, p in pairs.items():
            add(f"  paired[{proto}] {pname}: rmse_diff={p['paired_pooled_rmse_diff_mean']:+.6f} CI95={fmt_ci(p['paired_pooled_rmse_diff_ci95'], 6)} | red_diff={p['paired_reduction_diff_pp_mean']:+.3f}pp CI95={fmt_ci(p['paired_reduction_diff_pp_ci95'], 3)}")
    add('')
    add('Per-lead RMSE (norm_southwest_china) for all models:')
    add('  lead  ' + '  '.join((f'{m:>20s}' for m in key_models)))
    for l in range(RK):
        add(f'  {l:2d}    ' + '  '.join((f"{payload['models'][m]['per_lead_rmse'][l]:20.6f}" for m in key_models)))
    add('')
    add('Physical-unit per-variable metrics (full per-lead arrays in JSON):')
    add('  units: ' + ', '.join((f'{v}={u}' for v, u in zip(VAR_NAMES, VAR_UNITS))) + '; q850 converted kg/kg -> g/kg (x1000)')
    add(f"  ACC: monthly climatology from 1024 train-slot init frames only (month_counts={clim_ctx['month_counts']})")
    for var, unit in zip(VAR_NAMES, VAR_UNITS):
        add(f"  [{var} ({unit})] {'model':24s} {'rmse_pool':>12s} {'bias_pool':>12s} {'acc_pool':>9s} {'acc_meanL':>10s} {'std_ratio':>10s} {'psd_ret':>9s}")
        for name in key_models:
            x = payload['physical_metrics']['models'][name]['by_variable'][var]
            acc_mean = float(np.mean(x['acc_by_lead']))
            add(f"    {'':22s}{name:24s} {x['rmse_pooled']:12.6f} {x['bias_pooled']:+12.6f} {x['acc_pooled']:9.5f} {acc_mean:10.5f} {x['std_ratio_pooled']:10.5f} {x['psd_hf_retention_pooled']:9.5f}")
    add('')
    add('Extreme-tail conditional metrics (physical units; truth-quantile masks; pooled over all leads):')
    for ev in EVENTS:
        tctx = payload['physical_metrics_context']['extreme_tails'][ev]
        add(f"  [{ev}] units={tctx['units']} rule={tctx['rule']} threshold={tctx['threshold']:.6g} pooled_cells={payload['physical_metrics_context']['tail_counts_pooled'][ev]}")
        for name in key_models:
            x = payload['physical_metrics']['models'][name]['extreme_tails'][ev]
            add(f"    {name:24s} rmse={x['rmse_pooled']:.6f}  bias={x['bias_pooled']:+.6f}")
    add('')
    add('Terrain elevation strata: reduction% vs pangu_backbone (norm_southwest_china MSE; top/bottom 1/3 = 4880 pixels each):')
    add(f"  dem_high_min={terrain_ctx['dem_high_min']:.5f} dem_low_max={terrain_ctx['dem_low_max']:.5f} middle_excluded={terrain_ctx['excluded_middle_pixels']}")
    for name in payload['models']:
        t = payload['physical_metrics']['models'][name]['terrain']
        add(f"  {name:24s} high_elev_red={t['high_elevation']['red_pct_vs_pangu']:+7.3f}%  low_elev_red={t['low_elevation']['red_pct_vs_pangu']:+7.3f}%")
    return lines
lines = []
add = lines.append
add('single-stage 47-ch evaluation on 519 test slots (field ensemble when multiple seeds)')
add(f"generated_at: {res['generated_at']}  elapsed_sec: {res['elapsed_sec']}  device: {res['device']}  limit_slots={A.limit_slots}")
add(f"split: train 1024 ({splits['first_dt']['train']}..{splits['last_dt']['train']}), val 428 ({splits['first_dt']['val']}..{splits['last_dt']['val']}), test 519 ({splits['first_dt']['test']}..{splits['last_dt']['test']}); overlaps=0, strict order")
add(f"normalization: norm_southwest_china.json ONLY scope={norm.get('scope')} n_slots={norm.get('n_slots')} sha256={norm_sha[:16]}...")
add(f"Stage-1 (pool lineage): {stage1_info['checkpoint']} sha256={stage1_info['checkpoint_sha256'][:16]}... init={stage1_info['init']} window_bottleneck=True best_val={stage1_info['best_val']} best_step={stage1_info['best_step']}")
for s in SEEDS:
    si = stages[s]['info']
    add(f"single-stage s{s}: {si['checkpoint']} sha256={si['sha256'][:16]}... params={si['params']} in_ch={si['in_ch']} width={si['width']} heads={si['heads']} init={si['init']} best_val={si['best_val']} best_step={si['best_step']}")
add(f"ensemble: {res['ensemble_definition']}")
if A.limit_slots > 0:
    add('WARNING: QUICK-RUN SUBSET ONLY (--limit-slots %d); metrics are NOT the official 519-slot results.' % A.limit_slots)
lines.extend(render_subset_txt(test_payload, 'MAIN TEST 519' if A.limit_slots == 0 else f'QUICK-RUN SUBSET first {A.limit_slots} test slots', MODELS))
if payload_511 is not None:
    lines.append('')
    lines.append('TEST 511 BOUNDARY SUBSET = test_slots[4:-4]')
    lines.extend(render_subset_txt(payload_511, 'TEST 511 BOUNDARY SENSITIVITY', MODELS))
lines.append('')
lines.append('Baseline point cross-check:')
lines.append(f"  file={baseline_crosscheck['file']} available={baseline_crosscheck.get('available')} pass={baseline_crosscheck.get('pass')} max_abs_diff_pooled_rmse={baseline_crosscheck.get('max_abs_diff_pooled_rmse')}")
if baseline_crosscheck.get('available'):
    for m, d in baseline_crosscheck.get('models', {}).items():
        lines.append(f"  {m:24s} ref={d['reference_pooled_rmse']:.9f} new={d['recomputed_pooled_rmse']:.9f} diff={d['abs_diff']:.3e}")
lines.append('')
lines.append('Selfcheck:')
for k, v in res['selfcheck'].items():
    lines.append(f'  {k}: {v}')
atomic_write_text('\n'.join(lines) + '\n', out_txt)
log(f'wrote {out_txt}')
summ = ' '.join((f"{m}={test_payload['models'][m]['pooled_red_pct']:+.3f}%" for m in MODELS))
log(f"SINGLE-STAGE-SEEDS-EVAL-DONE pass={selfcheck['overall_pass']} {summ}")
if A.limit_slots == 0 and (not selfcheck['overall_pass']):
    raise SystemExit('full 519 selfcheck failed')
