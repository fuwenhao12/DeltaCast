"""Evaluate Stage-1-only predictions from the precomputed Stage-1 pool.
Inputs: split files, Stage-1 pool directory, and normalization statistics.
Outputs: JSON and text summary for the supporting Stage-1 baseline."""
import argparse
import datetime as dt
import json
import math
import os
import sys
import time
import numpy as np
import torch
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train'))
import common as cc
RK = 12
H = W = 121
CELLS = H * W
N_PIXELS = CELLS
VAR_NAMES = cc.CHANNELS
VAR_UNITS = ['K', 'm/s', 'm/s', 'g/kg', 'm2/s2', 'm2/s2']
VAR_SCALE = np.asarray([1.0, 1.0, 1.0, 1000.0, 1.0, 1.0], dtype=np.float64)
ap = argparse.ArgumentParser(description='Evaluate Stage-1-only predictions from the precomputed Stage-1 pool.')
ap.add_argument('--pools', required=True, help='Stage-1 pool directories, one per seed')
ap.add_argument('--seeds', default='', help='seed ids matching pools, heads, checkpoints')
ap.add_argument('--model-prefix', default='stage1_only', help='output model row prefix')
ap.add_argument('--out', required=True, help='output file path')
ap.add_argument('--limit-slots', type=int, default=0, help='evaluate first N slots only (0 = all)')
A = ap.parse_args()

def _split_csv(s):
    return [x.strip() for x in str(s).split(',') if x.strip()]
POOL_PATHS = _split_csv(A.pools)
if not A.seeds:
    if len(POOL_PATHS) == 3:
        SEEDS = [1701, 2701, 3701]
    else:
        ap.error('--seeds is required when --pools has fewer than 3 entries')
else:
    SEEDS = [int(x) for x in _split_csv(A.seeds)]
assert 1 <= len(POOL_PATHS) <= 3, f'need 1..3 pools, got {len(POOL_PATHS)}'
assert len(POOL_PATHS) == len(SEEDS), (len(POOL_PATHS), len(SEEDS))
assert len(set(SEEDS)) == len(SEEDS), f'duplicate seeds: {SEEDS}'
assert len(set((os.path.abspath(p) for p in POOL_PATHS))) == len(POOL_PATHS), f'duplicate pools: {POOL_PATHS}'
POOL_BY_SEED = dict(zip(SEEDS, POOL_PATHS))
PREFIX = str(A.model_prefix)
QUICK_RUN = A.limit_slots > 0
assert not QUICK_RUN or 0 < A.limit_slots <= 519, A.limit_slots
N_EVAL = A.limit_slots if QUICK_RUN else 519
USdeltacast_pangu_ensHYS = not QUICK_RUN
MODELS = ['pangu_backbone']
for _s in SEEDS:
    MODELS.append(f'{PREFIX}_seed{_s}')
if len(SEEDS) >= 2:
    MODELS.append(f'{PREFIX}_ens_field')
torch.set_num_threads(max(1, min(16, os.cpu_count() or 1)))
DEV = 'cpu'

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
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
log(f'eval_stage1_only start pid={os.getpid()} host={os.uname().nodename} device={DEV} threads={torch.get_num_threads()} torch={torch.__version__} seeds={SEEDS} pools={POOL_PATHS} prefix={PREFIX}')
splits = cc.validate_splits()
meta = splits['meta']
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
train_slots = splits['train']
val_slots = splits['val']
test_slots = splits['test']
assert len(train_slots) == 1024 and len(val_slots) == 428 and (len(test_slots) == 519)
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
log(f"splits PASS train=1024 val=428 test=519 overlaps=0 strict_order=True; norm={cc.NORM_FILE} scope={norm.get('scope')} sha256={norm_sha[:16]}...")

def _coverage_for(pool):
    p = os.path.join(pool, 'precompute_coverage.json')
    if os.path.exists(p):
        return p
    return f'{cc.DATA_ROOT}/precompute_coverage.json'

def check_pool_coverage(seed, pool):
    assert os.path.isdir(pool), f'missing pool dir (seed {seed}): {pool}'
    cov_file = _coverage_for(pool)
    assert os.path.exists(cov_file), f'missing precompute coverage (seed {seed}): {cov_file}'
    with open(cov_file, 'r', encoding='utf-8') as f:
        cov = json.load(f)
    assert int(cov.get('candidates_history_valid', -1)) == 1971, f"seed {seed} coverage candidates={cov.get('candidates_history_valid')}"
    assert int(cov.get('files_ok', -1)) == 1971, f"seed {seed} coverage files_ok={cov.get('files_ok')}"
    assert cov.get('split_sizes') == {'train': 1024, 'val': 428, 'test': 519}, cov.get('split_sizes')
    if cov.get('out_dir') is not None:
        assert os.path.abspath(str(cov['out_dir'])) == os.path.abspath(pool), f"coverage out_dir mismatch seed {seed}: {cov.get('out_dir')} vs {pool}"
    if 'window_bottleneck' in cov:
        assert cov['window_bottleneck'] is True, f'seed {seed} coverage window_bottleneck != True'
    if 'init' in cov:
        assert cov['init'] == 'random_from_scratch', f"seed {seed} coverage init={cov.get('init')}"
    return {'seed': int(seed), 'pool_dir': os.path.abspath(pool), 'coverage_file': cov_file, 'coverage_sha256': cc.sha256_file(cov_file), 'coverage_files_ok': int(cov['files_ok']), 'coverage_candidates': int(cov['candidates_history_valid']), 'checkpoint_sha256': cov.get('checkpoint_sha256'), 'init': cov.get('init'), 'window_bottleneck': cov.get('window_bottleneck')}
COVERAGE_BY_SEED = {s: check_pool_coverage(s, POOL_BY_SEED[s]) for s in SEEDS}
for _s in SEEDS:
    _ci = COVERAGE_BY_SEED[_s]
    log(f"pool s{_s} coverage OK: {_ci['pool_dir']} files_ok={_ci['coverage_files_ok']}/1971 init={_ci['init']} window_bottleneck={_ci['window_bottleneck']}")

def truth_raw_at(kl, dtype=np.float32):
    kl = int(kl)
    assert 0 <= kl < T, f'slot out of range: {kl}'
    d, p = divmod(kl, 4)
    d = min(d, N - 1)
    assert str(mask[d]) == '1', f'truth mask missing at kl={kl}'
    a = np.asarray(CH[d, :, p], dtype=dtype)
    assert np.isfinite(a).all(), f'non-finite truth at kl={kl}'
    return a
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
terrain_ctx = {'static_source': 'common.build_static_terrain (1024 train slots only, z1000 proxy)', 'static_hash': static_hash, 'n_grid_points': N_PIXELS, 'high_elevation_definition': 'top 1/3 static DEM grid points (highest values)', 'low_elevation_definition': 'bottom 1/3 static DEM grid points (lowest values, basin proxy)', 'high_pixels': int(n_third), 'low_pixels': int(n_third), 'excluded_middle_pixels': int(N_PIXELS - 2 * n_third), 'dem_high_min': float(dem_flat[dem_order[-n_third]]), 'dem_low_max': float(dem_flat[dem_order[n_third - 1]]), 'metric': 'normalized-domain MSE over all 519 slots x 12 leads x 6 channels x mask pixels; reduction% vs pangu_backbone'}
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
clim_ctx = {'scope': "monthly raw physical climatology computed ONLY from the 1024 train slots' init frames", 'month_counts': [int(x) for x in clim_cnt.tolist()], 'keyed_by': 'calendar month of the valid target time (truth/forecast anomaly = field - clim[month])', 'acc_definition': 'Per variable and lead: Pearson correlation over all 519 slots x 121 x 121 pixels between pred anomaly and truth anomaly; pooled ACC over all leads also reported.'}
log(f'calibration clim from 1024 train init frames: month_counts={clim_cnt.tolist()}')
del clim_sum, clim_raw
n_test = len(test_slots)
total_cells = n_test * RK * CELLS
buf_t = np.empty(total_cells, dtype=np.float32)
buf_q = np.empty(total_cells, dtype=np.float32)
buf_w = np.empty(total_cells, dtype=np.float32)
pos = 0
t_thr = time.time()
for si, k in enumerate(test_slots):
    for l in range(RK):
        raw = truth_raw_at(int(k) + 1 + l, np.float32)
        buf_t[pos:pos + CELLS] = raw[0].ravel()
        buf_q[pos:pos + CELLS] = raw[3].ravel()
        u = raw[1]
        v = raw[2]
        buf_w[pos:pos + CELLS] = np.sqrt(u * u + v * v).ravel()
        pos += CELLS
    if (si + 1) % 100 == 0:
        log(f'tail-threshold truth prepass {si + 1}/{n_test} ({time.time() - t_thr:.0f}s)')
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
ENV_CH = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
PHYS_SQ = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
PHYS_BIAS = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
STD_SUM_P = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
STD_SQ_P = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
ACC_SUM_P = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
ACC_SQ_P = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
ACC_AP_AT = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
PSD_P = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODELS}
REGION_SQ_HIGH = {m: 0.0 for m in MODELS}
REGION_SQ_LOW = {m: 0.0 for m in MODELS}
TAIL_SQ = {m: {ev: np.zeros(RK, dtype=np.float64) for ev in EVENTS} for m in MODELS}
TAIL_BIAS = {m: {ev: np.zeros(RK, dtype=np.float64) for ev in EVENTS} for m in MODELS}
ERR_PIX_SUM = {m: np.zeros((6, H, W), dtype=np.float64) for m in MODELS}
TRUTH_STD_SUM = np.zeros((RK, 6), dtype=np.float64)
TRUTH_STD_SQ = np.zeros((RK, 6), dtype=np.float64)
TRUTH_ACC_SUM = np.zeros((RK, 6), dtype=np.float64)
TRUTH_ACC_SQ = np.zeros((RK, 6), dtype=np.float64)
TRUTblend_linear_panguSD = np.zeros((RK, 6), dtype=np.float64)
TAIL_CNT = {ev: np.zeros(RK, dtype=np.int64) for ev in EVENTS}
SD_SCALE = sd64[:, 0, 0] * VAR_SCALE
SD_SCALE_SQ = SD_SCALE ** 2

def psd_hf(fields_phys):
    arr = fields_phys.astype(np.float32, copy=False)
    arr = arr - arr.mean(axis=(2, 3), keepdims=True)
    F = np.fft.rfft2(arr * WIN, axes=(2, 3))
    P = F.real * F.real + F.imag * F.imag
    return P[:, :, HF_MASK].sum(axis=-1).astype(np.float64) / float(CELLS * CELLS)

def acc_tail(name, ev, diff, mask):
    sq_acc = TAIL_SQ[name][ev]
    b_acc = TAIL_BIAS[name][ev]
    for l in range(RK):
        ml = mask[l]
        if ml.any():
            v = diff[l][ml].astype(np.float64)
            sq_acc[l] += float(np.dot(v, v))
            b_acc[l] += float(v.sum())
n_eval = N_EVAL
BACKGROUND_MAX_DIFF = 0.0
t_loop = time.time()
for i, k in enumerate(test_slots[:n_eval]):
    k = int(k)
    z_by_seed = {}
    background_forecast_reference = None
    for s in SEEDS:
        zpath = os.path.join(POOL_BY_SEED[s], f'slot_{k}.npz')
        assert os.path.exists(zpath), f'missing pool slot s{s}: {zpath}'
        with np.load(zpath) as z:
            assert tuple(z['d1'].shape) == (RK, 6, H, W) and tuple(z['bg6'].shape) == (RK, 6, H, W)
            d1_s = z['d1'].astype(np.float32)
            background_forecast_seed = z['bg6'].astype(np.float32)
        assert np.isfinite(d1_s).all() and np.isfinite(background_forecast_seed).all(), f'non-finite pool slot s{s} k={k}'
        if background_forecast_reference is None:
            background_forecast_reference = background_forecast_seed
        else:
            _bd = float(np.max(np.abs(background_forecast_seed - background_forecast_reference)))
            BACKGROUND_MAX_DIFF = max(BACKGROUND_MAX_DIFF, _bd)
            assert _bd <= 1e-05, f'bg6 mismatch across pools at slot k={k} seed s={s}: maxabs={_bd}'
        z_by_seed[s] = (d1_s, background_forecast_seed)
    background_forecast = background_forecast_reference
    pred_by_seed = {}
    for s in SEEDS:
        d1_s, background_forecast_seed = z_by_seed[s]
        pred_by_seed[s] = (background_forecast_seed + d1_s).astype(np.float32)
    tr_raw = np.stack([truth_raw_at(k + 1 + l, np.float32) for l in range(RK)], axis=0)
    tn32 = ((tr_raw - mu32b) / sd32b).astype(np.float32)
    truth64 = tn32.astype(np.float64)
    c_slot = np.empty((RK, 6, H, W), dtype=np.float32)
    for l in range(RK):
        mon = cc.slot_datetime(k + 1 + l, meta).month - 1
        c_slot[l] = clim_norm[mon]
    c64 = c_slot.astype(np.float64)
    at64 = truth64 - c64
    TRUTH_STD_SUM += truth64.sum(axis=(2, 3))
    TRUTH_STD_SQ += (truth64 * truth64).sum(axis=(2, 3))
    TRUTH_ACC_SUM += at64.sum(axis=(2, 3))
    TRUTH_ACC_SQ += (at64 * at64).sum(axis=(2, 3))
    TRUTblend_linear_panguSD += psd_hf(tr_raw)
    truth_wind = np.sqrt(tr_raw[:, 1] * tr_raw[:, 1] + tr_raw[:, 2] * tr_raw[:, 2]).astype(np.float32)
    ev_masks = {'t850_warm_P95': tr_raw[:, 0] > THR_T_P95, 't850_cold_P5': tr_raw[:, 0] < THR_T_P5, 'q850_wet_P90': tr_raw[:, 3] > THR_Q_P90, 'wind850_P90': truth_wind > THR_W_P90}
    for ev in EVENTS:
        TAIL_CNT[ev] += ev_masks[ev].sum(axis=(1, 2), dtype=np.int64)
    preds = {'pangu_backbone': background_forecast.astype(np.float32)}
    for s in SEEDS:
        preds[f'{PREFIX}_seed{s}'] = pred_by_seed[s]
    if len(SEEDS) >= 2:
        preds[f'{PREFIX}_ens_field'] = np.mean(np.stack([pred_by_seed[s] for s in SEEDS], axis=0), axis=0).astype(np.float32)
    for name in MODELS:
        pred = preds[name]
        pred64 = pred.astype(np.float64)
        dn64 = pred64 - truth64
        sqdn = dn64 * dn64
        E[name][i] = np.mean(sqdn, axis=(1, 2, 3))
        ENV_CH[name] += sqdn.sum(axis=(2, 3))
        PHYS_SQ[name] += sqdn.sum(axis=(2, 3)) * SD_SCALE_SQ
        PHYS_BIAS[name] += dn64.sum(axis=(2, 3)) * SD_SCALE
        ERR_PIX_SUM[name] += dn64.sum(axis=0) * SD_SCALE[:, None, None]
        STD_SUM_P[name] += pred64.sum(axis=(2, 3))
        STD_SQ_P[name] += (pred64 * pred64).sum(axis=(2, 3))
        ap64 = pred64 - c64
        ACC_SUM_P[name] += ap64.sum(axis=(2, 3))
        ACC_SQ_P[name] += (ap64 * ap64).sum(axis=(2, 3))
        ACC_AP_AT[name] += (ap64 * at64).sum(axis=(2, 3))
        REGION_SQ_HIGH[name] += float(sqdn[:, :, mask_high].sum())
        REGION_SQ_LOW[name] += float(sqdn[:, :, mask_low].sum())
        pred_phys = (pred * sd32b + mu32b).astype(np.float32)
        PSD_P[name] += psd_hf(pred_phys)
        d_t = pred_phys[:, 0] - tr_raw[:, 0]
        acc_tail(name, 't850_warm_P95', d_t, ev_masks['t850_warm_P95'])
        acc_tail(name, 't850_cold_P5', d_t, ev_masks['t850_cold_P5'])
        d_q = (pred_phys[:, 3] - tr_raw[:, 3]) * np.float32(1000.0)
        acc_tail(name, 'q850_wet_P90', d_q, ev_masks['q850_wet_P90'])
        pred_wind = np.sqrt(pred_phys[:, 1] * pred_phys[:, 1] + pred_phys[:, 2] * pred_phys[:, 2]).astype(np.float32)
        acc_tail(name, 'wind850_P90', pred_wind - truth_wind, ev_masks['wind850_P90'])
    if (i + 1) % 25 == 0 or i + 1 == n_eval:
        el = time.time() - t_loop
        log(f'test eval {i + 1}/{n_eval} ({el:.0f}s, eta {(n_eval - i - 1) * el / (i + 1):.0f}s)')
    del z_by_seed, tr_raw, tn32, truth64, c_slot, c64, at64
assert np.isfinite(np.stack([E[m][:n_eval] for m in MODELS])).all(), 'non-finite core errors'
log(f'test eval loop done n_eval={n_eval} elapsed={time.time() - t_loop:.0f}s bg6_max_diff={BACKGROUND_MAX_DIFF:.3e}')
out_json = A.out
out_txt = out_json[:-5] + '.txt' if out_json.endswith('.json') else out_json + '.txt'
out_npz = out_json[:-5] + '.npz' if out_json.endswith('.json') else out_json + '.npz'
if QUICK_RUN:
    _base = {}
    for m in MODELS:
        _e = E[m][:n_eval]
        assert np.isfinite(_e).all()
        _per = np.sqrt(np.mean(_e, axis=0))
        _base[m] = {'pooled_rmse': float(np.sqrt(np.mean(_per ** 2))), 'per_lead_rmse': [float(x) for x in _per]}
    _pg = _base['pangu_backbone']['pooled_rmse']
    for m in MODELS:
        _base[m]['pooled_red_pct'] = (1.0 - _base[m]['pooled_rmse'] / _pg) * 100.0
    _res = {'task': 'eval_stage1_only', 'quick_run_subset': True, 'limit_slots': int(n_eval), 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start_all, 1), 'device': DEV, 'seeds': [int(s) for s in SEEDS], 'pools': {str(s): POOL_BY_SEED[s] for s in SEEDS}, 'model_prefix': PREFIX, 'coverage': COVERAGE_BY_SEED, 'models': _base, 'bg6_max_diff_across_pools': float(BACKGROUND_MAX_DIFF), 'slots': [int(k) for k in test_slots[:n_eval]], 'metrics_computed': ['core']}
    atomic_write_text(json.dumps(to_jsonable(_res), indent=1, ensure_ascii=False), out_json)
    np.savez(out_npz, e_l=np.stack([E[m][:n_eval] for m in MODELS], axis=0).astype(np.float64), model_names=np.array(MODELS, dtype='U64'), slots=np.array([int(k) for k in test_slots[:n_eval]], dtype=np.int64))
    _lines = ['eval_stage1_only QUICK-RUN SUBSET (first %d test slots)' % n_eval, f"elapsed_sec: {_res['elapsed_sec']}  bg6_max_diff={BACKGROUND_MAX_DIFF:.3e}", 'model  pooled_rmse  red_pct_vs_pangu']
    for _m in MODELS:
        _lines.append(f"{_m:26s} {_base[_m]['pooled_rmse']:.6f} {_base[_m]['pooled_red_pct']:+.3f}%")
    atomic_write_text('\n'.join(_lines) + '\n', out_txt)
    log(f'QUICK-RUN-DONE wrote {out_json}, {out_txt}, {out_npz}')
    raise SystemExit(0)
N_L = n_test * CELLS
N_ALL = n_test * RK * CELLS

def core_summary(e):
    assert e.shape == (n_test, RK) and np.isfinite(e).all()
    per = np.sqrt(np.mean(e, axis=0))
    pooled_primary = float(np.sqrt(np.mean(per ** 2)))
    pooled_sum_l = float(np.sqrt(np.sum(per ** 2)))
    return {'per_lead_rmse': per, 'pooled_primary': pooled_primary, 'pooled_sum_l': pooled_sum_l, 'per_slot_total_rmse': np.sqrt(np.sum(e, axis=1))}
base_sum = {m: core_summary(E[m]) for m in MODELS}
PG = base_sum['pangu_backbone']
for m in MODELS:
    s = base_sum[m]
    s['pooled_red_pct'] = (1.0 - s['pooled_primary'] / PG['pooled_primary']) * 100.0
    s['per_lead_red_pct'] = (1.0 - s['per_lead_rmse'] / PG['per_lead_rmse']) * 100.0
ALL_ROWS = {m: base_sum[m] for m in MODELS}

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
    B = idx_mat.shape[0]
    pg_lead = E['pangu_backbone'][idx_mat].mean(axis=1)
    pg_prim = np.sqrt(np.mean(pg_lead, axis=1))
    pg_leg = np.sqrt(np.sum(pg_lead, axis=1))
    prim_by = {}
    summary = {}
    for m in MODELS:
        lead = E[m][idx_mat].mean(axis=1)
        prim = np.sqrt(np.mean(lead, axis=1))
        leg = np.sqrt(np.sum(lead, axis=1))
        red = (1.0 - prim / pg_prim) * 100.0
        diff = prim - pg_prim
        prim_by[m] = prim
        point_red = float(ALL_ROWS[m]['pooled_red_pct'])
        summary[m] = {'pooled_rmse_ci95': [float(x) for x in np.percentile(prim, [2.5, 97.5])], 'pooled_red_pct_ci95': [float(x) for x in np.percentile(red, [2.5, 97.5])], 'point_pooled_red_pct': point_red, 'boot_mean_red_pct': float(red.mean()), 'boot_median_red_pct': float(np.median(red)), 'boot_ratio_mean_red_pct': float((1.0 - prim.mean() / pg_prim.mean()) * 100.0), 'boot_ratio_median_red_pct': float((1.0 - np.median(prim) / np.median(pg_prim)) * 100.0), 'paired_rmse_diff_vs_pangu_mean': float(diff.mean()), 'paired_rmse_diff_vs_pangu_ci95': [float(x) for x in np.percentile(diff, [2.5, 97.5])], 'significant_better_than_pangu': bool(np.percentile(diff, 97.5) < 0.0), 'sum_l_pooled_rmse_ci95': [float(x) for x in np.percentile(leg, [2.5, 97.5])]}
    return (summary, {})
idx_slot, idx_blk, block_meta = make_boot_indices()
boot_slot_models, paired_slot = boot_protocol(idx_slot)
boot_blk_models, paired_blk = boot_protocol(idx_blk)
BOOT_POINT_DEV = {}
for _proto, _summ in (('slot', boot_slot_models), ('block7d', boot_blk_models)):
    devs = {}
    for _m, _s in _summ.items():
        _p = _s['point_pooled_red_pct']
        d_mean = abs(_s['boot_mean_red_pct'] - _p)
        d_med = abs(_s['boot_median_red_pct'] - _p)
        devs[_m] = {'mean_abs_diff_pp': float(d_mean), 'median_abs_diff_pp': float(d_med)}
        assert d_mean < 0.35, f"bootstrap consistency FAIL [{_proto}] {_m}: point={_p:+.3f}% boot_mean={_s['boot_mean_red_pct']:+.3f}% diff={d_mean:.3f}pp"
        assert d_med < 0.35, f"bootstrap consistency FAIL [{_proto}] {_m}: point={_p:+.3f}% boot_median={_s['boot_median_red_pct']:+.3f}% diff={d_med:.3f}pp"
    BOOT_POINT_DEV[_proto] = devs
log(f"bootstraps done: paired slot B=1000 seed=20261219; block7d windows={block_meta['n_windows']} mean_slots={block_meta['slots_per_window_mean']:.2f} B=1000 seed=20261219; HARD ASSERT bootstrap point consistency PASS (max mean dev={max((v['mean_abs_diff_pp'] for p in BOOT_POINT_DEV.values() for v in p.values())):.4f}pp, max median dev={max((v['median_abs_diff_pp'] for p in BOOT_POINT_DEV.values() for v in p.values())):.4f}pp)")
N_HIGH = n_test * RK * 6 * int(mask_high.sum())
N_LOW = n_test * RK * 6 * int(mask_low.sum())

def build_phys_model(m):
    rmse_l = np.sqrt(PHYS_SQ[m] / N_L).T
    bias_l = (PHYS_BIAS[m] / N_L).T
    rmse_pool = np.sqrt(PHYS_SQ[m].sum(axis=0) / N_ALL)
    bias_pool = PHYS_BIAS[m].sum(axis=0) / N_ALL
    mp = STD_SUM_P[m] / N_L
    vp = np.maximum(STD_SQ_P[m] / N_L - mp * mp, 0.0)
    mt = TRUTH_STD_SUM / N_L
    vt = np.maximum(TRUTH_STD_SQ / N_L - mt * mt, 1e-30)
    sr_l = np.sqrt(vp / vt).T
    mp_all = STD_SUM_P[m].sum(axis=0) / N_ALL
    vp_all = np.maximum(STD_SQ_P[m].sum(axis=0) / N_ALL - mp_all * mp_all, 0.0)
    mt_all = TRUTH_STD_SUM.sum(axis=0) / N_ALL
    vt_all = np.maximum(TRUTH_STD_SQ.sum(axis=0) / N_ALL - mt_all * mt_all, 1e-30)
    sr_pool = np.sqrt(vp_all / vt_all)
    cov = ACC_AP_AT[m] - ACC_SUM_P[m] * TRUTH_ACC_SUM / N_L
    apv = np.maximum(ACC_SQ_P[m] - ACC_SUM_P[m] ** 2 / N_L, 0.0)
    atv = np.maximum(TRUTH_ACC_SQ - TRUTH_ACC_SUM ** 2 / N_L, 0.0)
    acc_l = (cov / np.sqrt(np.maximum(apv * atv, 1e-30))).T
    ap_at_all = ACC_AP_AT[m].sum(axis=0)
    ap_sum_all = ACC_SUM_P[m].sum(axis=0)
    ap_sq_all = ACC_SQ_P[m].sum(axis=0)
    at_sum_all = TRUTH_ACC_SUM.sum(axis=0)
    at_sq_all = TRUTH_ACC_SQ.sum(axis=0)
    cov_all = ap_at_all - ap_sum_all * at_sum_all / N_ALL
    vp_all_acc = np.maximum(ap_sq_all - ap_sum_all ** 2 / N_ALL, 0.0)
    vt_all_acc = np.maximum(at_sq_all - at_sum_all ** 2 / N_ALL, 0.0)
    acc_pool = cov_all / np.sqrt(np.maximum(vp_all_acc * vt_all_acc, 1e-30))
    psd_l = (PSD_P[m] / np.maximum(TRUTblend_linear_panguSD, 1e-30)).T
    psd_pool = PSD_P[m].sum(axis=0) / np.maximum(TRUTblend_linear_panguSD.sum(axis=0), 1e-30)
    out = {'by_variable': {}, 'extreme_tails': {}, 'terrain': {}}
    for ci, var in enumerate(VAR_NAMES):
        out['by_variable'][var] = {'rmse_by_lead': rmse_l[ci], 'rmse_pooled': rmse_pool[ci], 'bias_by_lead': bias_l[ci], 'bias_pooled': bias_pool[ci], 'acc_by_lead': acc_l[ci], 'acc_pooled': acc_pool[ci], 'std_ratio_by_lead': sr_l[ci], 'std_ratio_pooled': sr_pool[ci], 'psd_hf_retention_by_lead': psd_l[ci], 'psd_hf_retention_pooled': psd_pool[ci]}
    for ev in EVENTS:
        cnt = TAIL_CNT[ev].astype(np.float64)
        tot = float(cnt.sum())
        out['extreme_tails'][ev] = {'rmse_by_lead': np.sqrt(TAIL_SQ[m][ev] / np.maximum(cnt, 1.0)), 'bias_by_lead': TAIL_BIAS[m][ev] / np.maximum(cnt, 1.0), 'rmse_pooled': float(np.sqrt(TAIL_SQ[m][ev].sum() / max(tot, 1.0))), 'bias_pooled': float(TAIL_BIAS[m][ev].sum() / max(tot, 1.0))}
    pg_hi = float(np.sqrt(REGION_SQ_HIGH['pangu_backbone'] / N_HIGH))
    pg_lo = float(np.sqrt(REGION_SQ_LOW['pangu_backbone'] / N_LOW))
    rmse_hi = float(np.sqrt(REGION_SQ_HIGH[m] / N_HIGH))
    rmse_lo = float(np.sqrt(REGION_SQ_LOW[m] / N_LOW))
    out['terrain']['high_elevation'] = {'rmse_norm': rmse_hi, 'red_pct_vs_pangu': (1.0 - rmse_hi / pg_hi) * 100.0}
    out['terrain']['low_elevation'] = {'rmse_norm': rmse_lo, 'red_pct_vs_pangu': (1.0 - rmse_lo / pg_lo) * 100.0}
    return out
PHYS_NUM = {m: build_phys_model(m) for m in MODELS}
log('physical-unit per-variable metrics, ACC, std ratio, PSD HF retention, tail RMSE/Bias, terrain strata done')
NORM_VAR = {}
for m in MODELS:
    per_lead = np.sqrt(ENV_CH[m] / float(n_test * CELLS))
    pooled = np.sqrt(ENV_CH[m].sum(axis=0) / float(N_ALL))
    NORM_VAR[m] = {var: {'rmse_by_lead': per_lead[:, ci], 'rmse_pooled': pooled[ci]} for ci, var in enumerate(VAR_NAMES)}
val_last_k = int(val_slots[-1])
val_last_dt = cc.slot_datetime(val_last_k, meta)
boundary_dt = val_last_dt + dt.timedelta(hours=72)
test_dts = [cc.slot_datetime(int(k), meta) for k in test_slots]
_idx_gt72 = [i for i, t in enumerate(test_dts) if t > boundary_dt]
_idx_drop8 = list(range(8, n_test))

def _subset_table(idx):
    idx = np.asarray(idx, dtype=np.int64)
    pts = {}
    pgs = float(np.sqrt(np.mean(E['pangu_backbone'][idx])))
    for m in MODELS:
        p = float(np.sqrt(np.mean(E[m][idx])))
        pts[m] = {'pooled_rmse': p, 'pooled_red_pct': (1.0 - p / pgs) * 100.0}
    return {'n_slots': int(len(idx)), 'pangu_pooled_rmse': pgs, 'models': pts}

def _slot_info(i):
    t = test_dts[i]
    return {'test_index': int(i), 'slot': int(test_slots[i]), 'datetime': t.strftime('%Y-%m-%d %H:%M'), 'gap_hours_from_val_last': float((t - val_last_dt).total_seconds() / 3600.0)}
TRIM = {'val_last_slot': val_last_k, 'val_last_dt': val_last_dt.strftime('%Y-%m-%d %H:%M'), 'boundary_plus72h_dt': boundary_dt.strftime('%Y-%m-%d %H:%M'), 'rule_gt72_init': 'keep test slots whose init time is strictly > val_last + 72h; drops test slots whose init frames fall inside the val-last 72h target window', 'gt72': {'n_slots': int(len(_idx_gt72)), 'first_kept': _slot_info(_idx_gt72[0]) if _idx_gt72 else None, 'dropped': [_slot_info(i) for i in range(n_test) if i not in set(_idx_gt72)], **_subset_table(_idx_gt72)}, 'drop_first_8': {'n_slots': int(len(_idx_drop8)), 'note': 'conservative test_511: drop first 8 test slots; the 8th (index 7) is at +84h from val last, dropped so the 24h history window [k-3,k] starts at/after val_last+72h', 'first_kept': _slot_info(_idx_drop8[0]) if _idx_drop8 else None, 'dropped': [_slot_info(i) for i in range(8)], **_subset_table(_idx_drop8)}}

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
model_rows = {}
for name, row in ALL_ROWS.items():
    d = {'pooled_rmse': round(float(row['pooled_primary']), 6), 'pooled_rmse_precise': float(row['pooled_primary']), 'pooled_red_pct': round(float(row['pooled_red_pct']), 3), 'pooled_red_pct_precise': float(row['pooled_red_pct']), 'per_lead_rmse': [round(float(x), 6) for x in row['per_lead_rmse']], 'per_lead_rmse_precise': [float(x) for x in row['per_lead_rmse']], 'per_lead_red_pct': [round(float(x), 3) for x in row['per_lead_red_pct']], 'pooled_rmse_sum_l': round(float(row['pooled_sum_l']), 6), 'pooled_rmse_sum_l_precise': float(row['pooled_sum_l']), 'pooled_red_pct_sum_l': round((1.0 - row['pooled_sum_l'] / PG['pooled_sum_l']) * 100.0, 3), 'boot_slot': boot_slot_models[name], 'boot_block7d': boot_blk_models[name], 'per_slot_total_rmse': [round(float(x), 6) for x in row['per_slot_total_rmse']], 'per_slot_n_leads': [RK] * n_test}
    model_rows[name] = d
phys_ctx = {'units': {v: u for v, u in zip(VAR_NAMES, VAR_UNITS)}, 'variable_order': VAR_NAMES, 'q850_note': 'q850 reported in g/kg (raw kg/kg multiplied by 1000)', 'cell_counts': {'per_lead': N_L, 'all_12_leads': N_ALL, 'n_test_slots': n_test}, 'rmse_definition': 'per-lead RMSE = sqrt(mean over 519 slots x 121 x 121 pixels of squared physical error); pooled = sqrt(mean over all leads, slots, pixels)', 'bias_definition': 'mean(pred - truth) in physical units over the same cell set', 'std_ratio_definition': 'pooled std(pred)/std(truth) per variable over all 519 slots x 12 leads x pixels (computed in normalized domain; affine unit scaling cancels identically in the ratio)', 'acc': clim_ctx, 'psd_high_frequency': psd_ctx, 'extreme_tails': tail_ctx, 'tail_counts_by_lead': {ev: [int(x) for x in TAIL_CNT[ev].tolist()] for ev in EVENTS}, 'tail_counts_pooled': {ev: int(TAIL_CNT[ev].sum()) for ev in EVENTS}, 'terrain': terrain_ctx}
res = {'task': 'eval_stage1_only', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start_all, 1), 'device': DEV, 'host': os.uname().nodename, 'torch': torch.__version__, 'seeds': [int(s) for s in SEEDS], 'pools': {str(s): POOL_BY_SEED[s] for s in SEEDS}, 'model_prefix': PREFIX, 'coverage': COVERAGE_BY_SEED, 'bg6_max_diff_across_pools': float(BACKGROUND_MAX_DIFF), 'splits': {'train_slots_file': splits['train_file'], 'val_slots_file': splits['val_file'], 'test_slots_file': splits['test_file'], 'sizes': splits['sizes'], 'overlaps': splits['overlaps'], 'first_dt': splits['first_dt'], 'last_dt': splits['last_dt']}, 'normalization': {'file': cc.NORM_FILE, 'scope': norm.get('scope'), 'n_slots': norm.get('n_slots'), 'sha256': norm_sha, 'only_norm_used': 'norm_southwest_china.json'}, 'metric_definition': {'e_l': 'mean over 6 channels x 121 x 121 of (pred_norm - truth_norm)^2, norm_southwest_china domain', 'per_lead_rmse': 'sqrt(mean over 519 slots of e_l)', 'pooled_rmse': 'sqrt(mean_l(mean_slots(e_l)))  [primary per task spec]', 'pooled_rmse_sum_l': 'sqrt(sum_l(mean_slots(e_l)))  [sum_l convention; = sqrt(12)*primary here]', 'reduction_pct': '(1 - model/pangu_backbone) * 100 using the same pooled definition', 'per_seed_rows': f"{PREFIX}_s<seed> = bg6 + d1 from that seed's pool (no second-stage head)", 'ens_field': f'{PREFIX}_ens_field = equal-weight field mean of the per-seed rows in norm_southwest_china space'}, 'bootstrap': {'paired_slot': {'B': 1000, 'rng_seed': 20261219, 'method': 'paired bootstrap resampling the 519 test slots with replacement; identical indices for all models'}, 'moving_block_7d': block_meta, 'note': 'per-model CIs are in models.<name>.boot_slot / boot_block7d'}, 'pangu_pooled_rmse': model_rows['pangu_backbone']['pooled_rmse'], 'models': model_rows, 'normalized_per_variable_rmse': round_nested(NORM_VAR, 6), 'physical_metrics_context': phys_ctx, 'physical_metrics': {'models': round_nested(PHYS_NUM, 6)}, 'trim72_sensitivity': round_nested(TRIM, 6), 'bootstrap_point_consistency': round_nested(BOOT_POINT_DEV, 6), 'slots': [int(k) for k in test_slots], 'per_slot_mse_npz': out_npz}

def all_finite_nested(obj):
    if isinstance(obj, dict):
        return all((all_finite_nested(v) for v in obj.values()))
    if isinstance(obj, (list, tuple)):
        return all((all_finite_nested(v) for v in obj))
    if isinstance(obj, (np.ndarray,)):
        return bool(np.isfinite(obj).all())
    if isinstance(obj, (np.floating, float)):
        return bool(math.isfinite(float(obj)))
    return True

def headline_of(name):
    r = res['models'][name]
    return {'pooled_rmse': r['pooled_rmse'], 'pooled_red_pct': r['pooled_red_pct'], 'boot_slot_red_ci95': r['boot_slot']['pooled_red_pct_ci95'], 'boot_block7d_red_ci95': r['boot_block7d']['pooled_red_pct_ci95'], 'boot_block7d_paired_rmse_diff_ci95': r['boot_block7d']['paired_rmse_diff_vs_pangu_ci95']}
res['headline'] = {m: headline_of(m) for m in MODELS}
selfcheck = {'splits_zero_overlap_strict_order': True, 'test_slots_n': int(n_test), 'test_slots_n_is_expected': bool(n_test == 519), 'pools_all_1971': bool(all((v['coverage_files_ok'] == 1971 and v['coverage_candidates'] == 1971 for v in COVERAGE_BY_SEED.values()))), 'bg6_consistent_across_pools': bool(BACKGROUND_MAX_DIFF <= 1e-05), 'all_core_errors_finite': bool(np.isfinite(np.stack([E[m] for m in MODELS])).all()), 'all_physical_metrics_finite': bool(all_finite_nested(PHYS_NUM)), 'pangu_reduction_zero': bool(abs(res['models']['pangu_backbone']['pooled_red_pct_precise']) < 1e-09), 'bootstrap_ci_finite': bool(all_finite_nested({m: res['models'][m]['boot_slot'] for m in res['models']}) and all_finite_nested({m: res['models'][m]['boot_block7d'] for m in res['models']})), 'bootstrap_point_consistency_slot': bool(all((v['mean_abs_diff_pp'] < 0.35 and v['median_abs_diff_pp'] < 0.35 for v in BOOT_POINT_DEV['slot'].values()))), 'bootstrap_point_consistency_block7d': bool(all((v['mean_abs_diff_pp'] < 0.35 and v['median_abs_diff_pp'] < 0.35 for v in BOOT_POINT_DEV['block7d'].values())))}
selfcheck['overall_pass'] = bool(selfcheck['test_slots_n_is_expected'] and selfcheck['pools_all_1971'] and selfcheck['bg6_consistent_across_pools'] and selfcheck['all_core_errors_finite'] and selfcheck['all_physical_metrics_finite'] and selfcheck['pangu_reduction_zero'] and selfcheck['bootstrap_ci_finite'] and selfcheck['bootstrap_point_consistency_slot'] and selfcheck['bootstrap_point_consistency_block7d'])
res['selfcheck'] = selfcheck
res['elapsed_sec'] = round(time.time() - t_start_all, 1)
assert selfcheck['overall_pass'], f'selfcheck failed: {selfcheck}'
atomic_write_text(json.dumps(to_jsonable(res), indent=1, ensure_ascii=False), out_json)
log(f'wrote {out_json}')
e_l = np.stack([E[m] for m in MODELS], axis=0).astype(np.float64)
assert e_l.shape == (len(MODELS), n_test, RK), e_l.shape
np.savez(out_npz, e_l=e_l, model_names=np.array(MODELS, dtype='U64'), slots=np.array([int(k) for k in test_slots], dtype=np.int64))
log(f'wrote {out_npz} e_l shape={e_l.shape} dtype={e_l.dtype}')

def fmt_ci(v, nd=3, signed=True):
    if v is None:
        return 'NA'
    fmt = f'{{:+.{nd}f}}' if signed else f'{{:.{nd}f}}'
    return '[' + ','.join((fmt.format(float(x)) for x in v)) + ']'
lines = []
add = lines.append
add('Pool-only evaluation on 519 strict chronological test slots (pred = bg6 + d1; no second-stage head)')
add(f"generated_at: {res['generated_at']}  elapsed_sec: {res['elapsed_sec']}  device: cpu  seeds={SEEDS}  prefix={PREFIX}")
add(f'pools: ' + ', '.join((f's{s}={POOL_BY_SEED[s]}' for s in SEEDS)))
add(f"split: train 1024 ({splits['first_dt']['train']}..{splits['last_dt']['train']}), val 428 ({splits['first_dt']['val']}..{splits['last_dt']['val']}), test 519 ({splits['first_dt']['test']}..{splits['last_dt']['test']}); overlaps=0, strict order")
add(f"normalization: norm_southwest_china.json ONLY scope={norm.get('scope')} n_slots={norm.get('n_slots')} sha256={norm_sha[:16]}...")
add(f'bg6 max abs diff across pools: {BACKGROUND_MAX_DIFF:.3e}')
add('')
add('Core pooled table (norm_southwest_china domain)')
add('  pooled_primary = sqrt(mean_l(mean_slots(e_l))) [task spec]')
add('  pooled_sum_l  = sqrt(sum_l(mean_slots(e_l)))  [sum_l convention; = sqrt(12)*primary here]')
add(f"  {'model':22s} {'pooled':>9s} {'sum_l':>9s} {'red_pct':>9s}  {'slot_red_CI95%':<20s} {'block7d_red_CI95%':<21s} {'block7d_diff_rmse_CI95':<23s}")
for name in MODELS:
    r = res['models'][name]
    add(f"  {name:22s} {r['pooled_rmse']:9.6f} {r['pooled_rmse_sum_l']:9.6f} {r['pooled_red_pct']:+8.3f}%  {fmt_ci(r['boot_slot']['pooled_red_pct_ci95']):<20s} {fmt_ci(r['boot_block7d']['pooled_red_pct_ci95']):<21s} {fmt_ci(r['boot_block7d']['paired_rmse_diff_vs_pangu_ci95'], 4):<23s}")
add('')
add('Bootstrap protocols:')
add(f"  slot: B={res['bootstrap']['paired_slot']['B']} rng={res['bootstrap']['paired_slot']['rng_seed']} {res['bootstrap']['paired_slot']['method']}")
bm = res['bootstrap']['moving_block_7d']
add(f"  block7d: B={bm['B']} rng={bm['rng_seed']} windows={bm['n_windows']} slots/window mean={bm['slots_per_window_mean']:.2f} range={bm['slots_per_window_min']}..{bm['slots_per_window_max']} method={bm['method']}")
add('')
add('Per-lead RMSE (norm_southwest_china):')
add('  lead  ' + '  '.join((f'{m:>16s}' for m in MODELS)))
for l in range(RK):
    add(f'  {l:2d}    ' + '  '.join((f"{res['models'][m]['per_lead_rmse'][l]:16.6f}" for m in MODELS)))
add('')
add('Per-lead reduction% vs pangu_backbone (norm_southwest_china):')
add('  lead  ' + '  '.join((f'{m:>16s}' for m in MODELS)))
for l in range(RK):
    add(f'  {l:2d}    ' + '  '.join((f"{res['models'][m]['per_lead_red_pct'][l]:+16.3f}" for m in MODELS)))
add('')
add('Physical-unit per-variable metrics (pooled over 519 slots x 12 leads; full per-lead arrays in JSON):')
add('  units: ' + ', '.join((f'{v}={u}' for v, u in zip(VAR_NAMES, VAR_UNITS))) + '; q850 converted kg/kg -> g/kg (x1000)')
for var, unit in zip(VAR_NAMES, VAR_UNITS):
    add(f"  [{var} ({unit})] {'model':22s} {'rmse_pool':>12s} {'bias_pool':>12s} {'acc_pool':>9s} {'acc_meanL':>10s} {'std_ratio':>10s} {'psd_ret':>9s}")
    for name in MODELS:
        x = res['physical_metrics']['models'][name]['by_variable'][var]
        acc_mean = float(np.mean(x['acc_by_lead']))
        add(f"    {'':24s}{name:22s} {x['rmse_pooled']:12.6f} {x['bias_pooled']:+12.6f} {x['acc_pooled']:9.5f} {acc_mean:10.5f} {x['std_ratio_pooled']:10.5f} {x['psd_hf_retention_pooled']:9.5f}")
add('')
add('Normalized-domain per-variable pooled RMSE (norm_southwest_china):')
add(f"  {'model':22s} " + ' '.join((f'{v:>9s}' for v in VAR_NAMES)))
for name in MODELS:
    add(f'  {name:22s} ' + ' '.join((f"{res['normalized_per_variable_rmse'][name][v]['rmse_pooled']:9.5f}" for v in VAR_NAMES)))
add('')
add('Extreme-tail conditional metrics (physical units; truth-quantile masks, same-weight pooling; pooled over all leads):')
for ev in EVENTS:
    tctx = phys_ctx['extreme_tails'][ev]
    add(f"  [{ev}] units={tctx['units']} rule={tctx['rule']} threshold={tctx['threshold']:.6g} pooled_cells={phys_ctx['tail_counts_pooled'][ev]}")
    for name in MODELS:
        x = res['physical_metrics']['models'][name]['extreme_tails'][ev]
        add(f"    {name:22s} rmse={x['rmse_pooled']:.6f}  bias={x['bias_pooled']:+.6f}")
add('')
add('Terrain elevation strata: reduction% vs pangu_backbone (norm_southwest_china MSE; top/bottom 1/3 = 4880 pixels each):')
add(f"  dem_high_min={terrain_ctx['dem_high_min']:.5f} dem_low_max={terrain_ctx['dem_low_max']:.5f} middle_excluded={terrain_ctx['excluded_middle_pixels']}")
for name in MODELS:
    t = res['physical_metrics']['models'][name]['terrain']
    add(f"  {name:22s} high_elev_red={t['high_elevation']['red_pct_vs_pangu']:+7.3f}%  low_elev_red={t['low_elevation']['red_pct_vs_pangu']:+7.3f}%")
add('')
add('72h boundary-trim sensitivity (last validation day + 72h boundary):')
add(f"  val_last_slot={TRIM['val_last_slot']} val_last_dt={TRIM['val_last_dt']} boundary+72h={TRIM['boundary_plus72h_dt']}")
for key, label in (('gt72', 'strict >72h init (drops <=72h slots)'), ('drop_first_8', 'conservative drop first 8 (test_511)')):
    tr = TRIM[key]
    add(f"  [{key}] {label}: n_slots={tr['n_slots']} first_kept={tr['first_kept']['datetime']} (gap={tr['first_kept']['gap_hours_from_val_last']:.0f}h) dropped={[d['slot'] for d in tr['dropped']]}")
    add(f"    {'model':22s} {'pooled':>10s} {'red_pct':>9s}")
    for m in MODELS:
        row = tr['models'][m]
        add(f"    {m:22s} {row['pooled_rmse']:10.6f} {row['pooled_red_pct']:+8.3f}%")
add('')
add('Bootstrap point-consistency (max |boot mean/median red - point red| pp; hard assert < 0.35pp):')
for proto, devs in BOOT_POINT_DEV.items():
    for m, v in devs.items():
        add(f"  [{proto:7s}] {m:22s} mean_dev={v['mean_abs_diff_pp']:.4f}pp  median_dev={v['median_abs_diff_pp']:.4f}pp")
add('')
add('Selfcheck:')
for k, v in selfcheck.items():
    add(f'  {k}: {v}')
atomic_write_text('\n'.join(lines) + '\n', out_txt)
log(f'wrote {out_txt}')
log(f"EVAL-POOL-ONLY-DONE pass={selfcheck['overall_pass']} " + ' '.join((f"{m}={res['models'][m]['pooled_red_pct']:+.3f}%" for m in MODELS)))
