"""Evaluate predictions on above-ground grid points selected by pressure height.
Inputs: split files, Stage-1 pools, checkpoints, and reference evaluation JSON.
Outputs: JSON and text metrics for the supporting above-ground analysis."""
import argparse
import datetime as dt
import json
import math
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
VAR_NAMES = list(cc.CHANNELS)
NATIVE_UNITS = ['K', 'm/s', 'm/s', 'kg/kg', 'm2/s2', 'm2/s2']
REPORT_UNITS = ['K', 'm/s', 'm/s', 'g/kg', 'm2/s2', 'm2/s2']
REPORT_SCALE = np.asarray([1.0, 1.0, 1.0, 1000.0, 1.0, 1.0], dtype=np.float64)
P0_BY_CHANNEL = {'t850': 850.0, 'u850': 850.0, 'v850': 850.0, 'q850': 850.0, 'z500': 500.0, 'z1000': 1000.0}
MODEL_ORDER = ['pangu_backbone', 'stage1_only', 'cascade_seed1701', 'cascade_seed2701', 'cascade_seed3701', 'cascade_ens_field']
EXPECTED_FULLGRID = {'pangu_backbone': 0.23021472332859327, 'stage1_only': 0.2308667379866902, 'cascade_seed1701': 0.21731419176992686}
REF_MODEL_MAP = {'pangu_backbone': 'pangu_backbone', 'stage1_only': 'stage1_only', 'cascade_seed1701': 'main_seed1701'}
ap = argparse.ArgumentParser(description='Evaluate predictions on above-ground grid points selected by pressure height.')
ap.add_argument('--out', default=f'{cc.DATA_ROOT}/eval_aboveground.json', help='output file path')
ap.add_argument('--dem', default=f'{cc.DATA_ROOT}/ablation/dem_121.npy', help='DEM file for barrier lookup')
ap.add_argument('--ref', default=f'{cc.DATA_ROOT}/ablation/eval_head_ablation.json', help='reference file or directory')
ap.add_argument('--limit-test', type=int, default=0, help='evaluate first N test slots (0 = all)')
A = ap.parse_args()
torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

def pressure_hpa(h_m):
    return 1013.25 * (1.0 - 2.25577e-05 * np.asarray(h_m, dtype=np.float64)) ** 5.25588

def height_m(p0_hpa):
    return float((1.0 - (float(p0_hpa) / 1013.25) ** (1.0 / 5.25588)) / 2.25577e-05)

class Head(nn.Module):

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))

    def forward(self, x):
        return self.net(x)
t_start = time.time()
log(f'eval_aboveground start pid={os.getpid()} host={os.uname().nodename} device=cpu threads={torch.get_num_threads()} torch={torch.__version__} limit_test={A.limit_test}')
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
if A.limit_test and A.limit_test > 0:
    assert A.limit_test <= n_test
    eval_slots = list(test_slots[:A.limit_test])
else:
    eval_slots = list(test_slots)
n_eval = len(eval_slots)
quick_run = n_eval < n_test
norm = cc.ensure_norm()
assert os.path.abspath(cc.NORM_FILE).endswith('southwest_china/norm_southwest_china.json')
norm_sha = cc.sha256_file(cc.NORM_FILE)
CH = np.load(cc.ALL_DATA, mmap_mode='r')
mu32 = np.asarray(norm['mu'], dtype=np.float32).reshape(6, 1, 1)
sd32 = np.asarray(norm['sd'], dtype=np.float32).reshape(6, 1, 1)
mu32b = mu32[None]
sd32b = sd32[None]
mu64 = np.asarray(norm['mu'], dtype=np.float64).reshape(6, 1, 1)
sd64 = np.asarray(norm['sd'], dtype=np.float64).reshape(6, 1, 1)
mu64b = mu64[None]
sd64b = sd64[None]
log(f"splits PASS train=1024 val=428 test=519 n_eval={n_eval} quick_run={quick_run}; norm={cc.NORM_FILE} scope={norm.get('scope')} sha256={norm_sha}")
assert os.path.isfile(A.dem), f'missing DEM: {A.dem}'
dem_raw = np.load(A.dem)
assert dem_raw.shape == (H, W), f'unexpected DEM shape: {dem_raw.shape}'
dem = dem_raw.astype(np.float64)
assert np.isfinite(dem).all(), 'non-finite DEM values'
dem_sha = cc.sha256_file(A.dem)
MASK_BOOL = {}
masks_json = {}
for ci, var in enumerate(VAR_NAMES):
    p0 = P0_BY_CHANNEL[var]
    h_thr = height_m(p0)
    m = dem < h_thr
    n_pix = int(m.sum())
    assert n_pix > 0, f'empty above-ground mask for {var}'
    MASK_BOOL[var] = m
    masks_json[var] = {'p0_hpa': float(p0), 'h_threshold_m': float(h_thr), 'n_pixels': n_pix, 'frac_above_ground': float(n_pix / float(H * W)), 'n_pixels_below_ground': int(H * W - n_pix)}
    log(f'mask {var:5s} p0={p0:6.1f} hPa h_thr={h_thr:8.3f} m n_above={n_pix:5d}/{H * W} frac={n_pix / float(H * W):.6f}')
MASK_GROUPS = [(slice(0, 4), MASK_BOOL['t850'], 850.0), (slice(4, 5), MASK_BOOL['z500'], 500.0), (slice(5, 6), MASK_BOOL['z1000'], 1000.0)]
for _sl, _mm, _p0 in MASK_GROUPS:
    assert abs(height_m(_p0) - masks_json[VAR_NAMES[_sl.start]]['h_threshold_m']) < 1e-12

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

def load_head(s, path):
    assert os.path.isfile(path), f'missing checkpoint: {path}'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    assert int(ck.get('seed', -1)) == s, f"seed mismatch in {path}: {ck.get('seed')} vs {s}"
    assert str(ck.get('ablation', 'none')) == 'none', f"ablation mismatch in {path}: {ck.get('ablation', 'none')} vs none"
    assert int(ck.get('cin', -1)) == CIN, f"cin mismatch in {path}: {ck.get('cin')} vs {CIN}"
    assert 'head' in ck and 'best_state' in ck, f'missing head/best_state in {path}'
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
    info = {'checkpoint': os.path.abspath(path), 'sha256': cc.sha256_file(path), 'seed': s, 'cin': CIN, 'ablation': 'none', 'best_val': float(ck['best_val']) if ck.get('best_val') is not None else None, 'best_ep': int(ck['best_ep']) if ck.get('best_ep') is not None else None}
    log(f"checkpoint OK seed={s} cin={CIN} path={path} best_val={info['best_val']} best_ep={info['best_ep']}")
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
E_mask = {m: np.zeros((n_eval, RK), dtype=np.float64) for m in MODEL_ORDER}
E_full = {m: np.zeros((n_eval, RK), dtype=np.float64) for m in MODEL_ORDER}
PHYS_SQ = {m: np.zeros(6, dtype=np.float64) for m in MODEL_ORDER}
PHYS_BIAS = {m: np.zeros(6, dtype=np.float64) for m in MODEL_ORDER}
PHYS_SQ_L = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODEL_ORDER}
PHYS_BIAS_L = {m: np.zeros((RK, 6), dtype=np.float64) for m in MODEL_ORDER}
TRUTblend_linear_panguHYS_ACC = np.zeros((6, H, W), dtype=np.float64)
t_loop = time.time()
with torch.inference_mode():
    for i, k in enumerate(eval_slots):
        k = int(k)
        d, p = divmod(k, 4)
        ds = days[d]
        hh = f'{int(hours[p]):02d}'
        zpath = os.path.join(cc.STAGE1_POOL, f'slot_{k}.npz')
        assert os.path.exists(zpath), f'missing stage1 slot: {zpath}'
        with np.load(zpath) as z:
            assert tuple(z['d1'].shape) == (RK, 6, H, W) and tuple(z['bg6'].shape) == (RK, 6, H, W)
            d1 = z['d1'].astype(np.float32)
            background_forecast = z['bg6'].astype(np.float32)
        assert np.isfinite(d1).all() and np.isfinite(background_forecast).all(), f'non-finite stage1 pool slot {k}'
        stage1_pred = (background_forecast + d1).astype(np.float32)
        tr_raw = np.stack([truth_raw_at(k + 1 + l, np.float32) for l in range(RK)], axis=0)
        tn32 = ((tr_raw - mu32b) / sd32b).astype(np.float32)
        truth64 = tn32.astype(np.float64)
        tr_raw64 = tr_raw.astype(np.float64)
        TRUTblend_linear_panguHYS_ACC += tr_raw64.sum(axis=0)
        preds = {'pangu_backbone': background_forecast, 'stage1_only': stage1_pred}
        profiles_raw = np.load(cc.profiles_path(k, meta)).astype(np.float32).reshape(26, H, W)
        b_raw, valid_land = land_at(ds, hh)
        d1_t = torch.from_numpy(d1)
        background_tensor = torch.from_numpy(background_forecast)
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
            assert tuple(out.shape) == (RK, 6, H, W) and bool(torch.isfinite(out).all()), f'invalid output seed={s}'
            preds[f'cascade_seed{s}'] = (stage1_pred + out.numpy()).astype(np.float32)
        ens = ((preds['cascade_seed1701'] + preds['cascade_seed2701'] + preds['cascade_seed3701']) / 3.0).astype(np.float32)
        preds['cascade_ens_field'] = ens
        for name in MODEL_ORDER:
            pred = preds[name]
            pred64 = pred.astype(np.float64)
            dn64 = pred64 - truth64
            sqn = dn64 * dn64
            E_full[name][i] = sqn.mean(axis=(1, 2, 3))
            e_vec = np.zeros(RK, dtype=np.float64)
            for sl, mm, _p0 in MASK_GROUPS:
                sub = sqn[:, sl][:, :, mm]
                e_vec += sub.mean(axis=2).sum(axis=1) / 6.0
            E_mask[name][i] = e_vec
            pred_phys64 = pred64 * sd64b + mu64b
            diff_phys = pred_phys64 - tr_raw64
            for sl, mm, _p0 in MASK_GROUPS:
                sub = diff_phys[:, sl][:, :, mm]
                sq_pix = (sub * sub).sum(axis=2)
                sum_pix = sub.sum(axis=2)
                PHYS_SQ_L[name][:, sl] += sq_pix
                PHYS_BIAS_L[name][:, sl] += sum_pix
                PHYS_SQ[name][sl] += sq_pix.sum(axis=0)
                PHYS_BIAS[name][sl] += sum_pix.sum(axis=0)
        if (i + 1) % 25 == 0 or i + 1 == n_eval:
            el = time.time() - t_loop
            log(f'test above-ground eval {i + 1}/{n_eval} ({el:.0f}s, eta {(n_eval - i - 1) * el / (i + 1):.0f}s)')
        del d1, background_forecast, tr_raw, tn32, truth64, tr_raw64, preds
assert np.isfinite(np.stack([E_mask[m] for m in MODEL_ORDER])).all(), 'non-finite masked errors'
assert np.isfinite(np.stack([E_full[m] for m in MODEL_ORDER])).all(), 'non-finite full-grid errors'
log(f'test loop done elapsed={time.time() - t_loop:.0f}s')

def core_summary(e):
    assert e.shape == (n_eval, RK) and np.isfinite(e).all()
    per = np.sqrt(np.mean(e, axis=0))
    pooled = float(np.sqrt(np.mean(per ** 2)))
    return (per, pooled)
mask_per = {}
mask_pooled = {}
full_per = {}
full_pooled = {}
for name in MODEL_ORDER:
    mask_per[name], mask_pooled[name] = core_summary(E_mask[name])
    full_per[name], full_pooled[name] = core_summary(E_full[name])
pg_mask = mask_pooled['pangu_backbone']
pg_full = full_pooled['pangu_backbone']
if quick_run:
    selfcheck = {'skipped': True, 'reason': f'quick_run --limit-test={n_eval} < 519'}
else:
    assert os.path.isfile(A.ref), f'missing reference JSON: {A.ref}'
    with open(A.ref, 'r', encoding='utf-8') as f:
        ref = json.load(f)
    selfcheck = {'reference_file': A.ref, 'reference_sha256': cc.sha256_file(A.ref), 'expected_fullgrid_pooled_rmse': EXPECTED_FULLGRID, 'tolerance': 1e-06, 'rows': {}}
    all_ok = True
    for model_name, exp_val in EXPECTED_FULLGRID.items():
        ref_name = REF_MODEL_MAP[model_name]
        ref_row = ref['models'][ref_name]
        ref_val = float(ref_row['pooled_rmse'])
        comp_val = float(full_pooled[model_name])
        diff_exp = abs(comp_val - exp_val)
        diff_ref = abs(comp_val - ref_val)
        diff_ref_exp = abs(ref_val - exp_val)
        ref_lead = np.asarray(ref_row['per_lead_rmse'], dtype=np.float64)
        max_lead_diff = float(np.max(np.abs(full_per[model_name] - ref_lead)))
        passed = bool(diff_exp < 1e-06 and diff_ref < 1e-06 and (diff_ref_exp < 1e-06) and (max_lead_diff < 1e-06))
        selfcheck['rows'][model_name] = {'reference_model': ref_name, 'expected_pooled_rmse': exp_val, 'reference_file_pooled_rmse': ref_val, 'computed_fullgrid_pooled_rmse': comp_val, 'abs_diff_vs_expected': float(diff_exp), 'abs_diff_vs_reference_file': float(diff_ref), 'ref_file_abs_diff_vs_expected': float(diff_ref_exp), 'max_abs_per_lead_rmse_diff_vs_ref': max_lead_diff, 'passed': passed}
        all_ok = all_ok and passed
    selfcheck['all_passed'] = bool(all_ok)
    for name, row in selfcheck['rows'].items():
        log(f"selfcheck {name}: computed={row['computed_fullgrid_pooled_rmse']:.15f} expected={row['expected_pooled_rmse']:.15f} diff_exp={row['abs_diff_vs_expected']:.3e} diff_ref={row['abs_diff_vs_reference_file']:.3e} max_lead_diff={row['max_abs_per_lead_rmse_diff_vs_ref']:.3e} passed={row['passed']}")
    if not all_ok:
        log('FATAL: full-grid selfcheck FAILED; exiting nonzero')
        sys.exit(1)
    log('full-grid selfcheck PASS (pangu_backbone, stage1_only, cascade_seed1701 within 1e-6)')
truth_mean = TRUTblend_linear_panguHYS_ACC / float(n_eval * RK)
phys_models = {}
for name in MODEL_ORDER:
    phys_models[name] = {}
    for ci, var in enumerate(VAR_NAMES):
        npix = int(MASK_BOOL[var].sum())
        cnt = int(n_eval * RK * npix)
        rmse_nat = math.sqrt(float(PHYS_SQ[name][ci]) / float(cnt))
        bias_nat = float(PHYS_BIAS[name][ci]) / float(cnt)
        scale = float(REPORT_SCALE[ci])
        rmse = rmse_nat * scale
        bias = bias_nat * scale
        cnt_l = int(n_eval * npix)
        rmse_l = np.sqrt(PHYS_SQ_L[name][ci] / float(cnt_l)) * scale
        bias_l = PHYS_BIAS_L[name][ci] / float(cnt_l) * scale
        phys_models[name][var] = {'p0_hpa': float(P0_BY_CHANNEL[var]), 'h_threshold_m': masks_json[var]['h_threshold_m'], 'mask_pixels': npix, 'n_cells': cnt, 'rmse': float(rmse), 'bias': float(bias), 'unit': REPORT_UNITS[ci], 'rmse_native': float(rmse_nat), 'bias_native': float(bias_nat), 'native_unit': NATIVE_UNITS[ci], 'rmse_by_lead': [float(x) for x in rmse_l], 'bias_by_lead': [float(x) for x in bias_l]}
for name in MODEL_ORDER:
    for ci, var in enumerate(VAR_NAMES):
        row = phys_models[name][var]
        pg_row = phys_models['pangu_backbone'][var]
        row['red_pct_vs_pangu'] = float((1.0 - row['rmse'] / pg_row['rmse']) * 100.0)
        pg_l = np.asarray(pg_row['rmse_by_lead'], dtype=np.float64)
        row['red_pct_vs_pangu_by_lead'] = [float(x) for x in (1.0 - np.asarray(row['rmse_by_lead']) / pg_l) * 100.0]
corr_z1000 = float(np.corrcoef(dem.ravel(), truth_mean[5].ravel())[0, 1])
corr_t850 = float(np.corrcoef(dem.ravel(), truth_mean[0].ravel())[0, 1])
hi_elev = dem > 3000.0
lo_elev = dem < 100.0
orientation_check = {'note': 'Quick DEM/grid alignment check. Domain is 40N..10N (rows 0..120) x 90E..120E (cols 0..120); DEM peaks in the NW (Tibetan Plateau) and is ~0 in the SE (ocean).', 'dem_max_row_col': [int(x) for x in np.unravel_index(int(np.argmax(dem)), dem.shape)], 'dem_max_m': float(dem.max()), 'dem_nw_quadrant_mean_m': float(dem[:H // 2, :W // 2].mean()), 'dem_se_quadrant_mean_m': float(dem[H // 2:, W // 2:].mean()), 'corr_dem_vs_mean_truth_z1000_phys': corr_z1000, 'corr_dem_vs_mean_truth_t850_phys': corr_t850, 'mean_truth_z1000_high_elev_m2s2': float(truth_mean[5][hi_elev].mean()) if hi_elev.any() else None, 'mean_truth_z1000_low_elev_m2s2': float(truth_mean[5][lo_elev].mean()) if lo_elev.any() else None, 'sign_note': 'The observed correlation with truth z1000 is positive: 1000 hPa lies below ground over the plateau and ERA5 extrapolation gives higher z1000 over the cold high terrain; t850 shows the expected negative correlation and the DEM NW/SE pattern matches the domain. The DEM was NOT flipped.', 'passed': bool(dem[:H // 2, :W // 2].mean() > dem[H // 2:, W // 2:].mean() and corr_z1000 > 0.3)}
log(f"orientation check: dem_nw={orientation_check['dem_nw_quadrant_mean_m']:.1f} m dem_se={orientation_check['dem_se_quadrant_mean_m']:.1f} m corr(dem,z1000)={corr_z1000:+.4f} corr(dem,t850)={corr_t850:+.4f} passed={orientation_check['passed']}")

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
    pg_lead = E_mask['pangu_backbone'][idx_mat].mean(axis=1)
    pg_prim = np.sqrt(np.mean(pg_lead, axis=1))
    summary = {}
    for name in MODEL_ORDER:
        lead = E_mask[name][idx_mat].mean(axis=1)
        prim = np.sqrt(np.mean(lead, axis=1))
        red = (1.0 - prim / pg_prim) * 100.0
        diff = prim - pg_prim
        summary[name] = {'masked_pooled_rmse_ci95': [float(x) for x in np.percentile(prim, [2.5, 97.5])], 'masked_pooled_red_pct_ci95': [float(x) for x in np.percentile(red, [2.5, 97.5])], 'masked_pooled_red_pct_boot_mean': float(red.mean()), 'point_masked_pooled_rmse': float(mask_pooled[name]), 'point_masked_pooled_red_pct': float((1.0 - mask_pooled[name] / pg_mask) * 100.0), 'paired_rmse_diff_vs_pangu_mean': float(diff.mean()), 'paired_rmse_diff_vs_pangu_ci95': [float(x) for x in np.percentile(diff, [2.5, 97.5])], 'significant_better_than_pangu': bool(np.percentile(diff, 97.5) < 0.0)}
    return summary
if not quick_run:
    idx_slot, idx_blk, block_meta = make_boot_indices()
    boot_slot = boot_protocol(idx_slot)
    boot_blk = boot_protocol(idx_blk)
    bootstrap_json = {'moving_block_7d': {'meta': block_meta, 'protocol': 'paired moving-block bootstrap of the 519 test slots; for each replicate per_lead_mse = mean over drawn slots of e_mask; pooled = sqrt(mean_l per_lead_mse); red% = (1 - model/pangu)*100 with identical indices for all models', 'models': boot_blk}, 'paired_slot': {'B': 1000, 'rng_seed': 20261219, 'method': 'paired bootstrap resampling the 519 test slots with replacement; identical indices for all models', 'models': boot_slot}, 'note': 'per-model headline CIs in models.<name> use moving_block_7d'}
else:
    boot_slot = None
    boot_blk = None
    block_meta = None
    bootstrap_json = {'skipped': True, 'reason': f'quick_run --limit-test={n_eval} < 519'}
models_json = {}
for name in MODEL_ORDER:
    row = {'masked_pooled_rmse': float(mask_pooled[name]), 'masked_pooled_red_pct': float((1.0 - mask_pooled[name] / pg_mask) * 100.0), 'masked_per_lead_rmse': [float(x) for x in mask_per[name]], 'masked_per_lead_red_pct': [float(x) for x in (1.0 - mask_per[name] / mask_per['pangu_backbone']) * 100.0], 'allgrid_pooled_rmse': float(full_pooled[name]), 'allgrid_pooled_red_pct': float((1.0 - full_pooled[name] / pg_full) * 100.0), 'allgrid_per_lead_rmse': [float(x) for x in full_per[name]]}
    if not quick_run:
        row.update({'masked_pooled_rmse_ci95': boot_blk[name]['masked_pooled_rmse_ci95'], 'masked_pooled_red_pct_ci95': boot_blk[name]['masked_pooled_red_pct_ci95'], 'paired_rmse_diff_vs_pangu_mean': boot_blk[name]['paired_rmse_diff_vs_pangu_mean'], 'paired_rmse_diff_vs_pangu_ci95': boot_blk[name]['paired_rmse_diff_vs_pangu_ci95'], 'significant_better_than_pangu': boot_blk[name]['significant_better_than_pangu'], 'masked_boot_block7d': boot_blk[name], 'masked_boot_slot': boot_slot[name]})
    models_json[name] = row
mask_definition = {'pressure_height_formula': 'p(h) = 1013.25 * (1 - 2.25577e-5 * h) ** 5.25588  [hPa]', 'threshold_height_formula': 'h(p0) = (1 - (p0/1013.25) ** (1/5.25588)) / 2.25577e-5  [m]', 'mask_rule': 'above_ground = dem_m < h(p0); pixel is included only when true', 'channel_p0_hpa': {v: float(P0_BY_CHANNEL[v]) for v in VAR_NAMES}, 'note': 't850,u850,v850,q850 share p0=850 hPa; z500 p0=500 hPa; z1000 p0=1000 hPa'}
physical_unit_table = {'variable_order': VAR_NAMES, 'native_units': {v: u for v, u in zip(VAR_NAMES, NATIVE_UNITS)}, 'report_units': {v: u for v, u in zip(VAR_NAMES, REPORT_UNITS)}, 'report_scale': {v: float(s) for v, s in zip(VAR_NAMES, REPORT_SCALE)}, 'formula': 'pred_phys = pred_norm * norm_sd + norm_mu (float64); truth_phys = raw truth; q850 physical values multiplied by 1000 for reporting (kg/kg -> g/kg)', 'norm_mu': {v: float(norm['mu'][i]) for i, v in enumerate(VAR_NAMES)}, 'norm_sd': {v: float(norm['sd'][i]) for i, v in enumerate(VAR_NAMES)}, 'note': 'rmse/bias are in report_units; rmse_native/bias_native are in native_units. Reduction% is unit-scale invariant.'}
physical_metrics = {'definition': 'Per channel v, errors are accumulated only over pixels in mask_v across all n_eval slots x 12 leads: rmse = sqrt(sum(err^2)/n_cells), bias = sum(err)/n_cells, n_cells = n_eval*12*mask_pixels[v]; reduction% = (1 - rmse_model/rmse_pangu)*100', 'channel_order': VAR_NAMES, 'models': phys_models}
res = {'task': 'eval_aboveground', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start, 1), 'device': 'cpu', 'host': os.uname().nodename, 'torch': torch.__version__, 'threads': int(torch.get_num_threads()), 'quick_run': bool(quick_run), 'limit_test': int(A.limit_test), 'n_eval_slots': int(n_eval), 'splits': {'train_slots_file': splits['train_file'], 'val_slots_file': splits['val_file'], 'test_slots_file': splits['test_file'], 'sizes': splits['sizes'], 'overlaps': splits['overlaps'], 'first_dt': splits['first_dt'], 'last_dt': splits['last_dt']}, 'norm': {'file': cc.NORM_FILE, 'scope': norm.get('scope'), 'n_slots': norm.get('n_slots'), 'sha256': norm_sha, 'only_norm_used': 'norm_southwest_china.json'}, 'dem': {'path': os.path.abspath(A.dem), 'shape': [int(H), int(W)], 'dtype': str(dem_raw.dtype), 'sha256': dem_sha, 'min_m': float(dem.min()), 'max_m': float(dem.max()), 'mean_m': float(dem.mean())}, 'masks': masks_json, 'mask_definition': mask_definition, 'orientation_check': orientation_check, 'heads': head_info, 'heads_note': 'All three heads read from cc.CKPT_ROOT/head_seed{seed}/checkpoint.pt with seed/cin=47/ablation=none/norm_sha256/slots-file/test_slots_used=False asserts.', 'models': models_json, 'physical_unit_table': physical_unit_table, 'physical_metrics': physical_metrics, 'bootstrap': bootstrap_json, 'selfcheck': selfcheck}
out_abs = os.path.abspath(A.out)
os.makedirs(os.path.dirname(out_abs), exist_ok=True)
tmp = out_abs + '.tmp'
with open(tmp, 'w', encoding='utf-8') as f:
    json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)
    f.write('\n')
os.replace(tmp, out_abs)
print('')
print('Above-ground masks:')
for var in VAR_NAMES:
    m = masks_json[var]
    print(f"  {var:5s} p0={m['p0_hpa']:6.1f} hPa h_thr={m['h_threshold_m']:8.3f} m n={m['n_pixels']:5d} frac={m['frac_above_ground']:.6f}")
print('')
print('Masked pooled normalized RMSE / reduction% vs Pangu:')
print(f"{'model':<20s} {'masked_pooled':>15s} {'red%':>9s} {'red_CI95':>22s} {'diff_vs_pangu_CI95':>27s} {'sig_better':>10s}")
for name in MODEL_ORDER:
    row = models_json[name]
    if not quick_run:
        ci = row['masked_pooled_red_pct_ci95']
        dci = row['paired_rmse_diff_vs_pangu_ci95']
        print(f"{name:<20s} {row['masked_pooled_rmse']:15.9f} {row['masked_pooled_red_pct']:+8.3f}% [{ci[0]:+8.3f}, {ci[1]:+8.3f}] [{dci[0]:+10.6f}, {dci[1]:+10.6f}] {str(row['significant_better_than_pangu']):>10s}")
    else:
        print(f"{name:<20s} {row['masked_pooled_rmse']:15.9f} {row['masked_pooled_red_pct']:+8.3f}%")
print('')
print('Full-grid pooled self-check (pangu/stage1/cascade_seed1701):')
for name in ('pangu_backbone', 'stage1_only', 'cascade_seed1701'):
    print(f"  {name:<16s} fullgrid={models_json[name]['allgrid_pooled_rmse']:.12f} masked={models_json[name]['masked_pooled_rmse']:.12f}")
print('')
print('Above-ground physical RMSE by variable (report units), Pangu vs cascade_ens_field:')
for ci, var in enumerate(VAR_NAMES):
    pgr = phys_models['pangu_backbone'][var]
    ensr = phys_models['cascade_ens_field'][var]
    print(f"  {var:5s} [{REPORT_UNITS[ci]:5s}] pangu={pgr['rmse']:.6f} ens={ensr['rmse']:.6f} red={ensr['red_pct_vs_pangu']:+.3f}%  (native pangu={pgr['rmse_native']:.6g})")
print('')
if not quick_run:
    log(f"EVAL-ABOVE-GROUND-519-DONE out={out_abs} elapsed={res['elapsed_sec']:.1f}s selfcheck_all_passed={selfcheck['all_passed']}")
else:
    log(f"EVAL-ABOVE-GROUND-519-QUICK-RUN-DONE out={out_abs} elapsed={res['elapsed_sec']:.1f}s")
