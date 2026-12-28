"""Evaluate terrain-intervention experiments on the chronological test slots.
Inputs: split files, Stage-1 and head checkpoints, and intervention field variants.
Outputs: terrain_intervention.json and text report for Figures A2 and A3."""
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
from scipy import ndimage
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train'))
import common as cc
from barrier_backbone import BarrierBackbone
from terrain_backbone import WindowAttentionBlock
RK = 12
CIN = 47
H = W = 121
B_BOOT = 1000
RNG_SEED = 20261219
MAIN_TEST_EVAL = f'{cc.DATA_ROOT}/eval_main.json'
ap = argparse.ArgumentParser(description='Evaluate terrain-intervention experiments on the chronological test slots.')
ap.add_argument('--out', default=f'{cc.DATA_ROOT}/terrain_intervention.json', help='output file path')
ap.add_argument('--slots', default=cc.TEST_SLOTS_FILE, help='slot indices to evaluate')
ap.add_argument('--stage1-ckpt', default=cc.STAGE1_CKPT, help='Stage-1 checkpoint file')
ap.add_argument('--head-ckpt', default=f'{cc.CKPT_ROOT}/head_seed3701/checkpoint.pt', help='residual head checkpoint')
ap.add_argument('--lut', default=cc.LUT_PATH, help='directional barrier lookup table')
ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', help='torch device (cuda or cpu)')
ap.add_argument('--cpu', action='store_true', help='run on CPU')
A = ap.parse_args()
DEV = 'cpu' if A.cpu else A.device
if DEV.startswith('cuda'):
    assert torch.cuda.is_available()
    torch.backends.cudnn.benchmark = False
torch.set_num_threads(max(1, min(16, os.cpu_count() or 1)))

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

def atomic_write_text(text, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(text)
    os.replace(tmp, path)
TIME_START = time.time()
log(f'terrain_intervention_test start pid={os.getpid()} host={os.uname().nodename} device={DEV} threads={torch.get_num_threads()} torch={torch.__version__} cuda={torch.cuda.is_available()}')
splits = cc.validate_splits()
meta = splits['meta']
days, hours, mask_d = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
train_slots = splits['train']
val_slots = splits['val']
test_slots = splits['test']
assert len(train_slots) == 1024 and len(val_slots) == 428 and (len(test_slots) == 519)
norm = cc.ensure_norm(verbose=False)
norm_sha = cc.sha256_file(cc.NORM_FILE)
CH = np.load(cc.ALL_DATA, mmap_mode='r')
mu_np = np.asarray(norm['mu'], dtype=np.float32).reshape(6, 1, 1)
sd_np = np.asarray(norm['sd'], dtype=np.float32).reshape(6, 1, 1)
mu_t = torch.tensor(norm['mu'], dtype=torch.float32, device=DEV).view(6, 1, 1)
sd_t = torch.tensor(norm['sd'], dtype=torch.float32, device=DEV).view(6, 1, 1)
slots = [int(k) for k in json.load(open(A.slots))]
assert len(slots) == 519 and len(set(slots)) == 519
assert slots == list(test_slots), '--slots must be the strict 519 test slot list'
for k in slots:
    assert all((cc.valid_kl(k + d, meta, CH) for d in (-3, -2, -1, 0))), f'invalid history slot {k}'
    assert all((cc.valid_kl(k + 1 + l, meta, CH) for l in range(RK))), f'invalid target lead slot {k}'
    bp = cc.background_path(k, meta)
    assert os.path.exists(bp), f'missing bg {bp}'
    assert os.path.exists(cc.profiles_path(k, meta)), f'missing profiles {cc.profiles_path(k, meta)}'
    assert os.path.exists(os.path.join(cc.STAGE1_POOL, f'slot_{k}.npz'))
log(f'slots OK n={len(slots)} (all histories, 519x12 targets, bg/profiles/pool files present); norm sha={norm_sha[:16]}...')
static_np, static_hash = cc.build_static_terrain(train_slots, meta, CH)
log(f'static_feature_cache built from train {len(train_slots)} slots; hash={static_hash[:16]}...')
zsum = np.zeros((H, W), dtype=np.float64)
zcnt = 0
for k in train_slots:
    d, p = divmod(int(k), 4)
    a = np.asarray(CH[d, 5, p], dtype=np.float64)
    fin = np.isfinite(a)
    if fin.any():
        zsum += np.where(fin, a, 0.0)
        zcnt += 1
zc = (zsum / zcnt).astype(np.float32)
DEM = static_np[0].astype(np.float64)
LAT_AXIS = 40.0 - 0.25 * np.arange(121)
LON_AXIS = 90.0 + 0.25 * np.arange(121)
LATG, LONG = np.meshgrid(LAT_AXIS, LON_AXIS, indexing='ij')
YN_IN = (LATG >= 21.0) & (LATG <= 29.5) & (LONG >= 97.5) & (LONG <= 106.5)
P75 = float(np.quantile(DEM[YN_IN], 0.75))
P70 = float(np.quantile(DEM[YN_IN], 0.7))
LAB, NLAB = ndimage.label((DEM > P70) & YN_IN)
mtns = []
for o in range(1, NLAB + 1):
    m_ = LAB == o
    a_ = int(m_.sum())
    if a_ < 15:
        continue
    ii, jj = np.where(m_)
    mtns.append({'mask': m_, 'area': a_, 'lat_c': float(40 - 0.25 * ii.mean()), 'lon_c': float(90 + 0.25 * jj.mean()), 'dem_mean_m': float(DEM[m_].mean() * zc.std() + zc.mean())})
mtns.sort(key=lambda d: d['area'] * d['dem_mean_m'], reverse=True)
assert len(mtns) > 0, 'no mountain component found in YN box'
MTN = mtns[0]['mask']
MTN_UNION = np.zeros_like(YN_IN)
for md in mtns[:4]:
    MTN_UNION |= md['mask']
REGION_MASKS = {'mtn_1': MTN, 'dem_p75c': DEM <= P75}
region_info = {'source_script': 'eval_terrain_intervention.py', 'yn_box': 'lat 21.0..29.5, lon 97.5..106.5 (0.25 deg grid)', 'p70_yn': P70, 'p75_yn': P75, 'mtn_1': {'area': int(MTN.sum()), 'lat_c': mtns[0]['lat_c'], 'lon_c': mtns[0]['lon_c'], 'dem_mean_m': mtns[0]['dem_mean_m'], 'n_components': len(mtns)}, 'mtn_union_area': int(MTN_UNION.sum()), 'mtn_1_equals_mtn_union': bool(np.array_equal(MTN, MTN_UNION)), 'dem_p75c_area': int(REGION_MASKS['dem_p75c'].sum()), 'dem_source': 'common.build_static_terrain DEM (1024 train slots only)', 'arm_semantics': 'static_arm = static * (1 - mask) over all 3 channels (dem,gx,gy zeroed inside mask)'}
log(f"region masks: mtn_1 area={int(MTN.sum())} centroid=({mtns[0]['lat_c']:.2f}N,{mtns[0]['lon_c']:.2f}E) dem_mean={mtns[0]['dem_mean_m']:.0f}m dem_p75c_area={int(REGION_MASKS['dem_p75c'].sum())} mtn_1==mtn_union={region_info['mtn_1_equals_mtn_union']}")
LUT = torch.from_numpy(np.load(A.lut)).to(DEV)
assert tuple(LUT.shape) == (16, 121, 121), tuple(LUT.shape)
assert os.path.exists(A.stage1_ckpt), A.stage1_ckpt
stage1_sha = cc.sha256_file(A.stage1_ckpt)
stage1_checkpoint = torch.load(A.stage1_ckpt, map_location='cpu', weights_only=False)
assert stage1_checkpoint.get('init') == 'random_from_scratch', f"stage1 init={stage1_checkpoint.get('init')}"
assert stage1_checkpoint.get('window_bottleneck') is True
assert stage1_checkpoint.get('train_window_bottleneck') is True
assert stage1_checkpoint.get('precompute_window_bottleneck') is True
assert os.path.abspath(str(stage1_checkpoint.get('norm_file', ''))) == os.path.abspath(cc.NORM_FILE)
assert str(stage1_checkpoint.get('norm_sha256', '')) == norm_sha
assert int(stage1_checkpoint.get('n_train_slots_used', -1)) == 1024 and int(stage1_checkpoint.get('train_limit', 0)) == 0
assert stage1_checkpoint.get('test_slots_used') is False
assert str(stage1_checkpoint.get('static_hash', '')) == static_hash, 'stage1 static_hash != recomputed static'
stage1_model = BarrierBackbone(LUT, 'S', history_steps=4, state_channels=6, global_channels=12, static_channels=3, terrain_feature_channels=6, width=128, heads=8, use_sfilm=True, use_terrain_features=False, use_enc1_attn=False, window_bottleneck=True, up_bilinear=True, binned_bins=0, use_lead_film=True).to(DEV)
assert stage1_model.window_bottleneck is True and isinstance(stage1_model.enc2[-1], WindowAttentionBlock)
stage1_model._mu, stage1_model._sd = (mu_t, sd_t)
stage1_state = stage1_checkpoint.get('best_state') or stage1_checkpoint.get('model')
assert stage1_state is not None
missing, unexpected = stage1_model.load_state_dict(stage1_state, strict=True)
assert len(missing) == 0 and len(unexpected) == 0
stage1_model.eval()
log(f" Stage-1 loaded strict=True: {A.stage1_ckpt} sha={stage1_sha[:16]}... init={stage1_checkpoint.get('init')} best_step={stage1_checkpoint.get('best_step')} best_val={stage1_checkpoint.get('best_val')} window_bottleneck=True")

class Head(nn.Module):

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))

    def forward(self, x):
        return self.net(x)
assert os.path.exists(A.head_ckpt), A.head_ckpt
h_sha = cc.sha256_file(A.head_ckpt)
hck = torch.load(A.head_ckpt, map_location='cpu', weights_only=False)
assert int(hck.get('seed', -1)) == 3701, f"head seed mismatch: {hck.get('seed')}"
assert int(hck.get('cin', -1)) == CIN and 'best_state' in hck and ('head' in hck)
assert os.path.abspath(str(hck.get('train_slots_file', ''))) == os.path.abspath(cc.TRAIN_SLOTS_FILE)
assert os.path.abspath(str(hck.get('val_slots_file', ''))) == os.path.abspath(cc.VAL_SLOTS_FILE)
assert int(hck.get('n_train_slots_used', -1)) == 1024 and int(hck.get('train_limit', 0)) == 0
assert int(hck.get('n_val_slots_used', -1)) == 428
assert os.path.abspath(str(hck.get('norm_file', ''))) == os.path.abspath(cc.NORM_FILE)
assert str(hck.get('norm_sha256', '')) == norm_sha
assert hck.get('test_slots_used') is False
head = Head(CIN).to(DEV)
head.load_state_dict(hck['head'])
head.eval()
profiles_mean = np.asarray(hck['profiles_mean'], dtype=np.float32).reshape(26, 1, 1)
profiles_std = np.asarray(hck['profiles_std'], dtype=np.float32).reshape(26, 1, 1)
land_mean = np.asarray(hck['land_mean'], dtype=np.float32).reshape(8, 1, 1)
land_std = np.asarray(hck['land_std'], dtype=np.float32).reshape(8, 1, 1)
for arr in (profiles_mean, profiles_std, land_mean, land_std):
    assert np.isfinite(arr).all()
assert (profiles_std > 0).all() and (land_std > 0).all()
log(f" head loaded: {A.head_ckpt} sha={h_sha[:16]}... seed=3701 best_ep={hck.get('best_ep')} best_val={hck.get('best_val')} cin=47")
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

def directional_barrier_from_wind(u_n, v_n, q_n):
    u_m = float((u_n * sd_t[1] + mu_t[1]).mean())
    v_m = float((v_n * sd_t[2] + mu_t[2]).mean())
    theta = float(np.arctan2(-u_m, -v_m)) % (2 * np.pi)
    pos = theta * 180.0 / np.pi / 22.5
    k0 = int(pos) % 16
    k1 = (k0 + 1) % 16
    w = pos - int(pos)
    bar = LUT[k0] * (1 - w) + LUT[k1] * w
    s_m = float(torch.sqrt((u_n * sd_t[1] + mu_t[1]) ** 2 + (v_n * sd_t[2] + mu_t[2]) ** 2).mean())
    directional_barrier = (bar * float(np.tanh(s_m / 15.0)))[None]
    return (directional_barrier, directional_barrier * q_n[None])

def normalized_frame(k):
    d, p = divmod(int(k), 4)
    raw = torch.from_numpy(np.asarray(CH[d, :, p], dtype=np.float32).copy()).to(DEV).float()
    return (raw - mu_t) / sd_t

def make_static(arm):
    d, gx, gy = [a.copy() for a in static_np]
    if arm == 'base':
        pass
    elif arm.startswith('dose'):
        a = int(arm[4:]) / 100.0
        gx = gx * (1 - a)
        gy = gy * (1 - a)
        d = d * (1 - a) + d.mean() * a
    elif arm == 'flat100':
        d = np.full_like(d, d.mean())
        gx = np.zeros_like(gx)
        gy = np.zeros_like(gy)
    elif arm == 'roll':
        d = np.roll(d, d.shape[0] // 2, axis=0)
        gx = np.roll(gx, gx.shape[0] // 2, axis=0)
        gy = np.roll(gy, gy.shape[0] // 2, axis=0)
    elif arm == 'flip':
        d = d[:, ::-1].copy()
        gx = -gx[:, ::-1].copy()
        gy = gy[:, ::-1].copy()
    elif arm == 'gradzero_both':
        gx = np.zeros_like(gx)
        gy = np.zeros_like(gy)
    elif arm in ('gy_only', 'gx_only'):
        if arm == 'gy_only':
            gy = np.zeros_like(gy)
        else:
            gx = np.zeros_like(gx)
    elif arm.startswith('amplify'):
        a = float(arm[8:]) / 100.0
        gx = gx * a
        gy = gy * a
        d = d * (1 - a) + d.mean() * a
    elif arm == 'noise':
        rng = np.random.default_rng(7)
        perm = rng.permutation(d.size)
        d = d.ravel()[perm].reshape(d.shape)
        gx = gx.ravel()[rng.permutation(gx.size)].reshape(gx.shape)
        gy = gy.ravel()[rng.permutation(gy.size)].reshape(gy.shape)
    elif arm in REGION_MASKS:
        mk = REGION_MASKS[arm].astype(np.float32)
        return torch.from_numpy((static_np * (1.0 - mk[None])).astype(np.float32)[None]).to(DEV)
    else:
        raise ValueError(arm)
    return torch.from_numpy(np.stack([d, gx, gy]).astype(np.float32)[None]).to(DEV)
ARMS = ['base', 'flat100', 'dose25', 'dose50', 'dose75', 'roll', 'flip', 'noise', 'gy_only', 'gx_only', 'amplify150', 'amplify200', 'gradzero_both', 'mtn_1', 'dem_p75c']
STATIC_ARMS = {arm: make_static(arm) for arm in ARMS}
for arm in ARMS:
    assert tuple(STATIC_ARMS[arm].shape) == (1, 3, H, W)
    assert bool(torch.isfinite(STATIC_ARMS[arm]).all())
assert torch.equal(STATIC_ARMS['amplify150'], STATIC_ARMS['dose50']), 'amplify150 != dose50'
assert torch.equal(STATIC_ARMS['amplify200'], STATIC_ARMS['gradzero_both']), 'amplify200 != gradzero_both'
assert torch.equal(STATIC_ARMS['base'], torch.from_numpy(static_np[None]).to(DEV))
log(f'static arms ready n={len(ARMS)}: {ARMS}')
MSE = {arm: np.zeros((len(slots), RK, 6), dtype=np.float64) for arm in ARMS}
base_d1_diff = {'max_abs': 0.0, 'sum_abs': 0.0, 'n': 0}
t_loop = time.time()
with torch.inference_mode():
    for i, k in enumerate(slots):
        k = int(k)
        d, p = divmod(k, 4)
        ds = days[d]
        hh = f'{int(hours[p]):02d}'
        w0 = torch.stack([normalized_frame(k + j) for j in (-3, -2, -1, 0)])[None]
        background_raw = np.load(cc.background_path(k, meta)).astype(np.float32)
        assert tuple(background_raw.shape) == (RK, 6, H, W)
        background_forecast = (torch.from_numpy(np.ascontiguousarray(background_raw)).to(DEV).float() - mu_t[None]) / sd_t[None]
        assert torch.isfinite(background_forecast).all()
        background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
        directional_barriers, directional_barriers_moisture = zip(*[directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(RK)])
        profiles_raw = np.load(cc.profiles_path(k, meta)).astype(np.float32).reshape(26, H, W)
        profiles_normalized = ((profiles_raw - profiles_mean) / profiles_std).astype(np.float32)
        profiles_tensor0 = torch.from_numpy(profiles_normalized).to(DEV)
        b_raw, valid_land = land_at(ds, hh)
        bn = np.nan_to_num((np.nan_to_num(b_raw) - land_mean) / land_std, nan=0.0).astype(np.float32)
        land_in = np.concatenate([bn, valid_land[None]], axis=0).astype(np.float32)
        land_t0 = torch.from_numpy(land_in).to(DEV)
        truth32 = np.empty((RK, 6, H, W), dtype=np.float32)
        for l in range(RK):
            kl = k + 1 + l
            dd, pp = divmod(kl, 4)
            dd = min(dd, N - 1)
            raw = np.asarray(CH[dd, :, pp], dtype=np.float32)
            assert np.isfinite(raw).all(), f'non-finite truth kl={kl}'
            truth32[l] = ((raw - mu_np) / sd_np).astype(np.float32)
        truth64 = truth32.astype(np.float64)
        profiles_expected = profiles_tensor0[None].expand(RK, 26, H, W)
        land_exp = land_t0[None].expand(RK, 9, H, W)
        d1_pool = None
        for arm in ARMS:
            static_int = STATIC_ARMS[arm]
            wf = w0.clone()
            incs = []
            for l in range(RK):
                pl = stage1_model(wf, background_with_drift[l][None], static_int, lead=l, directional_barrier=directional_barriers[l][None], directional_barrier_moisture=directional_barriers_moisture[l][None])
                inc = pl['increment'].float()
                if inc.dim() == 4:
                    inc = inc[0]
                incs.append(inc)
                nf = background_forecast[l] + inc
                wf = torch.cat([wf[:, 1:], nf[None, None]], dim=1)
            d1_stack = torch.stack(incs)
            if arm == 'base':
                if d1_pool is None:
                    z = np.load(os.path.join(cc.STAGE1_POOL, f'slot_{k}.npz'))
                    d1_pool = z['d1'].astype(np.float32)
                diff = np.abs(d1_stack.cpu().numpy() - d1_pool)
                base_d1_diff['max_abs'] = max(base_d1_diff['max_abs'], float(diff.max()))
                base_d1_diff['sum_abs'] += float(diff.sum())
                base_d1_diff['n'] += int(diff.size)
            x = torch.cat([d1_stack, background_forecast, profiles_expected, land_exp], dim=1)
            assert tuple(x.shape) == (RK, CIN, H, W), tuple(x.shape)
            out = head(x)
            assert tuple(out.shape) == (RK, 6, H, W) and bool(torch.isfinite(out).all())
            pred = (background_forecast + d1_stack + out).cpu().numpy().astype(np.float32)
            p64 = pred.astype(np.float64)
            dn = p64 - truth64
            MSE[arm][i] = (dn * dn).mean(axis=(2, 3))
            del incs, d1_stack, x, out, pred, p64, dn
        if (i + 1) % 25 == 0 or i + 1 == len(slots):
            el = time.time() - t_loop
            log(f'519 arms eval {i + 1}/{len(slots)} ({el:.0f}s, eta {(len(slots) - i - 1) * el / (i + 1):.0f}s)')
        del w0, background_raw, background_forecast, background_with_drift, directional_barriers, directional_barriers_moisture, profiles_raw, profiles_normalized, profiles_tensor0, profiles_expected, b_raw, bn, land_in, land_t0, land_exp, truth32, truth64
log(f"519 arm loop done elapsed={time.time() - t_loop:.0f}s base_d1_diff mean_abs={base_d1_diff['sum_abs'] / max(base_d1_diff['n'], 1):.3e} max_abs={base_d1_diff['max_abs']:.3e}")
CH_NAMES = ['t850', 'u850', 'v850', 'q850', 'z500', 'z1000']
CH_REQUESTED = ['z1000', 't850', 'u850', 'v850', 'q850', 'z500']
CH_IDX = {name: CH_NAMES.index(name) for name in CH_REQUESTED}

def make_slot_indices(n):
    rng = np.random.default_rng(RNG_SEED)
    return rng.integers(0, n, size=(B_BOOT, n), dtype=np.int32)

def make_block_indices(slots_list):
    dates = [cc.slot_datetime(k, meta).date() for k in slots_list]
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
    rng_blk = np.random.default_rng(RNG_SEED)
    n = len(slots_list)
    idx_blk = np.empty((B_BOOT, n), dtype=np.int32)
    for b in range(B_BOOT):
        chunks = []
        total = 0
        while total < n:
            w = windows[int(rng_blk.integers(0, len(windows)))]
            chunks.append(w)
            total += len(w)
        idx_blk[b] = np.concatenate(chunks)[:n]
    sizes = np.asarray([len(w) for w in windows])
    return (idx_blk, {'B': B_BOOT, 'rng_seed': RNG_SEED, 'n_slots': n, 'method': 'moving block bootstrap over overlapping 7-calendar-day windows [day, day+7) starting on every calendar day inside the test span; each of B replicates draws windows with replacement until >= n_slots, then trims to n_slots', 'n_windows': len(windows), 'slots_per_window_min': int(sizes.min()), 'slots_per_window_mean': float(sizes.mean()), 'slots_per_window_max': int(sizes.max()), 'date_min': str(dmin), 'date_max': str(dmax)})
idx_slot = make_slot_indices(len(slots))
idx_blk, block_meta = make_block_indices(slots)
base_mse = MSE['base']
assert np.isfinite(base_mse).all()
base_pooled = float(np.sqrt(base_mse.mean()))
base_chan = np.sqrt(base_mse.mean(axis=(0, 1)))
slot_scalar = {arm: MSE[arm].mean(axis=(1, 2)) for arm in ARMS}
slot_chan = {arm: MSE[arm].mean(axis=1) for arm in ARMS}
base_slot_b = np.sqrt(slot_scalar['base'][idx_slot].mean(axis=1))
base_blk_b = np.sqrt(slot_scalar['base'][idx_blk].mean(axis=1))
base_chan_slot_b = {c: np.sqrt(slot_chan['base'][:, c][idx_slot].mean(axis=1)) for c in range(6)}
base_chan_blk_b = {c: np.sqrt(slot_chan['base'][:, c][idx_blk].mean(axis=1)) for c in range(6)}

def pct95(a):
    return [float(x) for x in np.percentile(a, [2.5, 97.5])]
ARMS_OUT = {}
max_boot_bias = 0.0
point_in_ci = True
for arm in ARMS:
    mse = MSE[arm]
    assert np.isfinite(mse).all()
    pooled = float(np.sqrt(mse.mean()))
    chan_rmse = np.sqrt(mse.mean(axis=(0, 1)))
    damage = (pooled / base_pooled - 1.0) * 100.0
    chan_damage = (chan_rmse / base_chan - 1.0) * 100.0
    rmse_by_lead = np.sqrt(mse.mean(axis=(0, 2)))
    base_rmse_by_lead = np.sqrt(base_mse.mean(axis=(0, 2)))
    damage_by_lead = (rmse_by_lead / base_rmse_by_lead - 1.0) * 100.0
    arm_slot_b = np.sqrt(slot_scalar[arm][idx_slot].mean(axis=1))
    arm_blk_b = np.sqrt(slot_scalar[arm][idx_blk].mean(axis=1))
    dmg_slot_b = (arm_slot_b / base_slot_b - 1.0) * 100.0
    dmg_blk_b = (arm_blk_b / base_blk_b - 1.0) * 100.0
    diff_slot_b = arm_slot_b - base_slot_b
    max_boot_bias = max(max_boot_bias, abs(float(dmg_slot_b.mean()) - float(damage)))
    max_boot_bias = max(max_boot_bias, abs(float(dmg_blk_b.mean()) - float(damage)))
    ci_s = pct95(dmg_slot_b)
    ci_b = pct95(dmg_blk_b)
    if not ci_s[0] - 1e-09 <= damage <= ci_s[1] + 1e-09:
        point_in_ci = False
    if not ci_b[0] - 1e-09 <= damage <= ci_b[1] + 1e-09:
        point_in_ci = False
    per_ch = {}
    for name in CH_REQUESTED:
        c = CH_IDX[name]
        acb = np.sqrt(slot_chan[arm][:, c][idx_slot].mean(axis=1))
        dcb = (acb / base_chan_slot_b[c] - 1.0) * 100.0
        max_boot_bias = max(max_boot_bias, abs(float(dcb.mean()) - float(chan_damage[c])))
        cci = pct95(dcb)
        if not cci[0] - 1e-09 <= chan_damage[c] <= cci[1] + 1e-09:
            point_in_ci = False
        per_ch[name] = {'rmse': round(float(chan_rmse[c]), 6), 'rmse_precise': float(chan_rmse[c]), 'damage_pct': round(float(chan_damage[c]), 3), 'damage_pct_precise': float(chan_damage[c]), 'damage_pct_slot_ci95': [round(x, 3) for x in cci], 'damage_pct_slot_boot_mean': round(float(dcb.mean()), 6)}
    ARMS_OUT[arm] = {'pooled_rmse': round(pooled, 6), 'pooled_rmse_precise': float(pooled), 'damage_pct': round(float(damage), 3), 'damage_pct_precise': float(damage), 'damage_pct_slot_ci95': [round(x, 3) for x in ci_s], 'damage_pct_block7d_ci95': [round(x, 3) for x in ci_b], 'damage_pct_slot_boot_mean': round(float(dmg_slot_b.mean()), 6), 'damage_pct_block7d_boot_mean': round(float(dmg_blk_b.mean()), 6), 'paired_rmse_diff_vs_base_mean': round(float(diff_slot_b.mean()), 6), 'paired_rmse_diff_vs_base_ci95': [round(float(x), 6) for x in pct95(diff_slot_b)], 'rmse_by_lead': [round(float(x), 6) for x in rmse_by_lead], 'damage_by_lead_pct': [round(float(x), 3) for x in damage_by_lead], 'per_channel': per_ch}
    log(f'{arm:12s} pooled={pooled:.6f} damage={damage:+.3f}% slot_CI=[{ci_s[0]:+.3f},{ci_s[1]:+.3f}] bk7d_CI=[{ci_b[0]:+.3f},{ci_b[1]:+.3f}] chan_dmg=' + ' '.join((f'{CH_REQUESTED[j]}:{chan_damage[CH_IDX[CH_REQUESTED[j]]]:+.2f}%' for j in range(6))))
checks = {}
checks['slots_test_all_targets_valid'] = True
checks['all_mse_finite'] = bool(all((np.isfinite(MSE[a]).all() for a in ARMS)))
checks['base_damage_zero'] = bool(ARMS_OUT['base']['damage_pct_precise'] == 0.0 and ARMS_OUT['base']['damage_pct_slot_ci95'] == [0.0, 0.0] and (ARMS_OUT['base']['damage_pct_block7d_ci95'] == [0.0, 0.0]))
checks['amplify150_equals_dose50_exact'] = bool(np.array_equal(MSE['amplify150'], MSE['dose50']))
checks['amplify200_equals_gradzero_both_exact'] = bool(np.array_equal(MSE['amplify200'], MSE['gradzero_both']))
checks['bootstrap_point_inside_ci95'] = bool(point_in_ci)
checks['bootstrap_max_abs_mean_minus_point_pp'] = round(float(max_boot_bias), 6)
checks['bootstrap_mean_matches_point_within_0.5pp'] = bool(max_boot_bias < 0.5)
checks['base_stage1_matches_precomputed_pool'] = {'mean_abs_diff': float(base_d1_diff['sum_abs'] / max(base_d1_diff['n'], 1)), 'max_abs_diff': float(base_d1_diff['max_abs']), 'mean_abs_lt_1e-3': bool(base_d1_diff['sum_abs'] / max(base_d1_diff['n'], 1) < 0.001), 'max_abs_lt_0.05': bool(base_d1_diff['max_abs'] < 0.05)}
repro = {'available': False}
if os.path.exists(MAIN_TEST_EVAL):
    ce = json.load(open(MAIN_TEST_EVAL))
    ref = ce['models']['cascade_seed3701']
    ref_prim = float(ref['pooled_rmse_precise'])
    diff = abs(base_pooled - ref_prim)
    repro = {'available': True, 'reference': ' eval_main cascade_seed3701 pooled_primary', 'reference_primary': ref_prim, 'terrain_base_primary': base_pooled, 'abs_diff': diff, 'rel_diff': diff / ref_prim, 'reproduced_within_1e-3': bool(diff < 0.001)}
checks['base_reproduces_main_eval_cascade_seed3701'] = bool(repro.get('reproduced_within_1e-3', False))
checks['all_finite_outputs'] = bool(math.isfinite(base_pooled) and all((math.isfinite(ARMS_OUT[a]['damage_pct_precise']) and all((math.isfinite(ARMS_OUT[a]['per_channel'][c]['damage_pct_precise']) for c in CH_REQUESTED)) for a in ARMS)))
checks['overall_pass'] = bool(checks['slots_test_all_targets_valid'] and checks['all_mse_finite'] and checks['base_damage_zero'] and checks['amplify150_equals_dose50_exact'] and checks['amplify200_equals_gradzero_both_exact'] and checks['bootstrap_point_inside_ci95'] and checks['bootstrap_mean_matches_point_within_0.5pp'] and checks['base_stage1_matches_precomputed_pool']['mean_abs_lt_1e-3'] and checks['base_stage1_matches_precomputed_pool']['max_abs_lt_0.05'] and checks['base_reproduces_main_eval_cascade_seed3701'] and checks['all_finite_outputs'])
res = {'task': 'terrain_intervention', 'description': 'Terrain-intervention rescoring on 519 strict chronological test slots', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - TIME_START, 1), 'device': DEV, 'torch': torch.__version__, 'split': {'train_slots_file': splits['train_file'], 'val_slots_file': splits['val_file'], 'test_slots_file': splits['test_file'], 'slots_file': A.slots, 'sizes': splits['sizes'], 'overlaps': splits['overlaps'], 'first_dt': splits['first_dt'], 'last_dt': splits['last_dt'], 'n_slots_evaluated': len(slots), 'slots': slots}, 'normalization': {'file': cc.NORM_FILE, 'scope': norm.get('scope'), 'n_slots': norm.get('n_slots'), 'sha256': norm_sha, 'channels': cc.CHANNELS, 'mu': [float(x) for x in norm['mu']], 'sd': [float(x) for x in norm['sd']], 'only_norm_used': 'norm_southwest_china.json'}, 'stage1': {'checkpoint': A.stage1_ckpt, 'sha256': stage1_sha, 'init': stage1_checkpoint.get('init'), 'window_bottleneck': True, 'best_step': stage1_checkpoint.get('best_step'), 'best_val': stage1_checkpoint.get('best_val'), 'static_hash': stage1_checkpoint.get('static_hash'), 'norm_file': stage1_checkpoint.get('norm_file'), 'strict_load': True}, 'head': {'checkpoint': A.head_ckpt, 'sha256': h_sha, 'seed': int(hck.get('seed')), 'cin': CIN, 'best_ep': hck.get('best_ep'), 'best_val': hck.get('best_val'), 'epoch': hck.get('epoch'), 'train_limit': int(hck.get('train_limit')), 'n_train_slots_used': int(hck.get('n_train_slots_used')), 'n_train_pairs': int(hck.get('n_train_pairs')), 'norm_file': hck.get('norm_file'), 'norm_sha256': hck.get('norm_sha256'), 'test_slots_used': hck.get('test_slots_used'), 'role': 'seed 3701; 1024-train head'}, 'static': {'source': 'common.build_static_terrain(train 1024 slots only, z1000 proxy)', 'hash': static_hash, 'shape': [3, H, W], 'channels': ['dem', '10*dem/dx', '10*dem/dy']}, 'region_control': region_info, 'arms_list': ARMS, 'arm_notes': {'base': ' static terrain (1024 train slots), no intervention', 'flat100': 'dem -> global mean; gx=gy=0', 'dose25/50/75': 'dem -> (1-a)*dem + a*mean; gx,gy -> (1-a)*gx,(1-a)*gy with a=0.25/0.50/0.75', 'roll': 'np.roll(dem/gx/gy, 60, axis=0): cyclically shifted terrain', 'flip': 'dem left-right mirrored; gx negated & mirrored; gy mirrored (source semantics)', 'noise': 'dem/gx/gy independently randomly permuted (default_rng(7), per-arm)', 'gradzero_both': 'height kept (dem untouched), both gradient channels zeroed', 'gy_only': 'gy zeroed, dem & gx kept (source semantics)', 'gx_only': 'gx zeroed, dem & gy kept (source semantics)', 'amplify150': 'source slice semantics a=float(arm[8:])/100=50/100=0.5 -> identical to dose50', 'amplify200': 'source slice semantics a=float(arm[8:])/100=00/100=0.0 -> identical to gradzero_both', 'mtn_1': 'regional control: static * (1-mask) inside largest connected DEM>P70 component (>=15 pts) in YN box', 'dem_p75c': 'regional control: static * (1-mask) inside lowland DEM<=P75(YN box)'}, 'metric_definition': {'domain': 'norm_southwest_china normalized domain (mu/sd from norm_southwest_china.json)', 'per_channel_mse': 'mean over 121x121 of (pred_norm - truth_norm)^2 per slot x lead x channel', 'pooled_rmse': 'sqrt(mean over 519 slots x 12 leads x 6 channels of per-channel MSE) [identical definition to eval_main pooled_primary]', 'damage_pct': '(pooled_rmse_arm / pooled_rmse_base - 1) * 100', 'per_channel_damage_pct': '(chan_rmse_arm / chan_rmse_base - 1) * 100; channel order reported [z1000, t850, u850, v850, q850, z500]', 'prediction': 'stage1 incremental rollout (12 leads, normalized-domain feedback) + 47-ch head(s3701) on intervened static; no precomputed pool reuse for intervened arms'}, 'bootstrap': {'paired_slot': {'B': B_BOOT, 'rng_seed': RNG_SEED, 'n_slots': len(slots), 'method': 'paired bootstrap resampling 519 test slots with replacement; identical indices for all arms'}, 'moving_block_7d': block_meta, 'note': 'CIs are percentile 95% intervals of damage% over B replicates'}, 'base_stage1_pool_check': {'note': 'recomputed base stage1 d1 (fp32) vs precomputed pool d1 (fp16) over all 519x12x6x121x121 elements', 'mean_abs_diff': float(base_d1_diff['sum_abs'] / max(base_d1_diff['n'], 1)), 'max_abs_diff': float(base_d1_diff['max_abs']), 'n_elements': int(base_d1_diff['n'])}, 'main_eval_base_reproduction': repro, 'base_pooled_rmse': base_pooled, 'base_channel_rmse': {name: round(float(base_chan[CH_IDX[name]]), 6) for name in CH_REQUESTED}, 'arms': ARMS_OUT, 'selfcheck': checks}
assert checks['overall_pass'], f'selfcheck failed: {json.dumps(checks, indent=1)}'
out_json = A.out
out_txt = out_json[:-5] + '.txt' if out_json.endswith('.json') else out_json + '.txt'
atomic_write_text(json.dumps(res, indent=1, ensure_ascii=False), out_json)
log(f'wrote {out_json}')

def fmt_ci(v, nd=3, signed=True):
    if v is None:
        return 'NA'
    fmt = f'{{:+.{nd}f}}' if signed else f'{{:.{nd}f}}'
    return '[' + ','.join((fmt.format(float(x)) for x in v)) + ']'
lines = []
add = lines.append
add('southwest China terrain-intervention rescoring on the 519 test slots (stage1_seed1701 + head_seed3701 + norm_southwest_china + static_feature_cache)')
add(f"generated_at: {res['generated_at']}  elapsed_sec: {res['elapsed_sec']}  device: {DEV}")
add(f'split: train 1024..test 519 strict chronological; test 519 n={len(slots)} all 12 leads valid')
add(f"norm: norm_southwest_china.json sha256={norm_sha[:16]}... scope={norm.get('scope')}")
add(f"stage1: {A.stage1_ckpt} sha256={stage1_sha[:16]}... init={stage1_checkpoint.get('init')} window_bottleneck=True best_step={stage1_checkpoint.get('best_step')}")
add(f"head: {A.head_ckpt} sha256={h_sha[:16]}... seed=3701 best_ep={hck.get('best_ep')} best_val={hck.get('best_val')}")
add(f'static: common.build_static_terrain(train 1024 only) hash={static_hash[:16]}...')
add(f"region masks: mtn_1 area={region_info['mtn_1']['area']} centroid=({region_info['mtn_1']['lat_c']:.2f}N,{region_info['mtn_1']['lon_c']:.2f}E) dem_mean={region_info['mtn_1']['dem_mean_m']:.0f}m dem_p75c_area={region_info['dem_p75c_area']} mtn_1==union={region_info['mtn_1_equals_mtn_union']}")
add(f"base pooled_rmse={base_pooled:.6f} ( eval_main cascade_seed3701 reference={repro.get('reference_primary', 'NA')} abs_diff={repro.get('abs_diff', 'NA')})")
add('')
add('Metric: pooled_rmse = sqrt(mean over 519 slots x 12 leads x 6 channels of norm_southwest_china squared error); damage% = (arm/base - 1)*100; slot paired bootstrap B=1000 rng=20261219')
add(f"  {'variant':12s} {'pooled_rmse':>11s} {'damage%':>8s} {'slot_CI95%':<18s} {'block7d_CI95%':<18s}")
for arm in ARMS:
    x = res['arms'][arm]
    add(f"  {arm:12s} {x['pooled_rmse']:11.6f} {x['damage_pct']:+7.3f}% {fmt_ci(x['damage_pct_slot_ci95']):<18s} {fmt_ci(x['damage_pct_block7d_ci95']):<18s}")
add('')
add('Per-channel damage% with slot paired bootstrap 95% CI (requested order z1000,t850,u850,v850,q850,z500):')
for arm in ARMS:
    x = res['arms'][arm]
    parts = []
    for cn in CH_REQUESTED:
        c = x['per_channel'][cn]
        parts.append(f"{cn}:{c['damage_pct']:+.3f}%{fmt_ci(c['damage_pct_slot_ci95'], 3)}")
    add(f'  {arm:12s} ' + '  '.join(parts))
add('')
add('Per-channel absolute RMSE (base): ' + '  '.join((f"{cn}={res['base_channel_rmse'][cn]:.6f}" for cn in CH_REQUESTED)))
add('')
add('Per-lead damage% (pooled over channels):')
add('  arm          ' + ' '.join((f'{l:>7d}' for l in range(RK))))
for arm in ARMS:
    x = res['arms'][arm]
    add(f'  {arm:12s} ' + ' '.join((f'{v:+7.3f}' for v in x['damage_by_lead_pct'])))
add('')
add('Bootstrap protocols:')
bs = res['bootstrap']['paired_slot']
bm = res['bootstrap']['moving_block_7d']
add(f"  slot: B={bs['B']} rng={bs['rng_seed']} {bs['method']}")
add(f"  block7d: B={bm['B']} rng={bm['rng_seed']} windows={bm['n_windows']} slots/window mean={bm['slots_per_window_mean']:.2f} range={bm['slots_per_window_min']}..{bm['slots_per_window_max']} dates {bm['date_min']}..{bm['date_max']}")
add('')
add('Selfcheck:')
for k, v in checks.items():
    add(f'  {k}: {v}')
atomic_write_text('\n'.join(lines) + '\n', out_txt)
log(f'wrote {out_txt}')
log(f"TERRAIN-INTERVENTION-519-DONE pass={checks['overall_pass']} base_pooled={base_pooled:.6f} flat100_damage={res['arms']['flat100']['damage_pct']:+.3f}% gradzero_damage={res['arms']['gradzero_both']['damage_pct']:+.3f}%")
