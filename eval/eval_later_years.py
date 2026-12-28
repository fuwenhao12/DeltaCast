"""Evaluate the trained models on later-year data and run self-checks.
Inputs: five-year archive, later-year data, checkpoints, and station files.
Outputs: JSON and text reports; supplies the Appendix table on later years."""
import argparse
import csv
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
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train'))
import common as cc
from barrier_backbone import BarrierBackbone
from terrain_backbone import WindowAttentionBlock
SEEDS = [1701, 2701, 3701]
RK = 12
CIN = 47
H = W = 121
CELLS = H * W
N_PIXELS = CELLS
MODELS = ['pangu_backbone', 'stage1_only', 'cascade_seed1701', 'cascade_seed2701', 'cascade_seed3701', 'cascade_ens_field', 'linear_anchor', 'ridge_val', 'blend_linear_cascade']
STATION_MODELS = ['pangu_backbone', 'linear_anchor', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade']
VAR_NAMES = cc.CHANNELS
LVARS = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
GH_DIR = '/data/deltacast/ghcnd_yunnan'
STATION_JSON = '/data/deltacast/stations.json'
STATIONS = {'CHM00056444': ('Deqin', 28.45, 98.883, 3318.0), 'CHM00056651': ('Lijiang', 26.833, 100.467, 2394.0), 'CHM00056739': ('Tengchong', 25.117, 98.483, 1650.0), 'CHM00056768': ('Chuxiong', 25.017, 101.517, 1775.0), 'CHM00056778': ('Kunming', 25.017, 102.683, 1892.0), 'CHM00056951': ('Lincang', 23.95, 100.217, 1503.0), 'CHM00056954': ('Lancang', 22.567, 99.933, 1055.0), 'CHM00056964': ("Pu'er", 22.767, 100.983, 1302.0), 'CHM00056985': ('Mengzi', 23.383, 103.383, 1301.0), 'CHM00056492': ('Yibin', 28.8, 104.6, 342.0), 'CHM00056671': ('Huili', 26.65, 102.25, 1788.0), 'CHM00057516': ('Chongqing', 29.583, 106.467, 416.0), 'CHM00057707': ('Bijie', 27.3, 105.233, 1511.0), 'CHM00057902': ('Xingren', 25.433, 105.183, 1379.0), 'CHM00059211': ('Baise', 23.9, 106.6, 177.0)}
SID_LIST = list(STATIONS.keys())
STATION_NAMES = [STATIONS[s][0] for s in SID_LIST]
ap = argparse.ArgumentParser(description='Evaluate the trained models on later-year data and run self-checks.')
ap.add_argument('--mode', choices=['later_years', 'gate', 'control_test'], default='later_years', help='run mode')
ap.add_argument('--out-dir', default='/data/deltacast/later_years', help='output directory')
ap.add_argument('--truth-npy', default='/data/deltacast/era5_archive/all_data.npy', help='truth array file')
ap.add_argument('--truth-meta', default='/data/deltacast/era5_archive/meta.json', help='truth metadata JSON')
ap.add_argument('--truth-five-year-npy', default='/data/deltacast/era5_archive/all_data_five_year.npy', help='five-year truth array')
ap.add_argument('--norm-file', default='/data/deltacast/southwest_china/norm_southwest_china.json', help='normalization statistics file')
ap.add_argument('--ckpt-root', default='/data/deltacast/southwest_china/ckpt', help='checkpoint root directory')
ap.add_argument('--stage1-ckpt', default='/data/deltacast/southwest_china/ckpt/stage1_seed1701/checkpoint.pt', help='Stage-1 checkpoint file')
ap.add_argument('--pool-dir', default='/data/deltacast/southwest_china/stage1_pool', help='Stage-1 pool directory')
ap.add_argument('--precompute-coverage', default='/data/deltacast/southwest_china/precompute_coverage.json', help='precompute coverage report JSON')
ap.add_argument('--ridge-cache-dir', default='/data/deltacast/southwest_china/independent_seeds/ridge/bagged_ridge_main_cache', help='ridge cache directory')
ap.add_argument('--lam', type=float, default=0.6863257353531839, help='ridge penalty multiplier')
ap.add_argument('--background-dir', default='/data/deltacast/pangu_background', help='background forecast directory')
ap.add_argument('--profiles-dir', default='/data/deltacast/profiles_2021_2024', help='profiles directory')
ap.add_argument('--land-dir', default='/data/deltacast/land_surface', help='land surface data directory')
ap.add_argument('--land-years', nargs='+', type=int, default=None, help='land surface years to load')
ap.add_argument('--ghcn-dir', default=GH_DIR, help='GHCN station data directory')
ap.add_argument('--station-json', default=STATION_JSON, help='station evaluation JSON file')
ap.add_argument('--years', nargs='+', default=['2021', '2022', '2023', '2024'], help='years to process')
ap.add_argument('--ghcn-years', nargs='+', default=None, help='GHCN years to load')
ap.add_argument('--slots-file', default='/root/deltacast/slots_test.json', help='slot list JSON file')
ap.add_argument('--stage1-mode', choices=['raw', 'pool'], default=None, help='Stage-1 conditioning mode')
ap.add_argument('--gate-n', type=int, default=60, help='self-check sample count')
ap.add_argument('--gate-seed', type=int, default=20261219, help='self-check random seed')
ap.add_argument('--bootstrap-B', type=int, default=1000, help='bootstrap resamples')
ap.add_argument('--bootstrap-seed', type=int, default=20261219, help='bootstrap random seed')
ap.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'], help='torch device (cuda or cpu)')
ap.add_argument('--eval-main-json', default='/data/deltacast/southwest_china/eval_main.json', help='main evaluation JSON file')
ap.add_argument('--gate-json', default=None, help='self-check reference JSON file')
ap.add_argument('--profiles-gdex-manifest', default='/data/deltacast/later_years/profile_gdex_manifest.json', help='GDEX profile manifest file')
ap.add_argument('--profiles-net-manifest', default='/data/deltacast/later_years/profile_net_manifest.json', help='network profile manifest file')
ap.add_argument('--truth-check-json', default='/data/deltacast/later_years/truth_overlap_check.json', help='truth cross-check JSON file')
ap.add_argument('--out-json', default=None, help='output JSON file')
ap.add_argument('--out-md', default=None, help='output Markdown report')
A = ap.parse_args()
if A.stage1_mode is None:
    A.stage1_mode = 'pool' if A.mode == 'control_test' else 'raw'
if A.land_years is None:
    if A.mode == 'later_years':
        A.land_years = [int(y) for y in A.years]
    else:
        A.land_years = list(range(2016, 2021))
if A.ghcn_years is None:
    A.ghcn_years = list(A.years) if A.mode == 'later_years' else ['2019', '2020']
if A.out_json is None:
    if A.mode == 'later_years':
        A.out_json = os.path.join(A.out_dir, 'later_years_results.json')
    elif A.mode == 'gate':
        A.out_json = os.path.join(A.out_dir, 'gate_reproduction.json')
    else:
        A.out_json = os.path.join(A.out_dir, 'control_test_check.json')
if A.out_md is None:
    if A.mode == 'later_years':
        A.out_md = os.path.join(A.out_dir, 'later_years_tables.md')
    else:
        A.out_md = A.out_json[:-5] + '.md'
if A.device == 'auto':
    DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
else:
    DEV = A.device
if DEV == 'cpu':
    torch.set_num_threads(min(8, os.cpu_count() or 1))
else:
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.cuda.set_device(0)
os.makedirs(A.out_dir, exist_ok=True)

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

def fmt_ci(v, nd=2, sign=True):
    if v is None:
        return 'NA'
    return '[' + ','.join((f'{float(x):+.{nd}f}' if sign else f'{float(x):.{nd}f}' for x in v)) + ']'

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

class Head(nn.Module):

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))

    def forward(self, x):
        return self.net(x)
t_start_all = time.time()
log(f'eval_later_years start mode={A.mode} pid={os.getpid()} host={os.uname().nodename} device={DEV} threads={torch.get_num_threads()} torch={torch.__version__}')
meta = json.load(open(A.truth_meta, 'r', encoding='utf-8'))
days, hours, mask = (meta['days'], meta['hours'], [str(x) for x in meta['mask']])
assert list(hours) == [0, 6, 12, 18], hours
N = len(days)
T = N * 4
DAY_IDX = {str(d): i for i, d in enumerate(days)}
HOUR_IDX = {int(h): j for j, h in enumerate(hours)}
TRUTH = np.load(A.truth_npy, mmap_mode='r')
assert TRUTH.shape == (N, 6, 4, H, W), TRUTH.shape
log(f'truth {A.truth_npy} meta {A.truth_meta} N_days={N} ({days[0]}..{days[-1]}) shape={TRUTH.shape}')

def truth_raw_at(kl, dtype=np.float32):
    kl = int(kl)
    assert 0 <= kl < T, f'slot out of range: {kl}'
    d, p = divmod(kl, 4)
    assert str(mask[d]) == '1', f'truth mask missing at kl={kl}'
    a = np.asarray(TRUTH[d, :, p], dtype=dtype)
    assert np.isfinite(a).all(), f'non-finite truth at kl={kl}'
    return a

def valid_kl(kl):
    kl = int(kl)
    if not 0 <= kl < T:
        return False
    d, p = divmod(kl, 4)
    if str(mask[d]) != '1':
        return False
    return bool(np.isfinite(np.asarray(TRUTH[d, :, p])).all())

def slot_dt(k):
    return cc.slot_datetime(int(k), meta)

def background_path(k):
    d, p = divmod(int(k), 4)
    return os.path.join(A.background_dir, f'background_roll_{days[d]}_{int(hours[p]):02d}.npy')

def profiles_path(k):
    d, p = divmod(int(k), 4)
    return os.path.join(A.profiles_dir, f'profile_{days[d]}_{int(hours[p]):02d}.npy')
norm = json.load(open(A.norm_file, 'r', encoding='utf-8'))
mu_v = np.asarray(norm['mu'], dtype=np.float64)
sd_v = np.asarray(norm['sd'], dtype=np.float64)
assert mu_v.shape == (6,) and sd_v.shape == (6,) and np.isfinite(mu_v).all() and (sd_v > 0).all()
assert int(norm.get('n_slots', -1)) == 1024
norm_sha = sha256_file(A.norm_file)
mu32 = mu_v.astype(np.float32).reshape(6, 1, 1)
sd32 = sd_v.astype(np.float32).reshape(6, 1, 1)
mu64 = mu_v.reshape(6, 1, 1)
sd64 = sd_v.reshape(6, 1, 1)
mu32b, sd32b = (mu32[None], sd32[None])
mu64b, sd64b = (mu64[None], sd64[None])
log(f"norm_southwest_china {A.norm_file} scope={norm.get('scope')} sha256={norm_sha[:16]}...")
train_slots = cc.load_slots('/root/deltacast/slots_train.json')
assert len(train_slots) == 1024
CH5Y = np.load(A.truth_five_year_npy, mmap_mode='r')
static_np, static_hash = cc.build_static_terrain(train_slots, meta, CH5Y, verbose=False)
STATIC = torch.from_numpy(static_np[None]).to(DEV)
LUT = torch.from_numpy(np.load(cc.LUT_PATH)).to(DEV)
assert tuple(LUT.shape) == (16, 121, 121)
assert os.path.exists(A.stage1_ckpt), f'missing stage1 ckpt: {A.stage1_ckpt}'
ck1 = torch.load(A.stage1_ckpt, map_location='cpu', weights_only=False)
assert ck1.get('init') == 'random_from_scratch'
assert ck1.get('window_bottleneck') is True and ck1.get('train_window_bottleneck') is True
assert ck1.get('precompute_window_bottleneck') is True
assert os.path.abspath(str(ck1.get('norm_file', ''))) == os.path.abspath(A.norm_file)
if ck1.get('norm_sha256'):
    assert str(ck1['norm_sha256']) == norm_sha, 'stage1 norm sha mismatch'
assert int(ck1.get('n_train_slots_used', -1)) == 1024 and int(ck1.get('train_limit', 0)) == 0
assert str(ck1.get('static_hash', '')) == static_hash, f"static_hash mismatch: ckpt={ck1.get('static_hash')} recomputed={static_hash}"
stage1_info = {'checkpoint': A.stage1_ckpt, 'checkpoint_sha256': sha256_file(A.stage1_ckpt), 'init': ck1.get('init'), 'window_bottleneck': True, 'best_val': ck1.get('best_val'), 'best_step': ck1.get('best_step'), 'static_hash': static_hash, 'norm_file': A.norm_file, 'norm_sha256': norm_sha}
if A.stage1_mode == 'pool':
    assert os.path.exists(A.precompute_coverage)
    cov = json.load(open(A.precompute_coverage, 'r', encoding='utf-8'))
    assert cov.get('checkpoint_sha256') == stage1_info['checkpoint_sha256']
    assert cov.get('norm_sha256') == norm_sha
    assert int(cov.get('files_ok', -1)) == 1971 and int(cov.get('candidates_history_valid', -1)) == 1971
    stage1_info['coverage_file'] = A.precompute_coverage
    stage1_info['coverage_files_ok'] = 1971
log(f"stage1 lineage OK sha={stage1_info['checkpoint_sha256'][:16]}... static_hash={static_hash[:16]}... mode={A.stage1_mode}")
stage1_model = None
if A.stage1_mode == 'raw':
    mu_t = torch.tensor(norm['mu'], dtype=torch.float32, device=DEV).view(6, 1, 1)
    sd_t = torch.tensor(norm['sd'], dtype=torch.float32, device=DEV).view(6, 1, 1)
    stage1_model = BarrierBackbone(LUT, 'S', history_steps=4, state_channels=6, global_channels=12, static_channels=3, terrain_feature_channels=6, width=128, heads=8, use_sfilm=True, use_terrain_features=False, use_enc1_attn=False, window_bottleneck=True, up_bilinear=True, binned_bins=0, use_lead_film=True).to(DEV)
    assert stage1_model.window_bottleneck is True and isinstance(stage1_model.enc2[-1], WindowAttentionBlock)
    stage1_model._mu, stage1_model._sd = (mu_t, sd_t)
    state = ck1.get('best_state') or ck1.get('model')
    assert state is not None
    missing, unexpected = stage1_model.load_state_dict(state, strict=True)
    assert len(missing) == 0 and len(unexpected) == 0
    stage1_model.eval()

    def normalized_frame(k):
        d, p = divmod(int(k), 4)
        return (torch.from_numpy(np.ascontiguousarray(TRUTH[d, :, p])).to(DEV).float() - mu_t) / sd_t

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
        sn = float(np.tanh(s_m / 15.0))
        directional_barrier = (bar * sn)[None]
        return (directional_barrier, directional_barrier * q_n[None])

    def raw_stage1(k):
        k = int(k)
        w0 = torch.stack([normalized_frame(k + d) for d in (-3, -2, -1, 0)])[None]
        background_raw = np.load(background_path(k))
        assert tuple(background_raw.shape) == (RK, 6, H, W) and np.isfinite(background_raw).all(), (background_path(k), background_raw.shape)
        background_forecast = (torch.from_numpy(background_raw).to(DEV).float() - mu_t[None]) / sd_t[None]
        background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
        directional_barriers, directional_barriers_moisture = list(zip(*[directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(RK)]))
        lead_flags = [valid_kl(k + 1 + l) for l in range(RK)]
        with torch.inference_mode():
            wf = w0.clone()
            nfs = []
            for l in range(RK):
                if not lead_flags[l]:
                    nf = background_forecast[min(l, 11)]
                else:
                    pl = stage1_model(wf, background_with_drift[min(l, 11)][None], STATIC, lead=l, directional_barrier=directional_barriers[min(l, 11)][None], directional_barrier_moisture=directional_barriers_moisture[min(l, 11)][None])
                    inc = pl['increment'].float()
                    if inc.dim() == 4:
                        inc = inc[0]
                    nf = background_forecast[min(l, 11)] + inc
                nfs.append(nf)
                wf = torch.cat([wf[:, 1:], nf[None, None]], dim=1)
            d1 = (torch.stack(nfs) - background_forecast).float().cpu().numpy()
        assert d1.shape == (RK, 6, H, W) and np.isfinite(d1).all()
        return (d1.astype(np.float32), background_forecast.float().cpu().numpy().astype(np.float32))

def pool_stage1(k):
    zpath = os.path.join(A.pool_dir, f'slot_{k}.npz')
    assert os.path.exists(zpath), f'missing stage1 slot: {zpath}'
    z = np.load(zpath)
    assert tuple(z['d1'].shape) == (RK, 6, H, W) and tuple(z['bg6'].shape) == (RK, 6, H, W)
    d1 = z['d1'].astype(np.float32)
    background_forecast = z['bg6'].astype(np.float32)
    assert np.isfinite(d1).all() and np.isfinite(background_forecast).all()
    return (d1, background_forecast)

def load_heads():
    heads, stats, head_info = ({}, {}, {})
    for s in SEEDS:
        p = f'{A.ckpt_root}/head_seed{s}/checkpoint.pt'
        assert os.path.exists(p), f'missing head checkpoint: {p}'
        ck = torch.load(p, map_location='cpu', weights_only=False)
        assert int(ck.get('seed', -1)) == s, f"head seed mismatch {p}: {ck.get('seed')}"
        assert int(ck.get('cin', -1)) == CIN and 'best_state' in ck and ('head' in ck)
        assert os.path.abspath(str(ck.get('train_slots_file', ''))) == os.path.abspath('/root/deltacast/slots_train.json')
        assert os.path.abspath(str(ck.get('val_slots_file', ''))) == os.path.abspath('/root/deltacast/slots_val.json')
        assert int(ck.get('n_train_slots_used', -1)) == 1024 and int(ck.get('train_limit', 0)) == 0
        assert int(ck.get('n_val_slots_used', -1)) == 428
        assert os.path.abspath(str(ck.get('norm_file', ''))) == os.path.abspath(A.norm_file)
        if ck.get('norm_sha256'):
            assert str(ck['norm_sha256']) == norm_sha, f'head norm sha mismatch {p}'
        assert ck.get('test_slots_used') is False, 'head checkpoint says test slots were used'
        h = Head(CIN).to(DEV)
        h.load_state_dict(ck['head'])
        h.eval()
        heads[s] = h
        profiles_mean = np.asarray(ck['profiles_mean'], dtype=np.float32).reshape(26, 1, 1)
        profiles_std = np.asarray(ck['profiles_std'], dtype=np.float32).reshape(26, 1, 1)
        lm = np.asarray(ck['land_mean'], dtype=np.float32).reshape(8, 1, 1)
        ls = np.asarray(ck['land_std'], dtype=np.float32).reshape(8, 1, 1)
        for arr in (profiles_mean, profiles_std, lm, ls):
            assert np.isfinite(arr).all()
        assert (profiles_std > 0).all() and (ls > 0).all()
        stats[s] = {'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': lm, 'land_std': ls}
        head_info[str(s)] = {'checkpoint': p, 'sha256': sha256_file(p), 'best_val': ck.get('best_val'), 'best_ep': ck.get('best_ep'), 'cin': CIN}
        log(f"head s{s} lineage OK best_val={ck.get('best_val')} best_ep={ck.get('best_ep')}")
    return (heads, stats, head_info)
heads, head_stats, head_info = load_heads()
CACHE = A.ridge_cache_dir
meta_cache = json.load(open(os.path.join(CACHE, 'stage_single_meta.json'), 'r', encoding='utf-8'))
train_XtX = np.load(os.path.join(CACHE, 'train_XtX.npy'))
train_Xty = np.load(os.path.join(CACHE, 'train_Xty.npy'))
assert tuple(train_XtX.shape) == (RK, N_PIXELS, 13, 13), train_XtX.shape
assert tuple(train_Xty.shape) == (RK, N_PIXELS, 13, 6), train_Xty.shape
lam_derived = 0.001 * float(np.trace(train_XtX, axis1=-2, axis2=-1).mean()) / 13.0
assert abs(lam_derived - A.lam) < 1e-12, (lam_derived, A.lam)
W_lin = np.linalg.solve(train_XtX + A.lam * np.eye(13)[None, None], train_Xty)
W_lin32 = W_lin.reshape(RK, H, W, 13, 6).astype(np.float32)
assert np.isfinite(W_lin32).all()
W_lin_sha = hashlib.sha256(W_lin32.tobytes()).hexdigest()
assert W_lin_sha == meta_cache['anchor_W_sha256_ref'], (W_lin_sha, meta_cache['anchor_W_sha256_ref'])
Wlin64 = W_lin32.astype(np.float64)
W_ridge32 = np.load(os.path.join(CACHE, 'W_ridge32.npy'))
assert tuple(W_ridge32.shape) == (RK, H, W, 13, 6) and np.isfinite(W_ridge32).all()
W_ridge_sha = hashlib.sha256(W_ridge32.tobytes()).hexdigest()
assert W_ridge_sha == meta_cache['ridge_val_W_sha256'], (W_ridge_sha, meta_cache['ridge_val_W_sha256'])
Wridge64 = W_ridge32.astype(np.float64)
del train_XtX, train_Xty, W_lin
anchor_info = {'source': 'closed_form_from_ridge_main_cache_train_XtX_train_Xty', 'cache_dir': CACHE, 'lam': A.lam, 'lam_derived_from_cache': lam_derived, 'W_linear_sha256': W_lin_sha, 'W_linear_sha256_matches_ref': True, 'W_ridge_sha256': W_ridge_sha, 'W_ridge_sha256_matches_ref': True, 'ridge_val_best_mult': meta_cache.get('ridge_val', {}).get('best_mult'), 'ridge_val_best_lam': meta_cache.get('ridge_val', {}).get('best_lam')}
log(f'linear/ridge cache OK lam={A.lam:.12g} W_lin_sha={W_lin_sha[:16]}... W_ridge_sha={W_ridge_sha[:16]}...')
_with = open(A.station_json, 'r', encoding='utf-8')
_station = json.load(_with)
_with.close()
MOS_COEF = {sid: (float(_station['mos']['coef'][sid]['b']), float(_station['mos']['coef'][sid]['a'])) for sid in SID_LIST}
assert len(MOS_COEF) == 15
STATION_BIL = []
for sid in SID_LIST:
    name, lat, lon, elev = STATIONS[sid]
    i_f = (40.0 - lat) / 0.25
    j_f = (lon - 90.0) / 0.25
    i0 = min(max(int(math.floor(i_f)), 0), 119)
    j0 = min(max(int(math.floor(j_f)), 0), 119)
    di = min(max(i_f - i0, 0.0), 1.0)
    dj = min(max(j_f - j0, 0.0), 1.0)
    STATION_BIL.append((i0, j0, di, dj))
_st_i0 = np.asarray([x[0] for x in STATION_BIL], dtype=np.int64)
_st_j0 = np.asarray([x[1] for x in STATION_BIL], dtype=np.int64)
_st_di = np.asarray([x[2] for x in STATION_BIL], dtype=np.float64)
_st_dj = np.asarray([x[3] for x in STATION_BIL], dtype=np.float64)
GHCN_LOAD_YEARS = set((str(y) for y in A.ghcn_years)) | {str(max((int(y) for y in A.ghcn_years)) + 1)}

def load_ghcn_tavg():
    tgt = {}
    for sid in STATIONS:
        with open(f'{A.ghcn_dir}/{sid}.csv', newline='') as fh:
            for row in csv.DictReader(fh):
                d = row.get('DATE', '')
                if d[:4] not in GHCN_LOAD_YEARS:
                    continue
                v = row.get('TAVG', '')
                try:
                    x = float(v) / 10.0
                except (TypeError, ValueError):
                    continue
                if -60.0 <= x <= 60.0:
                    tgt[sid, d] = x
    return tgt
GHCN_TGT = load_ghcn_tavg()
log(f'GHCN TAVG loaded years={sorted(GHCN_LOAD_YEARS)} entries={len(GHCN_TGT)} requested_years={A.ghcn_years}')
LAND_YEARS = sorted(set((int(y) for y in A.land_years)))
LAND_MM = {y: [np.load(f'{A.land_dir}/{v}_{y}.npy', mmap_mode='r') for v in LVARS] for y in LAND_YEARS}

def land_at(ds, hh):
    y = int(ds[:4])
    doy = (dt.date(y, int(ds[4:6]), int(ds[6:8])) - dt.date(y, 1, 1)).days
    idx = doy * 4 + int(hh) // 6
    ms = LAND_MM.get(y)
    blocks = [np.array(m[idx], 'float32') if ms and idx < m.shape[0] else np.full((121, 121), np.nan, 'float32') for m in ms or []]
    b = np.stack(blocks)
    return (b, np.isfinite(b).all(axis=0).astype('float32'))
log(f'land years loaded={LAND_YEARS}')
screening = None
gate_info = None
if A.mode in ('gate', 'control_test'):
    slots_test = cc.load_slots(A.slots_file)
    assert len(slots_test) == 519, len(slots_test)
    if A.mode == 'gate':
        rng = np.random.default_rng(A.gate_seed)
        sel_idx = np.sort(rng.choice(len(slots_test), size=A.gate_n, replace=False))
        slots = [int(slots_test[i]) for i in sel_idx]
        gate_info = {'seed': A.gate_seed, 'n': A.gate_n, 'sampled_indices_into_test': sel_idx.tolist(), 'slots': slots, 'dates': [slot_dt(k).strftime('%Y-%m-%d %H:%M') for k in slots]}
        log(f'gate slots sampled n={len(slots)} seed={A.gate_seed}')
    else:
        slots = [int(k) for k in slots_test]
    for k in slots:
        for x in range(k - 3, k + 13):
            assert valid_kl(x), f'slot {k} invalid history/lead at {x}'
else:
    import re
    pat = re.compile('background_roll_(\\d{8})_(\\d{2})\\.npy$')
    inv = []
    for f in os.listdir(A.background_dir):
        m = pat.match(f)
        if not m:
            continue
        d, h = (m.group(1), int(m.group(2)))
        if d[:4] not in A.years:
            continue
        if d not in DAY_IDX or h not in HOUR_IDX:
            continue
        inv.append((DAY_IDX[d] * 4 + HOUR_IDX[h], d, h))
    inv.sort()
    screened = []
    exclusions = []
    for k, d, h in inv:
        hist_ok = all((valid_kl(k + x) for x in (-3, -2, -1, 0)))
        lead_ok = all((valid_kl(k + 1 + l) for l in range(RK)))
        reason = []
        if not hist_ok:
            reason.append('history_truth_invalid')
        if not lead_ok:
            reason.append('leads_truth_invalid')
        background_file_path = background_path(k)
        background_finite = False
        if not os.path.exists(background_file_path):
            reason.append('missing_bg_file')
        else:
            try:
                a = np.load(background_file_path, mmap_mode='r')
                background_finite = bool(a.shape == (RK, 6, H, W) and np.isfinite(np.asarray(a[::2])).all())
                if not background_finite:
                    background_finite = bool(np.isfinite(np.asarray(a)).all())
            except Exception:
                background_finite = False
            if not background_finite:
                reason.append('background_nonfinite')
        profiles_file_path = profiles_path(k)
        profiles_finite = False
        profiles_exists = os.path.exists(profiles_file_path)
        if not profiles_exists:
            reason.append('missing_profiles_file')
        else:
            try:
                ta = np.load(profiles_file_path)
                profiles_finite = bool(ta.shape in ((2, 13, H, W), (26, H, W)) and np.isfinite(ta).all())
            except Exception:
                profiles_finite = False
            if not profiles_finite:
                reason.append('profiles_nonfinite')
        rec = {'slot': int(k), 'day': d, 'hour': int(h), 'init_dt': slot_dt(k).strftime('%Y-%m-%d %H:%M'), 'year': d[:4], 'history_valid': bool(hist_ok), 'leads_valid': bool(lead_ok), 'background_finite': bool(background_finite), 'profiles_exists': bool(profiles_exists), 'profiles_finite': bool(profiles_finite)}
        if reason:
            exclusions.append({'slot': int(k), 'day': d, 'hour': int(h), 'reasons': reason})
            rec['excluded'] = True
            screened.append(rec)
        else:
            rec['excluded'] = False
            screened.append(rec)
    slots = [r['slot'] for r in screened if not r['excluded']]
    inv_counts = {}
    for _, d, h in inv:
        inv_counts[d[:4]] = inv_counts.get(d[:4], 0) + 1
    fin_counts = {}
    for r in screened:
        if not r['excluded']:
            fin_counts[r['year']] = fin_counts.get(r['year'], 0) + 1
    hour_counts = {}
    for r in screened:
        if not r['excluded']:
            hour_counts.setdefault(r['year'], {'0': 0, '6': 0, '12': 0, '18': 0})
            hour_counts[r['year']][str(r['hour'])] = hour_counts[r['year']].get(str(r['hour']), 0) + 1
    ex_by_reason = {}
    for e in exclusions:
        for rs in e['reasons']:
            ex_by_reason[rs] = ex_by_reason.get(rs, 0) + 1
    screening = {'inventory_counts_by_year': inv_counts, 'inventory_total': len(inv), 'excluded_total': len(exclusions), 'excluded_by_reason': ex_by_reason, 'exclusions': exclusions, 'final_counts_by_year': fin_counts, 'final_total': len(slots), 'hour_counts_by_year': hour_counts, 'validity_rule': 'same rule as 519 test set: history k-3..k truth valid (mask=1, finite); leads k+1..k+12 truth valid; input bg/profiles finite; pangu bg file exists'}
    with open(os.path.join(A.out_dir, 'later_years_samples.json'), 'w', encoding='utf-8') as f:
        json.dump({'task': 'later_years_samples', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'years': A.years, 'screening': screening, 'samples': screened}, f, indent=1, ensure_ascii=False)
    log(f'sample screening: inventory={len(inv)} final={len(slots)} by_year={fin_counts} excluded={len(exclusions)} reasons={ex_by_reason}')
n_test = len(slots)
assert n_test > 0
log(f'evaluating n_slots={n_test} mode={A.mode} stage1_mode={A.stage1_mode}')
STATION_Y = np.full((n_test, RK, 15), np.nan, dtype=np.float64)
for _i, _k in enumerate(slots):
    for _l in range(RK):
        _date = slot_dt(int(_k) + 1 + _l).date().isoformat()
        for _si, _sid in enumerate(SID_LIST):
            _y = GHCN_TGT.get((_sid, _date))
            if _y is not None:
                STATION_Y[_i, _l, _si] = _y
if A.mode == 'control_test':
    assert np.isfinite(STATION_Y).all() and STATION_Y.size == 93420, (int(np.isfinite(STATION_Y).sum()), STATION_Y.size)
STATION_PRED = {m: np.empty((n_test, RK, 15), dtype=np.float64) for m in STATION_MODELS}
log(f'station targets built: pairs_valid={int(np.isfinite(STATION_Y).sum())}/{STATION_Y.size}')
E = {m: np.zeros((n_test, RK), dtype=np.float64) for m in MODELS}
ones13 = np.ones((1, H, W), dtype=np.float64)
gate_d1_diffs = []
gate_background_diffs = []
t_loop = time.time()
with torch.inference_mode():
    for i, k in enumerate(slots):
        k = int(k)
        d, p = divmod(k, 4)
        ds = days[d]
        hh = f'{int(hours[p]):02d}'
        tr_raw = np.stack([truth_raw_at(k + 1 + l, np.float32) for l in range(RK)], axis=0)
        tn32 = ((tr_raw - mu32b) / sd32b).astype(np.float32)
        truth64 = tn32.astype(np.float64)
        if A.mode == 'gate':
            d1_pool, background_forecast_pool = pool_stage1(k)
            d1_raw, background_forecast_raw = raw_stage1(k)
            dd = float(np.abs(d1_raw - d1_pool).max())
            db = float(np.abs(background_forecast_raw - background_forecast_pool).max())
            gate_d1_diffs.append({'slot': k, 'max_abs_d1_diff': dd, 'max_abs_bg6_diff': db, 'd1_pool_fp16_max_abs_diff_vs_raw': dd})
            d1, background_forecast = (d1_raw, background_forecast_raw)
        elif A.mode == 'control_test':
            d1, background_forecast = pool_stage1(k)
        else:
            d1, background_forecast = raw_stage1(k)
        stage1_pred = (background_forecast + d1).astype(np.float32)
        preds = {'pangu_backbone': background_forecast.astype(np.float32), 'stage1_only': stage1_pred}
        profiles_raw = np.load(profiles_path(k)).astype(np.float32).reshape(26, H, W)
        b_raw, valid_land = land_at(ds, hh)
        d1_t = torch.from_numpy(d1).to(DEV)
        background_tensor = torch.from_numpy(background_forecast).to(DEV)
        for s in SEEDS:
            st = head_stats[s]
            profiles_normalized = ((profiles_raw - st['profiles_mean']) / st['profiles_std']).astype(np.float32)
            bn = np.nan_to_num((np.nan_to_num(b_raw) - st['land_mean']) / st['land_std'], nan=0.0).astype(np.float32)
            land_in = np.concatenate([bn, valid_land[None]], axis=0).astype(np.float32)
            profiles_tensor = torch.from_numpy(profiles_normalized).to(DEV)[None].expand(RK, 26, H, W)
            land_t = torch.from_numpy(land_in).to(DEV)[None].expand(RK, 9, H, W)
            x = torch.cat([d1_t, background_tensor, profiles_tensor, land_t], dim=1)
            assert tuple(x.shape) == (RK, CIN, H, W), tuple(x.shape)
            out = heads[s](x)
            assert tuple(out.shape) == (RK, 6, H, W) and bool(torch.isfinite(out).all())
            preds[f'cascade_seed{s}'] = (stage1_pred + out.cpu().numpy()).astype(np.float32)
        ens = ((preds['cascade_seed1701'] + preds['cascade_seed2701'] + preds['cascade_seed3701']) / 3.0).astype(np.float32)
        preds['cascade_ens_field'] = ens
        b64 = background_forecast.astype(np.float64)
        b0_64 = b64[0]
        L64 = np.empty((RK, 6, H, W), dtype=np.float64)
        R64 = np.empty((RK, 6, H, W), dtype=np.float64)
        for l in range(RK):
            features_13 = np.concatenate([b64[l], b64[l] - b0_64, ones13], axis=0)
            L64[l] = b64[l] + np.einsum('fhw,hwfc->chw', features_13, Wlin64[l], optimize=True)
            R64[l] = b64[l] + np.einsum('fhw,hwfc->chw', features_13, Wridge64[l], optimize=True)
        preds['linear_anchor'] = L64.astype(np.float32)
        preds['ridge_val'] = R64.astype(np.float32)
        preds['blend_linear_cascade'] = (0.5 * L64 + 0.5 * ens.astype(np.float64)).astype(np.float32)
        for name in MODELS:
            pred64 = preds[name].astype(np.float64)
            dn64 = pred64 - truth64
            E[name][i] = np.mean(dn64 * dn64, axis=(1, 2, 3))
            if name in STATION_PRED:
                _t850 = pred64[:, 0] * float(sd64[0, 0, 0]) + float(mu64[0, 0, 0])
                _v = _t850[:, _st_i0, _st_j0] * (1.0 - _st_di) * (1.0 - _st_dj) + _t850[:, _st_i0 + 1, _st_j0] * _st_di * (1.0 - _st_dj) + _t850[:, _st_i0, _st_j0 + 1] * (1.0 - _st_di) * _st_dj + _t850[:, _st_i0 + 1, _st_j0 + 1] * _st_di * _st_dj
                STATION_PRED[name][i] = _v
        if (i + 1) % 25 == 0 or i + 1 == n_test:
            el = time.time() - t_loop
            log(f'eval {i + 1}/{n_test} ({el:.0f}s, eta {(n_test - i - 1) * el / (i + 1):.0f}s)')
assert np.isfinite(np.stack([E[m] for m in MODELS])).all(), 'non-finite core errors'
log(f'main loop done elapsed={time.time() - t_loop:.0f}s')

def core_summary(e):
    assert e.shape[0] == e.shape[0] and e.shape[1] == RK and np.isfinite(e).all()
    per = np.sqrt(np.mean(e, axis=0))
    pooled_primary = float(np.sqrt(np.mean(per ** 2)))
    pooled_sum_l = float(np.sqrt(np.sum(per ** 2)))
    return {'per_lead_rmse': per, 'pooled_primary': pooled_primary, 'pooled_sum_l': pooled_sum_l, 'per_slot_total_rmse': np.sqrt(np.sum(e, axis=1))}

def summarize_seedmean(base_sum):
    per = np.mean([base_sum[f'cascade_seed{s}']['per_lead_rmse'] for s in SEEDS], axis=0)
    prim = float(np.mean([base_sum[f'cascade_seed{s}']['pooled_primary'] for s in SEEDS]))
    leg = float(np.mean([base_sum[f'cascade_seed{s}']['pooled_sum_l'] for s in SEEDS]))
    return {'per_lead_rmse': per, 'pooled_primary': prim, 'pooled_sum_l': leg, 'per_slot_total_rmse': None, 'kind': 'scalar_seed_mean_not_a_field'}

def make_boot_indices(slot_list, B, seed):
    n = len(slot_list)
    rng_slot = np.random.default_rng(seed)
    idx_slot = rng_slot.integers(0, n, size=(B, n), dtype=np.int32)
    dates = [slot_dt(k).date() for k in slot_list]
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
    rng_blk = np.random.default_rng(seed)
    idx_blk = np.empty((B, n), dtype=np.int32)
    for b in range(B):
        chunks = []
        total = 0
        while total < n:
            w = windows[int(rng_blk.integers(0, len(windows)))]
            chunks.append(w)
            total += len(w)
        idx_blk[b] = np.concatenate(chunks)[:n]
    sizes = np.asarray([len(w) for w in windows])
    block_meta = {'B': B, 'rng_seed': seed, 'n_slots': n, 'method': 'moving block bootstrap over overlapping 7-calendar-day windows [day, day+7) starting on every calendar day inside the span; each of B replicates draws windows with replacement until >=n slots, then trims to n', 'n_windows': len(windows), 'slots_per_window_min': int(sizes.min()), 'slots_per_window_mean': float(sizes.mean()), 'slots_per_window_max': int(sizes.max()), 'date_min': str(dmin), 'date_max': str(dmax)}
    return (idx_slot, idx_blk, block_meta)

def boot_protocol(E_sub, rows, idx_mat):
    B = idx_mat.shape[0]
    pg_lead = E_sub['pangu_backbone'][idx_mat].mean(axis=1)
    pg_prim = np.sqrt(np.mean(pg_lead, axis=1))
    pg_leg = np.sqrt(np.sum(pg_lead, axis=1))
    prim_by = {}
    summary = {}
    for m in MODELS:
        lead = E_sub[m][idx_mat].mean(axis=1)
        prim = np.sqrt(np.mean(lead, axis=1))
        leg = np.sqrt(np.sum(lead, axis=1))
        red = (1.0 - prim / pg_prim) * 100.0
        diff = prim - pg_prim
        prim_by[m] = prim
        point_red = float(rows[m]['pooled_red_pct'])
        summary[m] = {'pooled_rmse_ci95': [float(x) for x in np.percentile(prim, [2.5, 97.5])], 'pooled_red_pct_ci95': [float(x) for x in np.percentile(red, [2.5, 97.5])], 'point_pooled_red_pct': point_red, 'boot_mean_red_pct': float(red.mean()), 'boot_median_red_pct': float(np.median(red)), 'boot_ratio_mean_red_pct': float((1.0 - prim.mean() / pg_prim.mean()) * 100.0), 'boot_ratio_median_red_pct': float((1.0 - np.median(prim) / np.median(pg_prim)) * 100.0), 'paired_rmse_diff_vs_pangu_mean': float(diff.mean()), 'paired_rmse_diff_vs_pangu_ci95': [float(x) for x in np.percentile(diff, [2.5, 97.5])], 'significant_better_than_pangu': bool(np.percentile(diff, 97.5) < 0.0), 'sum_l_pooled_rmse_ci95': [float(x) for x in np.percentile(leg, [2.5, 97.5])]}
    seed_prim = np.stack([prim_by[f'cascade_seed{s}'] for s in SEEDS], axis=1)
    prim_sm = seed_prim.mean(axis=1)
    red_sm = (1.0 - prim_sm / pg_prim) * 100.0
    diff_sm = prim_sm - pg_prim
    prim_by['cascade_seedmean'] = prim_sm
    point_red_sm = float(rows['cascade_seedmean']['pooled_red_pct'])
    summary['cascade_seedmean'] = {'pooled_rmse_ci95': [float(x) for x in np.percentile(prim_sm, [2.5, 97.5])], 'pooled_red_pct_ci95': [float(x) for x in np.percentile(red_sm, [2.5, 97.5])], 'point_pooled_red_pct': point_red_sm, 'boot_mean_red_pct': float(red_sm.mean()), 'boot_median_red_pct': float(np.median(red_sm)), 'boot_ratio_mean_red_pct': float((1.0 - prim_sm.mean() / pg_prim.mean()) * 100.0), 'boot_ratio_median_red_pct': float((1.0 - np.median(prim_sm) / np.median(pg_prim)) * 100.0), 'paired_rmse_diff_vs_pangu_mean': float(diff_sm.mean()), 'paired_rmse_diff_vs_pangu_ci95': [float(x) for x in np.percentile(diff_sm, [2.5, 97.5])], 'significant_better_than_pangu': bool(np.percentile(diff_sm, 97.5) < 0.0), 'sum_l_pooled_rmse_ci95': None}
    paired = {}
    for a, b in (('blend_linear_cascade', 'cascade_ens_field'), ('blend_linear_cascade', 'linear_anchor'), ('cascade_ens_field', 'linear_anchor'), ('ridge_val', 'cascade_ens_field'), ('ridge_val', 'linear_anchor'), ('blend_linear_cascade', 'ridge_val')):
        d_rmse = prim_by[a] - prim_by[b]
        d_red_pp = (prim_by[b] - prim_by[a]) / pg_prim * 100.0
        paired[f'{a}_vs_{b}'] = {'paired_pooled_rmse_diff_mean': float(d_rmse.mean()), 'paired_pooled_rmse_diff_ci95': [float(x) for x in np.percentile(d_rmse, [2.5, 97.5])], 'paired_reduction_diff_pp_mean': float(d_red_pp.mean()), 'paired_reduction_diff_pp_ci95': [float(x) for x in np.percentile(d_red_pp, [2.5, 97.5])], 'a_better_significant': bool(np.percentile(d_rmse, 97.5) < 0.0)}
    return (summary, paired)

def boot_devs(summary):
    devs = {}
    for m, s in summary.items():
        p = s['point_pooled_red_pct']
        devs[m] = {'mean_abs_diff_pp': abs(s['boot_mean_red_pct'] - p), 'median_abs_diff_pp': abs(s['boot_median_red_pct'] - p)}
    return devs

def station_summary(idx):
    idx = np.asarray(idx, dtype=np.int64)
    n = len(idx)
    Yg = STATION_Y[idx]
    valid = np.isfinite(Yg)
    per = {}
    sum_slot = {}
    cnt_slot = {}
    sum_st_slot = {}
    cnt_st_slot = {}
    for m in STATION_MODELS:
        P = STATION_PRED[m][idx]
        err = np.empty_like(P)
        for si, sid in enumerate(SID_LIST):
            b, a = MOS_COEF[sid]
            pt = b * (P[:, :, si] - 273.15) + a
            err[:, :, si] = np.abs(pt - Yg[:, :, si])
        err = np.where(valid, err, 0.0)
        s_ss = err.sum(axis=1)
        c_ss = valid.sum(axis=1).astype(np.float64)
        s_slot = s_ss.sum(axis=1)
        c_slot = c_ss.sum(axis=1)
        sum_slot[m] = s_slot
        cnt_slot[m] = c_slot
        sum_st_slot[m] = s_ss
        cnt_st_slot[m] = c_ss
    p_sum = sum_slot['pangu_backbone'].sum()
    p_cnt = cnt_slot['pangu_backbone'].sum()
    p_mae = float(p_sum / max(p_cnt, 1.0))
    p_st_mae = {}
    for si, sid in enumerate(SID_LIST):
        c = cnt_st_slot['pangu_backbone'][:, si].sum()
        p_st_mae[sid] = float(sum_st_slot['pangu_backbone'][:, si].sum() / c) if c > 0 else None
    out_models = {}
    for m in STATION_MODELS:
        tot_c = cnt_slot[m].sum()
        pooled_mae = float(sum_slot[m].sum() / max(tot_c, 1.0))
        per_st = {}
        skills = []
        for si, sid in enumerate(SID_LIST):
            c = cnt_st_slot[m][:, si].sum()
            mae = float(sum_st_slot[m][:, si].sum() / c) if c > 0 else None
            pm = p_st_mae[sid]
            sk = float(1.0 - mae / pm) if c > 0 and pm is not None and (pm > 0) else None
            per_st[STATIONS[sid][0]] = {'station_id': sid, 'mae': mae, 'skill': sk, 'valid_pairs': int(c)}
            if sk is not None:
                skills.append(sk)
        pooled_skill = float(1.0 - pooled_mae / p_mae) if m != 'pangu_backbone' else 0.0
        out_models[m] = {'pooled_mae': pooled_mae, 'pooled_skill': pooled_skill, 'pooled_skill_pct': pooled_skill * 100.0, 'macro_mean_skill_15st': float(np.mean(skills)) if m != 'pangu_backbone' and skills else 0.0, 'macro_mean_skill_15st_pct': float(np.mean(skills) * 100.0) if m != 'pangu_backbone' and skills else 0.0, 'positive_stations': int(sum((1 for x in skills if x > 0))) if m != 'pangu_backbone' else 0, 'valid_stations': int(len(skills)), 'per_station': per_st, 'valid_pairs': int(tot_c)}
    return ({'models': out_models, 'pangu_pooled_mae': p_mae, 'pairs_valid': int(cnt_slot['pangu_backbone'].sum()), 'pairs_total': int(n * RK * 15), 'per_station': {STATIONS[sid][0]: {'station_id': sid, 'pangu_mae': p_st_mae[sid], 'valid_pairs': int(cnt_st_slot['pangu_backbone'][:, si].sum())} for si, sid in enumerate(SID_LIST)}}, sum_slot, cnt_slot, sum_st_slot, cnt_st_slot)

def station_bootstrap(idx_slot, sum_slot, cnt_slot, sum_st_slot, cnt_st_slot, p_mae_point):
    B = idx_slot.shape[0]
    n = idx_slot.shape[1]
    M = np.zeros((B, n), dtype=np.float64)
    np.add.at(M, (np.repeat(np.arange(B), n), idx_slot.ravel()), 1.0)
    cnt_all = M @ cnt_slot['pangu_backbone']
    mae_p = M @ sum_slot['pangu_backbone'] / np.maximum(cnt_all, 1.0)
    out = {}
    sk_by_model = {}
    cnt_st_p = M @ cnt_st_slot['pangu_backbone']
    mae_st_p = M @ sum_st_slot['pangu_backbone'] / np.maximum(cnt_st_p, 1e-12)
    for m in STATION_MODELS:
        mae_m = M @ sum_slot[m] / np.maximum(cnt_all, 1.0)
        sk = (1.0 - mae_m / np.maximum(mae_p, 1e-12)) * 100.0
        sk_by_model[m] = sk
        if m == 'pangu_backbone':
            ci = [0.0, 0.0]
            macro_ci = [0.0, 0.0]
        else:
            ci = [float(x) for x in np.percentile(sk, [2.5, 97.5])]
            cnt_st_m = M @ cnt_st_slot[m]
            mae_st_m = M @ sum_st_slot[m] / np.maximum(cnt_st_m, 1e-12)
            ok = (cnt_st_p > 0) & (cnt_st_m > 0) & (mae_st_p > 0)
            sk_st = np.where(ok, (1.0 - mae_st_m / np.maximum(mae_st_p, 1e-12)) * 100.0, np.nan)
            with np.errstate(invalid='ignore'):
                macro = np.nanmean(sk_st, axis=1)
            macro_ci = [float(x) for x in np.percentile(macro, [2.5, 97.5])]
        out[m] = {'pooled_skill_pct_ci95': ci, 'macro_skill_pct_ci95': macro_ci, 'boot_mean_pooled_skill_pct': float(np.mean(sk)) if m != 'pangu_backbone' else 0.0}
    return (out, sk_by_model)

def paired_grid_diff(rows, E_sub, idx_mat, a, b):
    pg_lead = E_sub['pangu_backbone'][idx_mat].mean(axis=1)
    pg_prim = np.sqrt(np.mean(pg_lead, axis=1))

    def red(m):
        lead = E_sub[m][idx_mat].mean(axis=1)
        prim = np.sqrt(np.mean(lead, axis=1))
        return (1.0 - prim / pg_prim) * 100.0
    rb = red(a) - red(b)
    point = float(rows[a]['pooled_red_pct'] - rows[b]['pooled_red_pct'])
    return {'point_pp': point, 'ci95': [float(x) for x in np.percentile(rb, [2.5, 97.5])], 'boot_mean_pp': float(rb.mean()), 'boot_median_pp': float(np.median(rb)), 'prob_gt_0': float((rb > 0).mean()), 'a_minus_b': f'{a} - {b}'}

def eval_group(label, idx):
    idx = np.asarray(idx, dtype=np.int64)
    n_g = len(idx)
    slot_list = [slots[i] for i in idx]
    E_sub = {m: E[m][idx] for m in MODELS}
    rows = {m: core_summary(E_sub[m]) for m in MODELS}
    rows['cascade_seedmean'] = summarize_seedmean(rows)
    PG = rows['pangu_backbone']
    for m in rows:
        s = rows[m]
        s['pooled_red_pct'] = (1.0 - s['pooled_primary'] / PG['pooled_primary']) * 100.0
        s['per_lead_red_pct'] = (1.0 - s['per_lead_rmse'] / PG['per_lead_rmse']) * 100.0
    idx_slot, idx_blk, block_meta = make_boot_indices(slot_list, A.bootstrap_B, A.bootstrap_seed)
    boot_slot, paired_slot = boot_protocol(E_sub, rows, idx_slot)
    boot_blk, paired_blk = boot_protocol(E_sub, rows, idx_blk)
    devs_slot = boot_devs(boot_slot)
    devs_blk = boot_devs(boot_blk)
    models_out = {}
    for m in list(MODELS) + ['cascade_seedmean']:
        row = rows[m]
        models_out[m] = {'pooled_rmse': float(row['pooled_primary']), 'pooled_red_pct': float(row['pooled_red_pct']), 'per_lead_rmse': [float(x) for x in row['per_lead_rmse']], 'per_lead_red_pct': [float(x) for x in row['per_lead_red_pct']], 'boot_slot': boot_slot[m], 'boot_block7d': boot_blk[m]}
        if row.get('per_slot_total_rmse') is not None:
            models_out[m]['per_slot_total_rmse'] = [float(x) for x in row['per_slot_total_rmse']]
    st = station_summary(idx)
    st_boot, st_sk = station_bootstrap(idx_slot, st[1], st[2], st[3], st[4], st[0]['pangu_pooled_mae'])
    for m in STATION_MODELS:
        st[0]['models'][m]['pooled_skill_pct_ci95'] = st_boot[m]['pooled_skill_pct_ci95']
        st[0]['models'][m]['macro_skill_pct_ci95'] = st_boot[m]['macro_skill_pct_ci95']
    grid_paired = {}
    for a, b in (('cascade_ens_field', 'ridge_val'), ('cascade_ens_field', 'linear_anchor')):
        grid_paired[f'{a}_minus_{b}'] = paired_grid_diff(rows, E_sub, idx_blk, a, b)
    st_paired = {}
    for a, b in (('cascade_ens_field', 'ridge_val'), ('cascade_ens_field', 'linear_anchor')):
        diff_b = st_sk[a] - st_sk[b]
        point = float(st[0]['models'][a]['pooled_skill_pct'] - st[0]['models'][b]['pooled_skill_pct'])
        st_paired[f'{a}_minus_{b}'] = {'point_pp': point, 'ci95': [float(x) for x in np.percentile(diff_b, [2.5, 97.5])], 'boot_mean_pp': float(diff_b.mean()), 'boot_median_pp': float(np.median(diff_b)), 'prob_gt_0': float((diff_b > 0).mean()), 'a_minus_b': f'{a} - {b}'}
    date_eval_by_st = {sid: set() for sid in SID_LIST}
    for k in slot_list:
        for l in range(RK):
            dstr = slot_dt(int(k) + 1 + l).date().isoformat()
            for sid in SID_LIST:
                if (sid, dstr) in GHCN_TGT:
                    date_eval_by_st[sid].add(dstr)
    valid_days = {'calendar_year': {STATIONS[sid][0]: {y: sum((1 for s2, d in GHCN_TGT if s2 == sid and d.startswith(y))) for y in A.ghcn_years} for sid in SID_LIST}, 'eval_target_dates': {STATIONS[sid][0]: len(date_eval_by_st[sid]) for sid in SID_LIST}, 'eval_valid_pairs': {STATIONS[sid][0]: int(st[0]['per_station'][STATIONS[sid][0]]['valid_pairs']) for sid in SID_LIST}}
    out = {'label': label, 'n_slots': int(n_g), 'slots_first_last': [int(slot_list[0]), int(slot_list[-1])] if n_g else None, 'dates_first_last': [slot_dt(slot_list[0]).strftime('%Y-%m-%d %H:%M'), slot_dt(slot_list[-1]).strftime('%Y-%m-%d %H:%M')] if n_g else None, 'models': models_out, 'station': {'summary': st[0], 'valid_days': valid_days}, 'bootstrap': {'paired_slot': {'B': A.bootstrap_B, 'rng_seed': A.bootstrap_seed, 'method': 'paired bootstrap resampling slots with replacement; identical indices for all models'}, 'moving_block_7d': block_meta, 'paired_comparisons_slot': paired_slot, 'paired_comparisons_block7d': paired_blk, 'bootstrap_point_consistency_slot': devs_slot, 'bootstrap_point_consistency_block7d': devs_blk}, 'paired_diff': {'grid_block7d': grid_paired, 'station_slot': st_paired, 'n_slots': int(n_g)}}
    return out
if A.mode == 'later_years':
    groups_out = {}
    group_index = {}
    all_idx = np.arange(n_test, dtype=np.int64)
    years_present = []
    for y in A.years:
        idxs = np.asarray([i for i, k in enumerate(slots) if days[k // 4][:4] == y], dtype=np.int64)
        if len(idxs) == 0:
            continue
        years_present.append(y)
        group_index[y] = idxs
        log(f'--- group year {y}: n={len(idxs)} ---')
        groups_out[y] = eval_group(y, idxs)
        log(f"group {y} done: ens_red={groups_out[y]['models']['cascade_ens_field']['pooled_red_pct']:+.3f}% station_skill={groups_out[y]['station']['summary']['models']['cascade_ens_field']['pooled_skill_pct']:+.3f}%")
    log(f'--- group combined {years_present[0]}-{years_present[-1]}: n={n_test} ---')
    comb_label = f'{years_present[0]}-{years_present[-1]}'
    groups_out[comb_label] = eval_group(comb_label, all_idx)
    log(f"group combined done: ens_red={groups_out[comb_label]['models']['cascade_ens_field']['pooled_red_pct']:+.3f}% station_skill={groups_out[comb_label]['station']['summary']['models']['cascade_ens_field']['pooled_skill_pct']:+.3f}%")
    crit_i_items = {}
    for y in ('2021', '2022', '2023'):
        if y in groups_out:
            mo = groups_out[y]['models']['cascade_ens_field']
            point = mo['pooled_red_pct']
            ci = mo['boot_block7d']['pooled_red_pct_ci95']
            crit_i_items[y] = {'point_red_pct': point, 'block7d_ci95': ci, 'ge_3.5pp': bool(point >= 3.5), 'ci_low_gt_0': bool(ci[0] > 0.0), 'pass': bool(point >= 3.5 and ci[0] > 0.0)}
        else:
            crit_i_items[y] = {'pass': False, 'missing': True}
    crit_i = bool(all((v.get('pass', False) for v in crit_i_items.values())))
    if '2024' in groups_out:
        mo = groups_out['2024']['models']['cascade_ens_field']
        crit_i_items['2024_report_only'] = {'point_red_pct': mo['pooled_red_pct'], 'block7d_ci95': mo['boot_block7d']['pooled_red_pct_ci95']}
    st_comb = groups_out[comb_label]['station']['summary']['models']

    def _st_ok(m):
        s = st_comb[m]
        ci = s['pooled_skill_pct_ci95']
        return {'point_skill_pct': s['pooled_skill_pct'], 'ci95': ci, 'gt_0': bool(s['pooled_skill_pct'] > 0.0), 'ci_low_gt_0': bool(ci[0] > 0.0), 'pass': bool(s['pooled_skill_pct'] > 0.0 and ci[0] > 0.0)}
    crit_ii_by_model = {m: _st_ok(m) for m in STATION_MODELS if m != 'pangu_backbone'}
    crit_ii_primary = crit_ii_by_model['cascade_ens_field']
    crit_ii = bool(crit_ii_primary['pass'])
    determination = {'pre_registered': 'Criterion supported iff (i) cascade_ens_field grid pooled reduction vs pangu >=3.5pp with 95% CI lower >0 in each of 2021, 2022, 2023 (2024 report only) AND (ii) 2021-2024 combined station MAE skill >0 with 95% CI lower >0. Primary model for (ii): cascade_ens_field (same ensemble model as (i)); other models reported for transparency.', 'criterion_i': {'items': crit_i_items, 'pass': crit_i}, 'criterion_ii': {'primary_model': 'cascade_ens_field', 'primary': crit_ii_primary, 'by_model': crit_ii_by_model, 'pass': crit_ii}, 'supports_criterion': bool(crit_i and crit_ii), 'verdict': 'criterion met (correction remains effective years after training)' if crit_i and crit_ii else 'criterion not met by the pre-registered rule (report actual numbers as-is)'}
    test_reference = None
    if os.path.exists(A.eval_main_json):
        try:
            test_result = json.load(open(A.eval_main_json, 'r', encoding='utf-8'))
            test_reference = {'source': A.eval_main_json, 'models': {m: {'pooled_rmse': test_result['models'][m]['pooled_rmse'], 'pooled_red_pct': test_result['models'][m]['pooled_red_pct'], 'pooled_red_pct_ci95': test_result['models'][m]['boot_block7d']['pooled_red_pct_ci95'], 'pooled_rmse_ci95': test_result['models'][m]['boot_block7d']['pooled_rmse_ci95']} for m in test_result.get('models', {})}, 'headline': test_result.get('headline'), 'station_models': {m: {k: test_result['station_tavg']['models'][m][k] for k in ('pooled_mae', 'pooled_skill_pct', 'macro_mean_skill_15st_pct', 'positive_stations') if k in test_result['station_tavg']['models'][m]} for m in test_result.get('station_tavg', {}).get('models', {})}, 'slots_n': len(test_result.get('slots', [])), 'generated_at': test_result.get('generated_at')}
        except Exception as ex:
            test_reference = {'source': A.eval_main_json, 'error': repr(ex)}
    gate_summary = None
    if os.path.exists(os.path.join(A.out_dir, 'gate_reproduction.json')):
        try:
            gj = json.load(open(os.path.join(A.out_dir, 'gate_reproduction.json'), 'r', encoding='utf-8'))
            gate_summary = {k: gj.get(k) for k in ('gate_pass', 'd1_comparison', 'slots', 'trend_check', 'elapsed_sec')}
            gate_summary['file'] = os.path.join(A.out_dir, 'gate_reproduction.json')
        except Exception:
            pass
    crosschecks = {}
    for p in ('profiles_crosscheck_gdex.json', 'profiles_crosscheck_net.json', 'truth_overlap_check.json'):
        q = os.path.join(A.out_dir, p)
        if os.path.exists(q):
            try:
                crosschecks[p] = json.load(open(q, 'r', encoding='utf-8'))
            except Exception:
                pass
    profiles_generation = {}
    for key, p in (('gdex', A.profiles_gdex_manifest), ('net', A.profiles_net_manifest)):
        if p and os.path.exists(p):
            try:
                mm = json.load(open(p, 'r', encoding='utf-8'))
                profiles_generation[key] = {k: mm.get(k) for k in ('init_days', 'init_pairs', 'written', 'skipped_existing', 'failed', 'needed', 'ok', 'error', 'elapsed_sec', 'crosscheck')}
            except Exception:
                pass
    paired_diff_control = None
    cpath = os.path.join(A.out_dir, 'control_test_check.json')
    if os.path.exists(cpath):
        try:
            cj = json.load(open(cpath, 'r', encoding='utf-8'))
            cg = cj.get('group', {})
            cpd = cg.get('paired_diff')
            paired_diff_control = {'source': cpath, 'paired_diff': cpd, 'grid_point_red_pct': {m: cg['models'][m]['pooled_red_pct'] for m in ('cascade_ens_field', 'ridge_val', 'linear_anchor')}, 'grid_red_pct_ci95': {m: cg['models'][m]['boot_block7d']['pooled_red_pct_ci95'] for m in ('cascade_ens_field', 'ridge_val', 'linear_anchor')}, 'station_point_skill_pct': {m: cg['station']['summary']['models'][m]['pooled_skill_pct'] for m in ('cascade_ens_field', 'ridge_val', 'linear_anchor')}, 'station_skill_pct_ci95': {m: cg['station']['summary']['models'][m]['pooled_skill_pct_ci95'] for m in ('cascade_ens_field', 'ridge_val', 'linear_anchor')}}
            if cpd and 'grid_block7d' in cpd:
                pd = cpd['grid_block7d']['cascade_ens_field_minus_ridge_val']
                paired_diff_control['paper_text_check'] = {'paper_statement': '0.55-1.28 percentage points above Ridge', 'computed_point_pp': pd['point_pp'], 'computed_ci95': pd['ci95'], 'matches_ci_0.55_to_1.28': bool(abs(pd['ci95'][0] - 0.55) < 0.02 and abs(pd['ci95'][1] - 1.28) < 0.02), 'note': 'The 519 control uses the same code and the same paired resampling; the paper range 0.55-1.28 corresponds to the rounded 95% CI bounds.'}
        except Exception as ex:
            paired_diff_control = {'error': repr(ex)}
    paired_diff = {'protocol': {'grid': 'paired 7-day moving-block bootstrap on identical resampled slots; difference = pooled reduction% (a - b) vs pangu_backbone', 'station': 'paired slot bootstrap on identical resampled slots; difference = pooled MAE skill% (a - b) vs pangu_backbone', 'B': A.bootstrap_B, 'rng_seed': A.bootstrap_seed, 'units': 'percentage points (pp)', 'note': 'same resample indices for both models within each replicate; point = difference of point estimates'}, 'later_years': {lbl: groups_out[lbl]['paired_diff'] for lbl in groups_out}, 'control_test': paired_diff_control}
    res = {'task': 'eval_later_years', 'mode': 'later_years', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start_all, 1), 'device': DEV, 'host': os.uname().nodename, 'torch': torch.__version__, 'config': {k: getattr(A, k) for k in ('truth_npy', 'truth_meta', 'norm_file', 'stage1_ckpt', 'background_dir', 'profiles_dir', 'land_dir', 'land_years', 'ghcn_years', 'years', 'ridge_cache_dir', 'lam', 'stage1_mode', 'bootstrap_B', 'bootstrap_seed')}, 'stage1': stage1_info, 'heads': head_info, 'anchor': anchor_info, 'screening': screening, 'results': {'groups': groups_out, 'combined_label': comb_label}, 'determination': determination, 'reference_test': test_reference, 'gate_summary': gate_summary, 'crosschecks': crosschecks, 'profiles_generation': profiles_generation, 'paired_diff': paired_diff, 'metric_definition': {'e_l': 'mean over 6 channels x 121 x 121 of (pred_norm - truth_norm)^2, norm_southwest_china domain', 'per_lead_rmse': 'sqrt(mean over group slots of e_l)', 'pooled_rmse': 'sqrt(mean_l(mean_slots(e_l))) [primary, same as eval_main.py]', 'reduction_pct': '(1 - model/pangu_backbone) * 100 using the same pooled definition', 'grid_ci': '7-day moving-block bootstrap over group slots, B=1000, rng=20261219', 'station_ci': 'paired slot bootstrap (same resample indices for all models), B=1000, rng=20261219', 'station_skill': '1 - MAE_model / MAE_pangu_backbone (pooled over all valid station-day pairs)', 'blend_linear_cascade': 'field-level 0.5*linear_anchor + 0.5*cascade_ens_field in norm_southwest_china space'}}
    atomic_write_text(json.dumps(to_jsonable(res), indent=1, ensure_ascii=False), A.out_json)
    log(f'wrote {A.out_json}')

    def fmt(v, nd=3, sign=False):
        if v is None:
            return 'NA'
        return f'{v:+.{nd}f}' if sign else f'{v:.{nd}f}'
    L = []
    L.append('# Later-years (2021-2024) evaluation tables')
    L.append('')
    L.append(f"- generated_at: {res['generated_at']}; elapsed={res['elapsed_sec']}s; device={DEV}")
    L.append(f'- Truth: `{A.truth_npy}` + `{A.truth_meta}`; norm: `{A.norm_file}` (sha256 {norm_sha[:16]}...)')
    L.append(f"- Stage-1: `{A.stage1_ckpt}` mode={A.stage1_mode} best_val={stage1_info['best_val']} static_hash={static_hash[:16]}...")
    L.append(f'- Heads: ' + ', '.join((f"s{s}(best_val={head_info[str(s)]['best_val']})" for s in SEEDS)))
    L.append(f'- Linear: closed-form solution from `{CACHE}/train_XtX.npy`+`train_Xty.npy` lambda={A.lam:.12g} (W sha {W_lin_sha[:16]}...)')
    L.append(f"- Ridge: `{CACHE}/W_ridge32.npy` (sha {W_ridge_sha[:16]}...; val best_mult={meta_cache['ridge_val']['best_mult']})")
    L.append(f'- Bootstrap: grid 7-day moving block B={A.bootstrap_B} rng={A.bootstrap_seed}; station paired-slot B={A.bootstrap_B} rng={A.bootstrap_seed}')
    L.append('')
    L.append('## 1. Reproduction gate and cross-checks')
    if gate_summary:
        dc = gate_summary.get('d1_comparison', {})
        L.append(f"- Reproduction gate (60 samples): max|d1_raw-d1_pool| = {dc.get('max_abs_d1_diff'):.6g} (<0.01: {gate_summary.get('gate_pass')}); bg max diff={dc.get('max_abs_bg6_diff'):.6g}")
        tc = gate_summary.get('trend_check', {})
        L.append(f'- 60-sample reduction trend: ' + ', '.join((f"{m}={tc.get('gate_red_pct', {}).get(m, float('nan')):+.2f}%" for m in ('linear_anchor', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade'))))
    else:
        L.append('- Reproduction gate: gate_reproduction.json not found (run gate mode)')
    for name in ('profiles_crosscheck_gdex.json', 'profiles_crosscheck_net.json'):
        if name in crosschecks:
            ccx = crosschecks[name]
            if name.startswith('profiles_crosscheck_gdex'):
                L.append(f"- Profile cross-check GDEX 2020: max|DeltaT|={ccx.get('max_abs_T'):.6g} K, max|DeltaQ|={ccx.get('max_abs_Q'):.6g} kg/kg, pass={ccx.get('pass')}")
            else:
                for src, v in ccx.get('sources', {}).items():
                    L.append(f"- Profile cross-check {src} 2020: max|DeltaT|={v['max_abs_T']:.6g} K, max|DeltaQ|={v['max_abs_Q']:.6g}, pass={v['pass']}")
    if 'truth_overlap_check.json' in crosschecks:
        tc = crosschecks['truth_overlap_check.json']
        L.append(f"- Truth overlap check (2016-2020): overlap_days={tc['overlap_days']}, mask_diff_days={tc['mask_diff_days_n']}, value_mismatch_count={tc['value_mismatch_count']} (all on mask=0 days where all_data_five_year is NaN), max|diff| on common finite={tc['max_abs_diff_on_both_finite']:g}")
    L.append('')
    L.append('## 2. Sample screening and distribution by initialization year')
    if screening:
        L.append('| Year | Background inventory | Excluded | Final samples | 00/06/12/18 hours |')
        L.append('|---|---:|---:|---:|---|')
        for y in A.years:
            hc = screening['hour_counts_by_year'].get(y, {})
            L.append(f"| {y} | {screening['inventory_counts_by_year'].get(y, 0)} | {screening['inventory_counts_by_year'].get(y, 0) - screening['final_counts_by_year'].get(y, 0)} | {screening['final_counts_by_year'].get(y, 0)} | {hc.get('0', 0)}/{hc.get('6', 0)}/{hc.get('12', 0)}/{hc.get('18', 0)} |")
        L.append(f"| Total | {screening['inventory_total']} | {screening['excluded_total']} | {screening['final_total']} | |")
        L.append(f"- Exclusion reasons: {screening['excluded_by_reason']}")
    L.append('')
    L.append('## 3. Grid pooled normalized RMSE and reduction vs Pangu')
    periods = [y for y in A.years if y in groups_out] + [comb_label]
    test_reference_models = (test_reference or {}).get('models') or {}
    L.append('### 3a. Pooled RMSE (same protocol as 519)')
    L.append('| Model | 519 test (control) | ' + ' | '.join(periods) + ' |')
    L.append('|---|---:|' + '---:|' * len(periods))
    for m in MODELS + ['cascade_seedmean']:
        ref_rmse = None
        if m in test_reference_models:
            ref_rmse = test_reference_models[m].get('pooled_rmse')
        row = [m, 'NA' if ref_rmse is None else f'{ref_rmse:.6f}']
        for p in periods:
            row.append(f"{groups_out[p]['models'][m]['pooled_rmse']:.6f}")
        L.append('| ' + ' | '.join(row) + ' |')
    L.append('')
    L.append('### 3b. Reduction vs Pangu % (7-day moving-block bootstrap 95% CI)')
    L.append('| Model | 519 test (control) | ' + ' | '.join(periods) + ' |')
    L.append('|---|---:|' + '---:|' * len(periods))
    for m in MODELS + ['cascade_seedmean']:
        ref_cell = 'NA'
        if m in test_reference_models:
            rm = test_reference_models[m]
            ap = rm.get('pooled_red_pct')
            ci = rm.get('pooled_red_pct_ci95')
            if ap is not None:
                ref_cell = f'{ap:+.3f}% {fmt_ci(ci, 2)}'
        row = [m, ref_cell]
        for p in periods:
            mo = groups_out[p]['models'][m]
            row.append(f"{mo['pooled_red_pct']:+.3f}% {fmt_ci(mo['boot_block7d']['pooled_red_pct_ci95'], 2)}")
        L.append('| ' + ' | '.join(row) + ' |')
    L.append('')
    L.append('## 4. 15-station GHCN-Daily TAVG MAE and skill')
    L.append('### 4a. Pooled MAE / skill% (paired-slot bootstrap 95% CI)')
    L.append('| Model | 519 test (control) | ' + ' | '.join(periods) + ' |')
    L.append('|---|---:|' + '---:|' * len(periods))
    ref_st = (test_reference or {}).get('station_models') or {}
    for m in STATION_MODELS:
        cell = 'NA'
        if m in ref_st:
            cell = f"MAE={ref_st[m].get('pooled_mae', float('nan')):.4f} skill={ref_st[m].get('pooled_skill_pct', float('nan')):+.2f}%"
        row = [m, cell]
        for p in periods:
            s = groups_out[p]['station']['summary']['models'][m]
            row.append(f"MAE={s['pooled_mae']:.4f} skill={s['pooled_skill_pct']:+.2f}% {fmt_ci(s['pooled_skill_pct_ci95'], 2)}")
        L.append('| ' + ' | '.join(row) + ' |')
    L.append('')
    L.append(f'### 4b. 2021-2024 pooled per-station MAE skill% (models: pangu/linear/ridge/ens/H) and valid days')
    st_all = groups_out[comb_label]['station']['summary']
    vd = groups_out[comb_label]['station']['valid_days']
    L.append('| Station | Valid pairs | Calendar-year valid days 2021/2022/2023/2024 | Eval target days | pangu MAE | linear skill% | ridge skill% | ens skill% | H skill% |')
    L.append('|---|---:|---|---:|---:|---:|---:|---:|---:|')
    for sid in SID_LIST:
        nm = STATIONS[sid][0]
        cal = vd['calendar_year'][nm]
        L.append(f"| {nm}({sid}) | {vd['eval_valid_pairs'][nm]} | {cal.get('2021', 0)}/{cal.get('2022', 0)}/{cal.get('2023', 0)}/{cal.get('2024', 0)} | {vd['eval_target_dates'][nm]} | {st_all['per_station'][nm]['pangu_mae']:.4f} | " + ' | '.join(('NA' if st_all['models'][m]['per_station'][nm]['skill'] is None else f"{st_all['models'][m]['per_station'][nm]['skill'] * 100:+.2f}" for m in ('linear_anchor', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade'))) + ' |')
    L.append('')
    L.append("### 4c. Per-station yearly valid coverage (X days/Y pairs: unique dates with TAVG among that year's target dates / valid (slot,lead) pairs; calendar-year valid days in 4b)")
    L.append('| Station | ' + ' | '.join((y for y in A.years if y in groups_out)) + ' |')
    L.append('|---|' + '---|' * len([y for y in A.years if y in groups_out]))
    for sid in SID_LIST:
        nm = STATIONS[sid][0]
        cells = []
        for y in A.years:
            if y not in groups_out:
                cells.append('NA')
                continue
            vd_y = groups_out[y]['station']['valid_days']
            cells.append(f"{vd_y['eval_target_dates'].get(nm, 0)}d/{vd_y['eval_valid_pairs'].get(nm, 0)} pairs")
        L.append(f'| {nm}({sid}) | ' + ' | '.join(cells) + ' |')
    L.append('')
    L.append('## 5. Pre-registered determination ((i)(ii))')
    L.append(f"- (i) Grid reduction >=3.5pp with 95% CI lower >0 in each of 2021/2022/2023: **{('PASS' if crit_i else 'FAIL')}**")
    for y, it in crit_i_items.items():
        if 'point_red_pct' in it:
            if 'ge_3.5pp' in it:
                L.append(f"  - {y}: point={it['point_red_pct']:+.3f}pp CI95={fmt_ci(it['block7d_ci95'], 2)} ge3.5={it['ge_3.5pp']} ci_low>0={it['ci_low_gt_0']}")
            else:
                L.append(f"  - {y}: point={it['point_red_pct']:+.3f}pp CI95={fmt_ci(it['block7d_ci95'], 2)} (report only)")
    L.append(f"- (ii) 2021-2024 pooled station skill >0 with 95% CI lower >0 (primary model cascade_ens_field): **{('PASS' if crit_ii else 'FAIL')}**")
    for m, it in crit_ii_by_model.items():
        L.append(f"  - {m}: point={it['point_skill_pct']:+.3f}% CI95={fmt_ci(it['ci95'], 2)} gt0={it['gt_0']} ci_low>0={it['ci_low_gt_0']}")
    L.append(f"- Determination: **{determination['verdict']}**")
    L.append('')
    L.append('## 6. Paired differences (same bootstrap indices; units: percentage points pp)')
    L.append('Protocol: grid = 7-day moving block B=1000 rng=20261219; station = paired-slot B=1000 rng=20261219; both models use the same resampled indices within each replicate; difference = model a - model b.')
    L.append('')
    L.append('### 6a. Grid RMS reduction vs Pangu and paired differences (cascade_ens_field vs ridge_val / linear_anchor)')
    L.append('| Period | Ensemble red.% [95%CI] | Ridge red.% [95%CI] | Linear red.% [95%CI] | Ensemble-ridge [95%CI] | Ensemble-linear [95%CI] | n |')
    L.append('|---|---:|---:|---:|---:|---:|---:|')
    for p in periods:
        me = groups_out[p]['models']['cascade_ens_field']
        mr = groups_out[p]['models']['ridge_val']
        ml = groups_out[p]['models']['linear_anchor']
        pdg = groups_out[p]['paired_diff']['grid_block7d']
        p_r = pdg['cascade_ens_field_minus_ridge_val']
        p_l = pdg['cascade_ens_field_minus_linear_anchor']
        L.append(f"| {p} | {me['pooled_red_pct']:+.3f}% {fmt_ci(me['boot_block7d']['pooled_red_pct_ci95'], 2)} | {mr['pooled_red_pct']:+.3f}% {fmt_ci(mr['boot_block7d']['pooled_red_pct_ci95'], 2)} | {ml['pooled_red_pct']:+.3f}% {fmt_ci(ml['boot_block7d']['pooled_red_pct_ci95'], 2)} | {p_r['point_pp']:+.3f} {fmt_ci(p_r['ci95'], 2)} | {p_l['point_pp']:+.3f} {fmt_ci(p_l['ci95'], 2)} | {groups_out[p]['n_slots']} |")
    L.append('')
    L.append('### 6b. Station MAE skill and paired differences (cascade_ens_field vs ridge_val / linear_anchor)')
    L.append('| Period | Ensemble skill% [95%CI] | Ridge skill% [95%CI] | Linear skill% [95%CI] | Ensemble-ridge [95%CI] | Ensemble-linear [95%CI] | n |')
    L.append('|---|---:|---:|---:|---:|---:|---:|')
    for p in periods:
        sm = groups_out[p]['station']['summary']['models']
        se, sr, sl = (sm['cascade_ens_field'], sm['ridge_val'], sm['linear_anchor'])
        pds = groups_out[p]['paired_diff']['station_slot']
        p_r = pds['cascade_ens_field_minus_ridge_val']
        p_l = pds['cascade_ens_field_minus_linear_anchor']
        L.append(f"| {p} | {se['pooled_skill_pct']:+.3f}% {fmt_ci(se['pooled_skill_pct_ci95'], 2)} | {sr['pooled_skill_pct']:+.3f}% {fmt_ci(sr['pooled_skill_pct_ci95'], 2)} | {sl['pooled_skill_pct']:+.3f}% {fmt_ci(sl['pooled_skill_pct_ci95'], 2)} | {p_r['point_pp']:+.3f} {fmt_ci(p_r['ci95'], 2)} | {p_l['point_pp']:+.3f} {fmt_ci(p_l['ci95'], 2)} | {groups_out[p]['n_slots']} |")
    L.append('')
    if isinstance(paired_diff_control, dict) and paired_diff_control.get('paired_diff'):
        cpd = paired_diff_control['paired_diff']
        c_grid = cpd['grid_block7d']
        c_st = cpd['station_slot']
        L.append('### 6c. 519 test set control (same code, control_test rerun; units pp)')
        L.append('| Period | Ensemble red.% [95%CI] | Ridge red.% [95%CI] | Linear red.% [95%CI] | Ensemble-ridge [95%CI] | Ensemble-linear [95%CI] | n |')
        L.append('|---|---:|---:|---:|---:|---:|---:|')
        gr = paired_diff_control['grid_point_red_pct']
        gc = paired_diff_control['grid_red_pct_ci95']
        pr = c_grid['cascade_ens_field_minus_ridge_val']
        pl = c_grid['cascade_ens_field_minus_linear_anchor']
        L.append(f"| 519 test | {gr['cascade_ens_field']:+.3f}% {fmt_ci(gc['cascade_ens_field'], 2)} | {gr['ridge_val']:+.3f}% {fmt_ci(gc['ridge_val'], 2)} | {gr['linear_anchor']:+.3f}% {fmt_ci(gc['linear_anchor'], 2)} | {pr['point_pp']:+.3f} {fmt_ci(pr['ci95'], 2)} | {pl['point_pp']:+.3f} {fmt_ci(pl['ci95'], 2)} | 519 |")
        L.append('| 519 station | Ensemble skill% [95%CI] | Ridge skill% [95%CI] | Linear skill% [95%CI] | Ensemble-ridge [95%CI] | Ensemble-linear [95%CI] | n |')
        L.append('|---|---:|---:|---:|---:|---:|---:|')
        sr2 = paired_diff_control['station_point_skill_pct']
        sc2 = paired_diff_control['station_skill_pct_ci95']
        psr = c_st['cascade_ens_field_minus_ridge_val']
        psl = c_st['cascade_ens_field_minus_linear_anchor']
        L.append(f"| 519 station | {sr2['cascade_ens_field']:+.3f}% {fmt_ci(sc2['cascade_ens_field'], 2)} | {sr2['ridge_val']:+.3f}% {fmt_ci(sc2['ridge_val'], 2)} | {sr2['linear_anchor']:+.3f}% {fmt_ci(sc2['linear_anchor'], 2)} | {psr['point_pp']:+.3f} {fmt_ci(psr['ci95'], 2)} | {psl['point_pp']:+.3f} {fmt_ci(psl['ci95'], 2)} | 519 |")
        pc = paired_diff_control.get('paper_text_check')
        if pc:
            L.append('')
            L.append(f"- Paper text check ({pc['paper_statement']}): same-code recomputed 519 ensemble-ridge point={pc['computed_point_pp']:+.3f}pp, CI95={fmt_ci(pc['computed_ci95'], 2)}, matches 0.55-1.28 interval={pc['matches_ci_0.55_to_1.28']}")
    L.append('')
    atomic_write_text('\n'.join(L) + '\n', A.out_md)
    log(f'wrote {A.out_md}')
elif A.mode == 'gate':
    idx = np.arange(n_test, dtype=np.int64)
    g = eval_group('gate60', idx)
    dmax = max((x['max_abs_d1_diff'] for x in gate_d1_diffs))
    background_max_diff = max((x['max_abs_bg6_diff'] for x in gate_d1_diffs))
    d1_cmp = {'max_abs_d1_diff': dmax, 'max_abs_bg6_diff': background_max_diff, 'threshold': 0.01, 'pass_threshold': bool(dmax < 0.01), 'mean_abs_d1_diff': float(np.mean([x['max_abs_d1_diff'] for x in gate_d1_diffs])), 'per_slot': gate_d1_diffs, 'note': 'd1 compared in normalized domain; pool d1 is stored float16 so ~1e-4 rounding is expected; bg6 pool also float16'}
    gate_red = {m: g['models'][m]['pooled_red_pct'] for m in ('linear_anchor', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade')}
    trend = {'gate_red_pct': gate_red, 'gate_pooled_rmse': {m: g['models'][m]['pooled_rmse'] for m in MODELS}, 'gate_station_skill_pct': {m: g['station']['summary']['models'][m]['pooled_skill_pct'] for m in STATION_MODELS}}
    test_reference = None
    if os.path.exists(A.eval_main_json):
        try:
            test_result = json.load(open(A.eval_main_json, 'r', encoding='utf-8'))
            test_reference = {'source': A.eval_main_json, 'red_pct': {m: test_result['models'][m]['pooled_red_pct'] for m in ('linear_anchor', 'ridge_val', 'cascade_ens_field', 'blend_linear_cascade')}, 'station_skill_pct': {m: test_result['station_tavg']['models'][m]['pooled_skill_pct'] for m in STATION_MODELS}}
            trend['reference_test_red_pct'] = test_reference['red_pct']
            trend['red_diff_pp_gate_minus_test'] = {m: gate_red[m] - test_reference['red_pct'][m] for m in gate_red}
        except Exception as ex:
            trend['reference_test_error'] = repr(ex)
    checks = {'all_red_positive': bool(all((v > 0 for v in gate_red.values()))), 'blend_linear_cascade_ge_ens': bool(gate_red['blend_linear_cascade'] >= gate_red['cascade_ens_field']), 'ens_ge_linear': bool(gate_red['cascade_ens_field'] >= gate_red['linear_anchor'])}
    if 'red_diff_pp_gate_minus_test' in trend:
        checks['all_within_3pp_of_test'] = bool(all((abs(v) <= 3.0 for v in trend['red_diff_pp_gate_minus_test'].values())))
    trend['checks'] = checks
    trend['consistent_with_test_trend'] = bool(all(checks.values()))
    gate_pass = bool(d1_cmp['pass_threshold'] and trend['consistent_with_test_trend'])
    res = {'task': 'gate_reproduction', 'mode': 'gate', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start_all, 1), 'device': DEV, 'host': os.uname().nodename, 'torch': torch.__version__, 'gate_info': gate_info, 'stage1': stage1_info, 'heads': head_info, 'anchor': anchor_info, 'd1_comparison': d1_cmp, 'trend_check': trend, 'reference_test': test_reference, 'group': g, 'gate_pass': gate_pass}
    atomic_write_text(json.dumps(to_jsonable(res), indent=1, ensure_ascii=False), A.out_json)
    L = []
    L.append('# Reproduction gate (60 samples)')
    L.append('')
    L.append(f"- Sample: seed={A.gate_seed}, n={A.gate_n}, slots={gate_info['slots'][:5]}...")
    L.append(f"- d1 max abs difference (normalized domain): {dmax:.6g} (<0.01: {d1_cmp['pass_threshold']}); bg6 max diff={background_max_diff:.6g}")
    L.append(f'- 60-sample reduction%: ' + ', '.join((f'{m}={gate_red[m]:+.3f}%' for m in gate_red)))
    if 'reference_test_red_pct' in trend:
        L.append('- 519 reference reduction%: ' + ', '.join((f"{m}={trend['reference_test_red_pct'][m]:+.3f}%" for m in gate_red)))
        L.append('- Difference (pp): ' + ', '.join((f'{m}={v:+.3f}' for m, v in trend['red_diff_pp_gate_minus_test'].items())))
    L.append(f"- Trend check: {json.dumps(checks)} => consistent={trend['consistent_with_test_trend']}")
    L.append(f'- **gate_pass = {gate_pass}**')
    L.append('')
    L.append('| model | pooled_rmse | red_pct | block7d CI95 |')
    L.append('|---|---:|---:|---|')
    for m in MODELS + ['cascade_seedmean']:
        mo = g['models'][m]
        L.append(f"| {m} | {mo['pooled_rmse']:.6f} | {mo['pooled_red_pct']:+.3f}% | {fmt_ci(mo['boot_block7d']['pooled_red_pct_ci95'], 2)} |")
    L.append('')
    L.append('| model | station pooled MAE | skill% | CI95 |')
    L.append('|---|---:|---:|---|')
    for m in STATION_MODELS:
        s = g['station']['summary']['models'][m]
        L.append(f"| {m} | {s['pooled_mae']:.4f} | {s['pooled_skill_pct']:+.3f}% | {fmt_ci(s['pooled_skill_pct_ci95'], 2)} |")
    atomic_write_text('\n'.join(L) + '\n', A.out_md)
    log(f'GATE PASS={gate_pass} d1_max={dmax:.6g} red={gate_red} wrote {A.out_json}')
    log(f'wrote {A.out_md}')
else:
    idx = np.arange(n_test, dtype=np.int64)
    g = eval_group('test', idx)
    test_reference = None
    if os.path.exists(A.eval_main_json):
        test_result = json.load(open(A.eval_main_json, 'r', encoding='utf-8'))
        diffs = {}
        for m in MODELS + ['cascade_seedmean']:
            a = g['models'][m]['pooled_red_pct']
            b = test_result['models'][m]['pooled_red_pct']
            diffs[m] = {'this': a, 'ref': b, 'diff_pp': a - b, 'rmse_this': g['models'][m]['pooled_rmse'], 'rmse_ref': test_result['models'][m]['pooled_rmse']}
        st_diffs = {}
        for m in STATION_MODELS:
            st_diffs[m] = {'this_pooled_mae': g['station']['summary']['models'][m]['pooled_mae'], 'ref_pooled_mae': test_result['station_tavg']['models'][m]['pooled_mae'], 'this_skill_pct': g['station']['summary']['models'][m]['pooled_skill_pct'], 'ref_skill_pct': test_result['station_tavg']['models'][m]['pooled_skill_pct']}
        test_reference = {'source': A.eval_main_json, 'grid_diffs': diffs, 'station_diffs': st_diffs}
    res = {'task': 'control_test', 'mode': 'control_test', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - t_start_all, 1), 'device': DEV, 'host': os.uname().nodename, 'torch': torch.__version__, 'stage1': stage1_info, 'heads': head_info, 'anchor': anchor_info, 'group': g, 'compare_to_eval_main': test_reference, 'paired_diff': g.get('paired_diff')}
    atomic_write_text(json.dumps(to_jsonable(res), indent=1, ensure_ascii=False), A.out_json)
    L = ['# control_test reproduction check', '']
    if test_reference:
        L.append('| model | red_this | red_ref | diff_pp | rmse_this | rmse_ref |')
        L.append('|---|---:|---:|---:|---:|---:|')
        for m, d in test_reference['grid_diffs'].items():
            L.append(f"| {m} | {d['this']:+.4f} | {d['ref']:+.4f} | {d['diff_pp']:+.5f} | {d['rmse_this']:.6f} | {d['rmse_ref']:.6f} |")
        L.append('')
        L.append('| model | station_mae_this | station_mae_ref | skill_this% | skill_ref% |')
        L.append('|---|---:|---:|---:|---:|')
        for m, d in test_reference['station_diffs'].items():
            L.append(f"| {m} | {d['this_pooled_mae']:.6f} | {d['ref_pooled_mae']:.6f} | {d['this_skill_pct']:+.4f} | {d['ref_skill_pct']:+.4f} |")
    L.append('')
    pd = g.get('paired_diff', {})
    if pd:
        L.append('| paired diff (pp) | point | CI95 |')
        L.append('|---|---:|---|')
        for proto in ('grid_block7d', 'station_slot'):
            for k, v in pd.get(proto, {}).items():
                L.append(f"| {proto}: {k} | {v['point_pp']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] |")
    atomic_write_text('\n'.join(L) + '\n', A.out_md)
    log(f'CONTROL519 done wrote {A.out_json}')
