"""Shared input builders and constants for the 47-channel single-stage model.
Inputs: split files, archives, and slot lists.
Outputs: static features, background inputs, and model helpers."""
import datetime as dt
import os
import time
import numpy as np
import torch
import common as cc
from barrier_backbone import BarrierBackbone
from terrain_backbone import WindowAttentionBlock
RK_TRAIN = 8
RK_FULL = 12
H = 121
W = 121
N_PIXELS = H * W
GLOBAL_CHANNELS = 47
WIDTH = 128
HEADS = 8
LVARS = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
JOINT_POOL_ROOT = f'{cc.DATA_ROOT}/joint_pools'
JOINT_POOL_ROOT = '/data/deltacast/joint_pools'
PARAM_MIN = 3450000
PARAM_MAX = 3800000

def load_land_mm():
    return {y: [np.load(f'{cc.LAND}/{v}_{y}.npy', mmap_mode='r') for v in LVARS] for y in range(2016, 2021)}

def land_day_index(ds):
    y = int(ds[:4])
    doy = (dt.date(y, int(ds[4:6]), int(ds[6:8])) - dt.date(y, 1, 1)).days
    return (y, doy)

def land_raw(land_mm, ds, hh):
    y, doy = land_day_index(ds)
    idx = doy * 4 + int(hh) // 6
    ms = land_mm.get(y)
    if ms is None:
        return (np.full((8, 121, 121), np.nan, 'float32'), np.zeros((121, 121), 'float32'))
    blocks = [np.array(m[idx], 'float32') if idx < m.shape[0] else np.full((121, 121), np.nan, 'float32') for m in ms]
    b = np.stack(blocks)
    return (b, np.isfinite(b).all(axis=0).astype('float32'))

def compute_train_stats(train_all, meta, land_mm, log=print, verbose=True):
    assert len(train_all) == 1024, f'stats must be computed on the 1024 train slots, got {len(train_all)}'
    days = meta['days']
    N_days = len(days)
    t0 = time.time()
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
        a_l, _ = land_raw(land_mm, days[d], hh)
        fin = np.isfinite(a_l)
        a0 = np.where(fin, a_l, 0.0).astype(np.float64)
        lm_s += a0.sum(axis=(1, 2))
        lm_q += np.square(a0).sum(axis=(1, 2))
        lm_n += fin.sum(axis=(1, 2))
        if verbose and ((si + 1) % 256 == 0 or si + 1 == len(train_all)):
            log(f'fs stats pass {si + 1}/{len(train_all)} ({time.time() - t0:.0f}s)')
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
    out = {'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': land_mean, 'land_std': land_std}
    if verbose:
        log(f'fs train-only stats ({len(train_all)} slots, {time.time() - t0:.0f}s): land_mean[0]={land_mean[0]:.4f} land_std[0]={land_std[0]:.4f} profiles_mean[0]={profiles_mean[0]:.6g} profiles_std[0]={profiles_std[0]:.6g}')
    return out

def static_features_for_slot(k, meta, stats, land_mm):
    days, hours = (meta['days'], meta['hours'])
    d, p = divmod(int(k), 4)
    ds = days[d]
    hh = f'{int(hours[p]):02d}'
    profiles_mean3 = stats['profiles_mean'].reshape(26, 1, 1)
    profiles_std3 = stats['profiles_std'].reshape(26, 1, 1)
    land_mean3 = stats['land_mean'].reshape(8, 1, 1)
    land_std3 = stats['land_std'].reshape(8, 1, 1)
    profiles_raw = np.load(cc.profiles_path(k, meta)).astype(np.float32).reshape(26, H, W)
    profiles_normalized = ((profiles_raw - profiles_mean3) / profiles_std3).astype(np.float32)
    b_raw, valid_land = land_raw(land_mm, ds, hh)
    bn = np.nan_to_num((np.nan_to_num(b_raw) - land_mean3) / land_std3, nan=0.0).astype(np.float32)
    return np.concatenate([profiles_normalized, bn, valid_land[None]], axis=0).astype(np.float32)

def build_model(LUT, mu, sd, device):
    m = BarrierBackbone(LUT, 'S', history_steps=4, state_channels=6, global_channels=GLOBAL_CHANNELS, static_channels=3, terrain_feature_channels=6, width=WIDTH, heads=HEADS, use_sfilm=True, use_terrain_features=False, use_enc1_attn=False, window_bottleneck=True, up_bilinear=True, binned_bins=0, use_lead_film=True)
    assert m.window_bottleneck is True, 'window_bottleneck must be True'
    assert isinstance(m.enc2[-1], WindowAttentionBlock), 'enc2 attention is not WindowAttentionBlock'
    n_params = int(sum((p.numel() for p in m.parameters())))
    print(f'[single_stage_47ch_common] params={n_params} ({n_params / 1000000.0:.3f}M) global_channels={GLOBAL_CHANNELS} width={WIDTH} heads={HEADS}; assert {PARAM_MIN} <= {n_params} <= {PARAM_MAX}', flush=True)
    assert PARAM_MIN <= n_params <= PARAM_MAX, f'single-stage 47-ch param count outside [3.45M, 3.80M]: {n_params}'
    m._mu, m._sd = (mu, sd)
    return (m, n_params)

def X(k, CH, mu, sd, device):
    k = int(k)
    d, p = divmod(k, 4)
    raw = torch.from_numpy(np.ascontiguousarray(CH[d, :, p])).to(device).float()
    return (raw - mu) / sd

def load_history(k, CH, mu, sd, device):
    return torch.stack([X(k + d, CH, mu, sd, device) for d in (-3, -2, -1, 0)])[None]

def load_background_forecast(k, meta, mu, sd, device):
    p = cc.background_path(k, meta)
    assert os.path.exists(p), f'missing bg file {p}'
    raw = torch.from_numpy(np.load(p)).to(device).float()
    assert tuple(raw.shape) == (RK_FULL, 6, H, W), tuple(raw.shape)
    return (raw - mu[None]) / sd[None]

def make_background_with_drift(background_forecast):
    return torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)

def directional_barrier_from_wind(u_n, v_n, q_n, mu, sd, LUT):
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

def directional_barriers_from_background_forecast(background_forecast, mu, sd, LUT):
    pairs = [directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3], mu, sd, LUT) for l in range(RK_FULL)]
    directional_barriers = [p[0] for p in pairs]
    directional_barriers_moisture = [p[1] for p in pairs]
    return (directional_barriers, directional_barriers_moisture)

def single_stage_input_for_lead(background_with_drift_lead, static_features_tensor):
    assert tuple(background_with_drift_lead.shape) == (12, H, W), tuple(background_with_drift_lead.shape)
    assert tuple(static_features_tensor.shape) == (35, H, W), tuple(static_features_tensor.shape)
    return torch.cat([background_with_drift_lead, static_features_tensor], dim=0)

def single_stage_inputs_all(background_forecast, static_features_tensor):
    assert tuple(background_forecast.shape) == (RK_FULL, 6, H, W), tuple(background_forecast.shape)
    assert tuple(static_features_tensor.shape) == (35, H, W), tuple(static_features_tensor.shape)
    background_with_drift = make_background_with_drift(background_forecast)
    rows = [single_stage_input_for_lead(background_with_drift[min(l, 11)], static_features_tensor) for l in range(RK_FULL)]
    return torch.stack(rows, dim=0)
