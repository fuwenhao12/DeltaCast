"""Shared model builders and constants for the two-stage joint training pipeline.
Inputs: model configuration and checkpoints.
Outputs: Stage-1 and head model builders."""
import datetime as dt
import os
import sys
import numpy as np
import torch
import torch.nn as nn
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import common as cc
from barrier_backbone import BarrierBackbone
from terrain_backbone import WindowAttentionBlock
RK_TRAIN = 8
RK_FULL = 12
WIDTH = 128
CIN = 47
H = 121
W = 121
LVARS = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
EXPECTED_STAGE1_PARAMS = 3511664
EXPECTED_HEAD_PARAMS = 255494
EXPECTED_TOTAL_PARAMS = 3767158

class Head(nn.Module):

    def __init__(self, cin=CIN):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)

def build_stage1_model(LUT, mu, sd):
    m = BarrierBackbone(LUT, 'S', history_steps=4, state_channels=6, global_channels=12, static_channels=3, terrain_feature_channels=6, width=WIDTH, heads=8, use_sfilm=True, use_terrain_features=False, use_enc1_attn=False, window_bottleneck=True, up_bilinear=True, binned_bins=0, use_lead_film=True)
    assert m.window_bottleneck is True, 'window_bottleneck must be True'
    assert isinstance(m.enc2[-1], WindowAttentionBlock), 'enc2 attention is not WindowAttentionBlock'
    m._mu, m._sd = (mu, sd)
    return m

def build_head_model():
    return Head(CIN)

def param_counts(stage1, head):
    stage1_value = sum((p.numel() for p in stage1.parameters()))
    hd = sum((p.numel() for p in head.parameters()))
    return (stage1_value, hd, stage1_value + hd)

def assert_param_counts(stage1, head):
    stage1_value, hd, tot = param_counts(stage1, head)
    assert stage1_value == EXPECTED_STAGE1_PARAMS, f'stage1 params {stage1_value} != {EXPECTED_STAGE1_PARAMS}'
    assert hd == EXPECTED_HEAD_PARAMS, f'head params {hd} != {EXPECTED_HEAD_PARAMS}'
    assert tot == EXPECTED_TOTAL_PARAMS, f'total params {tot} != {EXPECTED_TOTAL_PARAMS}'
    return (stage1_value, hd, tot)

def build_joint_models(seed, LUT, mu, sd, dev):
    torch.manual_seed(int(seed))
    stage1 = build_stage1_model(LUT, mu, sd).to(dev)
    head = build_head_model().to(dev)
    assert_param_counts(stage1, head)
    return (stage1, head)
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

def compute_head_stats(train_all, meta):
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
    N = len(meta['days'])
    lm_s = np.zeros(8, dtype=np.float64)
    lm_q = np.zeros(8, dtype=np.float64)
    lm_n = np.zeros(8, dtype=np.float64)
    for k in train_all:
        d = min(int(k) // 4, N - 1)
        hh = ('00', '06', '12', '18')[int(k) % 4]
        a, _ = land_raw(meta['days'][d], hh)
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
    return {'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': land_mean, 'land_std': land_std}

def static_features_np(k, meta, head_stats):
    days, hours = (meta['days'], meta['hours'])
    d, p = divmod(int(k), 4)
    ds = days[d]
    hh = f'{int(hours[p]):02d}'
    profiles_mean3 = head_stats['profiles_mean'].reshape(26, 1, 1)
    profiles_std3 = head_stats['profiles_std'].reshape(26, 1, 1)
    land_mean3 = head_stats['land_mean'].reshape(8, 1, 1)
    land_std3 = head_stats['land_std'].reshape(8, 1, 1)
    profiles_raw = np.load(cc.profiles_path(k, meta)).astype(np.float32).reshape(26, 121, 121)
    profiles_norm = ((profiles_raw - profiles_mean3) / profiles_std3).astype(np.float32)
    b_raw, valid_land = land_raw(ds, hh)
    bn = np.nan_to_num((np.nan_to_num(b_raw) - land_mean3) / land_std3, nan=0.0).astype(np.float32)
    land_in = np.concatenate([bn, valid_land[None]], axis=0).astype(np.float32)
    base = np.concatenate([profiles_norm, land_in], axis=0).astype(np.float32)
    assert base.shape == (35, 121, 121), base.shape
    return base

def joint_lead_step(stage1, head, w, background_forecast, background_with_drift, directional_barriers, directional_barriers_moisture, static, base35, lead):
    li = min(int(lead), 11)
    background_at_lead = background_forecast[li]
    pl = stage1(w, background_with_drift[li][None], static, lead=int(lead), directional_barrier=directional_barriers[li][None], directional_barrier_moisture=directional_barriers_moisture[li][None])
    inc = pl['increment'].float()
    if inc.dim() == 3:
        inc = inc[None]
    stage1_value = background_at_lead[None] + inc
    x = torch.cat([inc, background_at_lead[None], base35[None]], dim=1)
    assert tuple(x.shape) == (1, CIN, H, W), tuple(x.shape)
    h = head(x)
    final = stage1_value + h
    return {'pl': pl, 'inc': inc, 'stage1': stage1_value, 'h': h, 'final': final, 'background_at_lead': background_at_lead, 'x': x}

def rollout_joint(stage1, head, w0, background_forecast, background_with_drift, directional_barriers, directional_barriers_moisture, static, base35, lead_flags, n_leads=RK_FULL):
    assert len(lead_flags) >= n_leads, (len(lead_flags), n_leads)
    wf = w0
    nfs, finals, d1s, incs, hs = ([], [], [], [], [])
    for l in range(n_leads):
        li = min(int(l), 11)
        background_at_lead = background_forecast[li]
        if bool(lead_flags[l]):
            st = joint_lead_step(stage1, head, wf, background_forecast, background_with_drift, directional_barriers, directional_barriers_moisture, static, base35, l)
            nf = st['stage1'][0]
            final = st['final'][0]
            d1 = final - background_at_lead
            inc = st['inc'][0]
            hh = st['h'][0]
        else:
            nf = background_at_lead
            final = background_at_lead
            d1 = torch.zeros_like(background_at_lead)
            inc = torch.zeros_like(background_at_lead)
            hh = torch.zeros_like(background_at_lead)
        nfs.append(nf)
        finals.append(final)
        d1s.append(d1)
        incs.append(inc)
        hs.append(hh)
        wf = torch.cat([wf[:, 1:], nf[None, None]], dim=1)
    return {'nfs': torch.stack(nfs), 'finals': torch.stack(finals), 'd1s': torch.stack(d1s), 'incs': torch.stack(incs), 'hs': torch.stack(hs)}

def rollout_stage1_only(stage1, w0, background_forecast, background_with_drift, directional_barriers, directional_barriers_moisture, static, lead_flags, n_leads=RK_FULL):
    assert len(lead_flags) >= n_leads, (len(lead_flags), n_leads)
    wf = w0
    nfs = []
    for l in range(n_leads):
        li = min(int(l), 11)
        background_at_lead = background_forecast[li]
        if bool(lead_flags[l]):
            pl = stage1(wf, background_with_drift[li][None], static, lead=int(l), directional_barrier=directional_barriers[li][None], directional_barrier_moisture=directional_barriers_moisture[li][None])
            inc = pl['increment'].float()
            if inc.dim() == 4:
                inc = inc[0]
            nf = background_at_lead + inc
        else:
            nf = background_at_lead
        nfs.append(nf)
        wf = torch.cat([wf[:, 1:], nf[None, None]], dim=1)
    nfs = torch.stack(nfs)
    return {'nfs': nfs, 'd1s': nfs - background_forecast}
