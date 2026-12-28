"""Shared evaluation utilities for loading slots, data, models, and metrics.
Inputs: path constants, checkpoints, and Stage-1 pools.
Outputs: model wrappers and metric helpers imported by other evaluation scripts."""
import datetime as _dt
import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train'))
from barrier_backbone import BarrierBackbone
DEV = 'cuda'
FINAL = '/data/deltacast/era5_archive'
TAG = '_five_year'
BACKGROUND_DIR = '/data/deltacast/pangu_background'
PROFILES_DIR = '/data/deltacast/profiles'
LAND = '/data/deltacast/land_surface'
SCRIPT_ROOT = '/root/deltacast'
OUTD = '/data/deltacast'
RK = 12
CH = ['t850', 'u850', 'v850', 'q850', 'z500', 'z1000']
SEEDS = [1701, 2701, 3701]
STAGE1_MODEL_CKPT = '/root/deltacast/checkpoints/stage1_barrier_seed1701/checkpoint.pt'
CKPT = {s: f'/root/deltacast/checkpoints/deltacast_main_seed{s}/checkpoint.pt' for s in SEEDS}
LVARS = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
os.makedirs(OUTD, exist_ok=True)
meta = json.load(open(f'{FINAL}/meta{TAG}.json'))
norm = json.load(open(f'{FINAL}/norm{TAG}.json'))
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
CHarr = np.load(f'{FINAL}/all_data{TAG}.npy', mmap_mode='r')
mu = torch.tensor(norm['mu'], dtype=torch.float32).view(6, 1, 1).to(DEV)
sd = torch.tensor(norm['sd'], dtype=torch.float32).view(6, 1, 1).to(DEV)
n_tr = int(N * 0.7)
zs = np.zeros((121, 121), 'float64')
zc = 0
for d in range(n_tr):
    if mask[d] == '1':
        zs += np.asarray(CHarr[d, 5, 0], 'float64')
        zc += 1
zc_ = (zs / max(zc, 1)).astype('float32')
dem = ((zc_ - zc_.mean()) / (zc_.std() + 1e-06)).astype('float32')
gy, gx = np.gradient(dem)
STATIC = torch.from_numpy(np.stack([dem, gx * 10, gy * 10]).astype('float32')[None]).to(DEV)
LUT = torch.from_numpy(np.load('/data/deltacast/terrain/directional_barrier.npy')).to(DEV)

def load_slots(name):
    return [int(x) for x in json.load(open(f'{SCRIPT_ROOT}/{name}'))]

def valid_kl(kl):
    d, p = divmod(kl, 4)
    if not 0 <= kl < T:
        return False
    d = min(d, N - 1)
    return mask[d] == '1' and bool(np.isfinite(CHarr[d, :, p]).all())

def normalized_frame(k):
    d, p = divmod(k, 4)
    return (torch.from_numpy(np.ascontiguousarray(CHarr[d, :, p])).to(DEV).float() - mu) / sd

def truth_raw(k):
    d, p = divmod(k, 4)
    return torch.from_numpy(np.ascontiguousarray(CHarr[min(d, N - 1), :, p])).to(DEV).float()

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
    directional_barrier = (bar * float(np.tanh(s_m / 15.0)))[None]
    return (directional_barrier, directional_barrier * q_n[None])

class Head(nn.Module):

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))

    def forward(self, x):
        return self.net(x)
LAND_MM = {y: [np.load(f'{LAND}/{v}_{y}.npy', mmap_mode='r') for v in LVARS] for y in range(2016, 2021)}

def land_at(ds, hh):
    y = int(ds[:4])
    doy = (_dt.date(y, int(ds[4:6]), int(ds[6:8])) - _dt.date(y, 1, 1)).days
    idx = doy * 4 + int(hh) // 6
    ms = LAND_MM.get(y)
    blocks = [np.array(m[idx], 'float32') if ms and idx < m.shape[0] else np.full((121, 121), np.nan, 'float32') for m in ms or []]
    b = np.stack(blocks)
    valid = np.isfinite(b).all(axis=0).astype('float32')
    return (b, valid)

class EvalPipeline:

    def __init__(self):
        self.stage1_model = self.load_stage1_model()
        self.heads = {}
        self.ckmeta = {}
        for s in SEEDS:
            ck = torch.load(CKPT[s], map_location=DEV, weights_only=False)
            h = Head(ck['head']['net.0.weight'].shape[1]).to(DEV)
            h.load_state_dict(ck['head'])
            h.eval()
            self.heads[s] = h
            lm = torch.from_numpy(ck['land_mean']).view(8, 1, 1).numpy()
            ls = torch.from_numpy(ck['land_std']).view(8, 1, 1).numpy()
            self.ckmeta[s] = {'profiles_mean': torch.from_numpy(ck['profiles_mean']).view(26, 1, 1).to(DEV), 'profiles_std': torch.from_numpy(ck['profiles_std']).view(26, 1, 1).to(DEV), 'land_mean': torch.from_numpy(ck['land_mean']).view(8, 1, 1).to(DEV), 'land_std': torch.from_numpy(ck['land_std']).view(8, 1, 1).to(DEV), 'lm': lm, 'ls': ls}

    @staticmethod
    def load_stage1_model():
        m = BarrierBackbone(LUT, 'S', history_steps=4, state_channels=6, global_channels=12, static_channels=3, terrain_feature_channels=6, width=128, heads=8, use_sfilm=True, use_terrain_features=False, use_enc1_attn=False, window_bottleneck=True, up_bilinear=True, binned_bins=0, use_lead_film=True).to(DEV)
        m._mu, m._sd = (mu, sd)
        st = torch.load(STAGE1_MODEL_CKPT, map_location=DEV, weights_only=False)
        m.load_state_dict(st['model'], strict=False)
        m.eval()
        return m

    @torch.no_grad()
    def rollout_slot(self, k, want_raw_truth=False):
        d, p = divmod(k, 4)
        ds, hh = (days[d], f'{int(hours[p]):02d}')
        background_forecast = (torch.from_numpy(np.load(f'{BACKGROUND_DIR}/background_roll_{ds}_{hh}.npy')).to(DEV).float() - mu[None]) / sd[None]
        background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
        directional_barriers, directional_barriers_moisture = zip(*[directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(RK)])
        w0 = torch.stack([normalized_frame(k + i) for i in (-3, -2, -1, 0)])[None]
        profiles_array = np.load(f'{PROFILES_DIR}/profile_{ds}_{hh}.npy').astype('float32').reshape(26, 121, 121)
        b_raw, valid = land_at(ds, hh)
        profiles_raw = torch.from_numpy(profiles_array).to(DEV)
        wf = w0.clone()
        incs = []
        for l in range(RK):
            pl = self.stage1_model(wf, background_with_drift[min(l, 11)][None], STATIC, lead=l, directional_barrier=directional_barriers[min(l, 11)][None], directional_barrier_moisture=directional_barriers_moisture[min(l, 11)][None])
            inc = pl['increment'].float()
            if inc.dim() == 4:
                inc = inc[0]
            incs.append(inc)
            wf = torch.cat([wf[:, 1:], (background_forecast[min(l, 11)] + inc)[None, None]], dim=1)
        incs = torch.stack(incs)
        preds = {'pangu': background_forecast, 'stage1': background_forecast + incs}
        for s in SEEDS:
            ckm = self.ckmeta[s]
            profiles = (profiles_raw - ckm['profiles_mean']) / ckm['profiles_std']
            bn = np.nan_to_num((np.nan_to_num(b_raw) - ckm['lm']) / ckm['ls'], nan=0.0).astype('float32')
            land = torch.from_numpy(np.concatenate([bn, valid[None]], 0)).to(DEV)
            plist = []
            for l in range(RK):
                d1l = incs[min(l, 11)][None]
                background = background_forecast[min(l, 11)][None]
                d2 = self.heads[s](torch.cat([d1l, background, profiles[None], land[None]], dim=1))[0]
                plist.append((background + d1l)[0] + d2)
            preds[f's{s}'] = torch.stack(plist)
        tl_list = []
        raw_list = []
        for l in range(RK):
            kl = k + 1 + l
            if not valid_kl(kl):
                raise RuntimeError(f'invalid lead target kl={kl} for slot k={k} l={l}')
            tl_list.append(normalized_frame(kl))
            if want_raw_truth:
                raw_list.append(truth_raw(kl))
        truth_norm = torch.stack(tl_list)
        return {'k': k, 'd': d, 'p': p, 'ds': ds, 'hh': hh, 'bg6': background_forecast, 'incs': incs, 'preds': preds, 'truth_norm': truth_norm, 'truth_raw': torch.stack(raw_list) if want_raw_truth else None}

def write_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
