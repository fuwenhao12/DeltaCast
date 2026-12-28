"""Precompute Stage-1 rollout outputs for the Rocky Mountains dataset.
Inputs: Stage-1 checkpoint, Rocky Mountains splits, and data files.
Outputs: per-slot NPZ precomputation pool."""
import argparse
import datetime as dt
import json
import os
import sys
import time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from barrier_backbone import BarrierBackbone
ROCKIES_ROOT = '/data/deltacast/rockies_2020'
DATA = f'{ROCKIES_ROOT}/data'
BACKGROUND_DIR = f'{ROCKIES_ROOT}/pangu_background'
OUT = f'{ROCKIES_ROOT}/stage1_pool'
CKPT = f'{ROCKIES_ROOT}/ckpt/stage1_seed1701/checkpoint.pt'
START = dt.datetime(2020, 1, 1, 18, 0)
T_GRID = 1465

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def k_of(s):
    t = dt.datetime.strptime(s, '%Y%m%d%H')
    return int((t - START).total_seconds() // 21600)

def background_path(k):
    t = START + dt.timedelta(hours=6 * int(k))
    return f'{BACKGROUND_DIR}/background_roll_{t:%Y%m%d}_{t:%H}.npy'

def main():
    ap = argparse.ArgumentParser(description='Precompute Stage-1 rollout outputs for the Rocky Mountains dataset.')
    ap.add_argument('--cpu', action='store_true', help='run on CPU')
    ap.add_argument('--limit', type=int, default=0, help='limit number of processed slots')
    ap.add_argument('--out', default=OUT, help='output file path')
    ap.add_argument('--ckpt', default=CKPT, help='checkpoint file')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = 'cpu' if args.cpu else 'cuda'
    truth = np.load(f'{DATA}/truth.npy', mmap_mode='r')
    valid = np.load(f'{DATA}/truth_valid.npy')
    norm = json.load(open(f'{DATA}/norm.json'))
    splits = json.load(open(f'{DATA}/splits.json'))
    mu = torch.tensor(norm['mu'], dtype=torch.float32, device=dev).view(6, 1, 1)
    sd = torch.tensor(norm['sd'], dtype=torch.float32, device=dev).view(6, 1, 1)
    static = torch.from_numpy(np.load(f'{DATA}/static.npy')).float()[None].to(dev)
    LUT = torch.from_numpy(np.load(f'{DATA}/directional_barrier.npy')).to(dev)
    yy, xx = torch.meshgrid(torch.arange(121, device=dev), torch.arange(121, device=dev), indexing='ij')

    def normalized_frame(k):
        return (torch.from_numpy(np.ascontiguousarray(truth[k])).to(dev).float() - mu) / sd

    def directional_barrier_from_wind(u_n, v_n, q_n):
        u_m = float((u_n * sd[1] + mu[1]).mean())
        v_m = float((v_n * sd[2] + mu[2]).mean())
        theta = float(np.arctan2(-u_m, -v_m)) % (2 * np.pi)
        pos = theta * 180.0 / np.pi / 22.5
        k0, k1 = (int(pos) % 16, (int(pos) + 1) % 16)
        w = pos - int(pos)
        bar = LUT[k0] * (1 - w) + LUT[k1] * w
        s_m = float(torch.sqrt((u_n * sd[1] + mu[1]) ** 2 + (v_n * sd[2] + mu[2]) ** 2).mean())
        directional_barrier = (bar * float(np.tanh(s_m / 15.0)))[None]
        return (directional_barrier, directional_barrier * q_n[None])
    model = BarrierBackbone(LUT, 'S', history_steps=4, state_channels=6, global_channels=12, static_channels=3, terrain_feature_channels=6, width=128, heads=8, use_sfilm=True, use_terrain_features=False, use_enc1_attn=False, window_bottleneck=True, up_bilinear=True, binned_bins=0, use_lead_film=True).to(dev)
    model._mu, model._sd = (mu, sd)
    st = torch.load(args.ckpt, map_location=dev, weights_only=False)
    missing, unexpected = model.load_state_dict(st['model'], strict=False)
    model.eval()
    log(f"S-arm loaded ckpt={args.ckpt} step={st.get('steps')} missing={len(missing)} unexpected={len(unexpected)} dev={dev}")
    val_set = set((k_of(s) for s in splits['val']))
    all_slots = sorted(set((k_of(s) for s in splits['train'] + splits['val'] + splits['test'])))
    if args.limit:
        all_slots = all_slots[:args.limit]
    pending = [k for k in all_slots if not os.path.exists(f'{args.out}/slot_{k}.npz')]
    log(f'valid slots={len(all_slots)} pending={len(pending)} out={args.out}')
    t0 = time.time()
    with torch.no_grad():
        for n, k in enumerate(pending):
            bpath = background_path(k)
            if not os.path.exists(bpath):
                log(f'SKIP k={k} missing bg {bpath}')
                continue
            w0 = torch.stack([normalized_frame(k + d) for d in (-3, -2, -1, 0)])[None]
            background_forecast = (torch.from_numpy(np.load(bpath)).to(dev).float() - mu[None]) / sd[None]
            background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
            directional_barriers, directional_barriers_moisture = zip(*[directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(12)])
            wf = w0.clone()
            nfs = []
            for l in range(12):
                kl = k + 1 + l
                if 0 <= kl < T_GRID and bool(valid[kl]):
                    pl = model(wf, background_with_drift[min(l, 11)][None], static, lead=l, directional_barrier=directional_barriers[min(l, 11)][None], directional_barrier_moisture=directional_barriers_moisture[min(l, 11)][None])
                    inc = pl['increment'].float()
                    if inc.dim() == 4:
                        inc = inc[0]
                    nf = background_forecast[min(l, 11)] + inc
                else:
                    nf = background_forecast[min(l, 11)]
                nfs.append(nf)
                wf = torch.cat([wf[:, 1:], nf[None, None]], dim=1)
            d1 = torch.stack(nfs) - background_forecast
            tmp = f'{args.out}/slot_{k}.npz.tmp.npz'
            np.savez(tmp, d1=d1.half().cpu().numpy(), background_forecast=background_forecast.half().cpu().numpy(), val=np.uint8(1 if k in val_set else 0))
            os.replace(tmp, f'{args.out}/slot_{k}.npz')
            if (n + 1) % 25 == 0 or n + 1 == len(pending):
                el = time.time() - t0
                log(f'{n + 1}/{len(pending)} k={k} ({el / (n + 1):.2f}s/slot, ETA {el / (n + 1) * (len(pending) - n - 1) / 60:.1f}min)')
    log(f"PRECOMPUTE-DONE slots_ready={len([k for k in all_slots if os.path.exists(f'{args.out}/slot_{k}.npz')])}/{len(all_slots)}")
if __name__ == '__main__':
    main()
