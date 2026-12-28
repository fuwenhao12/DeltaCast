"""Train the first-stage corrector on the Rocky Mountains dataset.
Inputs: Rocky Mountains splits, data files, static features, and configuration.
Outputs: Stage-1 checkpoint and training logs."""
import argparse
import datetime as dt
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from barrier_backbone import BarrierBackbone
ROCKIES_ROOT = '/data/deltacast/rockies_2020'
DATA = f'{ROCKIES_ROOT}/data'
BACKGROUND_DIR = f'{ROCKIES_ROOT}/pangu_background'
BASE_CKPT = '/root/deltacast/checkpoints/stage1_pangu_five_year_w128/checkpoint.pt'
START = dt.datetime(2020, 1, 1, 18, 0)
T_GRID = 1465
RK = 8

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def variant_loss(pred, tgt_inc, ext, pos_weight=None):
    continuous = F.smooth_l1_loss(pred['increment'], tgt_inc)
    gx = F.l1_loss(torch.diff(pred['increment'], dim=-1), torch.diff(tgt_inc, dim=-1))
    gy = F.l1_loss(torch.diff(pred['increment'], dim=-2), torch.diff(tgt_inc, dim=-2))
    if pos_weight is not None:
        extreme = F.binary_cross_entropy_with_logits(pred['extreme_logits'], ext, pos_weight=torch.tensor(pos_weight, device=ext.device))
    else:
        extreme = F.binary_cross_entropy_with_logits(pred['extreme_logits'], ext)
    sigma = pred['log_sigma'].exp()
    nll = torch.mean(0.5 * ((pred['increment'] - tgt_inc) / sigma) ** 2 + pred['log_sigma'])
    return continuous + 0.1 * (gx + gy) + 0.5 * extreme + 0.05 * nll

def k_of(s):
    t = dt.datetime.strptime(s, '%Y%m%d%H')
    return int((t - START).total_seconds() // 21600)

def background_path(k):
    t = START + dt.timedelta(hours=6 * int(k))
    return f'{BACKGROUND_DIR}/background_roll_{t:%Y%m%d}_{t:%H}.npy'

def main():
    ap = argparse.ArgumentParser(description='Train the first-stage corrector on the Rocky Mountains dataset.')
    ap.add_argument('--steps', type=int, default=6000, help='training steps')
    ap.add_argument('--seed', type=int, default=1701, help='random seed')
    ap.add_argument('--lr-head', type=float, default=0.001, help='learning rate for head parameters')
    ap.add_argument('--lr-rest', type=float, default=1e-05, help='learning rate for backbone parameters')
    ap.add_argument('--out', default=f'{ROCKIES_ROOT}/ckpt/stage1_seed1701', help='output file path')
    ap.add_argument('--no-window', action='store_true', default=False, help='disable window bottleneck')
    ap.add_argument('--cpu', action='store_true', help='run on CPU')
    args = ap.parse_args()
    STEPS = args.steps
    SEED = args.seed
    os.makedirs(args.out, exist_ok=True)
    dev = 'cpu' if args.cpu else 'cuda'
    torch.manual_seed(SEED)
    truth = np.load(f'{DATA}/truth.npy', mmap_mode='r')
    valid = np.load(f'{DATA}/truth_valid.npy')
    norm = json.load(open(f'{DATA}/norm.json'))
    splits = json.load(open(f'{DATA}/splits.json'))
    mu = torch.tensor(norm['mu'], dtype=torch.float32, device=dev).view(6, 1, 1)
    sd = torch.tensor(norm['sd'], dtype=torch.float32, device=dev).view(6, 1, 1)
    mu_np, sd_np = (mu.cpu().numpy(), sd.cpu().numpy())
    T = truth.shape[0]
    assert T == T_GRID and valid.shape[0] == T_GRID

    def X(k):
        return (torch.from_numpy(np.ascontiguousarray(truth[k])).to(dev).float() - mu) / sd

    def Xd(k):
        return torch.from_numpy(np.ascontiguousarray(truth[k])).to(dev).float()

    def step_ok(k):
        return 0 <= k < T and bool(valid[k]) and bool(np.isfinite(truth[k]).all())
    train_pool = [k_of(s) for s in splits['train']]
    val_slots = [k_of(s) for s in splits['val']]
    for k in train_pool + val_slots:
        ok = all((step_ok(k + d) for d in list(range(-3, 1)) + list(range(1, 13))))
        assert ok, f'slot {k} incomplete'
    assert len(train_pool) >= 150 and len(val_slots) >= 50, (len(train_pool), len(val_slots))
    log(f'train_pool={len(train_pool)} val={len(val_slots)} steps={STEPS} seed={SEED} dev={dev}')
    vals = [Xd(k)[0].cpu().numpy().ravel() for k in train_pool[::max(1, len(train_pool) // 2000)]]
    thr = float(np.quantile(np.concatenate(vals), 0.9))
    log(f'thr(q90 t850 train)={thr:.3f}')
    static = torch.from_numpy(np.load(f'{DATA}/static.npy')).float()[None].to(dev)
    LUT = torch.from_numpy(np.load(f'{DATA}/directional_barrier.npy')).to(dev)
    BACKGROUND_CACHE = {}

    def load_background(k):
        p = background_path(k)
        if not os.path.exists(p):
            return None
        if p not in BACKGROUND_CACHE:
            if len(BACKGROUND_CACHE) > 600:
                BACKGROUND_CACHE.clear()
            BACKGROUND_CACHE[p] = (torch.from_numpy(np.load(p)).to(dev).float() - mu[None]) / sd[None]
        return BACKGROUND_CACHE[p]

    def directional_barrier_from_wind(u_n, v_n, q_n):
        u_m = float((u_n * sd[1] + mu[1]).mean())
        v_m = float((u_n * 0 + v_n * sd[2] + mu[2]).mean())
        theta = float(np.arctan2(-u_m, -v_m)) % (2 * np.pi)
        pos = theta * 180.0 / np.pi / 22.5
        k0 = int(pos) % 16
        k1 = (k0 + 1) % 16
        w = pos - int(pos)
        bar = LUT[k0] * (1 - w) + LUT[k1] * w
        s_m = float(torch.sqrt((u_n * sd[1] + mu[1]) ** 2 + (v_n * sd[2] + mu[2]) ** 2).mean())
        sn = float(np.tanh(s_m / 15.0))
        directional_barrier = (bar * sn)[None]
        directional_barrier_moisture = directional_barrier * q_n[None]
        return (directional_barrier, directional_barrier_moisture)
    model = BarrierBackbone(LUT, 'S', history_steps=4, state_channels=6, global_channels=12, static_channels=3, terrain_feature_channels=6, width=128, heads=8, use_sfilm=True, use_terrain_features=False, use_enc1_attn=False, window_bottleneck=True, up_bilinear=True, binned_bins=0, use_lead_film=True).to(dev)
    model._mu, model._sd = (mu, sd)
    st = torch.load(BASE_CKPT, map_location=dev, weights_only=False)
    sd_model = dict(st['model'])
    w_old = sd_model.get('global_proj.weight')
    if w_old is not None and w_old.shape[1] == 6:
        sd_model.pop('global_proj.weight')
        sd_model['global_proj.weight'] = torch.cat([w_old, torch.zeros_like(w_old)], dim=1)
    missing, unexpected = model.load_state_dict(sd_model, strict=False)
    log(f'init base {BASE_CKPT} global_proj_in={(None if w_old is None else w_old.shape[1])} missing={len(missing)} unexpected={len(unexpected)} arm=S')
    log(f'  init missing={list(missing)} unexpected={list(unexpected)}')
    pg_head, pg_rest = ([], [])
    for n_, p_ in model.named_parameters():
        if 'pgg' in n_ or 'prob_proj' in n_ or 'global' in n_ or ('increment_head' in n_):
            pg_head.append(p_)
        else:
            pg_rest.append(p_)
    opt = torch.optim.AdamW([{'params': pg_head, 'lr': args.lr_head}, {'params': pg_rest, 'lr': args.lr_rest}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    rng_s = np.random.default_rng(SEED)
    w_l = torch.tensor([1.0 + 0.5 * l for l in range(RK)], device=dev)
    w_l = w_l / w_l.sum()
    model.train()

    @torch.no_grad()
    def eval_val_step(step):
        model.eval()
        ms, ps = ([], [])
        for k in val_slots:
            w0 = torch.stack([X(k + d) for d in (-3, -2, -1, 0)])[None]
            background_forecast = load_background(k)
            if background_forecast is None:
                continue
            background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
            directional_barriers, directional_barriers_moisture = zip(*[directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(12)])
            wf = w0.clone()
            for l in range(12):
                tl = X(k + 1 + l)[None]
                pl = model(wf, background_with_drift[min(l, 11)][None], static, lead=l, directional_barrier=directional_barriers[min(l, 11)][None], directional_barrier_moisture=directional_barriers_moisture[min(l, 11)][None])
                nf = background_forecast[l] + pl['increment'].float()
                ms.append(float(torch.mean((nf - tl) ** 2)))
                ps.append(float(torch.mean((background_forecast[l] - tl[0]) ** 2)))
                wf = torch.cat([wf[:, 1:], nf[:, None]], dim=1)
        model.train()
        if not ms:
            return (None, None)
        ours = float(np.sqrt(np.mean(ms)))
        base = float(np.sqrt(np.mean(ps)))
        red = (1 - ours / base) * 100
        log(f'  val@{step}: ours={ours:.5f} pangu={base:.5f} red={red:+.2f}%')
        return (ours, red)
    t0 = time.time()
    losses = []
    for step in range(STEPS):
        ks = rng_s.choice(train_pool, size=min(4, len(train_pool)))
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for k in ks:
            hist = torch.stack([X(k + d) for d in (-3, -2, -1, 0)])[None]
            background_forecast = load_background(k)
            background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
            directional_barriers, directional_barriers_moisture = zip(*[directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(12)])
            bl6 = background_forecast[0]
            pl = model(hist, background_with_drift[0][None], static, lead=0, directional_barrier=directional_barriers[0][None], directional_barrier_moisture=directional_barriers_moisture[0][None])
            ev1 = (Xd(k + 1)[0] > thr).float()[None, None].repeat(1, 4, 1, 1)
            pen1 = 0.01 * torch.relu(pl['increment'].abs() - 4.0).mean()
            l_tot = 0.4 * (variant_loss(pl, X(k + 1)[None] - bl6[None], ev1) + pen1)
            w = hist
            lrs = 0.0
            for l in range(RK):
                bl6 = background_forecast[min(l, 11)]
                pl = model(w, background_with_drift[min(l, 11)][None], static, lead=l, directional_barrier=directional_barriers[min(l, 11)][None], directional_barrier_moisture=directional_barriers_moisture[min(l, 11)][None])
                evl = (Xd(k + 1 + l)[0] > thr).float()[None, None].repeat(1, 4, 1, 1)
                pen = 0.01 * torch.relu(pl['increment'].abs() - 4.0).mean()
                lrs = lrs + w_l[l] * (variant_loss(pl, X(k + 1 + l)[None] - bl6[None], evl) + pen)
                nf = bl6 + pl['increment'].float()
                w = torch.cat([w[:, 1:], nf[:, None]], dim=1)
            total = total + (l_tot + 0.6 * lrs)
        total = total / len(ks)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(total.item()))
        if (step + 1) % 100 == 0 or step + 1 == STEPS:
            log(f'step {step + 1}/{STEPS} loss(50) {np.mean(losses[-50:]):.4f} it/s {(step + 1) / (time.time() - t0):.2f}')
        if (step + 1) % 1000 == 0 and (not args.cpu) and (STEPS >= 1000):
            eval_val_step(step + 1)
        elif (step + 1) % 1000 == 0 and args.cpu:
            eval_val_step(step + 1)
    if args.cpu:
        model.eval()
        eval_val_step(STEPS)
    ck = {'model': model.state_dict(), 'variant': 'S', 'seed': SEED, 'steps': STEPS, 'init': BASE_CKPT, 'data': DATA, 'norm': norm, 'recipe': 'Rockies stage-1 model (window_bottleneck=True; lr-head 1e-3; matches precompute_stage1_rockies.py)'}
    tmp = f'{args.out}/checkpoint.pt.tmp'
    torch.save(ck, tmp)
    os.replace(tmp, f'{args.out}/checkpoint.pt')
    log(f'STAGE1-DONE saved {args.out}/checkpoint.pt')
if __name__ == '__main__':
    main()
