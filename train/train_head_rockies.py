"""Train the residual output head on the Rocky Mountains dataset.
Inputs: Rocky Mountains Stage-1 pool, split files, and normalization.
Outputs: head checkpoint and training logs."""
import argparse
import datetime as dt
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
ROCKIES_ROOT = '/data/deltacast/rockies_2020'
DATA = f'{ROCKIES_ROOT}/data'
STAGE1_POOL_DIR = f'{ROCKIES_ROOT}/stage1_pool'
START = dt.datetime(2020, 1, 1, 18, 0)

def log(m):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

def k_of(s):
    t = dt.datetime.strptime(s, '%Y%m%d%H')
    return int((t - START).total_seconds() // 21600)

def tag_of(k):
    return (START + dt.timedelta(hours=6 * int(k))).strftime('%Y%m%d%H')

class Head(nn.Module):

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)

def main():
    ap = argparse.ArgumentParser(description='Train the residual output head on the Rocky Mountains dataset.')
    ap.add_argument('--seed', type=int, default=1701, help='random seed')
    ap.add_argument('--epochs', type=int, default=400, help='number of training epochs')
    ap.add_argument('--out', default='', help='output directory')
    ap.add_argument('--cpu', action='store_true', help='run on CPU')
    ap.add_argument('--limit-train', type=int, default=0, help='limit training slots')
    ap.add_argument('--limit-val', type=int, default=0, help='limit validation slots')
    args = ap.parse_args()
    seed = args.seed
    outdir = args.out or f'{ROCKIES_ROOT}/ckpt/head_seed{seed}'
    os.makedirs(outdir, exist_ok=True)
    dev = 'cpu' if args.cpu else 'cuda'
    truth = np.load(f'{DATA}/truth.npy', mmap_mode='r')
    valid = np.load(f'{DATA}/truth_valid.npy')
    norm = json.load(open(f'{DATA}/norm.json'))
    splits = json.load(open(f'{DATA}/splits.json'))
    mu_np = np.asarray(norm['mu'], np.float32).reshape(6, 1, 1)
    sd_np = np.asarray(norm['sd'], np.float32).reshape(6, 1, 1)
    train_slots = [k_of(s) for s in splits['train']]
    val_slots = [k_of(s) for s in splits['val']]
    if args.limit_train:
        train_slots = train_slots[:args.limit_train]
    if args.limit_val:
        val_slots = val_slots[:args.limit_val]
    log(f'train_slots={len(train_slots)} val_slots={len(val_slots)} dev={dev} seed={seed} epochs={args.epochs}')

    def truth_n(kl):
        return (truth[kl].astype(np.float32) - mu_np) / sd_np
    lm_s = np.zeros(8)
    lm_q = np.zeros(8)
    lm_n = np.zeros(8)
    for k in train_slots:
        b = np.load(f'{DATA}/land/land_{tag_of(k)}.npy').astype(np.float32)
        fin = np.isfinite(b)
        lm_s += np.where(fin, b, 0).sum(axis=(1, 2))
        lm_q += np.where(fin, b * b, 0).sum(axis=(1, 2))
        lm_n += fin.sum(axis=(1, 2))
    land_mean = (lm_s / np.maximum(lm_n, 1)).astype('float32')
    land_std = np.sqrt(np.maximum(lm_q / np.maximum(lm_n, 1) - land_mean ** 2, 1e-12)).astype('float32')
    log(f'land_mean={np.round(land_mean, 4).tolist()} land_std={np.round(land_std, 4).tolist()} counts={lm_n.astype(int).tolist()}')
    s = q = None
    c = 0
    for k in train_slots:
        a = np.load(f'{DATA}/profiles/profile_{tag_of(k)}.npy').astype('float32').reshape(26, -1)
        s = a.sum(1).astype(np.float64) if s is None else s + a.sum(1)
        q = (a ** 2).sum(1).astype(np.float64) if q is None else q + (a ** 2).sum(1)
        c += a.shape[1]
    profiles_mean = (s / c).astype('float32')
    profiles_std = np.sqrt(np.maximum(q / c - profiles_mean.astype(np.float64) ** 2, 1e-12)).astype('float32')
    profiles_mean_tensor = torch.from_numpy(profiles_mean).view(26, 1, 1)
    profiles_std_tensor = torch.from_numpy(profiles_std).view(26, 1, 1)
    lm_t = torch.from_numpy(land_mean).view(8, 1, 1)
    ls_t = torch.from_numpy(land_std).view(8, 1, 1)
    tvals, qvals = ([], [])
    for k in train_slots:
        for l in range(12):
            tn = truth_n(k + 1 + l)
            tvals.append(float(tn[0].mean()))
            qvals.append(float(tn[3].mean()))
    thr_t = float(np.mean(tvals) + 2 * np.std(tvals))
    thr_q = float(np.mean(qvals) + 2 * np.std(qvals))
    log(f'tail thresholds t850={thr_t:.4f} q850={thr_q:.6f}')

    def slot_inputs(k):
        z = np.load(f'{STAGE1_POOL_DIR}/slot_{k}.npz')
        d1 = z['d1'].astype(np.float32)
        background_forecast = z['bg6'].astype(np.float32)
        profiles = (np.load(f'{DATA}/profiles/profile_{tag_of(k)}.npy').astype(np.float32).reshape(26, 121, 121) - profiles_mean_tensor.numpy()) / profiles_std_tensor.numpy()
        b = np.load(f'{DATA}/land/land_{tag_of(k)}.npy').astype(np.float32)
        valid_m = np.isfinite(b).all(axis=0).astype(np.float32)
        bn = np.nan_to_num((np.nan_to_num(b) - lm_t.numpy()) / ls_t.numpy(), nan=0.0).astype(np.float32)
        additional = torch.from_numpy(np.concatenate([profiles, bn, valid_m[None]], axis=0))
        return (torch.from_numpy(d1), torch.from_numpy(background_forecast), additional)

    def build_cache(slots):
        N = len(slots) * 12
        X = torch.empty((N, 47, 121, 121), dtype=torch.float32, device=dev)
        Y = torch.empty((N, 6, 121, 121), dtype=torch.float32, device=dev)
        W = torch.ones(N, dtype=torch.float32, device=dev)
        idx = 0
        t0 = time.time()
        for si, k in enumerate(slots):
            d1, background_forecast, additional = slot_inputs(k)
            for l in range(12):
                if not valid[k + 1 + l]:
                    raise RuntimeError(f'invalid target k={k} l={l}')
                tn = truth_n(k + 1 + l)
                x1 = background_forecast[l] + d1[l]
                X[idx, :6] = d1[l].to(dev)
                X[idx, 6:12] = background_forecast[l].to(dev)
                X[idx, 12:] = additional.to(dev)
                Y[idx] = torch.from_numpy(tn).to(dev) - x1.to(dev)
                w = 1.0
                if float(tn[0].mean()) > thr_t:
                    w += 3.0
                if float(tn[3].mean()) > thr_q:
                    w += 3.0
                W[idx] = w
                idx += 1
            if (si + 1) % 50 == 0:
                log(f"  cache {si + 1}/{len(slots)} ({time.time() - t0:.1f}s) mem={(torch.cuda.memory_allocated() / 1000000000.0 if dev == 'cuda' else 0):.2f}GB")
        return (X, Y, W)
    Xtr, Ytr, Wtr = build_cache(train_slots)
    Xva, Yva, Wva = build_cache(val_slots)
    log(f'cache ready train={Xtr.shape} val={Xva.shape}')
    torch.manual_seed(seed)
    head = Head(47).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=0.0003, weight_decay=1e-05)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rng = np.random.default_rng(1701)
    order = list(range(Xtr.shape[0]))

    def smooth_per(pred, tgt):
        return nn.functional.smooth_l1_loss(pred, tgt, reduction='none').mean(dim=(1, 2, 3))

    @torch.no_grad()
    def eval_val():
        head.eval()
        tot, nb = (0.0, 0)
        for i in range(0, Xva.shape[0], 8):
            xb = Xva[i:i + 8]
            yb = Yva[i:i + 8]
            w = Wva[i:i + 8]
            per = smooth_per(head(xb), yb)
            tot += float((per * w).sum() / w.sum())
            nb += 1
        head.train()
        return tot / max(1, nb)
    best_val, pat, best_state = (1000000000.0, 0, None)
    t0 = time.time()
    for ep in range(args.epochs):
        head.train()
        rng.shuffle(order)
        tot, nb = (0.0, 0)
        for i in range(0, len(order), 8):
            idx = order[i:i + 8]
            ti = torch.tensor(idx, device=dev)
            xb = Xtr[ti]
            yb = Ytr[ti]
            w = Wtr[ti]
            per = smooth_per(head(xb), yb)
            loss = (per * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            nb += 1
        sch.step()
        v = eval_val()
        if ep % 10 == 0 or ep == args.epochs - 1:
            log(f'ep {ep} train {tot / max(1, nb):.4f} val {v:.4f} best {best_val:.4f} pat {pat} ({time.time() - t0:.0f}s)')
        if v < best_val - 1e-06:
            best_val, pat = (v, 0)
            best_state = {kk: vv.detach().clone() for kk, vv in head.state_dict().items()}
        else:
            pat += 1
            if pat >= 30:
                log(f'early stop ep {ep}')
                break
    meta = {'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': land_mean, 'land_std': land_std, 'best_val': best_val, 'flags': vars(args), 'cin': 47, 'seed': seed}
    best_sd = best_state if best_state is not None else head.state_dict()
    torch.save({'head': best_sd, **meta}, f'{outdir}/checkpoint_best.pt')
    torch.save({'head': best_sd, **meta}, f'{outdir}/checkpoint.pt')
    torch.save({'head': head.state_dict(), **meta}, f'{outdir}/checkpoint_final.pt')
    src = 'best_state' if best_state is not None else 'head.state_dict() (no val record)'
    log(f'saved -> {outdir}/checkpoint.pt (=checkpoint_best.pt from {src}, best_val={best_val:.5f}) ; {outdir}/checkpoint_final.pt (final epoch weights)')
    log('HEAD-DONE')
if __name__ == '__main__':
    main()
