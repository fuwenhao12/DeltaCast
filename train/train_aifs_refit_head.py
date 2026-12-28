"""Refit the output head on a frozen fine-tuned AIFS Stage-1 model.
Inputs: fine-tuned Stage-1 checkpoint, AIFS rollouts, and profiles.
Outputs: refitted head checkpoint and training logs."""
import glob
import json
import os
import sys
import time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from terrain_backbone import TerrainBackbone
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
ROOT = os.environ.get('AIFS_ADAPTATION_ROOT', '/data/deltacast/multibackbone/aifs_adaptation')
STAGE_CKPT = ROOT + '/checkpoints/aifs_finetune_{S}/checkpoint.pt'
AIFS_DIR = '/data/deltacast/aifs_roll'
AIFS_ROLL_BASE_DIR = '/data/deltacast/aifs_roll_base'
OUTDIR = ROOT + '/logs'
CKPTDIR = ROOT + '/checkpoints'
SEED = int(os.environ.get('SEED', '1701'))
STEPS = int(os.environ.get('FULL_STEPS', '6000'))
RK = 12
LR = 0.0001
CH = np.load('/data/deltacast/era5_archive/all_data_five_year.npy', mmap_mode='r')
meta = json.load(open('/data/deltacast/era5_archive/meta_five_year.json'))
norm = json.load(open('/data/deltacast/era5_archive/norm_five_year.json'))
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
mu = torch.tensor(norm['mu'], dtype=torch.float32, device=dev).view(6, 1, 1)
sd = torch.tensor(norm['sd'], dtype=torch.float32, device=dev).view(6, 1, 1)
mu_np, sd_np = (mu.cpu().numpy(), sd.cpu().numpy())
T = len(days) * 4

def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)
model = TerrainBackbone(history_steps=4, state_channels=6, global_channels=12, static_channels=3, terrain_feature_channels=6, width=128, heads=8, use_sfilm=True, use_terrain_features=False, use_enc1_attn=False, window_bottleneck=True, up_bilinear=True, binned_bins=0, use_lead_film=True).to(dev)

class DeepHead(torch.nn.Module):

    def __init__(self, cin=128):
        super().__init__()
        self.c1 = torch.nn.Conv2d(cin, 256, 1)
        self.c2 = torch.nn.Conv2d(256, 256, 1)
        self.c3 = torch.nn.Conv2d(256, 6, 1)
        torch.nn.init.zeros_(self.c3.weight)
        torch.nn.init.zeros_(self.c3.bias)

    def forward(self, x):
        return self.c3(torch.nn.functional.gelu(self.c2(torch.nn.functional.gelu(self.c1(x)))))
model.increment_head = DeepHead(128).to(dev)
st = torch.load(STAGE_CKPT.format(S=SEED), map_location=dev, weights_only=False)
model.load_state_dict(st['model'], strict=False)
model.increment_head = DeepHead(128).to(dev)
model.eval()
log(f"[model] frozen stage-1(AIFS-retrained) step={st.get('stage_step', st.get('step'))}, head fresh zero-init")

def normalized_frame_np(k):
    d, p = divmod(k, 4)
    return (CH[d, :, p].astype(np.float32) - mu_np) / sd_np

def lead_ok(kl):
    return 0 <= kl < T and mask[min(kl // 4, len(days) - 1)] == '1' and bool(np.isfinite(CH[kl // 4, :, kl % 4]).all())

def aifs6_of(path):
    return (torch.from_numpy(np.load(path)).to(dev).float() - mu[None]) / sd[None]

def run_rollout(k, aifs6, use_head):
    if aifs6.ndim != 4 or aifs6.shape[0] < 12:
        return []
    background_with_drift = torch.cat([aifs6, aifs6 - aifs6[0:1]], dim=1)
    w0 = torch.from_numpy(np.stack([normalized_frame_np(k + d) for d in (-3, -2, -1, 0)]))[None].to(dev)
    wf = w0.clone()
    mses = []
    for l in range(RK):
        if not lead_ok(k + 1 + l):
            break
        tl = torch.from_numpy(normalized_frame_np(k + 1 + l))[None].to(dev)
        if use_head:
            pl = model(wf, background_with_drift[min(l, 11)][None], static, lead=l)
            nf = aifs6[l] + pl['increment'].float()
        else:
            nf = aifs6[l][None]
        mses.append(float(torch.mean((nf - tl) ** 2)))
        wf = torch.cat([wf[:, 1:], nf[:, None]], dim=1)
    return mses
n_train_days = int(len(days) * 0.7)
zsum = np.zeros((121, 121), 'float64')
zcnt = 0
for di in range(n_train_days):
    if mask[di] == '1':
        zsum += np.asarray(CH[di, 5, 0], 'float64')
        zcnt += 1
zc = (zsum / max(zcnt, 1)).astype('float32')
dem = (zc - zc.mean()) / (zc.std() + 1e-06)
gy, gx = np.gradient(dem)
static = torch.from_numpy(np.stack([dem, gx * 10, gy * 10]).astype('float32')[None]).to(dev)
recs = []
for path in sorted(glob.glob(f'{AIFS_DIR}/aifs_roll_*.npy')):
    tag = os.path.basename(path)[len('aifs_roll_'):].replace('.npy', '')
    day_str, hh = (tag[:8], int(tag[8:]))
    if day_str not in days:
        continue
    k = days.index(day_str) * 4 + hours.index(hh)
    recs.append((k, path))
train_recs = [(k, p) for k, p in recs if days[divmod(k, 4)[0]] <= '20201031']
val_recs = [(k, p) for k, p in recs if '20201101' <= days[divmod(k, 4)[0]] <= '20201130']
log(f'[split] train {len(train_recs)} / val {len(val_recs)}')
for p in model.parameters():
    p.requires_grad_(False)
for p in model.increment_head.parameters():
    p.requires_grad_(True)
opt = torch.optim.AdamW(model.increment_head.parameters(), lr=LR)
log(f'[trainable] {sum((p.numel() for p in model.increment_head.parameters()))} params')
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
best_val, best_state, best_step = (None, None, -1)
t0 = time.time()
for step in range(STEPS):
    try:
        k, apath = train_recs[int(rng.integers(len(train_recs)))]
        aifs6 = aifs6_of(apath)
        if aifs6.ndim != 4 or aifs6.shape[0] < 12:
            continue
        background_with_drift = torch.cat([aifs6, aifs6 - aifs6[0:1]], dim=1)
        w0 = torch.from_numpy(np.stack([normalized_frame_np(k + d) for d in (-3, -2, -1, 0)]))[None].to(dev)
        wf = w0.clone()
        loss = None
        model.increment_head.train()
        for l in range(RK):
            if not lead_ok(k + 1 + l):
                break
            tl = torch.from_numpy(normalized_frame_np(k + 1 + l))[None].to(dev)
            pl = model(wf, background_with_drift[min(l, 11)][None], static, lead=l)
            nf = aifs6[l] + pl['increment'].float()
            term = (nf - tl).pow(2).mean()
            loss = term if loss is None else loss + 0.7 ** l * term
            wf = torch.cat([wf[:, 1:], nf[:, None]], dim=1)
        if not isinstance(loss, torch.Tensor) or bool(torch.isnan(loss)) or bool(torch.isinf(loss)):
            continue
    except Exception:
        continue
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.increment_head.parameters(), 1.0)
    opt.step()
    if (step + 1) % 200 == 0:
        log(f'step {step + 1}/{STEPS} loss {loss.item():.5f} ({(step + 1) / (time.time() - t0):.2f} it/s)')
    if (step + 1) % 500 == 0 or step == 0:
        model.increment_head.eval()
        with torch.no_grad():
            vs = []
            for k2, roll_path in val_recs:
                try:
                    mses = run_rollout(k2, aifs6_of(roll_path), use_head=True)
                except Exception:
                    continue
                mses = [x for x in mses if x == x]
                if mses:
                    vs.append(float(np.sqrt(np.mean(mses))))
            v = float(np.mean(vs)) if vs else None
        if v is not None:
            log(f'  val@{step + 1}: {v:.5f}')
            if best_val is None or v < best_val:
                best_val, best_step = (v, step + 1)
                best_state = {kk: vv.detach().clone() for kk, vv in model.increment_head.state_dict().items()}
        model.increment_head.train()
if best_state is not None:
    model.increment_head.load_state_dict(best_state)
log(f'[best] step {best_step} val {best_val}')
os.makedirs(f'{CKPTDIR}/aifs_cascade_{SEED}', exist_ok=True)
os.makedirs(OUTDIR, exist_ok=True)
out = {'protocol': 'AIFS full cascade (stage-1 retrained on AIFS + fresh zero-init DeepHead): train 2020-09-01..10-31 / val 2020-11-01..11-30 / test 2020-12 (test not used here)', 'seed': SEED, 'steps': STEPS, 'best_step': best_step, 'best_val': best_val, 'n_train': len(train_recs), 'n_val': len(val_recs), 'stage1_checkpoint': STAGE_CKPT.format(S=SEED), 'checkpoint': f'{CKPTDIR}/aifs_cascade_{SEED}/checkpoint.pt'}
json.dump(out, open(f'{OUTDIR}/train_cascade_{SEED}.json', 'w'), indent=1)
torch.save({'model': model.state_dict(), 'step': best_step, 'best_step': best_step, 'val_best': best_val, 'seed': SEED, 'n_train': len(train_recs), 'n_val': len(val_recs)}, f'{CKPTDIR}/aifs_cascade_{SEED}/checkpoint.pt')
log(f'[saved] {CKPTDIR}/aifs_cascade_{SEED}/checkpoint.pt best_step={best_step} val={best_val}')
log(f'AIFS-CASCADE-{SEED}-DONE')
