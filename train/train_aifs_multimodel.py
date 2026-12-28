"""Train AIFS multi-model families in Stage-1 or cascade mode.
Inputs: AIFS rollouts, truth, profiles, land data, and initialization checkpoint.
Outputs: checkpoint directory and training logs."""
import argparse
import datetime as dt
import glob
import json
import os
import sys
import time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from terrain_backbone import TerrainBackbone
ap = argparse.ArgumentParser(description='Train AIFS multi-model families in Stage-1 or cascade mode.')
ap.add_argument('--mode', choices=['stage1', 'cascade'], required=True, help='run mode')
ap.add_argument('--split-tag', choices=['full_year_2020', 'summer_2020'], required=True, help='split tag name')
ap.add_argument('--seed', type=int, required=True, help='random seed')
ap.add_argument('--steps', type=int, default=6000, help='training steps')
args = ap.parse_args()
ARCO = os.environ.get('AIFS_2020_ROOT', '/data/deltacast/multibackbone/arco_2020')
AIFS_ARCHIVE = '/data/deltacast/aifs_roll'
FINAL = '/data/deltacast/era5_archive'
STAGE1_PANGU_FINETUNED = '/root/deltacast/checkpoints/stage1_pangu_finetuned/checkpoint.pt'
CKPTDIR = os.path.join(ARCO, 'checkpoints')
LOGDIR = os.path.join(ARCO, 'logs')
MODE = args.mode
SPLIT_TAG = args.split_tag
SEED = int(args.seed)
STEPS = int(args.steps)
RK = 12
LR = 0.0001
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
rng = np.random.default_rng(SEED)

def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)

class DeepHead(torch.nn.Module):

    def __init__(self, cin=128, zero_init=False):
        super().__init__()
        self.c1 = torch.nn.Conv2d(cin, 256, 1)
        self.c2 = torch.nn.Conv2d(256, 256, 1)
        self.c3 = torch.nn.Conv2d(256, 6, 1)
        if zero_init:
            torch.nn.init.zeros_(self.c3.weight)
            torch.nn.init.zeros_(self.c3.bias)

    def forward(self, x):
        return self.c3(torch.nn.functional.gelu(self.c2(torch.nn.functional.gelu(self.c1(x)))))

def build_backbone():
    m = TerrainBackbone(history_steps=4, state_channels=6, global_channels=12, static_channels=3, terrain_feature_channels=6, width=128, heads=8, use_sfilm=True, use_terrain_features=False, use_enc1_attn=False, window_bottleneck=True, up_bilinear=True, binned_bins=0, use_lead_film=True)
    m.increment_head = DeepHead(128, zero_init=MODE == 'cascade')
    return m.to(dev)
model = build_backbone()
stage_ckpt = None
if MODE == 'stage1':
    if not os.path.isfile(STAGE1_PANGU_FINETUNED):
        raise FileNotFoundError(STAGE1_PANGU_FINETUNED)
    st = torch.load(STAGE1_PANGU_FINETUNED, map_location=dev, weights_only=False)
    res = model.load_state_dict(st['model'], strict=False)
    log(f"[model] stage1 init from stage1_pangu_finetuned {STAGE1_PANGU_FINETUNED} step={st.get('step')} missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)} ALL params trainable")
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    log(f'[trainable] {sum((p.numel() for p in model.parameters()))} params')
else:
    stage_ckpt = os.path.join(CKPTDIR, f'aifs_stage1_{SPLIT_TAG}_seed{SEED}', 'checkpoint.pt')
    if not os.path.isfile(stage_ckpt):
        raise FileNotFoundError(f'stage-1 checkpoint missing for cascade: {stage_ckpt} (run --mode stage1 --split-tag %s --seed %d first)' % (SPLIT_TAG, SEED))
    st = torch.load(stage_ckpt, map_location=dev, weights_only=False)
    res = model.load_state_dict(st['model'], strict=False)
    model.increment_head = DeepHead(128, zero_init=True).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.increment_head.parameters():
        p.requires_grad_(True)
    model.eval()
    opt = torch.optim.AdamW(model.increment_head.parameters(), lr=LR)
    log(f"[model] cascade stage-1={stage_ckpt} step={st.get('stage_step', st.get('step'))} loaded missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}; fresh zero-init DeepHead")
    log(f'[trainable] {sum((p.numel() for p in model.increment_head.parameters()))} params')

def set_train_mode(on):
    if MODE == 'stage1':
        model.train(on)
    else:
        model.eval()
        model.increment_head.train(on)
final_meta = os.path.join(FINAL, 'meta_five_year.json')
CH = np.load(os.path.join(FINAL, 'all_data_five_year.npy'), mmap_mode='r')
meta = json.load(open(final_meta))
norm = json.load(open(os.path.join(FINAL, 'norm_five_year.json')))
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
mu = torch.tensor(norm['mu'], dtype=torch.float32, device=dev).view(6, 1, 1)
sd = torch.tensor(norm['sd'], dtype=torch.float32, device=dev).view(6, 1, 1)
mu_np, sd_np = (mu.cpu().numpy(), sd.cpu().numpy())
T = len(days) * 4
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

def normalized_frame_np(k):
    d, p = divmod(k, 4)
    return (CH[d, :, p].astype(np.float32) - mu_np) / sd_np

def lead_ok(kl):
    return 0 <= kl < T and mask[min(kl // 4, len(days) - 1)] == '1' and bool(np.isfinite(CH[kl // 4, :, kl % 4]).all())

def aifs6_of(path):
    return (torch.from_numpy(np.load(path)).to(dev).float() - mu[None]) / sd[None]

def parse_tag(tag):
    if '_' in tag:
        ds, hh = tag.split('_')
        return (ds, int(hh))
    return (tag[:8], int(tag[8:10]))

def nonempty(path):
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False

def valid_shape_npy(path, shape=(12, 6, 121, 121)):
    try:
        if not nonempty(path):
            return False
        a = np.load(path, mmap_mode='r')
        return tuple(a.shape) == shape
    except Exception:
        return False

def arco_roll_path(tag):
    cands = [os.path.join(ARCO, 'aifs_roll', f'aifs_roll_{tag}.npy'), os.path.join(ARCO, 'aifs_roll', f"aifs_roll_{tag.replace('_', '')}.npy")]
    for p in cands:
        if valid_shape_npy(p):
            return p
    return None

def collect_pool():
    pool, excluded_arco = ([], [])
    slots_path = os.path.join(ARCO, 'slots_jan_aug_2020.json')
    if not os.path.isfile(slots_path):
        raise FileNotFoundError(slots_path)
    for s in json.load(open(slots_path)):
        init = dt.datetime.fromisoformat(s['init_iso'])
        tag = init.strftime('%Y%m%d_%H')
        ds, hh = (tag[:8], int(tag[9:11]))
        if not '20200101' <= ds <= '20200831':
            continue
        roll = arco_roll_path(tag)
        background = os.path.join(ARCO, 'pangu_background', f'background_roll_{ds}_{hh:02d}.npy')
        if roll is None or not nonempty(background):
            excluded_arco.append({'tag': tag, 'reason': 'missing_aifs_roll' if roll is None else 'missing_pangu_background'})
            continue
        if ds not in days or hh not in hours:
            excluded_arco.append({'tag': tag, 'reason': 'not_in_meta_timeline'})
            continue
        k = days.index(ds) * 4 + hours.index(hh)
        pool.append({'k': int(k), 'ds': ds, 'hh': hh, 'tag': tag, 'datetime': f'{ds[:4]}-{ds[4:6]}-{ds[6:8]}T{hh:02d}', 'path': roll, 'pangu_background': background, 'source': 'arco_2020'})
    n_arco = len(pool)
    n_aifs = 0
    for path in sorted(glob.glob(f'{AIFS_ARCHIVE}/aifs_roll_*.npy')):
        tag = os.path.basename(path)[len('aifs_roll_'):-4]
        ds, hh = parse_tag(tag)
        if not '20200901' <= ds <= '20201231':
            continue
        if ds not in days or hh not in hours:
            continue
        if not valid_shape_npy(path):
            continue
        k = days.index(ds) * 4 + hours.index(hh)
        pool.append({'k': int(k), 'ds': ds, 'hh': int(hh), 'tag': f'{ds}_{hh:02d}', 'datetime': f'{ds[:4]}-{ds[4:6]}-{ds[6:8]}T{int(hh):02d}', 'path': path, 'pangu_background': None, 'source': 'aifs_roll_2020'})
        n_aifs += 1
    pool.sort(key=lambda r: r['k'])
    ks = [r['k'] for r in pool]
    assert len(ks) == len(set(ks)), f'duplicate k in pool: {len(ks) - len(set(ks))}'
    return (pool, n_arco, n_aifs, excluded_arco)
pool, n_arco, n_aifs, excluded_arco = collect_pool()
if SPLIT_TAG == 'full_year_2020':
    train_recs = [r for r in pool if r['ds'] <= '20200630' or '20200901' <= r['ds'] <= '20201031']
    val_recs = [r for r in pool if '20201101' <= r['ds'] <= '20201130']
    test_region = [r for r in pool if r['ds'] >= '20201201']
else:
    train_recs = [r for r in pool if r['ds'] <= '20200531']
    val_recs = [r for r in pool if '20200601' <= r['ds'] <= '20200630']
    test_region = [r for r in pool if '20200701' <= r['ds'] <= '20200831']
tr = {r['k'] for r in train_recs}
va = {r['k'] for r in val_recs}
te = {r['k'] for r in test_region}
assert not tr & va and (not tr & te) and (not va & te), f'split overlap: tr&va={len(tr & va)} tr&te={len(tr & te)} va&te={len(va & te)}'
assert len(train_recs) > 0, 'empty train split'
if SPLIT_TAG == 'full_year_2020':
    assert all((r['ds'] <= '20200630' or '20200901' <= r['ds'] <= '20201031' for r in train_recs))
    assert all(('20201101' <= r['ds'] <= '20201130' for r in val_recs))
else:
    assert all((r['ds'] <= '20200531' for r in train_recs))
    assert all(('20200601' <= r['ds'] <= '20200630' for r in val_recs))
log(f'[pool] total={len(pool)} arco={n_arco} aifs_archive={n_aifs} arco_excluded={len(excluded_arco)}')
log(f'[split] split_tag={SPLIT_TAG} train={len(train_recs)} val={len(val_recs)} test_region_not_used={len(test_region)} overlaps=0')
if train_recs:
    log(f"[split] train range {train_recs[0]['datetime']} .. {train_recs[-1]['datetime']}")
if val_recs:
    log(f"[split] val   range {val_recs[0]['datetime']} .. {val_recs[-1]['datetime']}")
else:
    log('[split] val is EMPTY -> early stopping skipped; final step weights will be used')

def run_rollout(k, aifs6):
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
        pl = model(wf, background_with_drift[min(l, 11)][None], static, lead=l)
        nf = aifs6[l] + pl['increment'].float()
        mses.append(float(torch.mean((nf - tl) ** 2)))
        wf = torch.cat([wf[:, 1:], nf[:, None]], dim=1)
    return mses
best_val, best_state, best_step = (None, None, -1)
do_val = len(val_recs) > 0
t0 = time.time()
for step in range(STEPS):
    try:
        idx = int(rng.integers(len(train_recs)))
        rec_pick = train_recs[idx]
        k, apath = (rec_pick['k'], rec_pick['path'])
        aifs6 = aifs6_of(apath)
        if aifs6.ndim != 4 or aifs6.shape[0] < 12:
            continue
        background_with_drift = torch.cat([aifs6, aifs6 - aifs6[0:1]], dim=1)
        w0 = torch.from_numpy(np.stack([normalized_frame_np(k + d) for d in (-3, -2, -1, 0)]))[None].to(dev)
        wf = w0.clone()
        loss = None
        set_train_mode(True)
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
    params_opt = model.parameters() if MODE == 'stage1' else model.increment_head.parameters()
    torch.nn.utils.clip_grad_norm_(params_opt, 1.0)
    opt.step()
    if (step + 1) % 200 == 0:
        log(f'step {step + 1}/{STEPS} loss {loss.item():.5f} ({(step + 1) / (time.time() - t0):.2f} it/s)')
    if do_val and ((step + 1) % 500 == 0 or step == 0):
        set_train_mode(False)
        with torch.no_grad():
            vs = []
            for r2 in val_recs:
                try:
                    mses = run_rollout(r2['k'], aifs6_of(r2['path']))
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
                if MODE == 'stage1':
                    best_state = {kk: vv.detach().clone() for kk, vv in model.state_dict().items()}
                else:
                    best_state = {kk: vv.detach().clone() for kk, vv in model.increment_head.state_dict().items()}
        set_train_mode(True)
if best_state is not None:
    if MODE == 'stage1':
        model.load_state_dict(best_state)
    else:
        model.increment_head.load_state_dict(best_state)
log(f'[best] step {best_step} val {best_val}')
os.makedirs(os.path.join(CKPTDIR, f'aifs_{MODE}_{SPLIT_TAG}_seed{SEED}'), exist_ok=True)
os.makedirs(LOGDIR, exist_ok=True)
ckpt_path = os.path.join(CKPTDIR, f'aifs_{MODE}_{SPLIT_TAG}_seed{SEED}', 'checkpoint.pt')
log_json = os.path.join(LOGDIR, f'train_{MODE}_{SPLIT_TAG}_{SEED}.json')
out = {'protocol': f'ARCO-2020 strict-chronological AIFS {MODE} ({SPLIT_TAG}); pool=arco2020 Jan-Aug ready aifs_roll+pangu_background + /data/models/aifs Sep-Dec 2020', 'mode': MODE, 'split_tag': SPLIT_TAG, 'seed': SEED, 'steps': STEPS, 'best_step': best_step, 'best_val': best_val, 'n_train': len(train_recs), 'n_val': len(val_recs), 'n_test_not_used': len(test_region), 'train_range': [train_recs[0]['datetime'], train_recs[-1]['datetime']], 'val_range': [val_recs[0]['datetime'], val_recs[-1]['datetime']] if val_recs else None, 'test_not_used_range': [test_region[0]['datetime'], test_region[-1]['datetime']] if test_region else None, 'overlap_train_val': 0, 'overlap_train_test': 0, 'overlap_val_test': 0, 'n_pool_arco': n_arco, 'n_pool_aifs_archive': n_aifs, 'arco_excluded': excluded_arco, 'init_checkpoint': STAGE1_PANGU_FINETUNED if MODE == 'stage1' else stage_ckpt, 'stage1_checkpoint': stage_ckpt if MODE == 'cascade' else None, 'checkpoint': ckpt_path, 'elapsed_s': round(time.time() - t0, 1), 'generated': time.strftime('%Y-%m-%d %H:%M:%S')}
with open(log_json + f'.tmp{os.getpid()}', 'w') as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
os.replace(log_json + f'.tmp{os.getpid()}', log_json)
tmp_ckpt = ckpt_path + f'.tmp{os.getpid()}'
torch.save({'model': model.state_dict(), 'step': best_step, 'best_step': best_step, 'val_best': best_val, 'seed': SEED, 'n_train': len(train_recs), 'n_val': len(val_recs), 'mode': MODE, 'split_tag': SPLIT_TAG, 'steps': STEPS}, tmp_ckpt)
os.replace(tmp_ckpt, ckpt_path)
log(f'[saved] {ckpt_path} best_step={best_step} val={best_val} n_train={len(train_recs)} n_val={len(val_recs)}')
log(f'AIFS-2020-{MODE}-{SPLIT_TAG}-{SEED}-DONE')
