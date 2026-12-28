"""Evaluate AIFS adaptation model families on the December 2020 rollout test set.
Inputs: December 2020 truth, profiles, background forecasts, and checkpoints.
Outputs: eval_december_2020.json, text report, and per-slot totals; Table 2 results."""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import sys
import time
import types
import numpy as np
import torch
from torch import nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train'))
from terrain_backbone import TerrainBackbone
FINAL = '/data/deltacast/era5_archive'
AIFS_DIR = '/data/deltacast/aifs_roll'
PROFILES_DIR = '/data/deltacast/profiles'
LAND = '/data/deltacast/land_surface'
ROOT = os.environ.get('AIFS_ADAPTATION_ROOT', '/data/deltacast/multibackbone/aifs_adaptation')
DEC = ROOT + '/december_2020'
ROCKIES_DATA = '/data/deltacast/rockies/data'
PANGU_BACKGROUND_DEC = DEC + '/pangu_background'
PROFILES_DEC = DEC + '/profiles'
LAND_DEC = DEC + '/land'
TRUTH_DEC_FILE = DEC + '/truth.npy'
VALID_DEC_FILE = DEC + '/truth_valid.npy'
DATA_CHECK = DEC + '/data_check.json'
CKPTDIR = ROOT + '/checkpoints'
LOGDIR = ROOT + '/logs'
OUT_JSON = DEC + '/eval_december_2020.json'
OUT_TXT = DEC + '/eval_december_2020.txt'
OUT_NPZ = DEC + '/per_slot_totals.npz'
LINEAR_ARTIFACTS_NPZ = ROOT + '/aifs_linear_weights.npz'
LINEAR_PANGU_FILE = '/data/deltacast/baseline/static_fit.npz'
SEP_NOV_LINEAR_FILE = '/data/deltacast/transfer_linear/aifs_linear_weights.npz'
BLEND_REFERENCE = '/data/deltacast/blend_reference/per_slot_totals.npz'
EXISTING_EVAL_NPZ = ROOT + '/per_slot_totals.npz'
STAGE1_PANGU_FINETUNED = '/root/deltacast/checkpoints/stage1_pangu_finetuned/checkpoint.pt'
SEEDS = [1701, 2701, 3701]
RK = 12
NP = 121 * 121
START_DEC = dt.datetime(2020, 9, 1, 0)
T_GRID = 492
REFERENCE_CHECKPOINTS = [f'/root/deltacast/checkpoints/aifs_full_{s}/checkpoint.pt' for s in SEEDS] + [f'/root/deltacast/checkpoints/aifs_finetune_{s}/checkpoint.pt' for s in SEEDS] + [f'/root/deltacast/checkpoints/aifs_cascade_stage1_{s}/checkpoint.pt' for s in SEEDS]
LVARS = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
TRUTH_CH = ['t850', 'u850', 'v850', 'q850', 'z500', 'z1000']
ap = argparse.ArgumentParser(description='Evaluate AIFS adaptation model families on the December 2020 rollout test set.')
ap.add_argument('--threads', type=int, default=16, help='CPU thread count')
ap.add_argument('--final', action='store_true', help='mark final output labels only')
ap.add_argument('--B', type=int, default=1000, help='bootstrap resamples')
ap.add_argument('--rng', type=int, default=20261219, help='random seed')
args = ap.parse_args()
B = int(args.B)
RNG_SEED = int(args.rng)
torch.set_num_threads(args.threads)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass
os.makedirs(DEC, exist_ok=True)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def load_cpu_eval_common():
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval_common.py'), encoding='utf-8').read()
    assert 'DEV = "cuda"' in src
    src = src.replace('DEV = "cuda"', 'DEV = "cpu"', 1)
    mod = types.ModuleType('eval_common_cpu')
    mod.__file__ = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval_common.py')
    sys.modules['eval_common_cpu'] = mod
    exec(compile(src, 'eval_common_cpu', 'exec'), mod.__dict__)
    return mod
meta = json.load(open(f'{FINAL}/meta_five_year.json'))
norm = json.load(open(f'{FINAL}/norm_five_year.json'))
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
CH = np.load(f'{FINAL}/all_data_five_year.npy', mmap_mode='r')
mu64 = np.asarray(norm['mu'], np.float64).reshape(6, 1, 1)
sd64 = np.asarray(norm['sd'], np.float64).reshape(6, 1, 1)
mu_np = np.asarray(norm['mu'], np.float32).reshape(6, 1, 1)
sd_np = np.asarray(norm['sd'], np.float32).reshape(6, 1, 1)
mu_t = torch.tensor(norm['mu'], dtype=torch.float32).view(6, 1, 1)
sd_t = torch.tensor(norm['sd'], dtype=torch.float32).view(6, 1, 1)
ONES = np.ones((1, NP), np.float64)
TRUTH_DEC = np.load(TRUTH_DEC_FILE, mmap_mode='r')
VALID_DEC = np.load(VALID_DEC_FILE).astype(bool)
assert tuple(TRUTH_DEC.shape) == (T_GRID, 6, 121, 121), TRUTH_DEC.shape
assert tuple(VALID_DEC.shape) == (T_GRID,), VALID_DEC.shape
log(f'loaded december_2020 truth {TRUTH_DEC.shape} valid_steps={int(VALID_DEC.sum())}/{T_GRID} (timeline START=2020-09-01T00, 6h grid like rockies/data)')

def dt_str(ds, hh):
    return f'{ds[:4]}-{ds[4:6]}-{ds[6:8]}T{int(hh):02d}'

def december_step_index(ds, hh):
    t = dt.datetime(int(ds[:4]), int(ds[4:6]), int(ds[6:8]), int(hh))
    d = (t - START_DEC).total_seconds()
    assert int(d) % 21600 == 0, (ds, hh, d)
    return int(d // 21600)

def collect_recs(dirpath):
    recs = []
    for f in sorted(glob.glob(f'{dirpath}/aifs_roll_*.npy')):
        tag = os.path.basename(f)[len('aifs_roll_'):-4]
        ds, hh = (tag[:8], int(tag[8:10]))
        assert ds in days, f'date {ds} not in meta days'
        assert hh in hours, f'hour {hh} not in meta hours'
        k5 = days.index(ds) * 4 + hours.index(hh)
        kd = december_step_index(ds, hh)
        recs.append({'tag': tag, 'k5': int(k5), 'kd': int(kd), 'ds': ds, 'hh': int(hh), 'datetime': dt_str(ds, hh), 'path': f})
    return recs

def truth_at_december_step(kd):
    if kd < 0 or kd >= T_GRID:
        return None
    if not VALID_DEC[kd]:
        return None
    a = np.asarray(TRUTH_DEC[kd], np.float64)
    if not np.isfinite(a).all():
        return None
    return a

def normalized_truth_december_2020(kd):
    return (np.asarray(TRUTH_DEC[kd], np.float32) - mu_np) / sd_np

def normalized_truth_december_2020_tensor(kd):
    return (torch.from_numpy(np.ascontiguousarray(TRUTH_DEC[kd])).float() - mu_t) / sd_t
allrecs = collect_recs(AIFS_DIR)
train_recs = [r for r in allrecs if r['ds'] <= '20201031']
val_recs = [r for r in allrecs if '20201101' <= r['ds'] <= '20201130']
dec_recs = [r for r in allrecs if r['ds'] >= '20201201']
log(f'AIFS recs: total={len(allrecs)} train={len(train_recs)} val={len(val_recs)} dec_archive={len(dec_recs)}')
assert len(train_recs) == 205 and len(val_recs) == 83 and (len(dec_recs) == 62)
assert len(set((r['tag'] for r in allrecs))) == len(allrecs)
assert len(set((r['kd'] for r in allrecs))) == len(allrecs)
test_recs, excluded = ([], [])
for r in dec_recs:
    kd = r['kd']
    hist_ok = all((truth_at_december_step(kd + d) is not None for d in (-3, -2, -1, 0)))
    leads_ok = [truth_at_december_step(kd + 1 + l) is not None for l in range(RK)]
    if hist_ok and all(leads_ok):
        test_recs.append(r)
    else:
        excluded.append({'tag': r['tag'], 'datetime': r['datetime'], 'kd': int(kd), 'hist_ok': bool(hist_ok), 'leads_ok': leads_ok, 'n_valid_leads': int(sum(leads_ok)), 'reason': 'history' if not hist_ok else f'leads={sum(leads_ok)}'})
test_ks = [r['kd'] for r in test_recs]
test_tags = [r['tag'] for r in test_recs]
n_test = len(test_recs)
log(f"test filter: dec_archive={len(dec_recs)} -> history+12leads december_2020-valid={n_test}; excluded={[(e['tag'], e['reason']) for e in excluded]}")
assert n_test > 0
splits_rockies = json.load(open(f'{ROCKIES_DATA}/splits.json'))
assert sorted(test_tags) == sorted(splits_rockies['test']), ('december_2020 test slots differ from splits.json test', set(test_tags) ^ set(splits_rockies['test']))
assert len(set(test_tags) & set((r['tag'] for r in train_recs))) == 0
assert len(set(test_tags) & set((r['tag'] for r in val_recs))) == 0
assert len(set((r['tag'] for r in train_recs)) & set((r['tag'] for r in val_recs))) == 0
assert all((r['ds'] <= '20201031' for r in train_recs))
assert all(('20201101' <= r['ds'] <= '20201130' for r in val_recs))
assert all((r['ds'] >= '20201201' for r in test_recs))
missing_art = []
for r in test_recs:
    tag, ds, hh = (r['tag'], r['ds'], r['hh'])
    req = [f'{PROFILES_DEC}/profile_{tag}.npy', f'{LAND_DEC}/land_{tag}.npy', f'{PANGU_BACKGROUND_DEC}/background_roll_{ds}_{hh:02d}.npy']
    for p in req:
        if not os.path.exists(p):
            missing_art.append(p)
if missing_art:
    raise FileNotFoundError(f'december_2020 artifacts missing ({len(missing_art)}): {missing_art[:10]}; run prepare_december_2020_data.py and pangu_background_december_2020.py first')
profiles_source = {}
profiles_existing_count = 0
for r in test_recs:
    tag, ds, hh = (r['tag'], r['ds'], r['hh'])
    profiles_path = f'{PROFILES_DIR}/profile_{ds}_{hh:02d}.npy'
    use13 = False
    if os.path.exists(profiles_path):
        try:
            z = np.load(profiles_path, mmap_mode='r')
            use13 = tuple(z.shape) == (2, 13, 121, 121) and bool(np.isfinite(z).all())
        except Exception:
            use13 = False
    profiles_source[tag] = profiles_path if use13 else f'{PROFILES_DEC}/profile_{tag}.npy'
    if use13:
        profiles_existing_count += 1
    if not os.path.exists(profiles_source[tag]):
        raise FileNotFoundError(f'profiles source missing for {tag}: {profiles_source[tag]}')
log(f'profiles source: existing_profiles={profiles_existing_count} december_2020_profiles={n_test - profiles_existing_count} (all {n_test} slots)')
art_checked = {'profiles': 0, 'land': 0, 'pangu_background': 0, 'profiles_src': 0}
for r in test_recs:
    tag, ds, hh = (r['tag'], r['ds'], r['hh'])
    a = np.load(f'{PROFILES_DEC}/profile_{tag}.npy', mmap_mode='r')
    assert tuple(a.shape) == (2, 13, 121, 121) and bool(np.isfinite(a).all()), f'bad december_2020 profiles {tag}'
    art_checked['profiles'] += 1
    b = np.load(f'{LAND_DEC}/land_{tag}.npy', mmap_mode='r')
    assert tuple(b.shape) == (8, 121, 121) and bool(np.isfinite(b[[0, 1, 4, 5]]).all()), f'bad december_2020 land {tag}'
    art_checked['land'] += 1
    c = np.load(f'{PANGU_BACKGROUND_DEC}/background_roll_{ds}_{hh:02d}.npy', mmap_mode='r')
    assert tuple(c.shape) == (12, 6, 121, 121) and bool(np.isfinite(c).all()), f'bad pangu bg {tag}'
    art_checked['pangu_background'] += 1
    d = np.load(profiles_source[tag], mmap_mode='r')
    assert tuple(d.shape) == (2, 13, 121, 121) and bool(np.isfinite(d).all()), f'bad profiles source {tag}'
    art_checked['profiles_src'] += 1
log(f'december_2020 artifact sanity scan ok: {art_checked}')
log('load linear_aifs weights (205-train fit, NOT refitted) ...')
zlin = np.load(LINEAR_ARTIFACTS_NPZ, allow_pickle=True)
W_A = zlin['W13']
lam_A = float(zlin['lam13'])
ntr_A = [int(x) for x in zlin['ntr']]
saved_ks = [int(x) for x in zlin['train_ks']]
exp_ks = [int(r['k5']) for r in train_recs]
linear_ks_match = bool(saved_ks == exp_ks)
if not linear_ks_match:
    log(f'WARNING linear weights train_ks mismatch: saved n={len(saved_ks)} first={saved_ks[:5]} expected first={exp_ks[:5]}')
assert linear_ks_match, 'linear_aifs weights train_ks do not match the 205 train slots'
LINEAR_NPZ_SHA = sha256_of(LINEAR_ARTIFACTS_NPZ)
W_A16 = W_A.reshape(RK, NP, 13, 6).astype(np.float64)
z_linear_pangu = np.load(LINEAR_PANGU_FILE)
W_LINEAR_PANGU = z_linear_pangu['W13'].reshape(RK, NP, 13, 6).astype(np.float64)
lam_linear_pangu = float(z_linear_pangu['lam13'])
W_linear_aifs_sep_nov = np.load(SEP_NOV_LINEAR_FILE)['W13'].reshape(RK, NP, 13, 6).astype(np.float64)
log(f'linear_aifs loaded: shape={W_A.shape} lam={lam_A:.9g} ntr={ntr_A} sha={LINEAR_NPZ_SHA[:12]}; linear_pangu lam={lam_linear_pangu:.9g}')

def lin_field(background_norm, W):
    out = np.empty_like(background_norm)
    for l in range(RK):
        b = background_norm[l]
        f = np.concatenate([b.reshape(6, NP), (b - background_norm[0]).reshape(6, NP), ONES], axis=0).T
        out[l] = (b.reshape(6, NP).T + np.einsum('nf,nfc->nc', f, W[l])).T.reshape(6, 121, 121)
    return out

class DeepHead(nn.Module):

    def __init__(self, cin=128):
        super().__init__()
        self.c1 = nn.Conv2d(cin, 256, 1)
        self.c2 = nn.Conv2d(256, 256, 1)
        self.c3 = nn.Conv2d(256, 6, 1)

    def forward(self, x):
        return self.c3(torch.nn.functional.gelu(self.c2(torch.nn.functional.gelu(self.c1(x)))))

def make_backbone():
    m = TerrainBackbone(history_steps=4, state_channels=6, global_channels=12, static_channels=3, terrain_feature_channels=6, width=128, heads=8, use_sfilm=True, use_terrain_features=False, use_enc1_attn=False, window_bottleneck=True, up_bilinear=True, binned_bins=0, use_lead_film=True)
    m.increment_head = DeepHead(128)
    return m
ckpt_records = {}
loaded_checkpoint_paths = []
ref_ckpt_shas = {p: sha256_of(p) if os.path.exists(p) else None for p in REFERENCE_CHECKPOINTS}
models_roll = {}
for fam, tag in [('stage1', 'aifs_finetune'), ('cascade', 'aifs_cascade')]:
    for s in SEEDS:
        p = f'{CKPTDIR}/{tag}_{s}/checkpoint.pt'
        jp = f"{LOGDIR}/train_{('stage1' if fam == 'stage1' else 'cascade')}_{s}.json"
        if not os.path.exists(p):
            raise FileNotFoundError(f'required checkpoint missing: {p}')
        st = torch.load(p, map_location='cpu', weights_only=False)
        m = make_backbone()
        m.load_state_dict(st['model'], strict=True)
        m.eval()
        meta_j = json.load(open(jp)) if os.path.exists(jp) else None
        if meta_j is not None:
            assert meta_j['n_train'] == 205 and meta_j['n_val'] == 83, meta_j
        rec = {'path': p, 'sha256': sha256_of(p), 'step': int(st.get('step', -1)), 'best_step': int(st.get('best_step', st.get('step', -1))), 'val_best': st.get('val_best'), 'n_train_meta': (meta_j or {}).get('n_train'), 'n_val_meta': (meta_j or {}).get('n_val'), 'train_json': jp if os.path.exists(jp) else None}
        ckpt_records[f"{('aifs_stage1' if fam == 'stage1' else 'aifs_cascade')}_seed{s}"] = rec
        loaded_checkpoint_paths.append(p)
        models_roll[f"{('aifs_stage1' if fam == 'stage1' else 'aifs_cascade')}_seed{s}"] = m
        log(f"loaded {fam} seed={s}: step={rec['step']} sha={rec['sha256'][:12]} n_train={rec['n_train_meta']} n_val={rec['n_val_meta']}")
new_shas = {r['sha256'] for k, r in ckpt_records.items() if k.startswith('aifs_')}
assert not new_shas & {v for v in ref_ckpt_shas.values() if v}, 'checkpoint hash matches a reference checkpoint'
for p in loaded_checkpoint_paths:
    assert p.startswith(CKPTDIR + '/'), p
    assert p not in REFERENCE_CHECKPOINTS
n_tr_days = int(N * 0.7)
zsum = np.zeros((121, 121), 'float64')
zcnt = 0
for di in range(n_tr_days):
    if mask[di] == '1':
        zsum += np.asarray(CH[di, 5, 0], 'float64')
        zcnt += 1
zc_ = (zsum / max(zcnt, 1)).astype('float32')
dem = (zc_ - zc_.mean()) / (zc_.std() + 1e-06)
gy, gx = np.gradient(dem)
static = torch.from_numpy(np.stack([dem, gx * 10, gy * 10]).astype('float32')[None])

def rollout(model, kd, aifs6_t, background_with_drift):
    out = torch.zeros(RK, 6, 121, 121, dtype=torch.float32)
    w0 = torch.from_numpy(np.stack([normalized_truth_december_2020(kd + d) for d in (-3, -2, -1, 0)]))[None]
    wf = w0.clone()
    with torch.no_grad():
        for l in range(RK):
            pl = model(wf, background_with_drift[min(l, 11)][None], static, lead=l)
            nf = aifs6_t[l] + pl['increment'].float()[0]
            out[l] = nf
            wf = torch.cat([wf[:, 1:], nf[None, None]], dim=1)
    return out
log('load eval_common (CPU) + EvalPipeline + static_fit W13 ...')
AC = load_cpu_eval_common()
pipe = AC.EvalPipeline()
log(f'EvalPipeline ready (AC.DEV={AC.DEV}); STATIC from 5y truth first 70% days; LAND_MM 8/8 land_surface')

@torch.no_grad()
def rollout_slot_december_2020(pipe_, rec, profiles_path):
    kd, ds, hh = (rec['kd'], rec['ds'], rec['hh'])
    background_forecast = (torch.from_numpy(np.load(f'{PANGU_BACKGROUND_DEC}/background_roll_{ds}_{hh:02d}.npy')).float() - mu_t[None]) / sd_t[None]
    background_with_drift = torch.cat([background_forecast, background_forecast - background_forecast[0:1]], dim=1)
    directional_barriers, directional_barriers_moisture = zip(*[AC.directional_barrier_from_wind(background_forecast[l, 1], background_forecast[l, 2], background_forecast[l, 3]) for l in range(RK)])
    w0 = torch.stack([normalized_truth_december_2020_tensor(kd + i) for i in (-3, -2, -1, 0)])[None]
    profiles_array = np.load(profiles_path).astype('float32').reshape(26, 121, 121)
    b_raw, valid = AC.land_at(ds, hh)
    profiles_raw = torch.from_numpy(profiles_array)
    wf = w0.clone()
    incs = []
    for l in range(RK):
        pl = pipe_.stage1_model(wf, background_with_drift[min(l, 11)][None], AC.STATIC, lead=l, directional_barrier=directional_barriers[min(l, 11)][None], directional_barrier_moisture=directional_barriers_moisture[min(l, 11)][None])
        inc = pl['increment'].float()
        if inc.dim() == 4:
            inc = inc[0]
        incs.append(inc)
        wf = torch.cat([wf[:, 1:], (background_forecast[min(l, 11)] + inc)[None, None]], dim=1)
    incs = torch.stack(incs)
    preds = {'pangu': background_forecast, 'stage1': background_forecast + incs}
    for s in AC.SEEDS:
        ckm = pipe_.ckmeta[s]
        profiles = (profiles_raw - ckm['profiles_mean']) / ckm['profiles_std']
        bn = np.nan_to_num((np.nan_to_num(b_raw) - ckm['lm']) / ckm['ls'], nan=0.0).astype('float32')
        land = torch.from_numpy(np.concatenate([bn, valid[None]], 0))
        plist = []
        for l in range(RK):
            d1l = incs[min(l, 11)][None]
            background = background_forecast[min(l, 11)][None]
            d2 = pipe_.heads[s](torch.cat([d1l, background, profiles[None], land[None]], dim=1))[0]
            plist.append((background + d1l)[0] + d2)
        preds[f's{s}'] = torch.stack(plist)
    truth_norm = torch.stack([normalized_truth_december_2020_tensor(kd + 1 + l) for l in range(RK)])
    return {'k': kd, 'ds': ds, 'hh': hh, 'bg6': background_forecast, 'incs': incs, 'preds': preds, 'truth_norm': truth_norm}
MODEL_NAMES = ['pangu', 'linear_pangu', 'deltacast_pangu_ens', 'blend_linear_pangu', 'aifs_backbone', 'linear_aifs', 'linear_aifs_sep_nov_fit_compare_only', 'aifs_stage1_seed1701', 'aifs_stage1_seed2701', 'aifs_stage1_seed3701', 'deltacast_aifs_stage1', 'blend_linear_aifs_stage1', 'aifs_cascade_seed1701', 'aifs_cascade_seed2701', 'aifs_cascade_seed3701', 'deltacast_aifs_cascade', 'blend_linear_aifs_cascade'] + ['avg_three', 'sensitivity_avg_pangu_aifs', 'sensitivity_avg_blend_aifs', 'sensitivity_avg_three', 'avg_pangu_aifs', 'avg_blend_aifs', 'avg_pangu_aifs_stage1']
E = {m: np.zeros((n_test, RK), np.float64) for m in MODEL_NAMES}
log(f'rolling out {n_test}  Dec-2020 test slots on CPU ...')
t0 = time.time()
truth_diff_max = 0.0
for i, rec in enumerate(test_recs):
    kd, ds, hh = (rec['kd'], rec['ds'], rec['hh'])
    raw = np.load(rec['path'])
    aifs6_np32 = (raw.astype(np.float32) - mu_np[None]) / sd_np[None]
    aifs6_t = torch.from_numpy(aifs6_np32)
    background_with_drift = torch.cat([aifs6_t, aifs6_t - aifs6_t[0:1]], dim=1)
    aifs6_f64 = (raw.astype(np.float64) - mu64[None]) / sd64[None]
    truth64 = np.empty((RK, 6, 121, 121), np.float64)
    for l in range(RK):
        tr = truth_at_december_step(kd + 1 + l)
        assert tr is not None
        truth64[l] = (tr - mu64) / sd64
    prec = rollout_slot_december_2020(pipe, rec, profiles_source[rec['tag']])
    truth_p = prec['truth_norm'].double().cpu().numpy()
    truth_diff_max = max(truth_diff_max, float(np.abs(truth_p - truth64).max()))
    pangu = prec['bg6'].double().cpu().numpy()
    preds = prec['preds']
    ens_t = (preds['s1701'] + preds['s2701'] + preds['s3701']) / 3.0
    deltacast_pangu_ens = ens_t.double().cpu().numpy()
    background_norm_pangu = (np.load(f'{PANGU_BACKGROUND_DEC}/background_roll_{ds}_{hh:02d}.npy').astype(np.float64) - mu64[None]) / sd64[None]
    linear_pangu = lin_field(background_norm_pangu, W_LINEAR_PANGU)
    blend_linear_pangu = 0.5 * linear_pangu + 0.5 * deltacast_pangu_ens
    linear_aifs = lin_field(aifs6_f64, W_A16)
    linear_aifs_ref = lin_field(aifs6_f64, W_linear_aifs_sep_nov)
    P = {'pangu': pangu, 'linear_pangu': linear_pangu, 'deltacast_pangu_ens': deltacast_pangu_ens, 'blend_linear_pangu': blend_linear_pangu, 'aifs_backbone': aifs6_f64, 'linear_aifs': linear_aifs, 'linear_aifs_sep_nov_fit_compare_only': linear_aifs_ref}
    for s in SEEDS:
        P[f'aifs_stage1_seed{s}'] = rollout(models_roll[f'aifs_stage1_seed{s}'], kd, aifs6_t, background_with_drift).double().numpy()
        P[f'aifs_cascade_seed{s}'] = rollout(models_roll[f'aifs_cascade_seed{s}'], kd, aifs6_t, background_with_drift).double().numpy()
    P['deltacast_aifs_stage1'] = np.mean([P[f'aifs_stage1_seed{s}'] for s in SEEDS], axis=0)
    P['deltacast_aifs_cascade'] = np.mean([P[f'aifs_cascade_seed{s}'] for s in SEEDS], axis=0)
    P['blend_linear_aifs_stage1'] = 0.5 * linear_aifs + 0.5 * P['deltacast_aifs_stage1']
    P['blend_linear_aifs_cascade'] = 0.5 * linear_aifs + 0.5 * P['deltacast_aifs_cascade']
    P['avg_three'] = (P['deltacast_pangu_ens'] + P['deltacast_aifs_cascade'] + P['linear_pangu']) / 3.0
    P['sensitivity_avg_pangu_aifs'] = 0.5 * P['deltacast_pangu_ens'] + 0.5 * P['deltacast_aifs_cascade']
    P['sensitivity_avg_blend_aifs'] = 0.5 * P['blend_linear_pangu'] + 0.5 * P['blend_linear_aifs_cascade']
    P['sensitivity_avg_three'] = (P['deltacast_pangu_ens'] + P['deltacast_aifs_cascade'] + P['linear_aifs']) / 3.0
    P['avg_pangu_aifs'] = 0.5 * P['deltacast_pangu_ens'] + 0.5 * P['deltacast_aifs_cascade']
    P['avg_blend_aifs'] = 0.5 * P['blend_linear_pangu'] + 0.5 * P['deltacast_aifs_cascade']
    P['avg_pangu_aifs_stage1'] = 0.5 * P['deltacast_pangu_ens'] + 0.5 * P['deltacast_aifs_stage1']
    for m in MODEL_NAMES:
        pred = P[m]
        assert pred.shape == (RK, 6, 121, 121) and np.isfinite(pred).all(), f'non-finite pred {m}'
        err = pred - truth64
        E[m][i] = np.square(err).mean(axis=(1, 2, 3))
    assert np.isfinite(E['avg_three'][i]).all()
    del P, aifs6_t, background_with_drift, truth64, prec, pangu, ens_t, deltacast_pangu_ens, background_norm_pangu, linear_pangu, blend_linear_pangu, linear_aifs, linear_aifs_ref
    if (i + 1) % 5 == 0 or i + 1 == n_test:
        el = time.time() - t0
        log(f'  test {i + 1}/{n_test} ({el:.0f}s, eta {(n_test - i - 1) * el / (i + 1):.0f}s)')
log(f'rollouts + errors done ({time.time() - t0:.0f}s); max |Pangu truth - CH truth| = {truth_diff_max:.3e}')
assert np.isfinite(E['avg_three']).all() and all((np.isfinite(E[m]).all() for m in MODEL_NAMES))
PANGU_ONLY = ['pangu', 'linear_pangu', 'deltacast_pangu_ens', 'blend_linear_pangu']
AIFS_ONLY = ['aifs_backbone', 'linear_aifs', 'deltacast_aifs_stage1', 'deltacast_aifs_cascade', 'blend_linear_aifs_stage1', 'blend_linear_aifs_cascade'] + [f'{fam}_seed{s}' for fam in ('aifs_stage1', 'aifs_cascade') for s in SEEDS]
SINGLE_BB = PANGU_ONLY + AIFS_ONLY
MULTI_BB = ['avg_three', 'sensitivity_avg_pangu_aifs', 'sensitivity_avg_blend_aifs', 'sensitivity_avg_three', 'avg_pangu_aifs', 'avg_blend_aifs', 'avg_pangu_aifs_stage1']
assert set(SINGLE_BB) | set(MULTI_BB) | {'linear_aifs_sep_nov_fit_compare_only'} == set(MODEL_NAMES)
V = np.ones((n_test, RK), bool)

def stats_from_E(Emat, idx=None):
    if idx is None:
        e, v = (Emat, V)
    else:
        e, v = (Emat[idx], V[idx])
    cnt = v.sum(0)
    mse_l = np.where(v, e, 0.0).sum(0) / np.maximum(cnt, 1)
    rmse_l = np.sqrt(mse_l)
    return (float(np.sqrt(mse_l.sum())), rmse_l, cnt)

def boot_direct(Emat, idx, bidx):
    e, v = (Emat[idx], V[idx])
    e0 = np.where(v, e, 0.0)
    s = e0[bidx].sum(axis=1)
    c = v[bidx].sum(axis=1).astype(np.float64)
    mse = s / np.maximum(c, 1.0)
    return (np.sqrt(mse.sum(axis=1)), np.sqrt(mse))
all_idx = np.arange(n_test)
rng = np.random.default_rng(RNG_SEED)
bidx = rng.integers(0, n_test, size=(B, n_test), dtype=np.int64)
bb_pangu_pool, bb_pangu_lead, _ = stats_from_E(E['pangu'])
bb_aifs_pool, bb_aifs_lead, _ = stats_from_E(E['aifs_backbone'])
blocks = {}
BOOT = {}
for m in MODEL_NAMES:
    p, rl, cnt = stats_from_E(E[m])
    pb, rlb = boot_direct(E[m], all_idx, bidx)
    red_p = (1 - p / bb_pangu_pool) * 100.0
    red_a = (1 - p / bb_aifs_pool) * 100.0
    blocks[m] = {'pooled_rmse': round(float(p), 6), 'per_lead_rmse': [round(float(x), 6) for x in rl], 'red_vs_pangu_pct': round(float(red_p), 3), 'red_vs_aifs_pct': round(float(red_a), 3), 'per_lead_red_vs_pangu_pct': [round(float((1 - a / b) * 100.0), 3) for a, b in zip(rl, bb_pangu_lead)], 'all12_leads_pos_vs_pangu': bool(np.all((1 - rl / bb_pangu_lead) * 100.0 > 0)), 'per_slot_total': [round(float(x), 6) for x in np.sqrt(E[m].sum(axis=1))]}
    BOOT[m] = (pb, rlb)
bb_pangu_pb, bb_pangu_rlb = BOOT['pangu']
bb_aifs_pb, bb_aifs_rlb = BOOT['aifs_backbone']
for m in MODEL_NAMES:
    pb, rlb = BOOT[m]
    red_p_b = (1 - pb / bb_pangu_pb) * 100.0
    red_a_b = (1 - pb / bb_aifs_pb) * 100.0
    red_l_p = (1 - rlb / bb_pangu_rlb) * 100.0
    blocks[m]['red_vs_pangu_ci95'] = [round(float(np.percentile(red_p_b, 2.5)), 3), round(float(np.percentile(red_p_b, 97.5)), 3)]
    blocks[m]['red_vs_aifs_ci95'] = [round(float(np.percentile(red_a_b, 2.5)), 3), round(float(np.percentile(red_a_b, 97.5)), 3)]
    blocks[m]['pooled_rmse_ci95'] = [round(float(np.percentile(pb, 2.5)), 6), round(float(np.percentile(pb, 97.5)), 6)]
    blocks[m]['per_lead_red_vs_pangu_ci95'] = [[round(float(np.percentile(red_l_p[:, l], 2.5)), 3), round(float(np.percentile(red_l_p[:, l], 97.5)), 3)] for l in range(RK)]

def best_of(cands):
    return min(cands, key=lambda m: blocks[m]['pooled_rmse'])
best_single = best_of(SINGLE_BB)
best_pangu = best_of(PANGU_ONLY)
best_aifs = best_of(AIFS_ONLY)

def compare(a, b):
    pba, rlba = BOOT[a]
    pbb, rlbb = BOOT[b]
    d_red_p = (1 - pba / bb_pangu_pb - (1 - pbb / bb_pangu_pb)) * 100.0
    d_red_a = (1 - pba / bb_aifs_pb - (1 - pbb / bb_aifs_pb)) * 100.0
    d_rmse = pbb - pba
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]
    ci6 = lambda x: [round(float(np.percentile(x, 2.5)), 6), round(float(np.percentile(x, 97.5)), 6)]
    return {'delta_red_pp_vs_pangu': round(blocks[a]['red_vs_pangu_pct'] - blocks[b]['red_vs_pangu_pct'], 3), 'delta_red_pp_vs_pangu_ci95': ci(d_red_p), 'delta_red_pp_vs_aifs': round(blocks[a]['red_vs_aifs_pct'] - blocks[b]['red_vs_aifs_pct'], 3), 'delta_red_pp_vs_aifs_ci95': ci(d_red_a), 'delta_rmse': round(blocks[b]['pooled_rmse'] - blocks[a]['pooled_rmse'], 6), 'delta_rmse_ci95': ci6(d_rmse), 'frac_delta_red_vs_pangu_gt0': round(float((d_red_p > 0).mean()), 3)}
comparisons = {'avg_three_vs_best_single_backbone': {'best_single_backbone': best_single, **compare('avg_three', best_single)}, 'avg_three_vs_best_pangu_only': {'best_pangu_only': best_pangu, **compare('avg_three', best_pangu)}, 'avg_three_vs_best_aifs_only': {'best_aifs_only': best_aifs, **compare('avg_three', best_aifs)}}
for cand in SINGLE_BB:
    comparisons[f'avg_three_vs_{cand}'] = compare('avg_three', cand)
AVG_CANDIDATES = ['deltacast_pangu_ens', 'blend_linear_pangu', 'deltacast_aifs_cascade', 'deltacast_aifs_stage1', 'aifs_backbone', 'pangu']
comparisons['avg_pangu_aifs_vs_best_single_backbone'] = {'best_single_backbone': best_single, **compare('avg_pangu_aifs', best_single)}
for cand in AVG_CANDIDATES:
    comparisons[f'avg_pangu_aifs_vs_{cand}'] = compare('avg_pangu_aifs', cand)
c_best = comparisons['avg_three_vs_best_single_backbone']
criterion_pass_pangu = bool(c_best['delta_red_pp_vs_pangu'] >= 1.0 and c_best['delta_red_pp_vs_pangu_ci95'][0] > 0)
criterion_pass_aifs = bool(c_best['delta_red_pp_vs_aifs'] >= 1.0 and c_best['delta_red_pp_vs_aifs_ci95'][0] > 0)
criterion_verdict = {'criterion': 'avg_three point reduction exceeds best single-backbone system by >= +1.0pp AND paired bootstrap CI of delta reduction strictly positive (B=1000, rng=20261219, slot-level).', 'primary_denominator': 'Pangu backbone (pangu; same denominator for all systems)', 'best_single_backbone': best_single, 'best_single_pooled_rmse': blocks[best_single]['pooled_rmse'], 'best_single_red_vs_pangu_pct': blocks[best_single]['red_vs_pangu_pct'], 'avg_three_pooled_rmse': blocks['avg_three']['pooled_rmse'], 'avg_three_red_vs_pangu_pct': blocks['avg_three']['red_vs_pangu_pct'], 'delta_red_pp_vs_pangu': c_best['delta_red_pp_vs_pangu'], 'delta_red_pp_vs_pangu_ci95': c_best['delta_red_pp_vs_pangu_ci95'], 'delta_red_pp_vs_aifs': c_best['delta_red_pp_vs_aifs'], 'delta_red_pp_vs_aifs_ci95': c_best['delta_red_pp_vs_aifs_ci95'], 'delta_rmse': c_best['delta_rmse'], 'delta_rmse_ci95': c_best['delta_rmse_ci95'], 'criterion_pass_primary_pangu_denominator': criterion_pass_pangu, 'criterion_pass_secondary_aifs_denominator': criterion_pass_aifs, 'note': f'n_test={n_test} strictly-forward Dec-2020 slots; no test-time weight/variant selection.'}
months = sorted(set((r['ds'][:6] for r in test_recs)))
monthly = {}
for mo in months:
    idx = np.array([i for i, r in enumerate(test_recs) if r['ds'][:6] == mo], dtype=np.int64)
    pm = {}
    bp, _, _ = stats_from_E(E['pangu'], idx)
    ba, _, _ = stats_from_E(E['aifs_backbone'], idx)
    for m in MODEL_NAMES:
        p, rl, _ = stats_from_E(E[m], idx)
        pm[m] = {'pooled_rmse': round(float(p), 6), 'red_vs_pangu_pct': round(float((1 - p / bp) * 100.0), 3), 'red_vs_aifs_pct': round(float((1 - p / ba) * 100.0), 3)}
    monthly[mo] = {'n': int(len(idx)), 'models': pm}
seed_mean_metrics = {}
for fam, base, seeds_names in [('aifs_stage1', 'aifs_stage1', [f'aifs_stage1_seed{s}' for s in SEEDS]), ('aifs_cascade', 'aifs_cascade', [f'aifs_cascade_seed{s}' for s in SEEDS])]:
    seed_mean_metrics[fam] = {'pooled_rmse_mean': round(float(np.mean([blocks[n]['pooled_rmse'] for n in seeds_names])), 6), 'red_vs_pangu_mean_pct': round(float(np.mean([blocks[n]['red_vs_pangu_pct'] for n in seeds_names])), 3), 'red_vs_aifs_mean_pct': round(float(np.mean([blocks[n]['red_vs_aifs_pct'] for n in seeds_names])), 3), 'per_seed_pooled': {n: blocks[n]['pooled_rmse'] for n in seeds_names}, 'per_seed_red_vs_pangu': {n: blocks[n]['red_vs_pangu_pct'] for n in seeds_names}}
sc = {'pass': True, 'items': {}}
split_item = {'train_n': len(train_recs), 'train_range': [train_recs[0]['datetime'], train_recs[-1]['datetime']], 'val_n': len(val_recs), 'val_range': [val_recs[0]['datetime'], val_recs[-1]['datetime']], 'dec_archive_n': len(dec_recs), 'dec_archive_range': [dec_recs[0]['datetime'], dec_recs[-1]['datetime']], 'history_and_12lead_valid_n': n_test, 'test_n': n_test, 'test_range': [test_recs[0]['datetime'], test_recs[-1]['datetime']], 'test_times': [r['datetime'] for r in test_recs], 'test_tags': test_tags, 'test_ks_december_2020': test_ks, 'test_ks_5y': [r['k5'] for r in test_recs], 'overlap_train_test': 0, 'overlap_val_test': 0, 'overlap_train_val': 0, 'excluded_dec_archive': excluded, 'note': 'train=2020-09-01..10-31 (205), val=2020-11-01..11-30 (83), test=Dec 2020 archive 62 filtered to 4 history + 12 leads valid in december_2020 truth -> 60; december_2020 truth timeline START=2020-09-01T00, 492 steps, 6h.'}
sc['items']['split_disjoint'] = {'pass': True, **split_item}
ref_shas = {k: v for k, v in ref_ckpt_shas.items()}
ck_item = {'new_checkpoints': ckpt_records, 'loaded_checkpoint_paths': loaded_checkpoint_paths, 'reference_aifs_checkpoints_not_used': REFERENCE_CHECKPOINTS, 'reference_aifs_checkpoint_sha256': ref_shas, 'new_vs_reference_sha_disjoint': bool(not new_shas & {v for v in ref_shas.values() if v}), 'new_checkpoints_under_main_root': all((p.startswith(CKPTDIR + '/') for p in loaded_checkpoint_paths))}
ck_item['pass'] = bool(ck_item['new_vs_reference_sha_disjoint'] and ck_item['new_checkpoints_under_main_root'])
sc['items']['checkpoint_separation'] = ck_item
sc['pass'] = sc['pass'] and ck_item['pass']
lw_item = {'path': LINEAR_ARTIFACTS_NPZ, 'sha256': LINEAR_NPZ_SHA, 'train_slots_n': len(train_recs), 'valid_slots_per_lead': ntr_A, 'lambda_linear_ridge': lam_A, 'w13_shape': list(W_A.shape), 'train_ks_match_current_train_recs': bool(linear_ks_match), 'role': 'existing linear_aifs fit on the 205 train slots (loaded, NOT refitted during december_2020 eval)', 'linear_pangu_W13_lambda': lam_linear_pangu, 'linear_pangu_sha256': sha256_of(LINEAR_PANGU_FILE)}
lw_item['pass'] = bool(linear_ks_match and len(saved_ks) == 205)
sc['items']['linear_aifs_autumn_fit'] = lw_item
sc['pass'] = sc['pass'] and lw_item['pass']
dc_item = {'path': DATA_CHECK}
try:
    dc = json.load(open(DATA_CHECK))
    tc = dc.get('truth_cross_check', {})
    dc_slots = dc.get('slots', {}).get('test', [])
    dc_item.update({'present': True, 'truth_cross_check_pass': bool(tc.get('pass')), 'truth_max_abs_diff': tc.get('max_abs_diff'), 'truth_overlap_times': tc.get('n_overlap_times'), 'truth_both_finite_times': tc.get('n_both_finite_times'), 'truth_missing_in_december_2020_times': tc.get('n_missing_in_december_2020_times'), 'land_max_abs_diff': dc.get('land_cross_check', {}).get('max_abs_diff'), 'profiles_max_abs_diff': dc.get('profiles_cross_check', {}).get('max_abs_diff'), 'truth_valid_steps': dc.get('timeline', {}).get('valid_steps'), 'slots_match_current_test': bool(list(dc_slots) == test_tags), 'data_check_pass': bool(dc.get('pass'))})
    dc_item['pass'] = bool(dc_item['truth_cross_check_pass'] and dc_item['slots_match_current_test'] and dc_item['data_check_pass'])
except Exception as e:
    dc_item['error'] = repr(e)
    dc_item['pass'] = False
sc['items']['december_2020_data_check'] = dc_item
sc['pass'] = sc['pass'] and bool(dc_item.get('pass', False))
da_item = {'truth_file': TRUTH_DEC_FILE, 'pangu_background_dir': PANGU_BACKGROUND_DEC, 'profiles_source_counts': {'existing_profiles': profiles_existing_count, 'december_2020_profiles': n_test - profiles_existing_count}, 'land_source': '/data/deltacast/land_surface 8/8 vars via eval_common.EvalPipeline (as in the main evaluation)', 'december_2020_land_artifact': LAND_DEC + ' (8ch artifact with 4/8 vars available, 4 NaN; cross-checked vs land_surface, not fed to model)', 'artifact_sanity_scan': art_checked, 'pass': bool(art_checked['profiles'] == n_test and art_checked['land'] == n_test and (art_checked['pangu_background'] == n_test) and (art_checked['profiles_src'] == n_test))}
sc['items']['data_availability'] = da_item
sc['pass'] = sc['pass'] and da_item['pass']
pg_check = {'ref_file': BLEND_REFERENCE, 'slots_ref_overlap': 0}
try:
    zref = np.load(BLEND_REFERENCE, allow_pickle=True)
    ref_slots = [int(x) for x in zref['slots']]
    pos = {k: i for i, k in enumerate(ref_slots)}
    ref_map = {'pangu': 'total_pangu', 'linear_pangu': 'total_linear_pangu', 'deltacast_pangu_ens': 'total_ensemble3', 'blend_linear_pangu': 'total_H0p5_linear_pangu'}
    m_diffs = {}
    m_pool_ours = {}
    m_pool_ref = {}
    test_k5 = [r['k5'] for r in test_recs]
    pairs = [(i, pos[k5]) for i, k5 in enumerate(test_k5) if k5 in pos]
    pg_check['slots_ref_overlap'] = len(pairs)
    ok_overlap = len(pairs) > 0
    if ok_overlap:
        ours_idx = [i for i, _ in pairs]
        ref_idx = [p for _, p in pairs]
        for m, key in ref_map.items():
            ref_tot = np.asarray(zref[key], np.float64)[ref_idx]
            ours_tot = np.sqrt(E[m].sum(axis=1))[ours_idx]
            m_diffs[m] = float(np.abs(ours_tot - ref_tot).max())
            m_pool_ours[m] = float(np.sqrt((ours_tot ** 2).mean()))
            m_pool_ref[m] = float(np.sqrt((ref_tot ** 2).mean()))
    pg_check.update({'ours_pooled_subset': {k: round(v, 6) for k, v in m_pool_ours.items()}, 'ref_pooled_subset': {k: round(v, 6) for k, v in m_pool_ref.items()}, 'max_abs_diff_per_slot_total': {k: round(v, 6) for k, v in m_diffs.items()}, 'pass_tolerance': 'max per-slot total diff <= 1e-4 and pooled diff <= 1e-4'})
    pg_check['pass'] = bool(ok_overlap and all((v <= 0.0001 for v in m_diffs.values())) and all((abs(m_pool_ours[k] - m_pool_ref[k]) <= 0.0001 for k in ref_map)))
    pg_check['truth_max_abs_diff_vs_eval_common'] = float(truth_diff_max)
except Exception as e:
    pg_check['error'] = repr(e)
    pg_check['pass'] = False
sc['items']['pangu_reproduction_vs_reference'] = pg_check
sc['pass'] = sc['pass'] and bool(pg_check.get('pass', False))
cont = {'ref_file': EXISTING_EVAL_NPZ, 'slots_overlap_5y': 0}
try:
    if not os.path.exists(EXISTING_EVAL_NPZ):
        raise FileNotFoundError(f'missing {EXISTING_EVAL_NPZ}')
    z_linear_aifs_sep_nov = np.load(EXISTING_EVAL_NPZ, allow_pickle=True)
    ref_slots = [int(x) for x in z_linear_aifs_sep_nov['slots']]
    ref_names = [str(x) for x in z_linear_aifs_sep_nov['model_names']]
    ref_pos = {k: i for i, k in enumerate(ref_slots)}
    ref_pairs = [(i, ref_pos[r['k5']]) for i, r in enumerate(test_recs) if r['k5'] in ref_pos]
    cont['slots_overlap_5y'] = len(ref_pairs)
    if ref_pairs:
        ref_tot = np.asarray(z_linear_aifs_sep_nov['per_slot_total'], np.float64)
        per_model_max = {}
        for m in MODEL_NAMES:
            if m not in ref_names:
                continue
            oi = ref_names.index(m)
            ref_vals = ref_tot[oi][[p for _, p in ref_pairs]]
            ours_vals = np.sqrt(E[m].sum(axis=1))[[i for i, _ in ref_pairs]]
            per_model_max[m] = float(np.abs(ours_vals - ref_vals).max())
        cont['per_model_max_abs_diff_per_slot_total'] = {k: round(v, 8) for k, v in per_model_max.items()}
        cont['max_abs_diff_all_models'] = float(max(per_model_max.values())) if per_model_max else None
        cont['pass'] = bool(cont['max_abs_diff_all_models'] is not None and cont['max_abs_diff_all_models'] <= 0.001)
    else:
        cont['pass'] = False
except Exception as e:
    cont['error'] = repr(e)
    cont['pass'] = False
sc['items']['continuity_vs_eval_adaptation'] = cont
finite_item = {'all_finite': bool(np.isfinite(E['avg_three']).all() and all((np.isfinite(E[m]).all() for m in MODEL_NAMES))), 'e_l_shapes': {m: list(E[m].shape) for m in ['pangu', 'aifs_backbone', 'avg_three', 'avg_pangu_aifs']}}
finite_item['pass'] = finite_item['all_finite']
sc['items']['all_finite'] = finite_item
sc['pass'] = sc['pass'] and finite_item['pass']
sep_nov_item = {'fitted_on': 'reference 288-slot split (2020-09-01..11-30; includes the November validation month)', 'role': 'comparison only (linear_aifs_sep_nov_fit_compare_only); not used in primary/sensitivity/avg_three metrics', 'sep_nov_train_ks_overlap_new_val': 'see below'}
try:
    z_linear_aifs_sep_nov = np.load(SEP_NOV_LINEAR_FILE, allow_pickle=True)
    ref_ks = set((int(x) for x in z_linear_aifs_sep_nov['train_ks']))
    sep_nov_item['sep_nov_train_ks_overlap_new_val'] = len(ref_ks & set((r['k5'] for r in val_recs)))
    sep_nov_item['sep_nov_train_ks_overlap_new_test'] = len(ref_ks & set((r['k5'] for r in test_recs)))
except Exception as e:
    sep_nov_item['error'] = repr(e)
sc['items']['linear_sep_nov_compare_only'] = sep_nov_item
proto_notes = {'normalization': 'norm_five_year fixed (mu/sd from 2016-01-01..2019-07-01; verified excludes Dec 2020). No statistic is computed from Dec 2020/test.', 'static_prior': 'Static terrain prior identical to existing AIFS scripts: first 70% days of 5y truth (2016-01-01..2019-07-01, mask==1) z1000 mean + gradients; does not use Dec 2020/test.', 'aifs_init': 'train_aifs_finetune initialized from /root/deltacast/checkpoints/stage1_pangu_finetuned/checkpoint.pt; cascade = frozen new stage-1 + fresh zero-init DeepHead.', 'early_stopping': 'validation on Nov 2020 (83 slots) only; test (Dec 2020) not touched in training scripts or checkpoint selection.', 'linear_aifs': 'existing aifs_linear_weights.npz (linear 13-feature closed-form ridge, features [b_norm(6), b_norm-b0_norm(6), 1], lambda=1e-3*mean(trace(XtX))/13) fitted ONLY on the 205 new train slots; loaded, NOT refitted during december_2020 eval; train_ks verified == 205 train slots.', 'linear_pangu': 'baseline/static_fit.npz W13 (fitted on the random-split pool-train slots, rng 1701); NOT selected on 519.', 'avg_three': 'pre-fixed (deltacast_pangu_ens + deltacast_aifs_cascade + linear_pangu)/3, equal weights in normalized domain per slot/lead; deltacast_aifs_cascade = 3-seed field mean of cascade on stage 1.', 'sensitivities': 'sensitivity_avg_pangu_aifs=0.5*deltacast_pangu_ens+0.5*deltacast_aifs_cascade; sensitivity_avg_blend_aifs=0.5*blend_linear_pangu+0.5*blend_linear_aifs_cascade; sensitivity_avg_three=(deltacast_pangu_ens+deltacast_aifs_cascade+linear_aifs)/3; descriptive only, not used to choose main.', 'symmetric_rows': 'avg_pangu_aifs=0.5*deltacast_pangu_ens+0.5*deltacast_aifs_cascade (numerically identical to sensitivity_avg_pangu_aifs); avg_blend_aifs=0.5*blend_linear_pangu+0.5*deltacast_aifs_cascade; avg_pangu_aifs_stage1=0.5*deltacast_pangu_ens+0.5*deltacast_aifs_stage1; pre-fixed explicit symmetric dual-backbone equal-weight rows.', 'december_2020_data': 'december_2020 truth/profiles/land extracted from global ERA5 GRIB via rockies grib_index crop rows 200:321 cols 360:481; truth cross-checked vs all_data_five_year (<1e-3 per data_check.json). pangu_background under december_2020/pangu_background reuses pangu_background when present (symlink) else generated by ONNX (validated vs existing t850_rmse<0.5). temperature and moisture profiles uses existing profiles when present+finite else december_2020/profiles. Land uses existing land_surface 8/8 (same as original EvalPipeline); december_2020/land 4/8 artifact cross-checked but not fed to model.', 'reference_45_bench': 'not used; reference 288/62 AIFS checkpoints not loaded.'}
out = {'meta': {'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'script': os.path.abspath(__file__), 'script_sha256': sha256_of(os.path.abspath(__file__)), 'device': 'cpu', 'root': ROOT, 'out_dir': DEC, 'n_test': n_test, 'full_eval_label': bool(args.final)}, 'protocol': proto_notes, 'split': split_item, 'test_filter': {'dec_archive_n': len(dec_recs), 'history_and_12lead_valid_n': n_test, 'excluded': excluded, 'note': 'december_2020 truth grid: START=2020-09-01T00, T=492'}, 'data_sources': da_item, 'linear_fit': {'train_slots_n': len(train_recs), 'valid_slots_per_lead': ntr_A, 'lambda_linear_ridge': lam_A, 'weights_file': LINEAR_ARTIFACTS_NPZ, 'weights_sha256': LINEAR_NPZ_SHA, 'weights_reused_not_refitted': True, 'sep_nov_compare_only_weights': SEP_NOV_LINEAR_FILE, 'linear_pangu_W13_lambda': lam_linear_pangu}, 'checkpoints': ckpt_records, 'models': blocks, 'monthly': monthly, 'seed_mean_metrics': seed_mean_metrics, 'paired_bootstrap': {'B': B, 'rng_seed': RNG_SEED, 'unit': 'slot', 'paired': True, 'note': 'same B x n_test resample matrix for all models; reductions relative to Pangu backbone and AIFS backbone; avg_pangu_aifs comparisons included.'}, 'comparisons': comparisons, 'best_single_backbone': {'name': best_single, 'candidates': SINGLE_BB, 'best_pangu_only': best_pangu, 'best_aifs_only': best_aifs}, 'criterion_verdict': criterion_verdict, 'per_slot': {'slots': [{'tag': r['tag'], 'k_december_2020': int(r['kd']), 'k_5y': int(r['k5']), 'datetime': r['datetime'], 'n_leads': RK} for r in test_recs], 'total': {m: blocks[m]['per_slot_total'] for m in MODEL_NAMES}}, 'self_check': sc}
lines = []
A = lines.append
A('=' * 112)
A('AIFS DECEMBER EVALUATION (eval_aifs_december.py) -- strictly-forward Dec-2020 test suite')
A('=' * 112)
A(f"Generated: {out['meta']['generated']}   device: CPU   n_test={n_test}   script sha256={out['meta']['script_sha256'][:16]}...")
A('')
A('SPLIT (fixed; timing-forward; reference checkpoints not used)')
A(f"  train: n={len(train_recs)}  {train_recs[0]['datetime']} .. {train_recs[-1]['datetime']}  (2020-09-01..10-31)")
A(f"  val  : n={len(val_recs)}  {val_recs[0]['datetime']} .. {val_recs[-1]['datetime']}  (2020-11-01..11-30, early stopping only)")
A(f'  test : Dec 2020 archive n={len(dec_recs)} -> 4 history + 12 leads valid in december_2020 truth n={n_test}')
A(f"         test range {test_recs[0]['datetime']} .. {test_recs[-1]['datetime']}; n_per_lead={[n_test] * 12}")
A(f"         excluded (dec archive but history/leads incomplete): {len(excluded)}; {[(e['tag'], e['reason']) for e in excluded]}")
A('  overlaps: train&test=0, val&test=0, train&val=0')
A('')
A('DECEMBER_2020 DATA SOURCES')
A(f'  truth/history : {TRUTH_DEC_FILE} (492-step grid START=2020-09-01T00, valid_steps={int(VALID_DEC.sum())})')
A(f'  pangu_background      : {PANGU_BACKGROUND_DEC} (reuse pangu_background + generated missing; validated vs existing)')
A(f'  temperature and moisture profiles       : existing profiles n={profiles_existing_count}, december_2020/profiles n={n_test - profiles_existing_count}')
A(f'  land 8/8      : /data/deltacast/land_surface via eval_common.EvalPipeline (december_2020/land 4/8 artifact not fed to model)')
A(f"  data_check    : truth_max_abs_diff={dc_item.get('truth_max_abs_diff')} truth_both_finite_times={dc_item.get('truth_both_finite_times')} truth_missing_in_december_2020_times={dc_item.get('truth_missing_in_december_2020_times')}")
A('')
A('CHECKPOINTS (under ROOT/checkpoints)')
for k, r in ckpt_records.items():
    if k == 'stage1_pangu_finetuned':
        A(f"  {k:24s} {r['path']} (Pangu-trained init stage, step={r.get('step')}) sha={r['sha256'][:12]}..")
    else:
        A(f"  {k:24s} {r['path']} step={r['step']} best_step={r.get('best_step')} val_best={r.get('val_best')} sha={r['sha256'][:12]}..")
A('')
A('LINEAR FITS')
A(f'  linear_aifs (PRIMARY): existing 13-feature ridge fitted ONLY on new train {len(train_recs)} slots; lambda={lam_A:.8g}; valid/lead={ntr_A}; loaded sha={LINEAR_NPZ_SHA[:12]}.. (not refitted)')
A(f'  linear_pangu (Pangu side): static_fit W13 (random-split train), lambda={lam_linear_pangu:.8g}')
A(f'  linear_aifs_sep_nov_fit_compare_only: reference 288-slot fit (includes validation month) -> comparison row only, NOT primary')
A('')
A('MAIN RESULTS on december_2020 test slots (normalized domain; reductions in %)')
A(f"  {'model':36s} {'pooled':>9s} {'redP%':>8s} {'CI95(redP)':>18s} {'redA%':>8s}  per-lead redP%")
for m in MODEL_NAMES:
    b = blocks[m]
    A(f"  {m:36s} {b['pooled_rmse']:9.4f} {b['red_vs_pangu_pct']:+8.2f}  [{b['red_vs_pangu_ci95'][0]:+6.2f},{b['red_vs_pangu_ci95'][1]:+6.2f}] {b['red_vs_aifs_pct']:+8.2f}  {b['per_lead_red_vs_pangu_pct']}")
A('')
A('PER-LEAD RMSE (key models)')
keys = ['pangu', 'linear_pangu', 'deltacast_pangu_ens', 'blend_linear_pangu', 'aifs_backbone', 'deltacast_aifs_cascade', 'linear_aifs', 'avg_three', 'avg_pangu_aifs']
A('  lead  ' + ' '.join((f'{m:>14s}' for m in keys)))
for l in range(RK):
    A(f'  +{6 * (l + 1):2d}h ' + ' '.join((f"{blocks[m]['per_lead_rmse'][l]:14.4f}" for m in keys)))
A('')
A(f'MONTHLY SUBSET (init month): ' + ', '.join((f"{mo}: n={monthly[mo]['n']}" for mo in months)))
for mo in months:
    A(f'  {mo} red vs Pangu: ' + '  '.join((f"{m}={monthly[mo]['models'][m]['red_vs_pangu_pct']:+.2f}%" for m in ['pangu', 'deltacast_pangu_ens', 'blend_linear_pangu', 'aifs_backbone', 'deltacast_aifs_cascade', 'linear_aifs', 'avg_three', 'avg_pangu_aifs'])))
A('')
A('avg_three vs SINGLE-BACKBONE SYSTEMS (paired slot bootstrap B=1000, rng=20261219; positive = avg_three better)')
A(f"  best single-backbone (by lowest pooled RMSE): {best_single}  (pooled={blocks[best_single]['pooled_rmse']:.6f}, redP={blocks[best_single]['red_vs_pangu_pct']:+.3f}%)")
A(f'  best Pangu-only: {best_pangu};  best AIFS-only: {best_aifs}')
for k, v in comparisons.items():
    if k.startswith('avg_three_vs_best') or k in ('avg_three_vs_pangu', 'avg_three_vs_deltacast_pangu_ens', 'avg_three_vs_blend_linear_pangu', 'avg_three_vs_deltacast_aifs_cascade', 'avg_three_vs_linear_pangu', 'avg_three_vs_linear_aifs', 'avg_three_vs_blend_linear_aifs_cascade'):
        A(f"  {k:32s} d_red(P)={v['delta_red_pp_vs_pangu']:+7.3f}pp CI[{v['delta_red_pp_vs_pangu_ci95'][0]:+7.3f},{v['delta_red_pp_vs_pangu_ci95'][1]:+7.3f}]  d_red(A)={v['delta_red_pp_vs_aifs']:+7.3f}pp CI[{v['delta_red_pp_vs_aifs_ci95'][0]:+7.3f},{v['delta_red_pp_vs_aifs_ci95'][1]:+7.3f}]  d_rmse={v['delta_rmse']:+8.5f} CI[{v['delta_rmse_ci95'][0]:+8.5f},{v['delta_rmse_ci95'][1]:+8.5f}]")
A('')
A('avg_pangu_aifs (=0.5*deltacast_pangu_ens+0.5*deltacast_aifs_cascade; numerically = sensitivity_avg_pangu_aifs) VS ... (paired bootstrap B=1000, rng=20261219; positive = avg_pangu_aifs better)')
for k in ['avg_pangu_aifs_vs_' + c for c in AVG_CANDIDATES] + ['avg_pangu_aifs_vs_best_single_backbone']:
    v = comparisons[k]
    tagbest = f" (best_single={v['best_single_backbone']})" if 'best_single_backbone' in k else ''
    A(f"  {k:40s}{tagbest} d_red(P)={v['delta_red_pp_vs_pangu']:+7.3f}pp CI[{v['delta_red_pp_vs_pangu_ci95'][0]:+7.3f},{v['delta_red_pp_vs_pangu_ci95'][1]:+7.3f}]  d_red(A)={v['delta_red_pp_vs_aifs']:+7.3f}pp CI[{v['delta_red_pp_vs_aifs_ci95'][0]:+7.3f},{v['delta_red_pp_vs_aifs_ci95'][1]:+7.3f}]  d_rmse={v['delta_rmse']:+8.5f} CI[{v['delta_rmse_ci95'][0]:+8.5f},{v['delta_rmse_ci95'][1]:+8.5f}]")
A('')
A('DECISION RULE VERDICT (pre-fixed; no test tuning)')
A(f'  criterion: avg_three point reduction - best single-backbone reduction >= +1.0pp AND paired CI strictly positive')
A(f"  best single-backbone = {best_single}: pooled={blocks[best_single]['pooled_rmse']:.6f} redP={blocks[best_single]['red_vs_pangu_pct']:+.3f}%")
A(f"  avg_three: pooled={blocks['avg_three']['pooled_rmse']:.6f} redP={blocks['avg_three']['red_vs_pangu_pct']:+.3f}% CI={blocks['avg_three']['red_vs_pangu_ci95']}")
A(f"  delta_red_pp (avg_three - best single, vs Pangu denom) = {c_best['delta_red_pp_vs_pangu']:+.3f}pp  CI={c_best['delta_red_pp_vs_pangu_ci95']}")
A(f"  delta_red_pp (avg_three - best single, vs AIFS denom)  = {c_best['delta_red_pp_vs_aifs']:+.3f}pp  CI={c_best['delta_red_pp_vs_aifs_ci95']}")
A(f'  DECISION RULE PASS (primary, Pangu denom) = {criterion_pass_pangu} ; (secondary, AIFS denom) = {criterion_pass_aifs}')
A('')
A('SEED MEAN OF PER-SEED METRICS (descriptive)')
for fam, v in seed_mean_metrics.items():
    A(f"  {fam:12s} pooled_mean={v['pooled_rmse_mean']:.6f} redP_mean={v['red_vs_pangu_mean_pct']:+.3f}% per_seed_pooled={v['per_seed_pooled']}")
A('')
A('SELF-CHECK')
A(f"  OVERALL SELF-CHECK PASS = {sc['pass']}")
for k, v in sc['items'].items():
    if 'pass' in v:
        A(f"  {k}: pass={v['pass']}")
A(f'  split: train={len(train_recs)} val={len(val_recs)} test={n_test} overlaps=0')
A(f'  pangu reproduction: {pg_check}')
A(f"  continuity vs eval_aifs_adaptation (informational): overlap_slots={cont.get('slots_overlap_5y')} max_abs_diff={cont.get('max_abs_diff_all_models')} pass={cont.get('pass')}")
A(f"  checkpoint separation: new_vs_reference_sha_disjoint={ck_item['new_vs_reference_sha_disjoint']} under_root={ck_item['new_checkpoints_under_main_root']} reference_not_used={len(REFERENCE_CHECKPOINTS)}")
A('')
A('NOTES / CAVEATS')
A(f'  * n_test={n_test} strictly-forward Dec-2020 slots (archive 62; excluded 2020121906/2020121912 due to missing 2020-12-18 history in grib_index).')
A('  * norm_five_year (2016-2019) and static terrain prior (2016-01..2019-07) are fixed, no Dec-2020/test input; no statistic uses test.')
A('  * AIFS-Single backbone pretraining data are not controlled; results are adapter-level temporal holdout.')
A('  * Reference 288/62 AIFS checkpoints are not loaded; the 288-slot linear fit is reported as a comparison row only.')
A('  * Sensitivities sensitivity_avg_pangu_aifs / sensitivity_avg_blend_aifs / sensitivity_avg_three are descriptive; avg_three was pre-fixed and not chosen on test.')
A('  * avg_pangu_aifs / avg_blend_aifs / avg_pangu_aifs_stage1 are explicit symmetric equal-weight dual-backbone rows; avg_pangu_aifs equals sensitivity_avg_pangu_aifs by construction.')
A('  * deltacast_aifs_cascade = 3-seed field mean of new cascade_on_stage1 (primary AIFS ensemble used in avg_three); deltacast_aifs_stage1 reported separately.')
A('  * december_2020/land artifact has only 4/8 variables (rockies SFC format); evaluation uses existing land_surface 8/8 (identical to original EvalPipeline).')
A('=' * 112)
tmpj = OUT_JSON + '.tmp'
json.dump(out, open(tmpj, 'w'), indent=1, ensure_ascii=False)
os.replace(tmpj, OUT_JSON)
tmpt = OUT_TXT + '.tmp'
open(tmpt, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
os.replace(tmpt, OUT_TXT)
tmpn = OUT_NPZ + '.tmp.npz'
np.savez(tmpn, slots=np.array(test_ks, np.int64), slots_5y=np.array([r['k5'] for r in test_recs], np.int64), tags=np.array(test_tags), model_names=np.array(MODEL_NAMES), per_slot_total=np.stack([np.sqrt(E[m].sum(axis=1)) for m in MODEL_NAMES], axis=0), e_l=np.stack([E[m] for m in MODEL_NAMES], axis=0))
os.replace(tmpn, OUT_NPZ)
log(f'wrote {OUT_JSON} ({os.path.getsize(OUT_JSON)} bytes), {OUT_TXT}, {OUT_NPZ}')
log(f"DECISION RULE PASS (primary Pangu denom) = {criterion_pass_pangu}; best_single={best_single} pooled={blocks[best_single]['pooled_rmse']:.6f} redP={blocks[best_single]['red_vs_pangu_pct']:+.3f}%; avg_three pooled={blocks['avg_three']['pooled_rmse']:.6f} redP={blocks['avg_three']['red_vs_pangu_pct']:+.3f}% delta={c_best['delta_red_pp_vs_pangu']:+.3f}pp CI={c_best['delta_red_pp_vs_pangu_ci95']}")
log(f"avg_pangu_aifs pooled={blocks['avg_pangu_aifs']['pooled_rmse']:.6f} redP={blocks['avg_pangu_aifs']['red_vs_pangu_pct']:+.3f}% vs_best_single={best_single}: d_redP={comparisons['avg_pangu_aifs_vs_best_single_backbone']['delta_red_pp_vs_pangu']:+.3f}pp CI={comparisons['avg_pangu_aifs_vs_best_single_backbone']['delta_red_pp_vs_pangu_ci95']}")
log('EVAL-AIFS-DECEMBER-DONE')
