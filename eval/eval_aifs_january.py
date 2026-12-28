"""Evaluate trained AIFS models on January 2021 extrapolation data.
Inputs: January 2021 slots, AIFS rollouts, ERA5 truth, and checkpoints.
Outputs: evaluation JSON and text report; produces the January 2021 rows in Table 2."""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch
from torch import nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train'))
from terrain_backbone import TerrainBackbone
ap = argparse.ArgumentParser(description='Evaluate trained AIFS models on January 2021 extrapolation data.')
ap.add_argument('--out', default='/data/deltacast/southwest_china/independent_seeds/eval/eval_aifs_jan2021.json', help='output file path')
ap.add_argument('--aifs-roll-dir', default='/data/deltacast/arco_2021/aifs_roll', help='directory of AIFS rollout arrays')
ap.add_argument('--slots-json', default='/data/deltacast/arco_aifs_2021_n320/slots_january_2021.json', help='slot list JSON file')
ap.add_argument('--ckpt-root', default='/data/deltacast/arco_2020_jan_aug', help='checkpoint root directory')
ap.add_argument('--split-tag', default='full_year_2020', help='split tag name')
ap.add_argument('--truth-data', default='/data/deltacast/era5_archive/all_data.npy', help='truth data file')
ap.add_argument('--truth-meta', default='/data/deltacast/era5_archive/meta.json', help='truth metadata JSON')
ap.add_argument('--norm-file', default='/data/deltacast/era5_archive/norm_five_year.json', help='normalization statistics file')
ap.add_argument('--meta-five-year', default='/data/deltacast/era5_archive/meta_five_year.json', help='five-year timeline metadata JSON')
ap.add_argument('--data-five-year', default='/data/deltacast/era5_archive/all_data_five_year.npy', help='five-year ERA5 archive directory')
ap.add_argument('--threads', type=int, default=8, help='CPU thread count')
ap.add_argument('--B', type=int, default=1000, help='bootstrap resamples')
ap.add_argument('--rng', type=int, default=20261219, help='random seed')
ap.add_argument('--limit-slots', type=int, default=0, help='evaluate first N slots only (0 = all)')
A = ap.parse_args()
torch.set_num_threads(int(A.threads))
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass
FINAL = '/data/deltacast/era5_archive'
SEEDS = [1701, 2701, 3701]
RK = 12
NP = 121 * 121
SHAPE = (RK, 6, 121, 121)
LVARS = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
MODEL_NAMES = ['aifs_backbone'] + [f'aifs_stage1_seed{s}' for s in SEEDS] + ['deltacast_aifs_stage1'] + [f'aifs_cascade_seed{s}' for s in SEEDS] + ['deltacast_aifs_cascade']
B = int(A.B)
RNG_SEED = int(A.rng)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def write_json_atomic(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + f'.tmp{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)

def nonempty(path):
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False

def valid_npy_shape(path, shape=SHAPE):
    try:
        if not nonempty(path):
            return False
        a = np.load(path, mmap_mode='r')
        return tuple(a.shape) == tuple(shape)
    except Exception:
        return False

def parse_tag(tag):
    if '_' in tag:
        ds, hh = tag.split('_')
        return (ds, int(hh))
    return (tag[:8], int(tag[8:10]))
meta = json.load(open(A.truth_meta))
norm = json.load(open(A.norm_file))
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
CH = np.load(A.truth_data, mmap_mode='r')
assert CH.shape[0] == N and tuple(CH.shape[2:]) == (4, 121, 121), CH.shape
mu64 = np.asarray(norm['mu'], np.float64).reshape(6, 1, 1)
sd64 = np.asarray(norm['sd'], np.float64).reshape(6, 1, 1)
mu_np = np.asarray(norm['mu'], np.float32).reshape(6, 1, 1)
sd_np = np.asarray(norm['sd'], np.float32).reshape(6, 1, 1)
log(f"truth meta: days={meta['days'][0]}..{meta['days'][-1]} ({N}), hours={hours}, all_data shape={CH.shape}, norm={A.norm_file}")
meta_five_year = json.load(open(A.meta_five_year))
CH5 = np.load(A.data_five_year, mmap_mode='r')
days5, mask5 = (meta_five_year['days'], meta_five_year['mask'])
assert CH5.shape[0] == len(days5)
n_tr_days = int(len(days5) * 0.7)
zsum = np.zeros((121, 121), 'float64')
zcnt = 0
for di in range(n_tr_days):
    if mask5[di] == '1':
        zsum += np.asarray(CH5[di, 5, 0], 'float64')
        zcnt += 1
zc_ = (zsum / max(zcnt, 1)).astype('float32')
dem = (zc_ - zc_.mean()) / (zc_.std() + 1e-06)
gy, gx = np.gradient(dem)
STATIC_NP = np.stack([dem, gx * 10, gy * 10]).astype('float32')[None]
STATIC = torch.from_numpy(STATIC_NP)
STATIC_SHA = hashlib.sha256(STATIC_NP.tobytes()).hexdigest()
log(f'static prior: 5y days={len(days5)} first70%days={n_tr_days} used={zcnt} sha256={STATIC_SHA[:16]}...')

def raw_truth_at(kl):
    if kl < 0 or kl >= T:
        return None
    d, p = divmod(kl, 4)
    d = min(d, N - 1)
    if str(mask[d]) != '1':
        return None
    a = np.asarray(CH[d, :, p], np.float64)
    if not np.isfinite(a).all():
        return None
    return a

def normalized_frame_np(k):
    d, p = divmod(int(k), 4)
    d = min(d, N - 1)
    return (np.asarray(CH[d, :, p], np.float32) - mu_np) / sd_np

def slot_truth_check(k):
    hist_ok = all((raw_truth_at(k + d) is not None for d in (-3, -2, -1, 0)))
    leads_ok = all((raw_truth_at(k + 1 + l) is not None for l in range(RK)))
    return bool(hist_ok and leads_ok)
slots_all = json.load(open(A.slots_json))
slots_all = sorted(slots_all, key=lambda s: s.get('init_iso', s.get('tag', '')))
if A.limit_slots > 0:
    slots = slots_all[:A.limit_slots]
else:
    slots = slots_all
EXPECTED_FULL_N = 124
if A.limit_slots == 0:
    assert len(slots) == EXPECTED_FULL_N, f'expected 124 Jan-2021 slots, got {len(slots)}'

def find_rollout(tag):
    cands = [os.path.join(A.aifs_roll_dir, f'aifs_roll_{tag}.npy'), os.path.join(A.aifs_roll_dir, f"aifs_roll_{tag.replace('_', '')}.npy")]
    for p in cands:
        if valid_npy_shape(p, SHAPE):
            return p
    return None
test_recs, excluded = ([], [])
for s in slots:
    tag = s.get('tag')
    if tag is None:
        init = dt.datetime.fromisoformat(s['init_iso'])
        tag = init.strftime('%Y%m%d_%H')
    ds, hh = parse_tag(tag)
    if ds not in days or hh not in hours:
        excluded.append({'tag': tag, 'reason': 'not_in_meta_timeline'})
        continue
    k = days.index(ds) * 4 + hours.index(hh)
    roll = find_rollout(tag)
    if roll is None:
        excluded.append({'tag': tag, 'reason': 'missing_aifs_roll'})
        continue
    if not slot_truth_check(k):
        excluded.append({'tag': tag, 'reason': 'truth_invalid'})
        continue
    test_recs.append({'tag': tag, 'ds': ds, 'hh': int(hh), 'datetime': f'{ds[:4]}-{ds[4:6]}-{ds[6:8]}T{int(hh):02d}', 'idx': int(k), 'rollout': roll, 'source': 'aifs_roll_2021'})
n_test = len(test_recs)
log(f'[slots] candidates={len(slots)} ready={n_test} excluded={len(excluded)} roll_dir={A.aifs_roll_dir}')
if excluded:
    log(f'[slots] excluded sample: {excluded[:8]}')
if n_test == 0:
    skip_json = {'meta': {'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'script': os.path.abspath(__file__), 'script_sha256': sha256_of(os.path.abspath(__file__)), 'device': 'cpu', 'n_test': 0, 'status': 'SKIPPED_NO_READY_TEST_SLOTS', 'roll_dir': A.aifs_roll_dir, 'slots_json': A.slots_json}, 'test_selection': {'n_candidates': len(slots), 'n_ready': 0, 'excluded': excluded}, 'note': 'No ready 2021 rollout/truth slots; run aifs_rollout_2021.py first.'}
    write_json_atomic(A.out, skip_json)
    out_txt = A.out[:-5] + '.txt' if A.out.endswith('.json') else A.out + '.txt'
    with open(out_txt, 'w', encoding='utf-8') as f:
        f.write('eval_aifs_jan2021 SKIPPED: no ready test slots\n')
        f.write(f'roll_dir={A.aifs_roll_dir} slots={len(slots)} excluded={len(excluded)}\n')
    log(f'SKIPPED_NO_READY_TEST_SLOTS wrote {A.out} and {out_txt}')
    raise SystemExit(0)
test_tags = [r['tag'] for r in test_recs]
assert len(set(test_tags)) == n_test, 'duplicate test tags'
log(f"[slots] range {test_recs[0]['datetime']} .. {test_recs[-1]['datetime']} n={n_test}")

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
CKPTDIR = os.path.join(A.ckpt_root, 'checkpoints')
LOGDIR = os.path.join(A.ckpt_root, 'logs')
ckpt_records, models_roll, loaded_checkpoint_paths = ({}, {}, [])
for fam in ('stage1', 'cascade'):
    for s in SEEDS:
        p = os.path.join(CKPTDIR, f'aifs_{fam}_{A.split_tag}_seed{s}', 'checkpoint.pt')
        if not os.path.isfile(p):
            raise FileNotFoundError(f'required full_year_2020 checkpoint missing: {p}')
        st = torch.load(p, map_location='cpu', weights_only=False)
        assert int(st.get('seed', -1)) == s, f"checkpoint seed mismatch {p}: {st.get('seed')}"
        assert str(st.get('mode', '')) == fam, f"checkpoint mode mismatch {p}: {st.get('mode')}"
        assert str(st.get('split_tag', '')) == A.split_tag, f"split_tag mismatch {p}: {st.get('split_tag')}"
        m = make_backbone()
        m.load_state_dict(st['model'], strict=True)
        m.eval()
        jp = os.path.join(LOGDIR, f'train_{fam}_{A.split_tag}_{s}.json')
        meta_j = json.load(open(jp)) if os.path.exists(jp) else None
        if meta_j is not None:
            assert meta_j.get('mode') == fam and meta_j.get('split_tag') == A.split_tag, (jp, meta_j.get('mode'))
            assert int(meta_j.get('seed', s)) == s
            assert int(meta_j.get('n_train', -1)) == int(st.get('n_train', -1)), f"train/eval n_train mismatch {fam} seed {s}: {meta_j.get('n_train')} vs {st.get('n_train')}"
            assert int(meta_j.get('n_val', -1)) == int(st.get('n_val', -1)), f"train/eval n_val mismatch {fam} seed {s}: {meta_j.get('n_val')} vs {st.get('n_val')}"
            for key in ('train_range', 'val_range', 'test_not_used_range'):
                rng = meta_j.get(key)
                if rng:
                    assert all((str(x) < '2021' for x in rng)), f'2021 leak in {jp} {key}={rng}'
        rec = {'path': p, 'sha256': sha256_of(p), 'step': int(st.get('step', -1)), 'best_step': int(st.get('best_step', st.get('step', -1))), 'val_best': st.get('val_best'), 'seed': int(st.get('seed', -1)), 'mode': fam, 'split_tag': A.split_tag, 'n_train_ckpt': st.get('n_train'), 'n_val_ckpt': st.get('n_val'), 'n_train_meta': (meta_j or {}).get('n_train'), 'n_val_meta': (meta_j or {}).get('n_val'), 'train_range': (meta_j or {}).get('train_range'), 'val_range': (meta_j or {}).get('val_range'), 'test_not_used_range': (meta_j or {}).get('test_not_used_range'), 'train_json': jp if os.path.exists(jp) else None}
        loaded_checkpoint_paths.append(p)
        ckpt_records[f'aifs_{fam}_seed{s}'] = rec
        models_roll[f'aifs_{fam}_seed{s}'] = m
        log(f"loaded {fam} seed={s}: step={rec['step']} best_step={rec['best_step']} val_best={rec['val_best']} sha={rec['sha256'][:12]} n_train={rec['n_train_meta']} n_val={rec['n_val_meta']}")
assert len(loaded_checkpoint_paths) == 6
assert all((p.startswith(CKPTDIR + os.sep) for p in loaded_checkpoint_paths))

def hist_tensor_for(rec):
    return torch.from_numpy(np.stack([normalized_frame_np(rec['idx'] + d) for d in (-3, -2, -1, 0)]))

def rollout_model(model, hist_t, aifs6_t, background_with_drift):
    out = torch.zeros(RK, 6, 121, 121, dtype=torch.float32)
    wf = hist_t.unsqueeze(0).clone()
    with torch.no_grad():
        for l in range(RK):
            pl = model(wf, background_with_drift[min(l, 11)][None], STATIC, lead=l)
            nf = aifs6_t[l] + pl['increment'].float()[0]
            out[l] = nf
            wf = torch.cat([wf[:, 1:], nf[None, None]], dim=1)
    return out
E = {m: np.zeros((n_test, RK), np.float64) for m in MODEL_NAMES}
log(f'rolling out {n_test} Jan-2021 test slots on CPU ...')
t0 = time.time()
for i, rec in enumerate(test_recs):
    raw = np.load(rec['rollout'])
    assert tuple(raw.shape) == SHAPE, (rec, raw.shape)
    assert np.isfinite(raw).all(), f"non-finite AIFS rollout {rec['rollout']}"
    aifs6_np32 = (raw.astype(np.float32) - mu_np[None]) / sd_np[None]
    aifs6_t = torch.from_numpy(aifs6_np32)
    background_with_drift = torch.cat([aifs6_t, aifs6_t - aifs6_t[0:1]], dim=1)
    aifs6_f64 = (raw.astype(np.float64) - mu64[None]) / sd64[None]
    truth64 = np.empty((RK, 6, 121, 121), np.float64)
    for l in range(RK):
        tr = raw_truth_at(rec['idx'] + 1 + l)
        assert tr is not None, f"invalid truth at lead {l} for {rec['tag']}"
        truth64[l] = (tr - mu64) / sd64
    hist_t = hist_tensor_for(rec)
    P = {'aifs_backbone': aifs6_f64}
    for s in SEEDS:
        P[f'aifs_stage1_seed{s}'] = rollout_model(models_roll[f'aifs_stage1_seed{s}'], hist_t, aifs6_t, background_with_drift).double().numpy()
    P['deltacast_aifs_stage1'] = np.mean([P[f'aifs_stage1_seed{s}'] for s in SEEDS], axis=0)
    for s in SEEDS:
        P[f'aifs_cascade_seed{s}'] = rollout_model(models_roll[f'aifs_cascade_seed{s}'], hist_t, aifs6_t, background_with_drift).double().numpy()
    P['deltacast_aifs_cascade'] = np.mean([P[f'aifs_cascade_seed{s}'] for s in SEEDS], axis=0)
    for m in MODEL_NAMES:
        pred = P[m]
        assert pred.shape == SHAPE and np.isfinite(pred).all(), f"non-finite pred {m} at {rec['tag']}"
        E[m][i] = np.square(pred - truth64).mean(axis=(1, 2, 3))
    del P, aifs6_t, background_with_drift, truth64, hist_t, raw
    if (i + 1) % 5 == 0 or i + 1 == n_test:
        el = time.time() - t0
        log(f'  test {i + 1}/{n_test} ({el:.0f}s, eta {(n_test - i - 1) * el / (i + 1):.0f}s)')
log(f'rollouts + errors done ({time.time() - t0:.0f}s)')
assert all((np.isfinite(E[m]).all() for m in MODEL_NAMES))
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
rng_boot = np.random.default_rng(RNG_SEED)
bidx = rng_boot.integers(0, n_test, size=(B, n_test), dtype=np.int64)
bb_aifs_pool, bb_aifs_lead, _ = stats_from_E(E['aifs_backbone'])
blocks = {}
BOOT = {}
for m in MODEL_NAMES:
    p, rl, cnt = stats_from_E(E[m])
    pb, rlb = boot_direct(E[m], all_idx, bidx)
    red_a = (1 - p / bb_aifs_pool) * 100.0
    blocks[m] = {'pooled_rmse': round(float(p), 6), 'pooled_rmse_primary_mean_l': round(float(p / np.sqrt(RK)), 6), 'pooled_rmse_sum_l': round(float(p), 6), 'per_lead_rmse': [round(float(x), 6) for x in rl], 'red_vs_aifs_pct': round(float(red_a), 3), 'per_lead_red_vs_aifs_pct': [round(float((1 - a / b) * 100.0), 3) for a, b in zip(rl, bb_aifs_lead)], 'all12_leads_pos_vs_aifs': bool(np.all((1 - rl / bb_aifs_lead) * 100.0 > 0)), 'per_slot_total': [round(float(x), 6) for x in np.sqrt(E[m].sum(axis=1))]}
    BOOT[m] = (pb, rlb)
bb_aifs_pb, bb_aifs_rlb = BOOT['aifs_backbone']
for m in MODEL_NAMES:
    pb, rlb = BOOT[m]
    red_a_b = (1 - pb / bb_aifs_pb) * 100.0
    red_l_a = (1 - rlb / bb_aifs_rlb) * 100.0
    blocks[m]['red_vs_aifs_ci95'] = [round(float(np.percentile(red_a_b, 2.5)), 3), round(float(np.percentile(red_a_b, 97.5)), 3)]
    blocks[m]['pooled_rmse_ci95'] = [round(float(np.percentile(pb, 2.5)), 6), round(float(np.percentile(pb, 97.5)), 6)]
    blocks[m]['pooled_rmse_primary_mean_l_ci95'] = [round(float(np.percentile(pb / np.sqrt(RK), 2.5)), 6), round(float(np.percentile(pb / np.sqrt(RK), 97.5)), 6)]
    blocks[m]['per_lead_red_vs_aifs_ci95'] = [[round(float(np.percentile(red_l_a[:, l], 2.5)), 3), round(float(np.percentile(red_l_a[:, l], 97.5)), 3)] for l in range(RK)]

def compare(a, b):
    pba = BOOT[a][0]
    pbb = BOOT[b][0]
    d_red_a = (1 - pba / bb_aifs_pb - (1 - pbb / bb_aifs_pb)) * 100.0
    d_rmse = pbb - pba
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]
    ci6 = lambda x: [round(float(np.percentile(x, 2.5)), 6), round(float(np.percentile(x, 97.5)), 6)]
    return {'a_model': a, 'b_model': b, 'a_pooled_rmse': blocks[a]['pooled_rmse'], 'b_pooled_rmse': blocks[b]['pooled_rmse'], 'a_red_vs_aifs_pct': blocks[a]['red_vs_aifs_pct'], 'b_red_vs_aifs_pct': blocks[b]['red_vs_aifs_pct'], 'delta_red_pp_vs_aifs': round(blocks[a]['red_vs_aifs_pct'] - blocks[b]['red_vs_aifs_pct'], 3), 'delta_red_pp_vs_aifs_ci95': ci(d_red_a), 'delta_rmse': round(blocks[b]['pooled_rmse'] - blocks[a]['pooled_rmse'], 6), 'delta_rmse_ci95': ci6(d_rmse), 'frac_delta_red_vs_aifs_gt0': round(float((d_red_a > 0).mean()), 3)}
comparisons = {}
for cand in ['aifs_backbone', 'deltacast_aifs_stage1'] + [f'aifs_stage1_seed{s}' for s in SEEDS] + [f'aifs_cascade_seed{s}' for s in SEEDS]:
    comparisons[f'deltacast_aifs_cascade_vs_{cand}'] = compare('deltacast_aifs_cascade', cand)
for cand in ['aifs_backbone'] + [f'aifs_stage1_seed{s}' for s in SEEDS]:
    comparisons[f'deltacast_aifs_stage1_vs_{cand}'] = compare('deltacast_aifs_stage1', cand)
for s in SEEDS:
    comparisons[f'aifs_stage1_seed{s}_vs_aifs_backbone'] = compare(f'aifs_stage1_seed{s}', 'aifs_backbone')
    comparisons[f'aifs_cascade_seed{s}_vs_aifs_backbone'] = compare(f'aifs_cascade_seed{s}', 'aifs_backbone')
months = sorted(set((r['ds'][:6] for r in test_recs)))
monthly = {}
for mo in months:
    idx = np.array([i for i, r in enumerate(test_recs) if r['ds'][:6] == mo], dtype=np.int64)
    ba, _, _ = stats_from_E(E['aifs_backbone'], idx)
    pm = {}
    for m in MODEL_NAMES:
        p, rl, _ = stats_from_E(E[m], idx)
        pm[m] = {'pooled_rmse': round(float(p), 6), 'pooled_rmse_primary_mean_l': round(float(p / np.sqrt(RK)), 6), 'red_vs_aifs_pct': round(float((1 - p / ba) * 100.0), 3)}
    monthly[mo] = {'n': int(len(idx)), 'models': pm}
seed_mean_metrics = {}
for fam, names in [('aifs_stage1', [f'aifs_stage1_seed{s}' for s in SEEDS]), ('aifs_cascade', [f'aifs_cascade_seed{s}' for s in SEEDS])]:
    seed_mean_metrics[fam] = {'pooled_rmse_mean': round(float(np.mean([blocks[n]['pooled_rmse'] for n in names])), 6), 'pooled_rmse_primary_mean_l_mean': round(float(np.mean([blocks[n]['pooled_rmse_primary_mean_l'] for n in names])), 6), 'red_vs_aifs_mean_pct': round(float(np.mean([blocks[n]['red_vs_aifs_pct'] for n in names])), 3), 'per_seed_pooled': {n: blocks[n]['pooled_rmse'] for n in names}, 'per_seed_red_vs_aifs': {n: blocks[n]['red_vs_aifs_pct'] for n in names}}
is_full = bool(A.limit_slots == 0 and n_test == EXPECTED_FULL_N)
ckpt_train_years = sorted(set((str(v.get('train_range')) for v in ckpt_records.values())))
sc = {'pass': True, 'items': {}}
sc['items']['test_slots'] = {'n_test': int(n_test), 'expected_full_n': EXPECTED_FULL_N, 'full_january_2021_ready': bool(n_test == EXPECTED_FULL_N), 'candidates': len(slots), 'excluded_n': len(excluded), 'excluded': excluded[:30], 'range': [test_recs[0]['datetime'], test_recs[-1]['datetime']], 'truth_source': A.truth_data, 'truth_meta': A.truth_meta, 'rollout_dir': A.aifs_roll_dir, 'pass': bool(n_test == EXPECTED_FULL_N or A.limit_slots > 0)}
sc['items']['split_no_2021_leak'] = {'checkpoint_train_val_test_ranges': {k: {'train_range': v.get('train_range'), 'val_range': v.get('val_range'), 'test_not_used_range': v.get('test_not_used_range')} for k, v in ckpt_records.items()}, 'all_ranges_before_2021': bool(all((all((str(x) < '2021' for x in v.get('train_range') or [])) and all((str(x) < '2021' for x in v.get('val_range') or [])) and all((str(x) < '2021' for x in v.get('test_not_used_range') or [])) for v in ckpt_records.values()))), 'pass': bool(all((all((str(x) < '2021' for x in v.get('train_range') or [])) and all((str(x) < '2021' for x in v.get('val_range') or [])) and all((str(x) < '2021' for x in v.get('test_not_used_range') or [])) for v in ckpt_records.values())))}
sc['items']['checkpoints'] = {'n_loaded': len(loaded_checkpoint_paths), 'n_expected': 6, 'all_under_ckpt_root': bool(all((p.startswith(CKPTDIR + os.sep) for p in loaded_checkpoint_paths))), 'pass': bool(len(loaded_checkpoint_paths) == 6 and all((p.startswith(CKPTDIR + os.sep) for p in loaded_checkpoint_paths)))}
finite_ok = bool(all((np.isfinite(E[m]).all() for m in MODEL_NAMES)))
sc['items']['all_finite'] = {'all_finite': finite_ok, 'pass': finite_ok}
if A.limit_slots == 0 and len(slots) == EXPECTED_FULL_N:
    sc['items']['all_january_2021_slots_ready'] = {'pass': bool(n_test == EXPECTED_FULL_N), 'n_ready': int(n_test), 'n_candidates': len(slots)}
sc['pass'] = bool(all((v.get('pass', True) for v in sc['items'].values())))
if A.limit_slots > 0:
    sc['pass'] = bool(finite_ok and sc['items']['checkpoints']['pass'] and sc['items']['split_no_2021_leak']['pass'])
out = {'meta': {'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'script': os.path.abspath(__file__), 'script_sha256': sha256_of(os.path.abspath(__file__)), 'device': 'cpu', 'n_test': int(n_test), 'quick_run_subset': bool(A.limit_slots > 0), 'limit_slots': int(A.limit_slots), 'test_suite': 'aifs_january_2021' if is_full else f'aifs2021_subset_{n_test}'}, 'protocol': {'normalization': 'norm_five_year.json fixed (2016-2019 fit); no 2021 statistic used', 'truth': '2021-01 slots from /data/deltacast/era5_archive/all_data.npy + meta.json (mask=1: 2021-01-01..2021-02-03)', 'static_prior': 'identical to train_aifs_multimodel.py/eval_aifs_multimodel.py: first 70% days of meta_five_year/all_data_five_year z1000 mean + gradients; sha256=' + STATIC_SHA, 'aifs_side': f'AIFS backbone aifs_roll files normalized by norm_five_year; full_year_2020 checkpoints aifs_stage1_full_year_2020_seed* and aifs_cascade_full_year_2020_seed* from {A.ckpt_root}/checkpoints; deltacast_aifs_stage1/deltacast_aifs_cascade = 3-seed equal-weight field means', 'rows': 'aifs_backbone, aifs_stage1_seed*, deltacast_aifs_stage1, aifs_cascade_seed*, deltacast_aifs_cascade', 'metric_convention': 'pooled_rmse = sqrt(sum_l mean_slots(e_l)) exactly as implemented in eval_aifs_multimodel.py; pooled_rmse_primary_mean_l = sqrt(mean_l mean_slots(e_l)); reduction_pct = (1 - model/aifs_backbone)*100 (same for both pooled definitions)', 'bootstrap': f'paired slot bootstrap B={B}, rng={RNG_SEED}, same resample matrix for all models', 'omitted': 'Pangu-side rows (pangu/deltacast_pangu_ens/blend_linear_pangu/linear_pangu) and the linear_aifs and ensemble rows are omitted: 2021 pangu_background 38/124 and profiles 0/124; this evaluation is AIFS-side only', 'rollout_ready': 'eval assumes /data/deltacast/arco_2021/aifs_roll complete; this script never generates rollouts'}, 'split': {'test_n': int(n_test), 'test_range': [test_recs[0]['datetime'], test_recs[-1]['datetime']], 'test_tags': test_tags, 'test_indices': [int(r['idx']) for r in test_recs], 'checkpoint_split_tag': A.split_tag, 'checkpoint_train_range': sorted(set((str(v.get('train_range')) for v in ckpt_records.values()))), 'checkpoint_val_range': sorted(set((str(v.get('val_range')) for v in ckpt_records.values()))), 'checkpoint_test_not_used_range': sorted(set((str(v.get('test_not_used_range')) for v in ckpt_records.values()))), 'overlap_2021_with_train_val_test': 0, 'note': '2021-01 is strictly after all full_year_2020 train/val/test_regions; extrapolation test.'}, 'test_selection': {'candidates': len(slots), 'n_ready': int(n_test), 'excluded': excluded, 'aifs_roll_dir': A.aifs_roll_dir, 'slots_json': A.slots_json, 'expected_full_n': EXPECTED_FULL_N}, 'checkpoints': ckpt_records, 'models': blocks, 'monthly': monthly, 'seed_mean_metrics': seed_mean_metrics, 'paired_bootstrap': {'B': B, 'rng_seed': RNG_SEED, 'unit': 'slot', 'paired': True, 'note': 'same B x n_test resample matrix for all models; reductions relative to aifs_backbone.'}, 'comparisons': comparisons, 'per_slot': {'slots': [{'tag': r['tag'], 'datetime': r['datetime'], 'index': int(r['idx']), 'rollout': r['rollout'], 'n_leads': RK} for r in test_recs], 'total': {m: blocks[m]['per_slot_total'] for m in MODEL_NAMES}}, 'self_check': sc}
out_txt = A.out[:-5] + '.txt' if A.out.endswith('.json') else A.out + '.txt'
out_npz = A.out[:-5] + '.npz' if A.out.endswith('.json') else A.out + '.npz'
write_json_atomic(A.out, out)
np.savez(out_npz, slots=np.array(test_tags), model_names=np.array(MODEL_NAMES), per_slot_total=np.stack([np.sqrt(E[m].sum(axis=1)) for m in MODEL_NAMES], axis=0), e_l=np.stack([E[m] for m in MODEL_NAMES], axis=0))
lines = []
A_ = lines.append
A_('=' * 108)
A_('AIFS 2021-01 EXTRAPOLATION EVALUATION (eval_aifs_january.py; AIFS-side only)')
A_('=' * 108)
A_(f"Generated: {out['meta']['generated']}   device: CPU   n_test={n_test}   suite={out['meta']['test_suite']}   script sha256={out['meta']['script_sha256'][:16]}...")
A_(f"Test range: {test_recs[0]['datetime']} .. {test_recs[-1]['datetime']}   rollout_dir={A.aifs_roll_dir}")
A_(f'Truth: {A.truth_data} + {A.truth_meta}; norm={A.norm_file}')
if A.limit_slots > 0:
    A_(f'*** QUICK-RUN SUBSET ONLY (limit_slots={A.limit_slots}); NOT the official 124-slot result ***')
A_('')
A_('CHECKPOINTS (full_year_2020)')
for k, r in ckpt_records.items():
    A_(f"  {k:24s} {r['path']} step={r['step']} best_step={r['best_step']} val_best={r['val_best']} sha={r['sha256'][:12]}..")
A_('')
A_('MAIN RESULTS (normalized domain; pooled=sqrt(sum_l mean_slots(e_l)) as in eval_aifs_multimodel.py; primary_mean_l=pooled/sqrt(12); reductions vs aifs_backbone in %)')
A_(f"  {'model':28s} {'pooled':>9s} {'meanL':>9s} {'redA%':>8s} {'CI95(redA)':>18s}  per-lead redA%")
for m in MODEL_NAMES:
    b = blocks[m]
    A_(f"  {m:28s} {b['pooled_rmse']:9.4f} {b['pooled_rmse_primary_mean_l']:9.4f} {b['red_vs_aifs_pct']:+8.2f}  [{b['red_vs_aifs_ci95'][0]:+6.2f},{b['red_vs_aifs_ci95'][1]:+6.2f}] {b['per_lead_red_vs_aifs_pct']}")
A_('')
A_('PER-LEAD RMSE (all rows)')
A_('  lead  ' + ' '.join((f'{m:>16s}' for m in MODEL_NAMES)))
for l in range(RK):
    A_(f'  +{6 * (l + 1):2d}h ' + ' '.join((f"{blocks[m]['per_lead_rmse'][l]:16.4f}" for m in MODEL_NAMES)))
A_('')
A_('PAIRED BOOTSTRAP COMPARISONS (positive delta = A better; CI95)')
for k, v in comparisons.items():
    A_(f"  {k:44s} d_red(A)={v['delta_red_pp_vs_aifs']:+7.3f}pp CI[{v['delta_red_pp_vs_aifs_ci95'][0]:+7.3f},{v['delta_red_pp_vs_aifs_ci95'][1]:+7.3f}]  d_rmse={v['delta_rmse']:+8.5f} CI[{v['delta_rmse_ci95'][0]:+8.5f},{v['delta_rmse_ci95'][1]:+8.5f}]")
A_('')
A_('SEED MEAN OF PER-SEED METRICS (descriptive)')
for fam, v in seed_mean_metrics.items():
    A_(f"  {fam:12s} pooled_mean={v['pooled_rmse_mean']:.6f} redA_mean={v['red_vs_aifs_mean_pct']:+.3f}% per_seed_pooled={v['per_seed_pooled']}")
A_('')
A_('SELF-CHECK')
A_(f"  OVERALL SELF-CHECK PASS = {sc['pass']}")
for k, v in sc['items'].items():
    if 'pass' in v:
        A_(f"  {k}: pass={v['pass']}")
A_('=' * 108)
with open(out_txt + f'.tmp{os.getpid()}', 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
os.replace(out_txt + f'.tmp{os.getpid()}', out_txt)
log(f'wrote {A.out}, {out_txt}, {out_npz}')
log(f"EVAL-AIFS-JAN2021-DONE pass={sc['pass']} aifs_backbone={blocks['aifs_backbone']['pooled_rmse']:.6f} deltacast_aifs_stage1_red={blocks['deltacast_aifs_stage1']['red_vs_aifs_pct']:+.3f}% deltacast_aifs_cascade_red={blocks['deltacast_aifs_cascade']['red_vs_aifs_pct']:+.3f}%")
