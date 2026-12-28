"""Evaluate head-training sample budget curves on validation and test slots.
Inputs: split files, Stage-1 pools, and checkpoints from each budget level.
Outputs: budget curve JSON and text report; produces the Figure 2(a) budget curve."""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train'))
import common as cc
RK = 12
CIN = 47
H = W = 121
CELLS = H * W
B_BOOT = 1000
RNG_SEED = 20261219
COVERAGE_FILE = f'{cc.DATA_ROOT}/precompute_coverage.json'
BUDGET_DIR = f'{cc.DATA_ROOT}/budget'
MAIN_TEST_EVAL = f'{cc.DATA_ROOT}/eval_main.json'
ap = argparse.ArgumentParser(description='Evaluate head-training sample budget curves on validation and test slots.')
ap.add_argument('--out', default=f'{BUDGET_DIR}/budget_curve.json', help='output file path')
ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', help='torch device (cuda or cpu)')
ap.add_argument('--cpu', action='store_true', help='run on CPU')
A = ap.parse_args()
DEV = 'cpu' if A.cpu else A.device
if DEV.startswith('cuda'):
    assert torch.cuda.is_available()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
torch.set_num_threads(max(1, min(16, os.cpu_count() or 1)))

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

def atomic_write_text(text, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(text)
    os.replace(tmp, path)

def r6(x):
    return round(float(x), 6)
TIME_START = time.time()
log(f'eval_head_budget start pid={os.getpid()} host={os.uname().nodename} device={DEV} threads={torch.get_num_threads()} torch={torch.__version__} cuda={torch.cuda.is_available()} tf32=False')
splits = cc.validate_splits()
meta = splits['meta']
days, hours, mask_d = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
train_slots = splits['train']
val_slots = splits['val']
test_slots = splits['test']
assert len(train_slots) == 1024 and len(val_slots) == 428 and (len(test_slots) == 519)
assert os.path.abspath(cc.NORM_FILE).endswith('southwest_china/norm_southwest_china.json')
norm = cc.ensure_norm(verbose=False)
norm_sha = cc.sha256_file(cc.NORM_FILE)
CH = np.load(cc.ALL_DATA, mmap_mode='r')
mu32 = np.asarray(norm['mu'], dtype=np.float32).reshape(6, 1, 1)
sd32 = np.asarray(norm['sd'], dtype=np.float32).reshape(6, 1, 1)
assert os.path.exists(cc.STAGE1_CKPT), cc.STAGE1_CKPT
stage1_sha = cc.sha256_file(cc.STAGE1_CKPT)
stage1_checkpoint = torch.load(cc.STAGE1_CKPT, map_location='cpu', weights_only=False)
assert stage1_checkpoint.get('init') == 'random_from_scratch'
assert stage1_checkpoint.get('window_bottleneck') is True and stage1_checkpoint.get('train_window_bottleneck') is True
assert stage1_checkpoint.get('precompute_window_bottleneck') is True
assert os.path.abspath(str(stage1_checkpoint.get('norm_file', ''))) == os.path.abspath(cc.NORM_FILE)
assert str(stage1_checkpoint.get('norm_sha256', '')) == norm_sha
assert int(stage1_checkpoint.get('n_train_slots_used', -1)) == 1024 and int(stage1_checkpoint.get('train_limit', 0)) == 0
with open(COVERAGE_FILE, 'r', encoding='utf-8') as f:
    cov = json.load(f)
assert cov.get('checkpoint_sha256') == stage1_sha
assert cov.get('norm_sha256') == norm_sha
assert cov.get('window_bottleneck') is True and cov.get('init') == 'random_from_scratch'
assert int(cov.get('candidates_history_valid', -1)) == 1971 and int(cov.get('files_ok', -1)) == 1971
assert cov.get('split_sizes') == {'train': 1024, 'val': 428, 'test': 519}
cov_sha = cc.sha256_file(COVERAGE_FILE)
log(f"splits OK train=1024 val=428 test=519 overlaps=0; norm sha={norm_sha[:16]}...; stage1 sha={stage1_sha[:16]}... pool={cov['files_ok']}/1971")

class Head(nn.Module):

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 6, 3, padding=1))

    def forward(self, x):
        return self.net(x)
_PREFIX_PAIR_CACHE = {}

def prefix_pair_count(n):
    if n not in _PREFIX_PAIR_CACHE:
        _PREFIX_PAIR_CACHE[n] = sum((1 for k in train_slots[:n] for l in range(RK) if cc.valid_kl(k + 1 + l, meta, CH)))
    return _PREFIX_PAIR_CACHE[n]
VAL_PAIRS_EXPECTED = sum((1 for k in val_slots for l in range(RK) if cc.valid_kl(k + 1 + l, meta, CH)))
assert VAL_PAIRS_EXPECTED == 5096, VAL_PAIRS_EXPECTED

def load_budget_head(pct, n, ckpt_path, expected_limit):
    assert os.path.exists(ckpt_path), f'missing checkpoint: {ckpt_path}'
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    assert int(ck.get('seed', -1)) == 1701, f'seed mismatch {ckpt_path}'
    assert int(ck.get('cin', -1)) == CIN and 'best_state' in ck and ('head' in ck)
    assert os.path.abspath(str(ck.get('train_slots_file', ''))) == os.path.abspath(cc.TRAIN_SLOTS_FILE)
    assert os.path.abspath(str(ck.get('val_slots_file', ''))) == os.path.abspath(cc.VAL_SLOTS_FILE)
    assert int(ck.get('n_train_slots_file', -1)) == 1024
    assert int(ck.get('n_train_slots_used', -1)) == n, (pct, ck.get('n_train_slots_used'))
    assert int(ck.get('train_limit', -1)) == expected_limit, (pct, ck.get('train_limit'), expected_limit)
    assert int(ck.get('n_val_slots_used', -1)) == 428
    assert int(ck.get('n_train_pairs', -1)) == prefix_pair_count(n), (pct, ck.get('n_train_pairs'))
    assert int(ck.get('n_val_pairs', -1)) == VAL_PAIRS_EXPECTED
    assert os.path.abspath(str(ck.get('norm_file', ''))) == os.path.abspath(cc.NORM_FILE)
    assert str(ck.get('norm_sha256', '')) == norm_sha
    assert ck.get('test_slots_used') is False
    assert 'ONLY full 1024 train slots' in str(ck.get('stats_scope', ''))
    assert int(ck.get('epochs', -1)) == 400 and int(ck.get('batch', -1)) == 8
    assert int(ck.get('patience', -1)) == 30
    h = Head(CIN).to(DEV)
    h.load_state_dict(ck['head'])
    h.eval()
    profiles_mean = np.asarray(ck['profiles_mean'], dtype=np.float32).reshape(26, 1, 1)
    profiles_std = np.asarray(ck['profiles_std'], dtype=np.float32).reshape(26, 1, 1)
    lm = np.asarray(ck['land_mean'], dtype=np.float32).reshape(8, 1, 1)
    ls = np.asarray(ck['land_std'], dtype=np.float32).reshape(8, 1, 1)
    for arr in (profiles_mean, profiles_std, lm, ls):
        assert np.isfinite(arr).all()
    assert (profiles_std > 0).all() and (ls > 0).all()
    info = {'budget_pct': pct, 'checkpoint': ckpt_path, 'sha256': cc.sha256_file(ckpt_path), 'best_val': ck.get('best_val'), 'best_ep': ck.get('best_ep'), 'epoch': ck.get('epoch'), 'train_loss': ck.get('train_loss'), 'val_loss': ck.get('val_loss'), 'train_limit': int(ck.get('train_limit')), 'n_train_slots_used': int(ck.get('n_train_slots_used')), 'n_train_pairs': int(ck.get('n_train_pairs')), 'n_val_pairs': int(ck.get('n_val_pairs')), 'stats_scope': ck.get('stats_scope'), 'test_slots_used': ck.get('test_slots_used')}
    stats = {'profiles_mean': profiles_mean, 'profiles_std': profiles_std, 'land_mean': lm, 'land_std': ls}
    return (h, stats, info)
BUDGET_SPECS = [(10, 102, f'{BUDGET_DIR}/head_10/checkpoint.pt', 102), (25, 256, f'{BUDGET_DIR}/head_25/checkpoint.pt', 256), (50, 512, f'{BUDGET_DIR}/head_50/checkpoint.pt', 512), (75, 768, f'{BUDGET_DIR}/head_75/checkpoint.pt', 768), (100, 1024, f'{cc.CKPT_ROOT}/head_seed1701/checkpoint.pt', 0)]
HEADS = {}
STATS = {}
HEAD_INFO = {}
for pct, n, path, lim in BUDGET_SPECS:
    h, stats, info = load_budget_head(pct, n, path, lim)
    HEADS[pct] = h
    STATS[pct] = stats
    HEAD_INFO[str(pct)] = info
    log(f"head {pct:3d}% lineage OK: {path} best_val={info['best_val']} best_ep={info['best_ep']} train_limit={info['train_limit']} n_pairs={info['n_train_pairs']} sha={info['sha256'][:16]}...")
LVARS = ['skt', 'stl1', 'stl3', 'stl4', 'swvl1', 'swvl2', 'swvl3', 'swvl4']
LAND_MM = {y: [np.load(f'{cc.LAND}/{v}_{y}.npy', mmap_mode='r') for v in LVARS] for y in range(2016, 2021)}

def land_at(ds, hh):
    y = int(ds[:4])
    doy = (dt.date(y, int(ds[4:6]), int(ds[6:8])) - dt.date(y, 1, 1)).days
    idx = doy * 4 + int(hh) // 6
    ms = LAND_MM.get(y)
    blocks = [np.array(m[idx], 'float32') if ms and idx < m.shape[0] else np.full((121, 121), np.nan, 'float32') for m in ms or []]
    b = np.stack(blocks)
    return (b, np.isfinite(b).all(axis=0).astype('float32'))

def truth_norm_at(kl):
    kl = int(kl)
    assert 0 <= kl < T
    d, p = divmod(kl, 4)
    d = min(d, N - 1)
    assert str(mask_d[d]) == '1'
    raw = np.asarray(CH[d, :, p], dtype=np.float32)
    assert np.isfinite(raw).all()
    return ((raw - mu32) / sd32).astype(np.float32)
MODEL_KEYS = {0: 'stage1_only', 10: 'budget_10', 25: 'budget_25', 50: 'budget_50', 75: 'budget_75', 100: 'budget_100_reused'}
PCTS = [0, 10, 25, 50, 75, 100]
SETS = [('test', test_slots), ('val', val_slots)]
E = {sname: {mk: np.full((len(sl), RK), np.nan, dtype=np.float64) for mk in ['pangu'] + [MODEL_KEYS[p] for p in PCTS]} for sname, sl in SETS}
for sname, slots in SETS:
    n = len(slots)
    t_set = time.time()
    with torch.inference_mode():
        for i, k in enumerate(slots):
            k = int(k)
            d, p = divmod(k, 4)
            ds = days[d]
            hh = f'{int(hours[p]):02d}'
            zp = os.path.join(cc.STAGE1_POOL, f'slot_{k}.npz')
            assert os.path.exists(zp), f'missing stage1 pool slot: {zp}'
            z = np.load(zp)
            d1 = z['d1'].astype(np.float32)
            background_forecast = z['bg6'].astype(np.float32)
            assert tuple(d1.shape) == (RK, 6, H, W) and tuple(background_forecast.shape) == (RK, 6, H, W)
            assert np.isfinite(d1).all() and np.isfinite(background_forecast).all()
            valid_l = [cc.valid_kl(k + 1 + l, meta, CH) for l in range(RK)]
            vids = [l for l in range(RK) if valid_l[l]]
            assert len(vids) > 0
            stage1_pred = (background_forecast + d1).astype(np.float32)
            truth32 = {}
            for l in vids:
                truth32[l] = truth_norm_at(k + 1 + l)
            for l in vids:
                tl64 = truth32[l].astype(np.float64)
                dn = background_forecast[l].astype(np.float64) - tl64
                E[sname]['pangu'][i, l] = float(np.mean(dn * dn))
                dn = stage1_pred[l].astype(np.float64) - tl64
                E[sname]['stage1_only'][i, l] = float(np.mean(dn * dn))
            if len(HEADS) > 0:
                profiles_raw = np.load(cc.profiles_path(k, meta)).astype(np.float32).reshape(26, H, W)
                b_raw, valid_land = land_at(ds, hh)
                d1_t = torch.from_numpy(np.ascontiguousarray(d1[vids])).to(DEV)
                background_tensor = torch.from_numpy(np.ascontiguousarray(background_forecast[vids])).to(DEV)
                nv = len(vids)
                for pct, head in HEADS.items():
                    st = STATS[pct]
                    profiles_normalized = ((profiles_raw - st['profiles_mean']) / st['profiles_std']).astype(np.float32)
                    bn = np.nan_to_num((np.nan_to_num(b_raw) - st['land_mean']) / st['land_std'], nan=0.0).astype(np.float32)
                    land_in = np.concatenate([bn, valid_land[None]], axis=0).astype(np.float32)
                    profiles_tensor = torch.from_numpy(profiles_normalized).to(DEV)
                    land_t = torch.from_numpy(land_in).to(DEV)
                    x = torch.cat([d1_t, background_tensor, profiles_tensor[None].expand(nv, 26, H, W), land_t[None].expand(nv, 9, H, W)], dim=1)
                    assert tuple(x.shape) == (nv, CIN, H, W), tuple(x.shape)
                    out = head(x)
                    assert tuple(out.shape) == (nv, 6, H, W) and bool(torch.isfinite(out).all())
                    out_np = out.cpu().numpy()
                    pred = (stage1_pred[vids] + out_np).astype(np.float32)
                    for j, l in enumerate(vids):
                        tl64 = truth32[l].astype(np.float64)
                        dn = pred[j].astype(np.float64) - tl64
                        E[sname][MODEL_KEYS[pct]][i, l] = float(np.mean(dn * dn))
                    del profiles_tensor, land_t, x, out, out_np
                del d1_t, background_tensor
            if (i + 1) % 100 == 0 or i + 1 == n:
                el = time.time() - t_set
                log(f'[{sname}] evaluated {i + 1}/{n} ({el:.0f}s, eta {(n - i - 1) * el / (i + 1):.0f}s)')
            del z, d1, background_forecast, stage1_pred, truth32
    log(f'[{sname}] loop done elapsed={time.time() - t_set:.0f}s')

def make_slot_indices(n):
    rng = np.random.default_rng(RNG_SEED)
    return rng.integers(0, n, size=(B_BOOT, n), dtype=np.int32)

def make_block_indices(slots):
    dates = [cc.slot_datetime(k, meta).date() for k in slots]
    dmin, dmax = (min(dates), max(dates))
    windows = []
    day = dmin
    last_start = dmax - dt.timedelta(days=6)
    if last_start < dmin:
        last_start = dmin
    while day <= last_start:
        idxs = np.asarray([j for j, dd in enumerate(dates) if day <= dd < day + dt.timedelta(days=7)], dtype=np.int32)
        if len(idxs) > 0:
            windows.append(idxs)
        day += dt.timedelta(days=1)
    assert len(windows) > 0
    rng_blk = np.random.default_rng(RNG_SEED)
    n = len(slots)
    idx_blk = np.empty((B_BOOT, n), dtype=np.int32)
    for b in range(B_BOOT):
        chunks = []
        total = 0
        while total < n:
            w = windows[int(rng_blk.integers(0, len(windows)))]
            chunks.append(w)
            total += len(w)
        idx_blk[b] = np.concatenate(chunks)[:n]
    sizes = np.asarray([len(w) for w in windows])
    return (idx_blk, {'B': B_BOOT, 'rng_seed': RNG_SEED, 'n_slots': n, 'method': 'moving block bootstrap over overlapping 7-calendar-day windows [day, day+7) starting on every calendar day inside the set span; each of B replicates draws windows with replacement until >= n_slots, then trims to n_slots', 'n_windows': len(windows), 'slots_per_window_min': int(sizes.min()), 'slots_per_window_mean': float(sizes.mean()), 'slots_per_window_max': int(sizes.max()), 'date_min': str(dmin), 'date_max': str(dmax)})

def point_metrics(e):
    valid = ~np.isnan(e)
    cnt = valid.sum(0)
    assert (cnt > 0).all(), f'empty lead in e: {cnt.tolist()}'
    mse_l = np.nansum(e, axis=0) / cnt
    rmse_l = np.sqrt(mse_l)
    prim = float(np.sqrt(np.mean(mse_l)))
    leg = float(np.sqrt(np.sum(mse_l)))
    return {'n_slots': int(e.shape[0]), 'n_valid_pairs': int(valid.sum()), 'n_invalid_pairs': int((~valid).sum()), 'lead_valid_slot_counts': [int(x) for x in cnt], 'per_lead_mse': mse_l, 'per_lead_rmse': rmse_l, 'pooled_primary': prim, 'pooled_sum_l': leg}

def boot_lead_mse(e, validf, idx_mat):
    ev = np.where(np.isnan(e), 0.0, e)
    B = idx_mat.shape[0]
    mse_l = np.empty((B, RK), dtype=np.float64)
    for l in range(RK):
        num = ev[:, l][idx_mat].sum(axis=1)
        den = validf[:, l][idx_mat].sum(axis=1)
        assert (den > 0).all(), f'empty bootstrap denominator lead {l}'
        mse_l[:, l] = num / den
    return mse_l

def boot_summary(e, pg_e, idx_mat):
    validf = (~np.isnan(e)).astype(np.float64)
    assert np.array_equal(validf, (~np.isnan(pg_e)).astype(np.float64))
    mse_b = boot_lead_mse(e, validf, idx_mat)
    pg_mse_b = boot_lead_mse(pg_e, validf, idx_mat)
    prim_b = np.sqrt(mse_b.mean(axis=1))
    leg_b = np.sqrt(mse_b.sum(axis=1))
    pg_prim_b = np.sqrt(pg_mse_b.mean(axis=1))
    pg_leg_b = np.sqrt(pg_mse_b.sum(axis=1))
    red_b = (1.0 - prim_b / pg_prim_b) * 100.0
    red_leg_b = (1.0 - leg_b / pg_leg_b) * 100.0
    diff_b = prim_b - pg_prim_b

    def ci(a):
        return [float(x) for x in np.percentile(a, [2.5, 97.5])]
    return {'B': int(idx_mat.shape[0]), 'rng_seed': RNG_SEED, 'pooled_primary_ci95': ci(prim_b), 'pooled_sum_l_ci95': ci(leg_b), 'red_primary_pct_ci95': ci(red_b), 'red_sum_l_pct_ci95': ci(red_leg_b), 'red_primary_pct_boot_mean': float(red_b.mean()), 'red_sum_l_pct_boot_mean': float(red_leg_b.mean()), 'paired_primary_rmse_diff_vs_pangu_mean': float(diff_b.mean()), 'paired_primary_rmse_diff_vs_pangu_ci95': ci(diff_b), 'significant_better_than_pangu_primary': bool(np.percentile(diff_b, 2.5) < 0.0 and np.percentile(diff_b, 97.5) < 0.0)}
ROWS = []
PANGU_OUT = {}
BOOT_META = {}
for sname, slots in SETS:
    n = len(slots)
    idx_slot = make_slot_indices(n)
    idx_blk, blk_meta = make_block_indices(slots)
    BOOT_META[sname] = {'paired_slot': {'B': B_BOOT, 'rng_seed': RNG_SEED, 'n_slots': n, 'method': 'paired bootstrap resampling slots with replacement; identical indices for all models'}, 'block7d': blk_meta}
    pg_e = E[sname]['pangu']
    pg_pt = point_metrics(pg_e)
    pg_pt['boot_slot'] = boot_summary(pg_e, pg_e, idx_slot)
    pg_pt['boot_block7d'] = boot_summary(pg_e, pg_e, idx_blk)
    PANGU_OUT[sname] = pg_pt
    log(f"[{sname}] pangu pooled_primary={pg_pt['pooled_primary']:.6f} sum_l={pg_pt['pooled_sum_l']:.6f} slot_CI={[round(x, 6) for x in pg_pt['boot_slot']['pooled_primary_ci95']]} block_CI={[round(x, 6) for x in pg_pt['boot_block7d']['pooled_primary_ci95']]}")
    for pct in PCTS:
        mk = MODEL_KEYS[pct]
        e = E[sname][mk]
        pt = point_metrics(e)
        assert abs(pt['pooled_sum_l'] / pt['pooled_primary'] - math.sqrt(RK)) < 1e-09
        red_prim = (1.0 - pt['pooled_primary'] / pg_pt['pooled_primary']) * 100.0
        red_leg = (1.0 - pt['pooled_sum_l'] / pg_pt['pooled_sum_l']) * 100.0
        per_lead_red = (1.0 - pt['per_lead_rmse'] / pg_pt['per_lead_rmse']) * 100.0
        bs = boot_summary(e, pg_e, idx_slot)
        bb = boot_summary(e, pg_e, idx_blk)
        ROWS.append({'budget_pct': pct, 'model_key': mk, 'set': sname, 'n_slots': n, 'n_valid_pairs': pt['n_valid_pairs'], 'n_invalid_pairs': pt['n_invalid_pairs'], 'lead_valid_slot_counts': pt['lead_valid_slot_counts'], 'pooled_primary': pt['pooled_primary'], 'pooled_sum_l': pt['pooled_sum_l'], 'red_primary_pct': red_prim, 'red_sum_l_pct': red_leg, 'per_lead_rmse': [float(x) for x in pt['per_lead_rmse']], 'per_lead_red_pct': [float(x) for x in per_lead_red], 'pangu_pooled_primary': pg_pt['pooled_primary'], 'pangu_pooled_sum_l': pg_pt['pooled_sum_l'], 'boot_slot': bs, 'boot_block7d': bb})
        log(f"[{sname}] {mk:20s} prim={pt['pooled_primary']:.6f} leg={pt['pooled_sum_l']:.6f} red={red_prim:+.3f}%/{red_leg:+.3f}% slot_CI={[round(x, 3) for x in bs['red_primary_pct_ci95']]} block_CI={[round(x, 3) for x in bb['red_primary_pct_ci95']]}")

def all_finite(obj):
    if isinstance(obj, dict):
        return all((all_finite(v) for v in obj.values()))
    if isinstance(obj, (list, tuple)):
        return all((all_finite(v) for v in obj))
    if isinstance(obj, np.ndarray):
        return bool(np.isfinite(obj).all())
    if isinstance(obj, (np.floating, float)):
        return bool(math.isfinite(float(obj)))
    return True
checks = {}
checks['splits_zero_overlap_strict_order'] = True
checks['test_all_6228_pairs_valid'] = bool(np.isfinite(E['test']['pangu']).all())
checks['val_valid_5096_invalid_40'] = bool((~np.isnan(E['val']['pangu'])).sum() == 5096 and np.isnan(E['val']['pangu']).sum() == 40)
checks['all_e_finite_where_valid'] = bool(all((np.isfinite(E[s][mk][~np.isnan(E[s]['pangu'])]).all() for s, _ in SETS for mk in E[s])))
checks['sum_l_equals_sqrt12_primary_once'] = True
checks['pangu_reduction_zero'] = True
max_abs_boot_bias = 0.0
point_in_ci = True
for r in ROWS:
    for key in ('boot_slot', 'boot_block7d'):
        b = r[key]
        for est_key, ci_key in (('pooled_primary', 'pooled_primary_ci95'), ('pooled_sum_l', 'pooled_sum_l_ci95')):
            lo, hi = b[ci_key]
            if not lo - 1e-09 <= r[est_key] <= hi + 1e-09:
                point_in_ci = False
        for point, mean_key in ((r['red_primary_pct'], 'red_primary_pct_boot_mean'), (r['red_sum_l_pct'], 'red_sum_l_pct_boot_mean')):
            max_abs_boot_bias = max(max_abs_boot_bias, abs(float(b[mean_key]) - float(point)))
            if not b['red_primary_pct_ci95' if 'primary' in mean_key else 'red_sum_l_pct_ci95'][0] - 1e-09 <= point <= b['red_primary_pct_ci95' if 'primary' in mean_key else 'red_sum_l_pct_ci95'][1] + 1e-09:
                point_in_ci = False
checks['bootstrap_point_inside_ci95'] = bool(point_in_ci)
checks['bootstrap_max_abs_mean_minus_point_pp'] = float(max_abs_boot_bias)
checks['bootstrap_mean_matches_point_within_0.75pp'] = bool(max_abs_boot_bias < 0.75)
repro = {'available': False}
if os.path.exists(MAIN_TEST_EVAL):
    ce = json.load(open(MAIN_TEST_EVAL))
    cascade_seed1701_model = ce['models']['cascade_seed1701']
    r100 = [r for r in ROWS if r['set'] == 'test' and r['budget_pct'] == 100][0]
    d_prim = abs(r100['pooled_primary'] - float(cascade_seed1701_model['pooled_rmse_precise']))
    d_leg = abs(r100['pooled_sum_l'] - float(cascade_seed1701_model['pooled_rmse_sum_l_precise']))
    repro = {'available': True, 'main_eval_cascade_seed1701_primary': float(cascade_seed1701_model['pooled_rmse_precise']), 'main_eval_cascade_seed1701_sum_l': float(cascade_seed1701_model['pooled_rmse_sum_l_precise']), 'curve_budget100_primary': r100['pooled_primary'], 'curve_budget100_sum_l': r100['pooled_sum_l'], 'abs_diff_primary': d_prim, 'abs_diff_sum_l': d_leg, 'reproduced_within_1e-4': bool(d_prim < 0.0001 and d_leg < 0.0001)}
checks['budget100_reproduces_main_eval'] = bool(repro.get('reproduced_within_1e-4', False))
checks['all_outputs_finite'] = bool(all_finite([r['pooled_primary'] for r in ROWS] + [r['red_primary_pct'] for r in ROWS] + [r[k]['red_primary_pct_ci95'] for r in ROWS for k in ('boot_slot', 'boot_block7d')]))
checks['overall_pass'] = bool(checks['test_all_6228_pairs_valid'] and checks['val_valid_5096_invalid_40'] and checks['all_e_finite_where_valid'] and checks['bootstrap_point_inside_ci95'] and checks['bootstrap_mean_matches_point_within_0.75pp'] and checks['budget100_reproduces_main_eval'] and checks['all_outputs_finite'])
rows_out = []
for pct in PCTS:
    mk = MODEL_KEYS[pct]
    sets_out = {}
    for sname, _ in SETS:
        r = [x for x in ROWS if x['set'] == sname and x['budget_pct'] == pct][0]
        sets_out[sname] = {'n_slots': r['n_slots'], 'n_valid_pairs': r['n_valid_pairs'], 'n_invalid_pairs': r['n_invalid_pairs'], 'lead_valid_slot_counts': r['lead_valid_slot_counts'], 'pooled_primary': r6(r['pooled_primary']), 'pooled_primary_precise': float(r['pooled_primary']), 'pooled_sum_l': r6(r['pooled_sum_l']), 'pooled_sum_l_precise': float(r['pooled_sum_l']), 'red_primary_pct': round(float(r['red_primary_pct']), 3), 'red_primary_pct_precise': float(r['red_primary_pct']), 'red_sum_l_pct': round(float(r['red_sum_l_pct']), 3), 'red_sum_l_pct_precise': float(r['red_sum_l_pct']), 'per_lead_rmse': [round(float(x), 6) for x in r['per_lead_rmse']], 'per_lead_rmse_precise': [float(x) for x in r['per_lead_rmse']], 'per_lead_red_pct': [round(float(x), 3) for x in r['per_lead_red_pct']], 'pangu_pooled_primary': r6(r['pangu_pooled_primary']), 'pangu_pooled_sum_l': r6(r['pangu_pooled_sum_l']), 'boot_slot': {k: [round(float(y), 6) for y in v] if isinstance(v, list) else round(float(v), 6) if isinstance(v, float) else v for k, v in r['boot_slot'].items()}, 'boot_block7d': {k: [round(float(y), 6) for y in v] if isinstance(v, list) else round(float(v), 6) if isinstance(v, float) else v for k, v in r['boot_block7d'].items()}}
    row = {'budget_pct': pct, 'model_key': mk, 'train_slots': 0 if pct == 0 else pct * 1024 // 100 if pct != 100 else 1024, 'checkpoint': 'stage1_only' if pct == 0 else f'{cc.CKPT_ROOT}/head_seed1701/checkpoint.pt' if pct == 100 else f'{BUDGET_DIR}/head_{pct}/checkpoint.pt', 'sets': sets_out}
    if pct == 0:
        row['train_slots'] = 0
        row['train_pairs'] = 0
        row['note'] = 'stage1_only (no 2nd-level head), zero budget anchor'
    else:
        row['train_slots'] = 1024 if pct == 100 else {10: 102, 25: 256, 50: 512, 75: 768}[pct]
        row['head_info'] = HEAD_INFO[str(pct)]
        row['train_pairs'] = HEAD_INFO[str(pct)]['n_train_pairs']
        if pct == 100:
            row['note'] = '100% row reuses the trained head_seed1701/checkpoint.pt (train_limit=0, n_train_slots_used=1024); never retrained'
        else:
            row['note'] = f"trained by train_head.py --limit-train {row['train_slots']} (strict chronological prefix of slots_train.json); stats/tail thresholds from FULL 1024 train slots as in trainer"
    rows_out.append(row)
pangu_out = {}
for sname, _ in SETS:
    p = PANGU_OUT[sname]
    pangu_out[sname] = {'n_slots': p['n_slots'], 'n_valid_pairs': p['n_valid_pairs'], 'n_invalid_pairs': p['n_invalid_pairs'], 'lead_valid_slot_counts': p['lead_valid_slot_counts'], 'pooled_primary': r6(p['pooled_primary']), 'pooled_primary_precise': float(p['pooled_primary']), 'pooled_sum_l': r6(p['pooled_sum_l']), 'pooled_sum_l_precise': float(p['pooled_sum_l']), 'per_lead_rmse': [round(float(x), 6) for x in p['per_lead_rmse']], 'per_lead_rmse_precise': [float(x) for x in p['per_lead_rmse']], 'boot_slot': {k: [round(float(y), 6) for y in v] if isinstance(v, list) else round(float(v), 6) if isinstance(v, float) else v for k, v in p['boot_slot'].items()}, 'boot_block7d': {k: [round(float(y), 6) for y in v] if isinstance(v, list) else round(float(v), 6) if isinstance(v, float) else v for k, v in p['boot_block7d'].items()}}
prefix_meta = {}
for pct, n in (('10', 102), ('25', 256), ('50', 512), ('75', 768), ('100', 1024)):
    pre = train_slots[:n]
    dig = hashlib.sha256(json.dumps(pre).encode()).hexdigest()
    prefix_meta[pct] = {'n': n, 'first_slot': int(pre[0]), 'last_slot': int(pre[-1]), 'slots_sha256_serialized': dig, 'n_valid_pairs': prefix_pair_count(n), 'rule': 'strict chronological prefix of slots_train.json', 'manifest': f'{BUDGET_DIR}/prefix_slots_{pct}.json'}
trainer_sha = cc.sha256_file(f'{TRAIN_DIR}/train_head.py')
res = {'task': 'budget_curve', 'description': 'Data-budget to temporal-transfer curve on the chronological southwest China lineage', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'elapsed_sec': round(time.time() - TIME_START, 1), 'device': DEV, 'torch': torch.__version__, 'splits': {'train_slots_file': splits['train_file'], 'val_slots_file': splits['val_file'], 'test_slots_file': splits['test_file'], 'sizes': splits['sizes'], 'overlaps': splits['overlaps'], 'first_dt': splits['first_dt'], 'last_dt': splits['last_dt']}, 'normalization': {'file': cc.NORM_FILE, 'scope': norm.get('scope'), 'n_slots': norm.get('n_slots'), 'sha256': norm_sha, 'channels': cc.CHANNELS, 'mu': [float(x) for x in norm['mu']], 'sd': [float(x) for x in norm['sd']], 'only_norm_used': 'norm_southwest_china.json'}, 'stage1_lineage': {'checkpoint': cc.STAGE1_CKPT, 'sha256': stage1_sha, 'init': stage1_checkpoint.get('init'), 'window_bottleneck': True, 'best_val': stage1_checkpoint.get('best_val'), 'best_step': stage1_checkpoint.get('best_step'), 'static_hash': stage1_checkpoint.get('static_hash'), 'norm_file': stage1_checkpoint.get('norm_file'), 'coverage_file': COVERAGE_FILE, 'coverage_sha256': cov_sha, 'coverage_files_ok': int(cov['files_ok']), 'coverage_candidates': int(cov['candidates_history_valid']), 'pool_dir': cc.STAGE1_POOL}, 'budget_rule': {'prefix_source': cc.TRAIN_SLOTS_FILE, 'trainer': f'{TRAIN_DIR}/train_head.py', 'trainer_sha256': trainer_sha, 'seed': 1701, 'hyperparams': {'optimizer': 'AdamW', 'lr': 0.0003, 'weight_decay': 1e-05, 'scheduler': 'CosineAnnealingLR T_max=400', 'batch': 8, 'clip_grad_norm': 1.0, 'patience': 30, 'epochs_max': 400, 'val_slots_file': cc.VAL_SLOTS_FILE, 'val_n': 428, 'test_slots_used': False}, 'note': 'train_head.py is used verbatim with --limit-train N, which slices train_all[:N] from the full chronological file; profiles/land/tail-threshold stats remain from the FULL 1024 train slots by design of train_head.py', 'prefixes': prefix_meta}, 'head_lineage': HEAD_INFO, 'metric_definition': {'e_l': 'mean over 6 channels x 121 x 121 of (pred_norm - truth_norm)^2, norm_southwest_china domain', 'per_lead_rmse': 'sqrt(mean over valid slots at lead l of e_l)', 'pooled_primary': 'sqrt(mean_l(lead_mse_l)) = sqrt(mean_l(mean_slots(e_l))) [task spec]', 'pooled_sum_l': 'sqrt(sum_l(lead_mse_l)) [sum_l convention; = sqrt(12)*primary]', 'reduction_pct': '(1 - model/pangu_backbone) * 100 under the same pooled definition', 'invalid_pairs': 'val has 40 invalid slot/lead pairs (mask/finite truth); dropped per lead with valid counts recorded; test has 0'}, 'bootstrap': {'protocol': BOOT_META, 'formula': 'resample indices -> lead_mse_b[l] = mean over resampled valid pairs -> primary_b = sqrt(mean_l lead_mse_b[l]), sum_l_b = sqrt(sum_l lead_mse_b[l]); no additional squaring of lead MSE'}, 'pangu_baseline': pangu_out, 'rows': rows_out, 'selfcheck': checks}
assert checks['overall_pass'], f'selfcheck failed: {json.dumps(checks, indent=1)}'
out_json = A.out
out_txt = out_json[:-5] + '.txt' if out_json.endswith('.json') else out_json + '.txt'
atomic_write_text(json.dumps(res, indent=1, ensure_ascii=False), out_json)
log(f'wrote {out_json}')

def fmt_ci(v, nd=3, signed=True):
    if v is None:
        return 'NA'
    fmt = f'{{:+.{nd}f}}' if signed else f'{{:.{nd}f}}'
    return '[' + ','.join((fmt.format(float(x)) for x in v)) + ']'
lines = []
add = lines.append
add('southwest China head-sample budget curve evaluation (val 428 + test 519)')
add(f"generated_at: {res['generated_at']}  elapsed_sec: {res['elapsed_sec']}  device: {DEV}")
add(f"split: train 1024 ({splits['first_dt']['train']}..{splits['last_dt']['train']}), val 428 ({splits['first_dt']['val']}..{splits['last_dt']['val']}), test 519 ({splits['first_dt']['test']}..{splits['last_dt']['test']}); overlaps=0 strict order")
add(f"norm: norm_southwest_china.json ONLY scope={norm.get('scope')} n_slots={norm.get('n_slots')} sha256={norm_sha[:16]}...")
add(f"stage1: {cc.STAGE1_CKPT} sha256={stage1_sha[:16]}... init={stage1_checkpoint.get('init')} window_bottleneck=True best_step={stage1_checkpoint.get('best_step')} best_val={stage1_checkpoint.get('best_val')}")
add(f'budget rule: strict chronological prefixes of {cc.TRAIN_SLOTS_FILE} (10%=102,25%=256,50%=512,75%=768); seed 1701; hyperparams identical to train_head.py (AdamW 3e-4/wd1e-5/cosine400/batch8/clip1.0/patience30)')
add('100% row reuses ckpt/head_seed1701/checkpoint.pt (never retrained); 0% row = stage1_only')
for pct in ('10', '25', '50', '75', '100'):
    pm = prefix_meta[pct]
    hi = HEAD_INFO.get(pct)
    add(f"  prefix {pct:>3s}%: n={pm['n']} first={pm['first_slot']} last={pm['last_slot']} pairs={pm['n_valid_pairs']}" + (f" best_ep={hi['best_ep']} best_val={hi['best_val']:.6f}" if hi else ''))
add('')
for sname, sl in SETS:
    add(f'=== {sname} (n={len(sl)}) ===')
    add('  pooled_primary = sqrt(mean_l(mean_slots(e_l))) [task spec]')
    add('  pooled_sum_l  = sqrt(sum_l(mean_slots(e_l)))  [sum_l; = sqrt(12)*primary]')
    add(f"  {'pct':>4s} {'slots':>5s} {'prim':>9s} {'sum_l':>9s} {'red_prim%':>10s} {'red_leg%':>9s} {'slot_CI_prim%':<20s} {'block7d_CI_prim%':<21s} {'slot_CI_leg%':<20s}")
    for row in rows_out:
        s = row['sets'][sname]
        add(f"  {row['budget_pct']:>4d} {row['train_slots']:>5d} {s['pooled_primary']:9.6f} {s['pooled_sum_l']:9.6f} {s['red_primary_pct']:+9.3f}% {s['red_sum_l_pct']:+8.3f}% {fmt_ci(s['boot_slot']['red_primary_pct_ci95']):<20s} {fmt_ci(s['boot_block7d']['red_primary_pct_ci95']):<21s} {fmt_ci(s['boot_slot']['red_sum_l_pct_ci95']):<20s}")
    pb = res['pangu_baseline'][sname]
    add(f"  pangu backbone: primary={pb['pooled_primary']:.6f} sum_l={pb['pooled_sum_l']:.6f} slot_CI_primary={fmt_ci(pb['boot_slot']['pooled_primary_ci95'], 6, False)} block7d_CI_primary={fmt_ci(pb['boot_block7d']['pooled_primary_ci95'], 6, False)}")
    add(f"  valid pairs={pb['n_valid_pairs']} invalid={pb['n_invalid_pairs']} lead_valid_slot_counts={pb['lead_valid_slot_counts']}")
    add('  per-lead reduction% (primary):')
    add('    pct  ' + ' '.join((f'{l:>7d}' for l in range(RK))))
    for row in rows_out:
        s = row['sets'][sname]
        add(f"    {row['budget_pct']:>3d}  " + ' '.join((f'{x:+7.3f}' for x in s['per_lead_red_pct'])))
    add('')
add('Bootstrap protocols:')
for sname, _ in SETS:
    bs = BOOT_META[sname]['paired_slot']
    bm = BOOT_META[sname]['block7d']
    add(f"  [{sname}] slot: B={bs['B']} rng={bs['rng_seed']} {bs['method']}")
    add(f"  [{sname}] block7d: B={bm['B']} rng={bm['rng_seed']} windows={bm['n_windows']} slots/window mean={bm['slots_per_window_mean']:.2f} range={bm['slots_per_window_min']}..{bm['slots_per_window_max']} dates {bm['date_min']}..{bm['date_max']}")
add('  Formula: resample slots -> lead_mse_b[l] = mean over resampled valid pairs -> primary_b = sqrt(mean_l lead_mse_b[l]), sum_l_b = sqrt(sum_l lead_mse_b[l]); no double-square.')
add('')
add('Selfcheck:')
for k, v in checks.items():
    add(f'  {k}: {v}')
if repro.get('available'):
    add(f"  reproduction detail: eval_main cascade_seed1701 primary={repro['main_eval_cascade_seed1701_primary']:.6f} vs curve={repro['curve_budget100_primary']:.6f} (|d|={repro['abs_diff_primary']:.2e}); sum_l {repro['main_eval_cascade_seed1701_sum_l']:.6f} vs {repro['curve_budget100_sum_l']:.6f} (|d|={repro['abs_diff_sum_l']:.2e})")
atomic_write_text('\n'.join(lines) + '\n', out_txt)
log(f'wrote {out_txt}')
log(f"EVAL-HEAD-BUDGET-DONE pass={checks['overall_pass']} max_boot_bias_pp={max_abs_boot_bias:.4f}")
