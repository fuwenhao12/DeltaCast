"""Precompute 47-channel inputs and targets for the single-stage model.
Inputs: checkpoint, split files, and precomputation configuration.
Outputs: per-slot NPZ precomputation pool."""
import argparse
import datetime as dt
import json
import os
import sys
import time
import numpy as np
import torch
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
import common as cc
import single_stage_47ch_common as fs
RK = fs.RK_FULL
ap = argparse.ArgumentParser(description='Precompute 47-channel inputs and targets for the single-stage model.')
ap.add_argument('--checkpoint', required=True, help='checkpoint file to load')
ap.add_argument('--out-dir', required=True, help='output directory')
ap.add_argument('--cpu', action='store_true', help='run on CPU')
ap.add_argument('--limit-slots', type=int, default=0, help='evaluate first N slots only (0 = all)')
A = ap.parse_args()
DEV = 'cpu' if A.cpu else 'cuda' if torch.cuda.is_available() else 'cpu'

def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)

def atomic_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
out_dir = A.out_dir
out_abs = os.path.abspath(out_dir)
for _ro in (os.path.abspath(cc.STAGE1_POOL), os.path.abspath(f'{cc.DATA_ROOT}/independent_seeds/stage1')):
    assert not (out_abs == _ro or out_abs.startswith(_ro + os.sep)), f'refusing to write single_stage_47ch pool into read-only Stage-1 pool dir: {_ro}'
log(f'precompute_single_stage_47ch start pid={os.getpid()} torch={torch.__version__} cuda={torch.cuda.is_available()} dev={DEV} ckpt={A.checkpoint} out_dir={out_dir} limit_slots={A.limit_slots}')
splits = cc.validate_splits()
meta = splits['meta']
days, hours, mask = (meta['days'], meta['hours'], meta['mask'])
N = len(days)
T = N * 4
norm = cc.ensure_norm(verbose=False)
CH = np.load(cc.ALL_DATA, mmap_mode='r')
mu = torch.tensor(norm['mu'], dtype=torch.float32, device=DEV).view(6, 1, 1)
sd = torch.tensor(norm['sd'], dtype=torch.float32, device=DEV).view(6, 1, 1)
static_np, static_hash = cc.build_static_terrain(splits['train'], meta, CH)
STATIC = torch.from_numpy(static_np[None]).to(DEV)
LUT = torch.from_numpy(np.load(cc.LUT_PATH)).to(DEV)
assert tuple(LUT.shape) == (16, 121, 121), tuple(LUT.shape)
land_mm = fs.load_land_mm()
stats = fs.compute_train_stats(splits['train'], meta, land_mm, log=log)
assert os.path.exists(A.checkpoint), f'missing single_stage_47ch checkpoint: {A.checkpoint}'
ckpt_sha = cc.sha256_file(A.checkpoint)
norm_sha = cc.sha256_file(cc.NORM_FILE)
ck = torch.load(A.checkpoint, map_location='cpu', weights_only=False)
assert ck.get('experiment') == 'single_stage_47ch_same_input_single_stage', f"checkpoint experiment mismatch: {ck.get('experiment')}"
assert int(ck.get('global_channels', -1)) == fs.GLOBAL_CHANNELS, f"checkpoint global_channels={ck.get('global_channels')}"
assert ck.get('init') == 'random_from_scratch', f"checkpoint init is not random_from_scratch: {ck.get('init')}"
assert ck.get('window_bottleneck') is True, 'checkpoint window_bottleneck is not True'
assert ck.get('train_window_bottleneck') is True, 'checkpoint train_window_bottleneck is not True'
assert ck.get('precompute_window_bottleneck') is True, 'checkpoint precompute_window_bottleneck is not True'
assert os.path.abspath(str(ck.get('norm_file', ''))) == os.path.abspath(cc.NORM_FILE), f"checkpoint norm_file mismatch: {ck.get('norm_file')}"
if ck.get('norm_sha256'):
    assert str(ck['norm_sha256']) == norm_sha, 'checkpoint norm_sha256 mismatch'
assert int(ck.get('n_train_slots_used', -1)) == 1024, f"checkpoint n_train_slots_used={ck.get('n_train_slots_used')}"
assert int(ck.get('train_limit', 0)) == 0, f"checkpoint has train_limit={ck.get('train_limit')}"
if ck.get('static_hash'):
    assert str(ck['static_hash']) == static_hash, 'checkpoint static_hash != recomputed train-only static terrain'
for _name in ('profiles_mean', 'profiles_std', 'land_mean', 'land_std'):
    assert _name in ck, f'checkpoint missing {_name}'
    _diff = float(np.max(np.abs(np.asarray(ck[_name], dtype=np.float32) - stats[_name])))
    log(f'stats check vs checkpoint {_name}: max_abs_diff={_diff:.3e}')
    assert _diff <= 1e-06, f'stats mismatch {_name}: {_diff}'
state = ck.get('best_state') or ck.get('model')
assert state is not None, 'checkpoint has neither best_state nor model'
model, n_params = fs.build_model(LUT, mu, sd, DEV)
model = model.to(DEV)
if ck.get('params'):
    assert int(ck['params']) == int(n_params), f"checkpoint params={ck['params']} vs built {n_params}"
model.eval()
missing, unexpected = model.load_state_dict(state, strict=True)
assert len(missing) == 0 and len(unexpected) == 0, (list(missing)[:5], list(unexpected)[:5])
log(f"loaded single_stage_47ch ckpt={A.checkpoint} sha256={ckpt_sha[:16]}... init={ck.get('init')} best_step={ck.get('best_step')} best_val={ck.get('best_val')} window_bottleneck=True strict=True global_channels=47 params={n_params}")
log(f'norm_southwest_china sha256={norm_sha[:16]}... static_hash={static_hash[:16]}...')

def normalized_frame(k):
    return fs.X(k, CH, mu, sd, DEV)
all_slots = sorted(set(splits['train']) | set(splits['val']) | set(splits['test']))
assert len(all_slots) == 1971, len(all_slots)
split_of = {}
for k in splits['train']:
    split_of[k] = 'train'
for k in splits['val']:
    split_of[k] = 'val'
for k in splits['test']:
    split_of[k] = 'test'
candidates = []
hist_skipped = []
for k in all_slots:
    if not all((cc.valid_kl(k + d, meta, CH) for d in (-3, -2, -1, 0))):
        hist_skipped.append(int(k))
        continue
    bp = cc.background_path(k, meta)
    if not os.path.exists(bp):
        raise SystemExit(f'FATAL: missing bg file for slot {k}: {bp}')
    candidates.append(int(k))
log(f'slots union={len(all_slots)} candidates(history-valid)={len(candidates)} history_skipped={len(hist_skipped)} {hist_skipped[:20]}')
lead_flags = {k: [cc.valid_kl(k + 1 + l, meta, CH) for l in range(RK)] for k in candidates}
valid_pair_counts = {sp: [sum((1 for k in candidates if split_of[k] == sp and lead_flags[k][l])) for l in range(RK)] for sp in ('train', 'val', 'test')}
log(f"valid target pairs per lead: train={valid_pair_counts['train']} val={valid_pair_counts['val']} test={valid_pair_counts['test']}")
if A.limit_slots > 0:
    target_candidates = candidates[:A.limit_slots]
    log(f'LIMIT --limit-slots={A.limit_slots}: partial pool over {len(target_candidates)} slots')
else:
    target_candidates = candidates
os.makedirs(out_dir, exist_ok=True)
COVERAGE_FILE = os.path.join(out_dir, 'precompute_coverage.json')

def existing_ok(path):
    if not os.path.exists(path):
        return False
    try:
        z = np.load(path)
        ok = 'd1' in z.files and 'bg6' in z.files and (tuple(z['d1'].shape) == (RK, 6, 121, 121)) and (tuple(z['bg6'].shape) == (RK, 6, 121, 121)) and (z['d1'].dtype == np.float16) and (z['bg6'].dtype == np.float16)
        z.close()
        return bool(ok)
    except Exception:
        return False
pending = []
n_existing = 0
for k in target_candidates:
    outp = os.path.join(out_dir, f'slot_{k}.npz')
    if existing_ok(outp):
        n_existing += 1
    else:
        pending.append(k)
log(f'idempotent scan: existing={n_existing} pending={len(pending)} out_dir={out_dir}')
t_start = time.time()
n_done = 0
with torch.inference_mode():
    for k in pending:
        outp = os.path.join(out_dir, f'slot_{k}.npz')
        w0 = torch.stack([normalized_frame(k + d) for d in (-3, -2, -1, 0)])[None]
        background_forecast = fs.load_background_forecast(k, meta, mu, sd, DEV)
        st35 = torch.from_numpy(fs.static_features_for_slot(k, meta, stats, land_mm)).to(DEV)
        g47 = fs.single_stage_inputs_all(background_forecast, st35)
        directional_barriers, directional_barriers_moisture = fs.directional_barriers_from_background_forecast(background_forecast, mu, sd, LUT)
        wf = w0.clone()
        nfs = []
        for l in range(RK):
            kl = k + 1 + l
            if not lead_flags[k][l]:
                nf = background_forecast[min(l, 11)]
            else:
                pl = model(wf, g47[min(l, 11)][None], STATIC, lead=l, directional_barrier=directional_barriers[min(l, 11)][None], directional_barrier_moisture=directional_barriers_moisture[min(l, 11)][None])
                inc = pl['increment'].float()
                if inc.dim() == 4:
                    inc = inc[0]
                nf = background_forecast[min(l, 11)] + inc
            nfs.append(nf)
            wf = torch.cat([wf[:, 1:], nf[None, None]], dim=1)
        d1 = torch.stack(nfs) - background_forecast
        assert bool(torch.isfinite(d1).all()) and bool(torch.isfinite(background_forecast).all()), f'non-finite slot {k}'
        tmp = os.path.join(out_dir, f'slot_{k}.tmp.npz')
        final = os.path.join(out_dir, f'slot_{k}.npz')
        np.savez(tmp, d1=d1.half().cpu().numpy(), background_forecast=background_forecast.half().cpu().numpy(), val=np.uint8(1 if split_of[k] == 'val' else 0))
        os.replace(tmp, final)
        n_done += 1
        if n_done % 25 == 0 or n_done == len(pending):
            el = time.time() - t_start
            log(f'precompute {n_done}/{len(pending)} ({el / n_done:.2f}s/slot, eta {(len(pending) - n_done) * el / n_done / 60:.1f}min)')
files_ok = sum((1 for k in target_candidates if existing_ok(os.path.join(out_dir, f'slot_{k}.npz'))))
if A.limit_slots <= 0:
    assert files_ok == len(candidates), f'coverage failure: {files_ok}/{len(candidates)}'
coverage = {'task': 'precompute_single_stage_47ch', 'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'checkpoint': os.path.abspath(A.checkpoint), 'checkpoint_sha256': ckpt_sha, 'norm_file': cc.NORM_FILE, 'norm_sha256': norm_sha, 'norm_scope': norm.get('scope'), 'static_hash': static_hash, 'init': ck.get('init'), 'window_bottleneck': True, 'train_window_bottleneck': True, 'precompute_window_bottleneck': True, 'global_channels': int(fs.GLOBAL_CHANNELS), 'experiment': 'single_stage_47ch_same_input_single_stage', 'out_dir': os.path.abspath(out_dir), 'slots_union': len(all_slots), 'candidates_history_valid': len(candidates), 'history_skipped': hist_skipped, 'files_ok': files_ok, 'n_existing_at_start': n_existing, 'n_computed': n_done, 'limit_slots_debug': int(A.limit_slots), 'split_sizes': splits['sizes'], 'split_files': {'train': splits['train_file'], 'val': splits['val_file'], 'test': splits['test_file']}, 'valid_target_pairs_per_lead': valid_pair_counts, 'dtype': 'float16', 'keys': ['d1', 'bg6', 'val'], 'shape': [RK, 6, 121, 121], 'elapsed_sec': round(time.time() - t_start, 1)}
atomic_json(coverage, COVERAGE_FILE)
log(f'coverage -> {COVERAGE_FILE} files_ok={files_ok}/{len(target_candidates)} computed={n_done} existing={n_existing} skipped_history={len(hist_skipped)}')
log(f'PRECOMPUTE-SINGLE-STAGE-47CH-DONE files={files_ok} out_dir={out_dir} elapsed={time.time() - t_start:.0f}s')
