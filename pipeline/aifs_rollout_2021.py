"""Roll out AIFS-Single on January 2021 N320 states for 72 hours.
Inputs: N320 NPZ slots, static fields, and the AIFS-Single checkpoint.
Outputs: 12x6x121x121 float32 rollout arrays."""
import datetime as dt
import importlib.util
import json
import os
import sys
import time
import numpy as np
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('ANEMOI_INFERENCE_NUM_CHUNKS', '16')
ARCO = os.environ.get('AIFS2021_ROOT', '/data/deltacast/arco_aifs_2021_n320')
SLOTS_JSON = os.path.join(ARCO, 'slots_january_2021.json')
STATICS = os.path.join(ARCO, 'statics_n320.npz')
OUT_DIR = os.environ.get('AIFS2021_ROLL_OUT', '/data/deltacast/arco_2021/aifs_roll')
REFERENCE_MODULE = 'pipeline/aifs_reference.py'

def log(m):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

def nonempty(path):
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False

def load_reference_module():
    if not os.path.isfile(REFERENCE_MODULE):
        raise FileNotFoundError(REFERENCE_MODULE)
    spec = importlib.util.spec_from_file_location('aifs_reference_module', REFERENCE_MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.INIT_DIR = ARCO
    assert mod.CHANNELS == [('t', 850), ('u', 850), ('v', 850), ('q', 850), ('z', 500), ('z', 1000)], mod.CHANNELS
    return mod

def n320_path(tag):
    return os.path.join(ARCO, f'n320_{tag}.npz')

def out_path(tag):
    return os.path.join(OUT_DIR, f'aifs_roll_{tag}.npy')

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if not os.path.isfile(SLOTS_JSON):
        raise FileNotFoundError(SLOTS_JSON)
    slots = json.load(open(SLOTS_JSON))
    slots.sort(key=lambda s: s['init_iso'])
    log(f"start slots={len(slots)} arco={ARCO} out={OUT_DIR} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    ready_items = []
    pending = []
    not_ready = []
    for s in slots:
        tag = s['tag']
        init_dt = dt.datetime.fromisoformat(s['init_iso'])
        prev_dt = dt.datetime.fromisoformat(s['prev_iso'])
        init_tag = init_dt.strftime('%Y%m%d_%H')
        prev_tag = prev_dt.strftime('%Y%m%d_%H')
        if not (nonempty(n320_path(init_tag)) and nonempty(n320_path(prev_tag))):
            not_ready.append(tag)
            continue
        ready_items.append(s)
        if nonempty(out_path(tag)):
            continue
        pending.append((s, init_dt, out_path(tag)))
    existing = len(ready_items) - len(pending)
    log(f'scan ready={len(ready_items)} existing={existing} pending={len(pending)} not_ready={len(not_ready)}' + (f' not_ready_sample={not_ready[:6]}' if not_ready else ''))
    if not pending:
        log(f'AIFS-ROLL-DONE ready={len(ready_items)} done={existing}')
        return 0
    if not os.path.isfile(STATICS):
        raise FileNotFoundError(STATICS)
    sz = np.load(STATICS)
    statics = {k: sz[k] for k in sz.files}
    log(f'statics keys={sorted(statics)} shape={tuple(next(iter(statics.values())).shape)}')
    ref = load_reference_module()
    log(f'reference loaded from {REFERENCE_MODULE}; CKPT={ref.CKPT}; INIT_DIR->{ref.INIT_DIR}')
    runner = ref.SimpleRunner(ref.CKPT, device='cuda')
    log('[runner] loaded SimpleRunner(device=cuda)')
    failed = []
    t_all = time.time()
    for i, (s, init_dt, out) in enumerate(pending):
        tag = s['tag']
        t0 = time.time()
        try:
            state = ref.build_state(init_dt, statics)
            frames = ref.rollout(runner, state)
            if frames.shape != (12, 6, 121, 121):
                raise ValueError(f'unexpected rollout shape {frames.shape}')
            if not np.isfinite(frames).all():
                raise ValueError('non-finite rollout output')
            tmp = out + '.tmp.npy'
            np.save(tmp, frames.astype(np.float32))
            os.replace(tmp, out)
            log(f'[SLOT] {i + 1}/{len(pending)} tag={tag} wall={time.time() - t0:.1f}s shape={frames.shape} t850_mean={float(frames[:, 0].mean()):.2f}')
        except Exception as e:
            failed.append(tag)
            log(f'[SLOT-ERR] {i + 1}/{len(pending)} tag={tag}: {repr(e)[:300]}')
            try:
                tmp = out + '.tmp.npy'
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
    done = sum((1 for s in ready_items if nonempty(out_path(s['tag']))))
    log(f'elapsed={time.time() - t_all:.1f}s failed={len(failed)}' + (f' failed_tags={failed[:8]}' if failed else ''))
    log(f'AIFS-ROLL-DONE ready={len(ready_items)} done={done}')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
