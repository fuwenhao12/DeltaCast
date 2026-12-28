"""AIFS-Single v1.0 inference reference wrapper.

Loads N320 initial states, builds an anemoi-inference SimpleRunner state, and
rolls out 72 hours of six-channel regional fields for the rollout scripts.
Inputs: N320 NPZ initial states and static fields.
Outputs: 12x6x121x121 float32 regional rollout frames.
"""
import datetime as dt
import json
import os
import time
import numpy as np
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('ANEMOI_INFERENCE_NUM_CHUNKS', '16')
import torch
from anemoi.inference.runners.simple import SimpleRunner
import earthkit.regrid as ekr
CKPT = '/data/models/aifs/aifs-single-mse-1.0.ckpt'
INIT_DIR = '/data/deltacast/aifs_init'
ROLL_DIR = '/data/deltacast/aifs_roll'
VAL_REFERENCE = '/data/deltacast/aifs_roll/aifs_roll_2020122200.npy'
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
PL_KEYS = [f'{v}_{lv}' for v in ('z', 't', 'u', 'v', 'w', 'q') for lv in LEVELS]
SFC_KEYS = ['10u', '10v', '2d', '2t', 'msl', 'skt', 'sp', 'tcw', 'swvl1', 'swvl2', 'stl1', 'stl2']
CHANNELS = [('t', 850), ('u', 850), ('v', 850), ('q', 850), ('z', 500), ('z', 1000)]
MAX_WAIT_IDLE_MIN = 45

def log(m):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

def n320_to_region(a):
    g = ekr.interpolate(np.asarray(a, dtype='float64'), {'grid': 'N320'}, {'grid': (0.25, 0.25)})
    return np.asarray(g).reshape(721, 1440)[200:321, 360:481]

def load_n320(tag):
    z = np.load(os.path.join(INIT_DIR, f'n320_{tag}.npz'))
    return {k: z[k] for k in z.files}

def build_state(init_dt, statics):
    init_tag = init_dt.strftime('%Y%m%d_%H')
    prev_dt = init_dt - dt.timedelta(hours=6)
    prev_tag = prev_dt.strftime('%Y%m%d_%H')
    fi = load_n320(init_tag)
    fp = load_n320(prev_tag)
    fields = {}
    for key in PL_KEYS + SFC_KEYS:
        fields[key] = np.stack([fp[key], fi[key]])
    for k, v in statics.items():
        fields[k] = np.stack([v, v])
    return dict(date=init_dt, fields=fields)

def rollout(runner, state):
    frames = np.empty((12, 6, 121, 121), dtype='float32')
    n = 0
    for st in runner.run(input_state=state, lead_time=72):
        lat = st.get('latitudes')
        lon = st.get('longitudes')
        if n == 0 and lat is not None:
            m = (lat >= 10.0) & (lat <= 40.0) & (lon >= 90.0) & (lon <= 120.0)
            globals()['NPTS_OK'] = bool(m.sum() == 121 * 121)
        for j, (v, lv) in enumerate(CHANNELS):
            frames[n, j] = n320_to_region(st['fields'][f'{v}_{lv}'])
        n += 1
    assert n == 12, f'steps={n}'
    return frames

def main():
    os.makedirs(ROLL_DIR, exist_ok=True)
    slots = [(k, dt.datetime.strptime(s, '%Y-%m-%d %H:%M:%S')) for k, s in json.load(open(f'{INIT_DIR}/val_slots.json'))]
    slots.sort(key=lambda x: x[1])
    log(f'[slots] {len(slots)}')
    runner = SimpleRunner(CKPT, device='cuda')
    log('[runner] loaded')
    sz = np.load(os.path.join(INIT_DIR, 'statics_n320.npz'))
    statics = {k: sz[k] for k in sz.files}
    val_marker = os.path.join(INIT_DIR, '.val_done')

    def try_validate():
        if os.path.exists(val_marker):
            return
        need = [os.path.join(INIT_DIR, f'n320_{t}.npz') for t in ('20201222_00', '20201221_18')]
        if not all((os.path.exists(p) for p in need)):
            return
        val_dt = dt.datetime(2020, 12, 22, 0)
        t0 = time.time()
        try:
            state = build_state(val_dt, statics)
            frames = rollout(runner, state)
            reference = np.load(VAL_REFERENCE)
            diff = frames - reference
            rep = {f'ch{j}_{v}_{lv}': {'rmse': float(np.sqrt((diff[:, j] ** 2).mean())), 'maxabs': float(np.abs(diff[:, j]).max())} for j, (v, lv) in enumerate(CHANNELS)}
            overall = float(np.sqrt((diff ** 2).mean()))
            ok = overall < 0.5 and rep['ch0_t_850']['rmse'] < 0.3
            json.dump({'overall_rmse': overall, 'per_ch': rep, 'ok': bool(ok), 'wall': time.time() - t0}, open(val_marker, 'w'), indent=1)
            log(f"[VAL] overall_rmse={overall:.5f} t850={rep['ch0_t_850']} ok={ok}")
            if not ok:
                log('[VAL] FAIL -> abort (pipeline output differs from the stored reference; batch rollout blocked)')
                os._exit(3)
        except Exception as e:
            log(f'[VAL-ERR] {repr(e)[:300]} (will retry when the data are ready)')
    try_validate()
    t_start = time.time()
    last_progress = time.time()
    pending = [(k, d) for k, d in slots]
    while pending:
        try_validate()
        nxt = []
        for k, d in pending:
            tag = d.strftime('%Y%m%d%H')
            out = os.path.join(ROLL_DIR, f'aifs_roll_{tag}.npy')
            if os.path.exists(out):
                continue
            itag = d.strftime('%Y%m%d_%H')
            ptag = (d - dt.timedelta(hours=6)).strftime('%Y%m%d_%H')
            if os.path.exists(os.path.join(INIT_DIR, f'n320_{itag}.npz')) and os.path.exists(os.path.join(INIT_DIR, f'n320_{ptag}.npz')):
                t0 = time.time()
                try:
                    state = build_state(d, statics)
                    frames = rollout(runner, state)
                    tmp = out + '.tmp.npy'
                    np.save(tmp, frames)
                    os.replace(tmp, out)
                    log(f'[SLOT] k={k} {tag} wall={time.time() - t0:.0f}s')
                    last_progress = time.time()
                except Exception as e:
                    log(f'[SLOT-ERR] k={k} {tag}: {repr(e)[:300]}')
                    if time.time() - t0 > 300:
                        nxt.append((k, d))
                    else:
                        time.sleep(10)
                        nxt.append((k, d))
                    last_progress = max(last_progress, time.time() - 600)
            else:
                nxt.append((k, d))
        pending = nxt
        if pending and time.time() - last_progress > MAX_WAIT_IDLE_MIN * 60:
            log(f'[ABORT-WAIT] {len(pending)} slots pending, no progress {MAX_WAIT_IDLE_MIN}min -> exit')
            return 4
        if pending:
            if os.path.exists(os.path.join(INIT_DIR, '.pull_done')) and int(time.time()) % 300 < 35:
                miss = sorted({d.strftime('%Y%m%d_%H') for _, d in pending})
                log(f'[WAIT] pull_done but {len(pending)} slots missing n320: {miss[:6]}...')
            time.sleep(30)
    log('ALL-SLOTS-DONE')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
