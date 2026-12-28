"""Generate Pangu background forecasts for the Rocky Mountains dataset.
Inputs: Rocky Mountains truth and profiles, ERA5 fields, and the Pangu ONNX model.
Outputs: background rollout arrays."""
import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import sys
import time
import numpy as np
import eccodes as ec
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
import onnxruntime as ort
WORK = '/root/deltacast/rockies'
DATA = '/data/deltacast/rockies/data'
OUTDIR = '/data/deltacast/rockies/pangu_background'
ONNX_6H = '/data/models/pangu/pangu_weather_6.onnx'
ERA = '/data/deltacast/era5'
ROLL = '/data/deltacast/aifs_roll'
ROWS = slice(140, 261)
COLS = slice(940, 1061)
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
PL_ORDER = [('z', 'geopotential'), ('q', 'specific_humidity'), ('t', 'temperature'), ('u', 'u_component_of_wind'), ('v', 'v_component_of_wind')]
SFC_ORDER = ['msl', '10u', '10v', '2t']
CROP_CH = [('t', 850), ('u', 850), ('v', 850), ('q', 850), ('z', 500), ('z', 1000)]
START = dt.datetime(2020, 9, 1, 0)
T_GRID = 492

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def slot_tkey(s):
    return f'{s[:8]}_{int(s[8:10]) * 100:04d}'

class GribReader:

    def __init__(self, index):
        self.idx = index
        self.fh = {}

    def _handle(self, base):
        h = self.fh.get(base)
        if h is None:
            h = open(f'{ERA}/{base}', 'rb')
            self.fh[base] = h
        return h

    def read(self, entry):
        base, off = entry
        fh = self._handle(base)
        fh.seek(int(off))
        g = ec.codes_grib_new_from_file(fh)
        if g is None:
            raise RuntimeError(f'decode fail {base}@{off}')
        try:
            a = ec.codes_get_values(g).reshape(721, 1440).astype(np.float32)
        finally:
            ec.codes_release(g)
        return a

    def close(self):
        for h in self.fh.values():
            h.close()
        self.fh = {}

def load_inputs(reader, index, tag):
    tk = slot_tkey(tag)
    pl = index['pl'][tk]
    sf = index['sfc'][tk]
    upper = np.empty((5, 13, 721, 1440), np.float32)
    for vi, (short, _long) in enumerate(PL_ORDER):
        for li, lv in enumerate(LEVELS):
            k = f'{short}_{lv}'
            if k not in pl:
                raise KeyError(f'missing {tag} {k}')
            upper[vi, li] = reader.read(pl[k])
    surface = np.empty((4, 721, 1440), np.float32)
    for i, p in enumerate(SFC_ORDER):
        if p not in sf:
            raise KeyError(f'missing sfc {tag} {p}')
        surface[i] = reader.read(sf[p])
    if not (np.isfinite(upper).all() and np.isfinite(surface).all()):
        raise RuntimeError(f'non-finite input {tag}')
    return (upper, surface)

def cropped6(upper):
    vi = {s: i for i, (s, _) in enumerate(PL_ORDER)}
    li = {lv: i for i, lv in enumerate(LEVELS)}
    return np.stack([upper[vi[v], li[lv], ROWS, COLS] for v, lv in CROP_CH]).astype(np.float32)

def make_sess(use_cpu=False):
    if use_cpu:
        prov = ['CPUExecutionProvider']
    else:
        prov = [('CUDAExecutionProvider', {'gpu_mem_limit': int(34 * 1024 ** 3), 'arena_extend_strategy': 'kSameAsRequested'}), 'CPUExecutionProvider']
    sess = ort.InferenceSession(ONNX_6H, providers=prov)
    got = sess.get_providers()
    log(f'ORT providers requested={(prov[0] if isinstance(prov[0], str) else prov[0][0])} got={got}')
    if not use_cpu and 'CUDAExecutionProvider' not in got:
        raise RuntimeError(f'CUDA provider not active: {got}')
    return sess

def main():
    ap = argparse.ArgumentParser(description='Generate Pangu background forecasts for the Rocky Mountains dataset.')
    ap.add_argument('--out', default=OUTDIR, help='output file path')
    ap.add_argument('--quick-run', action='store_true', help='run a reduced quick evaluation')
    ap.add_argument('--slot', default='', help='slot index')
    ap.add_argument('--cpu', action='store_true', help='run on CPU')
    ap.add_argument('--steps', type=int, default=0, help='training steps')
    args = ap.parse_args()
    outdir = args.out
    os.makedirs(outdir, exist_ok=True)
    steps = args.steps if args.steps else 12
    if not args.quick_run:
        steps = 12
    index = json.load(open(f'{DATA}/grib_index.json'))
    slots = sorted((os.path.basename(f)[len('aifs_roll_'):-4] for f in __import__('glob').glob(f'{ROLL}/aifs_roll_*.npy')))

    def outpath(s):
        return f'{outdir}/background_roll_{s[:8]}_{s[8:10]}.npy'
    if args.quick_run:
        pending = [args.slot] if args.slot else [slots[0]]
    else:
        pending = [s for s in slots if not os.path.exists(outpath(s))]
    log(f'quick_run={args.quick_run} steps={steps} slots_total={len(slots)} pending={len(pending)} out={outdir}')
    if not pending:
        log('PANGU-BG-DONE nothing to do')
        return
    sess = make_sess(args.cpu)
    reader = GribReader(index)
    t0 = time.time()
    n_read = n_inf = 0.0
    ex = cf.ThreadPoolExecutor(max_workers=1)
    fut = ex.submit(load_inputs, reader, index, pending[0])
    for i, s in enumerate(pending):
        ts = time.time()
        upper, surface = fut.result()
        if i + 1 < len(pending):
            fut = ex.submit(load_inputs, reader, index, pending[i + 1])
        t_read = time.time() - ts
        inp, inps = (upper, surface)
        frames = []
        ti = time.time()
        for _ in range(steps):
            inp, inps = sess.run(None, {'input': inp, 'input_surface': inps})
            frames.append(cropped6(inp))
        t_inf = time.time() - ti
        arr = np.stack(frames).astype(np.float32)
        if not np.isfinite(arr).all():
            raise RuntimeError(f'non-finite output {s}')
        tmp = outpath(s) + '.tmp.npy'
        np.save(tmp, arr)
        os.replace(tmp, outpath(s))
        n_read += t_read
        n_inf += t_inf
        el = time.time() - t0
        log(f'[{i + 1}/{len(pending)}] {s} done read={t_read:.1f}s inf={t_inf:.1f}s shape={arr.shape} t850_mean={float(arr[:, 0].mean()):.1f} z500_mean={float(arr[:, 4].mean()):.0f} avg_read={n_read / (i + 1):.1f}s avg_inf={n_inf / (i + 1):.1f}s elapsed={el:.0f}s')
        if args.quick_run:
            t = dt.datetime.strptime(s, '%Y%m%d%H')
            k = int((t - START).total_seconds() // 21600)
            truth = np.load(f'{DATA}/truth.npy', mmap_mode='r')
            rep = {'slot': s, 'steps': steps, 'shape': list(arr.shape), 'finite': True, 't850_mean': float(arr[:, 0].mean()), 'z500_mean': float(arr[:, 4].mean())}
            if steps == 12:
                tr = np.asarray(truth[k + 1:k + 13], dtype=np.float32)
                rm = np.sqrt(((arr - tr) ** 2).mean(axis=(0, 2, 3)))
                rep['rmse_vs_truth'] = [round(float(x), 4) for x in rm]
                rep['rmse_lead72'] = [round(float(np.sqrt(((arr[l] - tr[l]) ** 2).mean())), 4) for l in range(12)]
            json.dump(rep, open(f'{WORK}/pangu_quick_run_report.json', 'w'), indent=1)
            log('QUICK-RUN-REPORT ' + json.dumps(rep))
            if not (180 < arr[:, 0].mean() < 340 and 40000 < arr[:, 4].mean() < 62000):
                raise RuntimeError(f'quick-run output scale implausible: {rep}')
    ex.shutdown()
    reader.close()
    log(f'PANGU-BG-DONE n={len(pending)} avg_read={n_read / len(pending):.1f}s avg_inf={n_inf / len(pending):.1f}s total={time.time() - t0:.0f}s')
if __name__ == '__main__':
    main()
