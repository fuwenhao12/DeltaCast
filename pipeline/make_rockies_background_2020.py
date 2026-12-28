"""Generate Pangu background forecasts for Rocky Mountains 2020 slots.
Inputs: initial-condition NPZ files and the Pangu ONNX model.
Outputs: background rollout arrays."""
import os
import sys
import glob
import time
import argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pangu_background_arco_2020 as pg
pg.ROWS = slice(140, 261)
pg.COLS = slice(940, 1061)
INIT_DIR = '/data/deltacast/rockies_init_2020'
OUT_DIR = '/data/deltacast/rockies_bg_2020'
TOTAL = 312

def log(m):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

def valid(path):
    try:
        a = np.load(path, mmap_mode='r')
        return tuple(a.shape) == (12, 6, 121, 121) and bool(np.isfinite(np.asarray(a)).all())
    except Exception:
        return False

def main():
    ap = argparse.ArgumentParser(description='Generate Pangu background forecasts for Rocky Mountains 2020 slots.')
    ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    sess = pg.make_sess()
    t0 = time.time()
    done = 0
    while True:
        tags = sorted((os.path.basename(p)[len('init_'):-len('.npz')] for p in glob.glob(INIT_DIR + '/init_*.npz')))
        have = {}
        for p in glob.glob(OUT_DIR + '/background_roll_*.npy'):
            if '.tmp' in os.path.basename(p):
                continue
            have[os.path.basename(p)] = p
        pending = []
        for tag in tags:
            fn = 'background_roll_' + tag[:8] + '_' + tag[8:] + '.npy'
            if fn in have and valid(have[fn]):
                continue
            pending.append(tag)
        n_good = len(tags) - len(pending)
        if not pending:
            if len(tags) >= TOTAL and n_good >= TOTAL:
                log(f'ALL-DONE bg={n_good} elapsed={(time.time() - t0) / 60:.1f}min')
                return 0
            log(f'WAIT more init files: init={len(tags)} bg={n_good} elapsed={(time.time() - t0) / 60:.1f}min sleep 60')
            time.sleep(60)
            continue
        progressed = False
        for tag in pending:
            src = os.path.join(INIT_DIR, f'init_{tag}.npz')
            if not (os.path.exists(src) and os.path.getsize(src) > 100000):
                continue
            dst = os.path.join(OUT_DIR, f'background_roll_{tag[:8]}_{tag[8:]}.npy')
            if valid(dst):
                continue
            t1 = time.time()
            try:
                upper, surface, _profiles = pg.load_aifsinit_bundle(src)
                arr = pg.run_12(sess, upper, surface)
                tmp = dst + f'.tmp{os.getpid()}.npy'
                np.save(tmp, arr)
                os.replace(tmp, dst)
            except Exception as e:
                log(f'ERR tag={tag} {type(e).__name__}: {str(e)[:140]}')
                time.sleep(2)
                continue
            progressed = True
            done += 1
            if done % 5 == 0 or done == 1:
                el = time.time() - t0
                log(f"BG {done} tag={tag} {time.time() - t1:.1f}s elapsed={el / 60:.1f}min files={len(glob.glob(OUT_DIR + '/background_roll_*.npy'))}")
        if not progressed:
            log('NO-PROGRESS in this pass; sleep 30')
            time.sleep(30)
        else:
            time.sleep(1)
if __name__ == '__main__':
    raise SystemExit(main())
