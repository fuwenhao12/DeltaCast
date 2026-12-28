"""Scan ERA5 GRIB files and record variable-level temporal coverage.
Inputs: ERA5 GRIB directory.
Outputs: era5_coverage.json."""
import collections
import glob
import json
import os
import time
os.environ['EKKO_PATH'] = ''
import earthkit.data as ekd
OUT = '/root/deltacast/rockies/era5_coverage.json'

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def scan_file(f):
    ds = ekd.from_source('file', f)
    md = ds.metadata(('param', 'level', 'date', 'time'))
    per = collections.defaultdict(set)
    for p, lv, d, t in md:
        per[int(d), int(t)].add((p, int(lv)))
    return {f'{d:08d}_{t:04d}': sorted(([p, lv] for p, lv in ks)) for (d, t), ks in per.items()}

def main():
    t0 = time.time()
    files = sorted(glob.glob('/data/deltacast/era5/era5_pl_*.grb')) + sorted(glob.glob('/data/deltacast/era5/era5_sfc_*.grb'))
    out = {'files': {}, 'generated': time.strftime('%Y-%m-%d %H:%M:%S')}
    for i, f in enumerate(files):
        b = os.path.basename(f)
        kind = 'pl' if '_pl_' in b else 'sfc'
        try:
            cov = scan_file(f)
            out['files'][b] = {'kind': kind, 'size': os.path.getsize(f), 'n_times': len(cov), 'keys': sorted(cov.keys()), 'n_kinds_per_time': sorted(set((len(v) for v in cov.values()))), 'kinds': cov}
            log(f"[{i + 1}/{len(files)}] {b}: {len(cov)} times, sizes={out['files'][b]['n_kinds_per_time']} ({time.time() - t0:.0f}s)")
            with open(OUT, 'w') as fh:
                json.dump(out, fh)
        except Exception as e:
            out['files'][b] = {'kind': kind, 'error': repr(e)}
            log(f'[{i + 1}/{len(files)}] {b}: ERROR {repr(e)[:120]}')
    out['elapsed_s'] = round(time.time() - t0, 1)
    with open(OUT, 'w') as fh:
        json.dump(out, fh)
    log('SCAN-DONE')
if __name__ == '__main__':
    main()
