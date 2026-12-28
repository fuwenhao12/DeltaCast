"""Check temporal coverage of AIFS rollouts against ERA5 GRIB fields.
Inputs: ERA5 coverage JSON and rollout directory.
Outputs: coverage_check.json with per-time coverage flags."""
import collections, datetime as dt, glob, json, os
COV = json.load(open('/root/deltacast/rockies/era5_coverage.json'))
ROLL = '/data/deltacast/aifs_roll'
PL_NEEDED = {(p, lv) for p in ['z', 't', 'u', 'v', 'q', 'w'] for lv in [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]}
SFC_NEEDED = {'10u', '10v', '2d', '2t', 'msl', 'skt', 'sp', 'stl1', 'stl2', 'swvl1', 'swvl2', 'tcw'}

def tkey(d, hh):
    return f'{d}_{int(hh) * 100:04d}'

def add_dt(tag, hours):
    t = dt.datetime.strptime(tag, '%Y%m%d%H')
    t += dt.timedelta(hours=hours)
    return t.strftime('%Y%m%d_%H00')
pl_full = collections.defaultdict(list)
sfc_full = collections.defaultdict(list)
for b, meta in COV['files'].items():
    if 'kinds' not in meta:
        continue
    for tk, kinds in meta['kinds'].items():
        ks = {(p, int(lv)) for p, lv in kinds}
        if meta['kind'] == 'pl':
            if PL_NEEDED <= ks:
                pl_full[tk].append(b)
        elif SFC_NEEDED <= {p for p, _ in ks}:
            sfc_full[tk].append(b)

def complete_pl(tk):
    return tk in pl_full

def complete_sfc(tk):
    return tk in sfc_full
slots = sorted((os.path.basename(f)[len('aifs_roll_'):-4] for f in glob.glob(f'{ROLL}/aifs_roll_*.npy')))
print('aifs slots:', len(slots), slots[0], slots[-1])
recs = []
for tag in slots:
    d, hh = (tag[:8], tag[8:10])
    k_init = tkey(d, hh)
    init_pl, init_sfc = (complete_pl(k_init), complete_sfc(k_init))
    hist_ok = all((complete_pl(add_dt(tag, -6 * h)) for h in (3, 2, 1)))
    leads_ok = [complete_pl(add_dt(tag, 6 * l)) for l in range(1, 13)]
    n_valid = sum((1 for x in leads_ok if x))
    recs.append({'tag': tag, 'date': tag[:8], 'hour': int(tag[8:10]), 'init_pl': init_pl, 'init_sfc': init_sfc, 'hist_ok': hist_ok, 'leads_ok': leads_ok, 'n_valid_leads': n_valid})
for split, lo, hi in [('train', '20200901', '20201031'), ('val', '20201101', '20201130'), ('test', '20201201', '20201231')]:
    sel = [r for r in recs if lo <= r['date'] <= hi]
    print(f"{split}: n={len(sel)} range {sel[0]['tag']}..{sel[-1]['tag']} initpl_bad={sum((not r['init_pl'] for r in sel))} initsfc_bad={sum((not r['init_sfc'] for r in sel))} hist_bad={sum((not r['hist_ok'] for r in sel))} leads_lt12={sum((r['n_valid_leads'] < 12 for r in sel))} valid_lead_total={sum((r['n_valid_leads'] for r in sel))}")
    bad = [r['tag'] for r in sel if not r['init_pl'] or not r['init_sfc'] or (not r['hist_ok']) or (r['n_valid_leads'] < 12)]
    print('  incomplete:', bad[:40], '...' if len(bad) > 40 else '')
    print('  per-lead complete count:', [sum((1 for r in sel if r['leads_ok'][l])) for l in range(12)])
all_times = set()
for tag in slots:
    for h in range(-3, 13):
        all_times.add(add_dt(tag, 6 * h))
print('needed time tags:', len(all_times), 'pl complete:', sum((complete_pl(t) for t in all_times)), 'sfc complete:', sum((complete_sfc(t) for t in all_times)))
print('times missing pl:', sorted((t for t in all_times if not complete_pl(t)))[:30])
print('times missing sfc:', sorted((t for t in all_times if not complete_sfc(t)))[:30])
for t in ['20200901_0600', '20201005_0600', '20201219_1800', '20201229_1200', '20210101_0000', '20210101_1200']:
    print(t, 'pl files:', pl_full.get(t), 'sfc files:', sfc_full.get(t))
out = {'slots': recs, 'pl_full': {k: v for k, v in pl_full.items()}, 'sfc_full': {k: v for k, v in sfc_full.items()}}
json.dump(out, open('/root/deltacast/rockies/coverage_check.json', 'w'), indent=1)
print('wrote coverage_check.json')
