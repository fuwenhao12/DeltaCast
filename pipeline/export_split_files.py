"""Export runtime slot files from the split definitions in data_splits/.

Writes slots_train.json, slots_val.json, slots_test.json, slots_january_2021.json,
and rockies_splits.json in the formats expected by the evaluation and training
scripts. Use --selftest to verify all exported counts with train/common.load_slots.
"""
import argparse
import importlib.util
import io
import json
import os
import sys
import tempfile
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SPLIT_DIR = os.path.join(HERE, os.pardir, 'data_splits')

def _read_json(path):
    with io.open(path, 'r', encoding='utf-8') as fh:
        return json.load(fh)

def _write_json(path, obj):
    with io.open(path, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)
        fh.write('\n')

def export_all(split_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    manifest = {}
    sw = _read_json(os.path.join(split_dir, 'southwest_china_split.json'))
    for split in ('train', 'val', 'test'):
        slots = [int(rec['slot']) for rec in sw['splits'][split]]
        assert len(slots) == int(sw['counts'][split]), (split, len(slots), sw['counts'][split])
        assert len(set(slots)) == len(slots), split
        name = 'slots_%s.json' % split
        _write_json(os.path.join(out_dir, name), slots)
        manifest[name] = len(slots)
    jan = _read_json(os.path.join(split_dir, 'aifs_january_2021_test.json'))
    recs = []
    for rec in jan['test']:
        recs.append({'tag': rec['tag'], 'init_iso': rec['init_utc'].rstrip('Z'), 'prev_iso': rec['prev_utc'].rstrip('Z')})
    assert len(recs) == int(jan['counts']['test']), (len(recs), jan['counts']['test'])
    name = 'slots_january_2021.json'
    _write_json(os.path.join(out_dir, name), recs)
    manifest[name] = len(recs)
    rock = _read_json(os.path.join(split_dir, 'rockies_2020_split.json'))
    rs = {}
    for split in ('train', 'val', 'test'):
        tags = [rec['tag'] for rec in rock['splits'][split]]
        assert len(tags) == int(rock['counts'][split]), (split, len(tags), rock['counts'][split])
        rs[split] = tags
        manifest['rockies_%s' % split] = len(tags)
    name = 'rockies_splits.json'
    _write_json(os.path.join(out_dir, name), rs)
    manifest[name] = {k: len(v) for k, v in rs.items()}
    return manifest

def _load_common_module():
    path = os.path.join(HERE, os.pardir, 'train', 'common.py')
    spec = importlib.util.spec_from_file_location('deltacast_common', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def selftest(split_dir):
    common = _load_common_module()
    with tempfile.TemporaryDirectory(prefix='deltacast_splits_') as tmp:
        export_all(split_dir, tmp)
        train = common.load_slots(os.path.join(tmp, 'slots_train.json'))
        val = common.load_slots(os.path.join(tmp, 'slots_val.json'))
        test = common.load_slots(os.path.join(tmp, 'slots_test.json'))
        assert len(train) == 1024, len(train)
        assert len(val) == 428, len(val)
        assert len(test) == 519, len(test)
        assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
        ya = _read_json(os.path.join(tmp, 'slots_january_2021.json'))
        assert len(ya) == 124, len(ya)
        assert all((set(r) == {'tag', 'init_iso', 'prev_iso'} for r in ya))
        rs = _read_json(os.path.join(tmp, 'rockies_splits.json'))
        assert len(rs['train']) == 228 and len(rs['val']) == 82 and (len(rs['test']) == 330), (len(rs['train']), len(rs['val']), len(rs['test']))
        print('selftest PASS: slots_train=1024 slots_val=428 slots_test=519 slots_january_2021=124 rockies=228/82/330')

def main():
    ap = argparse.ArgumentParser(description='Export runtime slot files from data_splits.')
    ap.add_argument('--out-dir', default='/root/deltacast', help='output directory for exported slot files')
    ap.add_argument('--split-dir', default=DEFAULT_SPLIT_DIR, help='directory containing data_splits JSON files')
    ap.add_argument('--selftest', action='store_true', help='export to a temporary directory and verify counts')
    args = ap.parse_args()
    if args.selftest:
        selftest(args.split_dir)
        return 0
    manifest = export_all(args.split_dir, args.out_dir)
    for name, count in sorted(manifest.items()):
        print('wrote %s: %s' % (os.path.join(args.out_dir, name), count))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
