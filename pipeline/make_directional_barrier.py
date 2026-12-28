"""Build the 16-bearing directional terrain barrier lookup table from the DEM.
Inputs: five-year archive fields.
Outputs: terrain/directional_barrier.npy."""
import numpy as np
import torch
sys_path = '/root/deltacast/southwest_china'
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'train'))
from terrain_backbone import _directional_barrier
import os
FINAL = '/data/deltacast/era5_archive'
TAG = '_five_year'
OUT = '/data/deltacast/terrain/directional_barrier.npy'
K = 16
MAX_PX = 16
meta = __import__('json').load(open(f'{FINAL}/meta{TAG}.json'))
mask = meta['mask']
N = len(meta['days'])
CH = np.load(f'{FINAL}/all_data{TAG}.npy', mmap_mode='r')
n_train_days = int(N * 0.7)
zsum = np.zeros((121, 121), 'float64')
zcnt = 0
for d in range(n_train_days):
    if mask[d] != '1':
        continue
    zsum += np.asarray(CH[d, 5, 0], 'float64')
    zcnt += 1
dem = (zsum / max(zcnt, 1)).astype('float32')
print('DEM stats:', dem.min(), dem.max(), dem.mean())
lut = np.empty((K, 121, 121), dtype='float32')
for k in range(K):
    bearing = k * 360.0 / K
    raw = _directional_barrier(dem, bearing, MAX_PX)
    lut[k] = np.tanh(raw / 800.0)
    print(f'k={k} bearing={bearing:.0f} range=({lut[k].min():.3f},{lut[k].max():.3f})')
np.save(OUT, lut)
print('saved', OUT, lut.shape)
