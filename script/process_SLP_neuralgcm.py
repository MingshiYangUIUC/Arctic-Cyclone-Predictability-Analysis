'''
Mean sea level pressure calculator
Author: Yang et al.
Description: calculate MSLP using NeuralGCM forecast output
'''

import os
import xarray as xr
import numpy as np

Rd = 287
g = 9.80665

wd = ''
files = [os.path.join(wd,f) for f in os.listdir(wd) if 'predict' in f if 'msl' not in f]
files.sort()
print(files)

for f in files:
    print(f)
    if os.path.isfile(f.replace('predict','predict-msl')):
        print('Skipping',f)
        continue
    ds = xr.open_dataset(f)
    # get mean_sea_level_pressure
    plevel=1000
    Z = ds['geopotential'].sel(level=plevel)
    T = ds['temperature'].sel(level=plevel)
    Q = ds['specific_humidity'].sel(level=plevel)
    W = Q/(1-Q)

    Tmsl = T + 6.5/1000 * Z / g
    T_avg = (T + Tmsl) / 2
    Tv_avg = T_avg*(1+0.608*W)
    SLP = (plevel*100 * np.exp(Z / g / (Rd * Tv_avg / g)))

    ds_slp = xr.Dataset({'mean_sea_level_pressure':SLP})
    ds_slp = ds_slp.drop_vars('level')
    ds_slp.to_netcdf(f.replace('predict','predict-msl'))
