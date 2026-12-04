import xarray as xr
import numpy as np
import os

Rd = 287
g = 9.80665
gamma = 0.0065 # as in paper

wd = '/glade/work/mingshiy/_GPU_work/NeuralGCM/nGCM_run/ACcluster/output_6h_523'
files = [os.path.join(wd, f) for f in os.listdir(wd) if 'predict' in f and 'msl' not in f and f.endswith('.nc')]
files.sort()
print(files)

for f in files:
    print(f)
    f_out = f.replace('predict', 'predict-mslB')

    if os.path.isfile(f_out):
        print('Skipping', f)
        continue

    with xr.open_dataset(f) as ds:
        # Get mean sea-level pressure using 1000-hPa fields
        Z = ds['z_1000']
        T = ds['t_1000']
        Q = ds['q_1000']
        W = Q / (1 - Q)

        Tmsl = T + gamma * Z / g
        T_avg = (T + Tmsl) / 2
        Tv_avg = T_avg * (1 + 0.608 * W)
        SLP = 100000 * np.exp(Z / (Rd * Tv_avg))

        ds_slp = xr.Dataset({'mean_sea_level_pressure': SLP})
        ds_slp.to_netcdf(f_out)
        print('Saved:', f_out)