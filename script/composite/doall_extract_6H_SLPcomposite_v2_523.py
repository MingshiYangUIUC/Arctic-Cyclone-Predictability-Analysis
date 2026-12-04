import sys
import xarray as xr
import netCDF4
import os
import numpy as np
import pandas as pd
import datetime
import glob
import subprocess 
import pickle
from tqdm import tqdm
import time
import gc

import numpy as np
from matplotlib import pyplot as plt
import xarray as xr
import pandas as pd
import os
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.ndimage import minimum_filter, generate_binary_structure
from scipy import stats
from multiprocessing import Pool, cpu_count
import seaborn as sns

import warnings
warnings.simplefilter('ignore', RuntimeWarning)

idxshift = 300
prefix = 'AC-523-cluster'
misc_dir = '/glade/work/mingshiy/_GPU_work/GenCast/data/misc'

with open(
    f'{misc_dir}/track_subset_3d_990_523_exc263_shift{idxshift}.pickle',
    'rb',
) as handle:
    trackinfo = pickle.load(handle)

tki2label = {}
for i, group in enumerate(trackinfo[:3]):
    for tk in group:
        tki2label[str(int(tk[2])).zfill(3)] = i

tkis = sorted(tki2label, key=int)
print(len(tkis))


def haversine(lat1, lon1, lat2, lon2):
    """
    Compute great-circle distance from (lat1, lon1) to each point in (lat2, lon2)
    """
    lat1, lon1 = np.deg2rad(lat1), np.deg2rad(lon1)
    lat2, lon2 = np.deg2rad(lat2), np.deg2rad(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371 * c  # Earth radius in kilometers

import math

def average_lat_lon(lat_lons):
    # Filter out points with NaNs
    filtered = [(lat, lon) for lat, lon in lat_lons 
                if not (math.isnan(lat) or math.isnan(lon))]

    if not filtered:
        #raise ValueError("No valid coordinates provided.")
        return np.nan,np.nan

    # Convert degrees to radians
    lat_lons_rad = [(math.radians(lat), math.radians(lon)) for lat, lon in filtered]

    # Convert to Cartesian coordinates
    x = [math.cos(lat) * math.cos(lon) for lat, lon in lat_lons_rad]
    y = [math.cos(lat) * math.sin(lon) for lat, lon in lat_lons_rad]
    z = [math.sin(lat) for lat, lon in lat_lons_rad]

    # Average Cartesian coordinates
    x_avg = sum(x) / len(x)
    y_avg = sum(y) / len(y)
    z_avg = sum(z) / len(z)

    # Convert back to latitude and longitude
    hyp = math.hypot(x_avg, y_avg)
    lat_avg = math.atan2(z_avg, hyp)
    lon_avg = math.atan2(y_avg, x_avg)

    return math.degrees(lat_avg), math.degrees(lon_avg) % 360

from scipy.spatial.transform import Rotation as R, Slerp

def interpolate_latlon(lat1, lon1, lat2, lon2, fraction):
    # Convert (lat, lon) to 3D unit vectors
    def to_cartesian(lat, lon):
        lat_rad = np.radians(lat)
        lon_rad = np.radians(lon)
        x = np.cos(lat_rad) * np.cos(lon_rad)
        y = np.cos(lat_rad) * np.sin(lon_rad)
        z = np.sin(lat_rad)
        return np.array([x, y, z])
    
    p0 = to_cartesian(lat1, lon1)
    p1 = to_cartesian(lat2, lon2)

    # Normalize to unit vectors in case of numerical issues
    p0 /= np.linalg.norm(p0)
    p1 /= np.linalg.norm(p1)

    # Create Slerp interpolator between two rotations
    key_times = [0, 1]
    rot = R.from_rotvec([np.zeros(3), np.arccos(np.clip(np.dot(p0, p1), -1, 1)) * np.cross(p0, p1) / np.linalg.norm(np.cross(p0, p1))])
    slerp = Slerp(key_times, rot)

    # Interpolate
    interp_rot = slerp([fraction])
    interp_vec = interp_rot.apply(p0)

    # Convert back to lat/lon
    x, y, z = interp_vec[0]
    lat_interp = np.degrees(np.arcsin(z))
    lon_interp = np.degrees(np.arctan2(y, x))
    return lat_interp, lon_interp




files = glob.glob('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tracks_6h_dev8-100km_aligned-523/models/tracks_6h_dev8-100km_tuned_ifs-523_genesisalign/_membertrack_ifs_*.txt')
files.sort()
TK_IF = [np.loadtxt(f) for f in files]
#TK_E5 = [align_track(TK_E5[i],shift[i]) for i in range(len(TK_E5))]
TK_IF = np.array(TK_IF).reshape((100,24,29,4))
print(TK_IF.shape)
#print(TK_IF[0,0,:,-1])

files = glob.glob('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tracks_6h_dev8-100km_aligned-523/models/tracks_6h_dev8-100km_tuned_aifs-523_genesisalign/_membertrack_aifs_*.txt')
files.sort()
TK_AF = [np.loadtxt(f) for f in files]
TK_AF = np.array(TK_AF).reshape((100,24,29,4))
print(TK_AF.shape)

files = glob.glob('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tracks_6h_dev8-100km_aligned-523/models/tracks_6h_dev8-100km_tuned_ngcm-523_genesisalign/_membertrack_ngcm_*.txt')
files.sort()
TK_NG = [np.loadtxt(f) for f in files]
TK_NG = np.array(TK_NG).reshape((100,24,29,4))
print(TK_NG.shape)

files = glob.glob('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tracks_6h_dev8-100km_aligned-523/models/tracks_6h_dev8-100km_tuned_fuxi-523_genesisalign/_membertrack_fuxi_*.txt')
files.sort()
TK_FX = [np.loadtxt(f) for f in files]
TK_FX = np.array(TK_FX).reshape((100,24,29,4))
print(TK_FX.shape)

#quit()


sys.path.append('/glade/work/mingshiy')
from _Tools import centered_grid as cg
from scipy.interpolate import RegularGridInterpolator


def interpolate_to_grid(data: xr.DataArray, new_grid: np.ndarray) -> xr.DataArray:
    """
    Interpolate a 2D xarray.DataArray on (lat, lon) to a new grid of lon/lat pairs.

    Parameters:
        data (xr.DataArray): 2D DataArray with dimensions ('lat', 'lon').
        new_grid (np.ndarray): array of shape (H, W, 2) with [lon, lat] pairs.

    Returns:
        xr.DataArray: interpolated 2D DataArray of shape (H, W).
    """
    if max(data.latitude) < 90:
        datat = data.sel(latitude=max(data.latitude))
        datat = datat*0+datat.mean(dim='longitude')
        datat['latitude'] = 90
        data = xr.concat([data, datat],dim='latitude').sortby('latitude')
    datar = data.sel(longitude=min(data.longitude),method='nearest')
    datar['longitude'] = datar['longitude'] + 360
    data = xr.concat([data, datar],dim='longitude').sortby('latitude')

    minlat,maxlat = np.min(new_grid[..., 1].flatten()), np.max(new_grid[..., 1].flatten())
    data = data.sel(latitude=slice(max(minlat-2,0),min(maxlat+2,90)))

    lat = data.latitude.values if 'latitude' in data.coords else data.lat.values
    lon = data.longitude.values if 'longitude' in data.coords else data.lon.values
    values = data.values

    # Ensure lat is increasing
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        values = values[::-1, :]

    # Build interpolator
    interpolator = RegularGridInterpolator((lat, lon), values, bounds_error=False, fill_value=np.nan)

    # Reshape and reorder new_grid to (N, 2) in [lat, lon] format
    H, W, _ = new_grid.shape
    points = np.stack([new_grid[..., 1], new_grid[..., 0]], axis=-1).reshape(-1, 2)

    # Interpolate and reshape to (H, W)
    interpolated = interpolator(points).reshape(H, W)

    return interpolated


#tkis = sorted(list(tki2label.keys()))
#print(tkis)

#create composites

crad,gsize = 2500,25
gshape = crad//gsize*2+1





def get_valid_points(TK_XX):
    valid_points = []
    for ii, track in enumerate(TK_XX):
        for m, tkm in enumerate(track):
            for tt in range(min(len(tkm), 29)):
                if np.isfinite(tkm[tt, 1:3]).all():
                    valid_points.append((ii, m, tt))
    return valid_points




def process_point_GenCast(args):
    ii, m, tt = args
    try:
        tki = tkis[ii]


        dsin = xr.open_dataset(glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/input/AC-263-cluster-tk{tki}*')[0])
        dsin = dsin.sel(batch=0,level=925).rename({'lon': 'longitude', 'lat': 'latitude'}).drop_vars('datetime')
        dsin = dsin.sel(time=dsin.time[1]) # second timestep is initialization time
        dsin = dsin[['mean_sea_level_pressure']]

        #fname = f'/glade/work/mingshiy/_GPU_work/GenCast/data/output_tpu_925/pred-AC-263-cluster-tk{tki}-B{str(m//4).zfill(2)}.nc'
        fname = f'/glade/work/mingshiy/_GPU_work/GenCast/data/output_tpu_msl/pred-AC-263-cluster-tk{tki}-B{str(m//4).zfill(2)}.nc'
        ds = xr.open_dataset(fname).sel(sample=m % 4).rename({'lon': 'longitude', 'lat': 'latitude'})

        ds = xr.concat([dsin,ds],dim='time').transpose('time','latitude','longitude')


        dst = ds.isel(time=tt)
        tkstep = TK_GC[ii][m][tt]

        center_lon, center_lat = tkstep[2], tkstep[1]
        lons, lats, grid = cg.get_centered_lonlat(center_lon, center_lat, crad, gsize, True, 'new', 0)
        dlon = np.deg2rad(lons - center_lon)
        grid[:, :, 0] %= 360

        result = np.full((gshape, gshape, 1), np.nan)

        result[:, :, 0] = interpolate_to_grid(dst['mean_sea_level_pressure'], grid)[::-1, ::-1].T


        ds.close()
        return ii, m, tt, result
    except Exception as e:
        print(f"Failed on {ii}, {tkis[ii]}, {m},{tt}: {e}")
        return ii, m, tt, None


def process_point_IFS(args):
    ii, m, tt = args
    try:
        tki = tkis[ii]


        #if m == 0:
        #    fname = glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ECMWF/PL925/AC-263-cluster-tk{tki}_CTRL_*168')[0]
        #    ds = xr.open_dataset(fname,engine='cfgrib')
        #else:
        #    fname = glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ECMWF/PL925/AC-263-cluster-tk{tki}_ENS_*168')[0]
        #    ds = xr.open_dataset(fname,engine='cfgrib').sel(number=m)
        

        filein = glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ECMWF/AC-523-cluster-tk{tki}_ENS_*_000-168')
        if len(filein) == 0:
            print(tki,'NF')
            return ii, m, tt, None
        T0 = filein[0].split('ENS_')[1][:10]
        
        n = m
        if n == 0: # use ctrl dataset
            #print('Ctrl',flush=True)
            ds = xr.open_dataset(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ECMWF/CTRL_{T0[:6]}_000-168',engine='cfgrib', indexpath='')
            ds = ds.sel(time=f'{T0[:4]}-{T0[4:6]}-{T0[6:8]}T{T0[8:10]}')
        else: # ensemble
            #print('Ensemble',flush=True)
            ds = xr.open_dataset(filein[0],engine='cfgrib', indexpath='')
            ds = ds.sel(number=n)
        
        #if len(ds.step) == 29:
        #    ds = ds.sel(step=ds.step[::2])
        #ds = ds.rename({'step':'time'})


        dst = ds.isel(step=tt)
        dst['longitude'] = (ds['longitude'] + 360) % 360
        dst = dst.sortby('longitude')
        #print(dst)
        #quit()
        tkstep = TK_IF[ii][m][tt]

        center_lon, center_lat = tkstep[2], tkstep[1]
        lons, lats, grid = cg.get_centered_lonlat(center_lon, center_lat, crad, gsize, True, 'new', 0)
        dlon = np.deg2rad(lons - center_lon)
        grid[:, :, 0] %= 360

        result = np.full((gshape, gshape, 1), np.nan)

        result[:, :, 0] = interpolate_to_grid(dst['msl'], grid)[::-1, ::-1].T

        ds.close()
        return ii, m, tt, result
    except Exception as e:
        print(f"Failed on {ii}, {tkis[ii]}, {m},{tt}: {e}")
        return ii, m, tt, None



def process_point_NGCM(args):
    ii, m, tt = args
    try:
        tki = tkis[ii]

        fname = glob.glob(f'/glade/work/mingshiy/_GPU_work/NeuralGCM/nGCM_run/ACcluster/output_6h_523/AC-523-cluster-tk{tki}_predict-msl*.nc')[0]
        ds = xr.open_dataset(fname).sel(member=m).transpose('time','latitude','longitude')


        dst = ds.isel(time=tt)
        tkstep = TK_NG[ii][m][tt]

        center_lon, center_lat = tkstep[2], tkstep[1]
        lons, lats, grid = cg.get_centered_lonlat(center_lon, center_lat, crad, gsize, True, 'new', 0)
        dlon = np.deg2rad(lons - center_lon)
        grid[:, :, 0] %= 360

        result = np.full((gshape, gshape, 1), np.nan)

        result[:, :, 0] = interpolate_to_grid(dst['mean_sea_level_pressure'], grid)[::-1, ::-1].T

        ds.close()
        return ii, m, tt, result
    except Exception as e:
        print(f"Failed on {ii}, {tkis[ii]}, {m},{tt}: {e}")
        return ii, m, tt, None


def process_point_AIFS(args):
    ii, m, tt = args
    try:
        tki = tkis[ii]


        #fname = glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ngcm_v1_925/AC-263-cluster-tk{tki}_predict-925*.nc')[0]
        f = f'/glade/work/mingshiy/_GPU_work/GenCast/AIFS/lat_lon_data_6h_523/r{tki}_e{str(m).zfill(2)}_msl.nc'
        #print(fs[0])
        ds = xr.open_dataset(f,engine='netcdf4')

        #print(ds)
        #ds = xr.open_dataset(fname).sel(member=m).transpose('time','latitude','longitude')


        dst = ds.isel(time=tt)
        tkstep = TK_AF[ii][m][tt]

        center_lon, center_lat = tkstep[2], tkstep[1]
        lons, lats, grid = cg.get_centered_lonlat(center_lon, center_lat, crad, gsize, True, 'new', 0)
        dlon = np.deg2rad(lons - center_lon)
        grid[:, :, 0] %= 360

        result = np.full((gshape, gshape, 1), np.nan)

        result[:, :, 0] = interpolate_to_grid(dst['msl'], grid)[::-1, ::-1].T

        ds.close()
        #print('Success')
        return ii, m, tt, result
    except Exception as e:
        print(f"Failed on {ii}, {tkis[ii]}, {m}, {tt}: {e}", flush=True)
        return ii, m, tt, None


def process_point_FUXI(args_in):
    ii, m, tt = args_in
    try:
        tki = tkis[ii]
        matches = sorted(glob.glob(
            f'/glade/work/mingshiy/_GPU_work/FUXI/fuxidata/output_523/'
            f'AC-523-cluster-tk{tki}_predict_*.nc'
        ))
        if len(matches) != 1:
            raise FileNotFoundError(
                f'Expected one 6-hourly FUXI file for track {tki}; found {len(matches)}: {matches}'
            )

        # 6-hourly NeuralGCM output has separate variables named z_925,
        # t_700, u_925, v_925, etc., rather than a pressure-level dimension.
        # Both wind components are required to rotate u/v to the storm grid.
        with xr.open_dataset(matches[0]) as ds:
            dst = ds['msl'].isel(time=0).drop_vars('time').sel(member=m).rename({"step":"time","lon":"longitude","lat":"latitude"}).isel(time=tt).load()

        tkstep = TK_FX[ii][m][tt]
        center_lon, center_lat = tkstep[2], tkstep[1]
        lons, lats, grid = cg.get_centered_lonlat(center_lon, center_lat, crad, gsize, True, 'new', 0)
        dlon = np.deg2rad(lons - center_lon)
        grid[:, :, 0] %= 360

        result = np.full((gshape, gshape, 1), np.nan)

        result[:, :, 0] = interpolate_to_grid(dst, grid)[::-1, ::-1].T

        ds.close()
        #print('Success')
        return ii, m, tt, result

    except Exception as e:
        print(f"Failed on {ii}, {tkis[ii]}, {m}, {tt}: {e}", flush=True)
        return ii, m, tt, None


#valid_points_GC = get_valid_points(TK_GC)
valid_points_IF = get_valid_points(TK_IF)
valid_points_NG = get_valid_points(TK_NG)
valid_points_AF = get_valid_points(TK_AF)
valid_points_FX = get_valid_points(TK_FX)

#print(len(valid_points_GC))
print(len(valid_points_IF))
print(len(valid_points_NG))
print(len(valid_points_AF))
print(len(valid_points_FX))
#quit()
import random
#random.shuffle(valid_points_GC)
random.shuffle(valid_points_IF)
random.shuffle(valid_points_NG)
random.shuffle(valid_points_AF)
random.shuffle(valid_points_FX)

NCPU = 36

'''# GenCast
GC_data = np.zeros((TK_GC.shape[:-1])+(gshape,gshape,1))*np.nan

print('GC', TK_GC.shape, GC_data.shape)
with Pool(NCPU) as pool:
    for ii, m, tt, data_block in tqdm(pool.imap_unordered(process_point_GenCast, valid_points_GC), total=len(valid_points_GC)):
        if data_block is not None:
            GC_data[ii, m, tt] = data_block

np.save(f'/glade/work/mingshiy/_GPU_work/GenCast/data/all_composite/GenCast_SLP-0713_{crad}-{gsize}.npy',GC_data)
del GC_data
gc.collect()'''

# IFS
IF_data = np.full(
    TK_IF.shape[:-1] + (gshape, gshape, 1),
    np.nan,
    dtype=np.float32
)

print('IFS', TK_IF.shape, IF_data.shape)
with Pool(NCPU) as pool:
    for ii, m, tt, data_block in tqdm(pool.imap_unordered(process_point_IFS, valid_points_IF), total=len(valid_points_IF)):
        if data_block is not None:
            IF_data[ii, m, tt] = data_block

np.save(f'/glade/work/mingshiy/_GPU_work/GenCast/data/all_composite/6H-523_IFS_SLP-0713_{crad}-{gsize}.npy',IF_data)
del IF_data
gc.collect()


# NGCM
NG_data = np.full(
    TK_IF.shape[:-1] + (gshape, gshape, 1),
    np.nan,
    dtype=np.float32
)


print('NG', TK_NG.shape, NG_data.shape)
with Pool(NCPU) as pool:
    for ii, m, tt, data_block in tqdm(pool.imap_unordered(process_point_NGCM, valid_points_NG), total=len(valid_points_NG)):
        if data_block is not None:
            NG_data[ii, m, tt] = data_block

np.save(f'/glade/work/mingshiy/_GPU_work/GenCast/data/all_composite/6H-523_NGCM_SLP-0713_{crad}-{gsize}.npy',NG_data)
del NG_data
gc.collect()


AF_data = np.full(
    TK_IF.shape[:-1] + (gshape, gshape, 1),
    np.nan,
    dtype=np.float32
)

print('AF', TK_AF.shape, AF_data.shape)
with Pool(NCPU) as pool:
    for ii, m, tt, data_block in tqdm(pool.imap_unordered(process_point_AIFS, valid_points_AF), total=len(valid_points_AF)):
        if data_block is not None:
            AF_data[ii, m, tt] = data_block

np.save(f'/glade/work/mingshiy/_GPU_work/GenCast/data/all_composite/6H-523_AIFS_SLP-0713_{crad}-{gsize}.npy',AF_data)
del AF_data
gc.collect()


FX_data = np.full(
    TK_IF.shape[:-1] + (gshape, gshape, 1),
    np.nan,
    dtype=np.float32
)

print('FX', TK_FX.shape, FX_data.shape)
with Pool(NCPU) as pool:
    for ii, m, tt, data_block in tqdm(pool.imap_unordered(process_point_FUXI, valid_points_FX), total=len(valid_points_FX)):
        if data_block is not None:
            FX_data[ii, m, tt] = data_block

np.save(f'/glade/work/mingshiy/_GPU_work/GenCast/data/all_composite/6H-523_FUXI_SLP-0713_{crad}-{gsize}.npy',FX_data)
del FX_data
gc.collect()