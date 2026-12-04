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
import argparse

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

parser = argparse.ArgumentParser()
parser.add_argument('--level', type=int, required=True)
parser.add_argument('--variable', type=str.lower, choices=['z','t','q','u','v'], required=True)
parser.add_argument('--crad', type=int, default=2500)
parser.add_argument('--gsize', type=int, default=25)
args = parser.parse_args()
level, variable, crad, gsize = args.level, args.variable, args.crad, args.gsize
gshape = crad//gsize*2+1
OUTDIR = '/glade/work/mingshiy/_GPU_work/GenCast/data/all_composite'
os.makedirs(OUTDIR, exist_ok=True)

idxshift = 300
with open(f'/glade/work/mingshiy/_GPU_work/GenCast/data/misc/track_subset_3d_990_523_exc263_shift{idxshift}.pickle', 'rb') as handle:
    trackinfo = pickle.load(handle)

tki2label = {}
for i in range(3):
    for tk in trackinfo[i]:
        tki2label[str(int(tk[2])).zfill(3)] = i

print(len(tki2label))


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




files = glob.glob('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tracks_6h_dev8-100km_aligned-523/era5_original/era5_original_tk*.txt')
files.sort()
TK_E5 = [np.loadtxt(f) for f in files]
#TK_E5 = [align_track(TK_E5[i],shift[i]) for i in range(len(TK_E5))]
TK_E5 = np.array(TK_E5)
TK_E5.shape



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
    data = xr.concat([data, datar],dim='longitude')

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


tkis = sorted(tki2label, key=int)
#print(tkis)

#create composites

#ERA5_NAMES = {'z':'geopotential','t':'temperature','q':'specific_humidity','u':'u_component_of_wind','v':'v_component_of_wind'}

def needed_vars():
    return [ERA5_NAMES[variable]] if variable in ['z','t','q'] else [ERA5_NAMES['u'],ERA5_NAMES['v']]

def extract_variable(dst, grid, dlon):
    var_name = f'{variable}_{level}'
    if variable in ['z','t','q']:
        result = interpolate_to_grid(dst[var_name],grid)[::-1,::-1].T
    else:
        interp_u = interpolate_to_grid(dst[f'u_{level}'],grid).flatten()
        interp_v = interpolate_to_grid(dst[f'v_{level}'],grid).flatten()
        u_trans = (interp_u*np.cos(dlon)-interp_v*np.sin(dlon)).reshape((gshape,gshape))
        v_trans = (interp_v*np.cos(dlon)+interp_u*np.sin(dlon)).reshape((gshape,gshape))
        result = (u_trans if variable == 'u' else v_trans)[::-1,::-1].T
    return result.astype(np.float32,copy=False)

def get_valid_points(TK_XX):
    valid_points = []
    for ii, track in enumerate(TK_XX):
        for m, tkm in enumerate(track):
            for tt in range(min(len(tkm), 29)):
                if np.isfinite(tkm[tt, 1:3]).all():
                    valid_points.append((ii, m, tt))
    return valid_points

def process_point_ERA5(args_in):
    ii, m, tt = args_in
    try:
        tki = tkis[ii]; tkstep = TK_E5[ii][m][tt]
        dsin = xr.open_dataset(glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ERA5_6h/AC-523-cluster-tk{tki}*')[0])
        dsin = dsin.sel(batch=0).rename({'lon':'longitude','lat':'latitude'}).drop_vars('datetime')
        
        dsin = dsin.sel(time=dsin.time[2:])

        dst = dsin.isel(time=tt)
        center_lon, center_lat = tkstep[2],tkstep[1]
        lons,lats,grid = cg.get_centered_lonlat(center_lon,center_lat,crad,gsize,True,'new',0)
        dlon = np.deg2rad(lons-center_lon); grid[:,:,0] %= 360
        result = extract_variable(dst,grid,dlon)
        dsin.close(); return ii,m,tt,result
    except Exception as e:
        print(f'Failed on {ii}, {tkis[ii]}, {m},{tt}: {e}'); return ii,m,tt,None

print(TK_E5.shape)
TK_E5 = TK_E5.reshape((len(tkis),1,29,4))
valid_points_E5 = get_valid_points(TK_E5)
print(len(valid_points_E5))

#quit()

NCPU = 36

E5_data = np.full(TK_E5.shape[:-1]+(gshape,gshape),np.nan,dtype=np.float32)
print('E5',TK_E5.shape,E5_data.shape)
with Pool(NCPU) as pool:
    for ii,m,tt,data_block in tqdm(pool.imap_unordered(process_point_ERA5,valid_points_E5),total=len(valid_points_E5)):
        if data_block is not None: E5_data[ii,m,tt] = data_block
np.save(os.path.join(OUTDIR,f'6H-523_ERA5_{variable}{level}_crad{crad}_gsize{gsize}.npy'),E5_data)
del E5_data

