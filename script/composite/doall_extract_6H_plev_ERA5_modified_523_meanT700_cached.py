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
parser.add_argument('--mean-t700', action='store_true', help='Use 6-168 h temporal-mean T700 for all forecast leads')
parser.add_argument('--mean-workers', type=int, default=4, help='Parallel ERA5 file preprocessing workers')
args = parser.parse_args()
level, variable, crad, gsize = args.level, args.variable, args.crad, args.gsize
if args.mean_t700 and (variable != 't' or level != 700):
    parser.error('--mean-t700 is only supported with --variable t --level 700')
if args.mean_workers < 1: parser.error('--mean-workers must be >= 1')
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

# ERA5 source contains two entries before the forecast initialization (hour 0).
# Original index 2 = hour 0; indices 3:31 = hours 6,12,...,168 (28 samples).
ERA5_DIR = '/glade/work/mingshiy/_GPU_work/GenCast/data/ERA5_6h'
MEAN_CACHE_DIR = os.path.join(OUTDIR, 'intermediate', '523', 'ERA5')

def era5_input_path(tki):
    paths = sorted(glob.glob(f'{ERA5_DIR}/AC-523-cluster-tk{tki}*'))
    if len(paths) != 1:
        raise FileNotFoundError(f'Expected one ERA5 file for tk{tki}, got {len(paths)}: {paths}')
    return paths[0]

def era5_mean_path(tki):
    return os.path.join(MEAN_CACHE_DIR, f'tk{tki}_t700_mean6-168h.nc')

def mean_cache_valid(path):
    if not os.path.isfile(path): return False
    try:
        with xr.open_dataset(path) as ds:
            return ('t_700' in ds and set(ds['t_700'].dims) == {'latitude', 'longitude'}
                    and ds['t_700'].ndim == 2 and ds.attrs.get('mean_hours') == '6-168'
                    and ds.attrs.get('n_times') == 28)
    except Exception:
        return False

def precompute_era5_mean(tki):
    path = era5_mean_path(tki)
    if mean_cache_valid(path): return tki, 'skip'
    tmp = path + f'.{os.getpid()}.tmp.nc'
    try:
        with xr.open_dataset(era5_input_path(tki)) as ds:
            ds = ds.sel(batch=0).rename({'lon':'longitude', 'lat':'latitude'})
            if ds.sizes['time'] < 31:
                raise ValueError(f'Expected >=31 source times (-6?, earlier, 0, 6,...,168), got {ds.sizes["time"]}')
            # The original extraction is ds.isel(time=slice(2,None)).isel(time=tt),
            # hence initialization is index 2 and the averaging window is indices 3..30.
            times = ds['time'].values
            if np.issubdtype(times.dtype, np.datetime64):
                hours = (times[3:31] - times[2]) / np.timedelta64(1, 'h')
                if not np.allclose(hours, np.arange(6, 169, 6)):
                    raise ValueError(f'Unexpected ERA5 time coordinates for tk{tki}: offsets={hours}')
            field = ds['t_700'].isel(time=slice(3,31)).mean('time').transpose('latitude','longitude').astype('float32').load()
            out = field.to_dataset(name='t_700')
            out.attrs.update(mean_hours='6-168', n_times=28, initialization_source_index=2)
            out.to_netcdf(tmp)
        os.replace(tmp, path)
        return tki, 'saved'
    except Exception as exc:
        if os.path.exists(tmp): os.remove(tmp)
        return tki, f'ERROR: {exc}'

def prepare_era5_means(valid_points):
    os.makedirs(MEAN_CACHE_DIR, exist_ok=True)
    unique_tkis = sorted({tkis[ii] for ii, _, _ in valid_points}, key=int)
    print(f'ERA5 523: preprocessing {len(unique_tkis)} unique T700 mean fields', flush=True)
    failures = []
    with Pool(args.mean_workers) as pool:
        for tki, status in tqdm(pool.imap_unordered(precompute_era5_mean, unique_tkis), total=len(unique_tkis)):
            if status.startswith('ERROR:'): failures.append((tki, status))
    if failures:
        raise RuntimeError(f'ERA5 mean preprocessing failed for {len(failures)} cases: {failures[:10]}')

def process_point_ERA5(args_in):
    ii, m, tt = args_in
    try:
        tki = tkis[ii]; tkstep = TK_E5[ii][m][tt]
        if args.mean_t700:
            with xr.open_dataset(era5_mean_path(tki)) as ds:
                dst = ds[['t_700']].transpose('latitude', 'longitude').load()
        else:
            with xr.open_dataset(era5_input_path(tki)) as ds:
                dsin = ds.sel(batch=0).rename({'lon':'longitude','lat':'latitude'}).drop_vars('datetime', errors='ignore')
                dst = dsin.isel(time=tt + 2).load()  # original hour-0 alignment
        center_lon, center_lat = tkstep[2], tkstep[1]
        lons, lats, grid = cg.get_centered_lonlat(center_lon,center_lat,crad,gsize,True,'new',0)
        dlon = np.deg2rad(lons-center_lon); grid[:,:,0] %= 360
        result = extract_variable(dst,grid,dlon)
        return ii,m,tt,result
    except Exception as e:
        print(f'Failed on {ii}, {tkis[ii]}, {m},{tt}: {e}', flush=True)
        return ii,m,tt,None

print(TK_E5.shape)
TK_E5 = TK_E5.reshape((len(tkis),1,29,4))
valid_points_E5 = get_valid_points(TK_E5)
print(len(valid_points_E5))

#quit()

if args.mean_t700: prepare_era5_means(valid_points_E5)

NCPU = 24

E5_data = np.full(TK_E5.shape[:-1]+(gshape,gshape),np.nan,dtype=np.float32)
print('E5',TK_E5.shape,E5_data.shape)
with Pool(NCPU) as pool:
    for ii,m,tt,data_block in tqdm(pool.imap_unordered(process_point_ERA5,valid_points_E5),total=len(valid_points_E5)):
        if data_block is not None: E5_data[ii,m,tt] = data_block
suffix = '_mean6-168h' if args.mean_t700 else ''
outfile = os.path.join(OUTDIR, f'6H-523_ERA5_{variable}{level}{suffix}_crad{crad}_gsize{gsize}.npy')
np.save(outfile, E5_data)
print(f'Saved {outfile}', flush=True)
del E5_data

