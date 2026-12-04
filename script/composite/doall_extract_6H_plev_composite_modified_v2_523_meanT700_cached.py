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

import warnings

# Suppress all FutureWarnings
warnings.filterwarnings("ignore", category=FutureWarning)

parser = argparse.ArgumentParser()
parser.add_argument('--level', type=int, required=True)
parser.add_argument('--variable', type=str.lower, choices=['z','t','q','u','v'], required=True)
parser.add_argument('--crad', type=int, default=2500)
parser.add_argument('--gsize', type=int, default=25)
parser.add_argument('--ignore-grib-index', action='store_true')
parser.add_argument('--mean-t700', action='store_true', help='Use cached +6..+168 h mean T700 for every forecast lead')
parser.add_argument('--mean-workers', type=int, default=4, help='Parallel source-file workers for mean-T700 precomputation')
args = parser.parse_args()
level, variable, crad, gsize = args.level, args.variable, args.crad, args.gsize
if args.mean_t700 and (level, variable) != (700, 't'):
    parser.error('--mean-t700 is supported only with --level 700 --variable t')
gshape = crad//gsize*2+1
OUTDIR = '/glade/work/mingshiy/_GPU_work/GenCast/data/all_composite'
os.makedirs(OUTDIR, exist_ok=True)
INTERMEDIATE_DIR = os.path.join(OUTDIR, 'intermediate', '523')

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
ERA5_NAMES = {'z':'geopotential','t':'temperature','q':'specific_humidity','u':'u_component_of_wind','v':'v_component_of_wind'}
GC_NAMES = {'z':'geopotential','t':'temperature','q':'specific_humidity','u':'u_component_of_wind','v':'v_component_of_wind'}
IFS_NAMES = {'z':'gh','t':'t','q':'q','u':'u','v':'v'}
AIFS_NAMES = {v:f'{v}_{level}' for v in ['z','t','q','u','v']}
NGCM_NAMES = {v:f'{v}_{level}' for v in ['z','t','q','u','v']}
FUXI_NAMES = {v:f'{v}_{level}' for v in ['z','t','q','u','v']}

def select_forecast_field(ds, dim, tt):
    """Original instantaneous-field selection; mean-T700 uses the disk cache."""
    return ds.isel({dim: tt})

def needed_vars(names):
    return [names[variable]] if variable in ['z','t','q'] else [names['u'],names['v']]

def extract_variable(dst, grid, dlon, names, zfactor=1.0):
    if variable in ['z','t','q']:
        result = interpolate_to_grid(dst[names[variable]],grid)[::-1,::-1].T
        if variable == 'z': result = result*zfactor
    else:
        interp_u = interpolate_to_grid(dst[names['u']],grid).flatten()
        interp_v = interpolate_to_grid(dst[names['v']],grid).flatten()
        u_trans = (interp_u*np.cos(dlon)-interp_v*np.sin(dlon)).reshape((gshape,gshape))
        v_trans = (interp_v*np.cos(dlon)+interp_u*np.sin(dlon)).reshape((gshape,gshape))
        result = (u_trans if variable == 'u' else v_trans)[::-1,::-1].T
    return result.astype(np.float32,copy=False)

def open_grib(fname):
    kwargs = {'engine':'cfgrib'}
    if args.ignore_grib_index: kwargs['backend_kwargs'] = {'indexpath':''}
    return xr.open_dataset(fname,**kwargs)

def pregenerate_ifs_grib_indexes(valid_points):
    """Delete existing cfgrib indexes and regenerate them serially."""
    if args.ignore_grib_index:
        print('Skipping GRIB pre-indexing (--ignore-grib-index).', flush=True)
        return

    base = f'/glade/work/mingshiy/_GPU_work/GenCast/data/ECMWF/PL{level}'
    suffix = f'_{variable.upper()}' if level != 925 and variable in ('t', 'z', 'q') else ''

    cases = sorted({
        (tkis[ii], 'CTRL' if m == 0 else 'ENS')
        for ii, m, _ in valid_points
    })

    filenames = []
    for tki, kind in cases:
        matches = sorted(glob.glob(
            f'{base}/AC-523-cluster-tk{tki}_{kind}_*168{suffix}'
        ))
        if not matches:
            print(f'WARNING: No IFS {kind} GRIB for track {tki}', flush=True)
            continue
        filenames.append(matches[0])

    filenames = sorted(set(filenames))

    '''# Remove old indexes before opening any GRIB files.
    removed = 0
    for fname in filenames:
        for idxfile in glob.glob(fname + '.*.idx'):
            try:
                os.remove(idxfile)
                removed += 1
            except OSError as exc:
                print(f'WARNING: Could not remove {idxfile}: {exc}', flush=True)

    print(f'Removed {removed} existing cfgrib index files.', flush=True)'''
    print(f'Generating indexes for {len(filenames)} unique IFS GRIB files...', flush=True)

    failed = []
    for fname in tqdm(filenames, desc='cfgrib indexes'):
        try:
            with open_grib(fname):
                pass
        except Exception as exc:
            failed.append((fname, str(exc)))
            print(f'WARNING: Could not pre-index {fname}: {exc}', flush=True)

    print(
        f'Pre-index finished: '
        f'{len(filenames) - len(failed)}/{len(filenames)} opened.',
        flush=True
    )

    if failed:
        print('WARNING: Some GRIBs could not be indexed.', flush=True)


def outfile(model):
    return os.path.join(OUTDIR,f'6H-523_{model}_{variable}{level}{"_mean6-168h" if args.mean_t700 else ""}_crad{crad}_gsize{gsize}.npy')

def get_valid_points(TK_XX):
    valid_points = []
    for ii, track in enumerate(TK_XX):
        for m, tkm in enumerate(track):
            for tt in range(min(len(tkm), 29)):
                if np.isfinite(tkm[tt, 1:3]).all():
                    valid_points.append((ii, m, tt))
    return valid_points

# no modification needed because the run is not done
'''
def process_point_GenCast(args_in):
    ii, m, tt = args_in
    try:
        tki = tkis[ii]
        dsin = xr.open_dataset(glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/input/AC-263-cluster-tk{tki}*')[0])
        dsin = dsin.sel(batch=0,level=level).rename({'lon':'longitude','lat':'latitude'}).drop_vars('datetime')
        dsin = dsin.sel(time=dsin.time[1])[needed_vars(GC_NAMES)]
        if variable == 't' or variable == 'z' or variable == 'q':
            fname = f'/glade/work/mingshiy/_GPU_work/GenCast/data/output_tpu_lvl/output_{level}/pred-AC-263-cluster-tk{tki}-B{str(m//4).zfill(2)}_{variable}{level}.nc'
        else:
            fname = f'/glade/work/mingshiy/_GPU_work/GenCast/data/output_tpu_{level}/pred-AC-263-cluster-tk{tki}-B{str(m//4).zfill(2)}.nc'
        ds = xr.open_dataset(fname).sel(sample=m%4,batch=0).rename({'lon':'longitude','lat':'latitude'})[needed_vars(GC_NAMES)]
        ds = xr.concat([dsin,ds],dim='time').transpose('time','latitude','longitude')
        dst = ds.isel(time=tt); tkstep = TK_GC[ii][m][tt]
        center_lon, center_lat = tkstep[2],tkstep[1]
        lons,lats,grid = cg.get_centered_lonlat(center_lon,center_lat,crad,gsize,True,'new',0)
        dlon = np.deg2rad(lons-center_lon); grid[:,:,0] %= 360
        result = extract_variable(dst,grid,dlon,GC_NAMES)
        ds.close(); return ii,m,tt,result
    except Exception as e:
        print(f'Failed on {ii}, {tkis[ii]}, {m},{tt}: {e}'); return ii,m,tt,None
'''

# Cache one native-grid mean T700 field per (model, case, member).
# Inputs are processed once per source file instead of once per cyclone location.
def mean_cache_path(model, tki, m):
    return os.path.join(INTERMEDIATE_DIR, model, f'tk{tki}_m{m:02d}_t700_mean6-168h.nc')

def mean_cache_ready(model, tki, m):
    return os.path.isfile(mean_cache_path(model, tki, m))

def write_mean_cache(model, tki, m, da):
    path = mean_cache_path(model, tki, m)
    if os.path.isfile(path): return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    da = da.astype('float32').rename('t700')
    tmp = path + f'.{os.getpid()}.tmp'
    try:
        da.to_dataset().to_netcdf(tmp, engine='netcdf4')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.remove(tmp)

def average_forecast(ds, dim, name):
    if ds.sizes.get(dim, 0) < 29:
        raise ValueError(f'Expected at least 29 six-hourly steps in {dim}, got {ds.sizes.get(dim)}')
    return ds[name].isel({dim: slice(1, 29)}).mean(dim=dim, skipna=True).load()

def read_mean_cache(model, tki, m):
    path = mean_cache_path(model, tki, m)
    if model == 'NGCM':
        with xr.open_dataset(path) as ds:
            return ds[['t700']].load().rename({'t700': f't_{level}' if model != 'IFS' else 't'}).transpose('latitude', 'longitude')
    else:
        with xr.open_dataset(path) as ds:
            return ds[['t700']].load().rename({'t700': f't_{level}' if model != 'IFS' else 't'})

def ifs_source(tki, kind):
    suffix = f'_{variable.upper()}' if level != 925 and variable in ('t','z','q') else ''
    matches = sorted(glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ECMWF/PL{level}/AC-523-cluster-tk{tki}_{kind}_*168{suffix}'))
    if not matches: raise FileNotFoundError(f'IFS {kind} GRIB missing for {tki}')
    return matches[0]

def ensemble_source(model, tki):
    if model == 'NGCM':
        pattern = f'/glade/work/mingshiy/_GPU_work/NeuralGCM/nGCM_run/ACcluster/output_6h_523/AC-523-cluster-tk{tki}_predict_*.nc'
    else:
        pattern = f'/glade/work/mingshiy/_GPU_work/FUXI/fuxidata/output_523/AC-523-cluster-tk{tki}_predict_*.nc'
    matches = sorted(glob.glob(pattern))
    if len(matches) != 1: raise FileNotFoundError(f'Expected one {model} file for {tki}, found {matches}')
    return matches[0]

def precompute_mean_file(task):
    model, tki, members, kind = task
    if all(mean_cache_ready(model, tki, m) for m in members): return model, tki, 0
    count = 0
    if model == 'IFS':
        with open_grib(ifs_source(tki, kind)) as ds:
            for m in members:
                if mean_cache_ready(model, tki, m): continue
                member_ds = ds if kind == 'CTRL' else ds.sel(number=m)
                da = average_forecast(member_ds, 'step', IFS_NAMES['t'])
                write_mean_cache(model, tki, m, da); count += 1
    elif model in ('NGCM', 'FUXI'):
        with xr.open_dataset(ensemble_source(model, tki)) as ds:
            if model == 'FUXI':
                ds = ds.isel(time=0).drop_vars('time').rename({'step':'time','lon':'longitude','lat':'latitude'})
            for m in members:
                if mean_cache_ready(model, tki, m): continue
                da = average_forecast(ds.sel(member=m), 'time', f't_{level}')
                write_mean_cache(model, tki, m, da); count += 1
    else: # AIFS: each member has its own t700 source file
        for m in members:
            if mean_cache_ready(model, tki, m): continue
            fname = f'/glade/work/mingshiy/_GPU_work/GenCast/AIFS/lat_lon_data_6h_523/r{tki}_e{m:02d}_t_{level}.nc'
            with xr.open_dataset(fname, engine='netcdf4') as ds:
                da = average_forecast(ds, 'time', f't_{level}')
                write_mean_cache(model, tki, m, da); count += 1
    return model, tki, count

def precompute_mean_caches(model, valid_points):
    by_case = {}
    for ii, m, _ in valid_points: by_case.setdefault(tkis[ii], set()).add(m)
    tasks = []
    for tki, members in sorted(by_case.items()):
        if model == 'IFS':
            for kind, group in [('CTRL', [0]), ('ENS', sorted(m for m in members if m != 0))]:
                group = [m for m in group if m in members and not mean_cache_ready(model, tki, m)]
                if group: tasks.append((model, tki, group, kind))
        elif model == 'AIFS':
            for m in sorted(members):
                if not mean_cache_ready(model, tki, m): tasks.append((model, tki, [m], None))
        else:
            group = sorted(m for m in members if not mean_cache_ready(model, tki, m))
            if group: tasks.append((model, tki, group, None))
    print(f'{model}: {len(tasks)} source files require mean-T700 preprocessing', flush=True)
    if tasks:
        with Pool(max(1, args.mean_workers)) as pool:
            for _ in tqdm(pool.imap_unordered(precompute_mean_file, tasks), total=len(tasks), desc=f'Mean {model}'):
                pass
    missing = [(tki,m) for tki, members in by_case.items() for m in members if not mean_cache_ready(model,tki,m)]
    if missing: raise RuntimeError(f'{model}: missing mean-T700 intermediate fields: {missing[:10]}')

def process_cached_point(args_in, model, tracks, names, zfactor=1.0):
    ii, m, tt = args_in; tki = tkis[ii]
    try:
        dst = read_mean_cache(model, tki, m)
        tkstep = tracks[ii][m][tt]
        center_lon, center_lat = tkstep[2], tkstep[1]
        lons, lats, grid = cg.get_centered_lonlat(center_lon, center_lat, crad, gsize, True, 'new', 0)
        dlon = np.deg2rad(lons-center_lon); grid[:, :, 0] %= 360
        result = extract_variable(dst, grid, dlon, names, zfactor)
        return ii, m, tt, result
    except Exception as e:
        print(f'Failed cached {model} on {ii}, {tki}, {m}, {tt}: {e}', flush=True)
        return ii, m, tt, None

def process_point_IFS(args_in):
    try:
        ii, m, tt = args_in; tki = tkis[ii]
        if args.mean_t700:
            return process_cached_point(args_in, 'IFS', TK_IF, IFS_NAMES, 9.81)
        if m == 0:
            if level != 925 and (variable == 't' or variable == 'z' or variable == 'q'):
                fname = glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ECMWF/PL{level}/AC-523-cluster-tk{tki}_CTRL_*168_{variable.upper()}')[0]
            else:
                fname = glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ECMWF/PL{level}/AC-523-cluster-tk{tki}_CTRL_*168')[0]
            ds = open_grib(fname)
        else:
            if level != 925 and (variable == 't' or variable == 'z' or variable == 'q'):
                fname = glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ECMWF/PL{level}/AC-523-cluster-tk{tki}_ENS_*168_{variable.upper()}')[0]
            else:
                fname = glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ECMWF/PL{level}/AC-523-cluster-tk{tki}_ENS_*168')[0]
            ds = open_grib(fname).sel(number=m)
        #if len(ds.step) == 29: ds = ds.sel(step=ds.step[::2])
        #if level == 925:
        #    ds = ds[IFS_NAMES[variable]]
        dst = select_forecast_field(ds, 'step', tt); tkstep = TK_IF[ii][m][tt]
        center_lon, center_lat = tkstep[2],tkstep[1]
        lons,lats,grid = cg.get_centered_lonlat(center_lon,center_lat,crad,gsize,True,'new',0)
        dlon = np.deg2rad(lons-center_lon); grid[:,:,0] %= 360
        result = extract_variable(dst,grid,dlon,IFS_NAMES,9.81)
        ds.close(); return ii,m,tt,result
    except Exception as e:
        print(f"Failed on {ii}, {tkis[ii]}, {m},{tt}: {e}")
        return ii, m, tt, None

def process_point_NGCM(args_in):
    ii, m, tt = args_in
    try:
        if args.mean_t700:
            return process_cached_point(args_in, 'NGCM', TK_NG, NGCM_NAMES)
        tki = tkis[ii]
        matches = sorted(glob.glob(
            f'/glade/work/mingshiy/_GPU_work/NeuralGCM/nGCM_run/'
            f'ACcluster/output_6h_523/AC-523-cluster-tk{tki}_predict_*.nc'
        ))
        if len(matches) != 1:
            raise FileNotFoundError(
                f'Expected one 6-hourly NeuralGCM file for track {tki}; found {len(matches)}: {matches}'
            )

        # 6-hourly NeuralGCM output has separate variables named z_925,
        # t_700, u_925, v_925, etc., rather than a pressure-level dimension.
        # Both wind components are required to rotate u/v to the storm grid.
        with xr.open_dataset(matches[0]) as ds:
            names = needed_vars(NGCM_NAMES)
            missing = [name for name in names if name not in ds.data_vars]
            if missing:
                raise KeyError(f'NeuralGCM file missing variables {missing}: {matches[0]}')
            dst = select_forecast_field(ds[names].sel(member=m), 'time', tt).load().transpose('latitude','longitude')

        tkstep = TK_NG[ii][m][tt]
        center_lon, center_lat = tkstep[2], tkstep[1]
        lons, lats, grid = cg.get_centered_lonlat(
            center_lon, center_lat, crad, gsize, True, 'new', 0
        )
        dlon = np.deg2rad(lons - center_lon)
        grid[:, :, 0] %= 360
        result = extract_variable(dst, grid, dlon, NGCM_NAMES)
        return ii, m, tt, result
    except Exception as e:
        print(f'Failed on {ii}, {tkis[ii]}, {m},{tt}: {e}', flush=True)
        return ii, m, tt, None

def process_point_AIFS(args_in):
    ii, m, tt = args_in
    try:
        if args.mean_t700:
            return process_cached_point(args_in, 'AIFS', TK_AF, AIFS_NAMES)
        tki = tkis[ii]
        fs = [f'/glade/work/mingshiy/_GPU_work/GenCast/AIFS/lat_lon_data_6h_523/r{tki}_e{str(m).zfill(2)}_{kw}.nc' for kw in needed_vars(AIFS_NAMES)]
        ds = xr.merge([xr.open_dataset(f,engine='netcdf4') for f in fs])
        dst = select_forecast_field(ds, 'time', tt); tkstep = TK_AF[ii][m][tt]
        center_lon, center_lat = tkstep[2],tkstep[1]
        lons,lats,grid = cg.get_centered_lonlat(center_lon,center_lat,crad,gsize,True,'new',0)
        dlon = np.deg2rad(lons-center_lon); grid[:,:,0] %= 360
        result = extract_variable(dst,grid,dlon,AIFS_NAMES)
        ds.close(); return ii,m,tt,result
    except Exception as e:
        print(f'Failed on {ii}, {tkis[ii]}, {m},{tt}: {e}'); return ii,m,tt,None


def process_point_FUXI(args_in):
    ii, m, tt = args_in
    try:
        if args.mean_t700:
            return process_cached_point(args_in, 'FUXI', TK_FX, FUXI_NAMES)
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
            names = needed_vars(FUXI_NAMES)
            missing = [name for name in names if name not in ds.data_vars]
            if missing:
                raise KeyError(f'FUXI file missing variables {missing}: {matches[0]}')
            dst = select_forecast_field(ds[names].isel(time=0).drop_vars('time').sel(member=m).rename({"step":"time","lon":"longitude","lat":"latitude"}), 'time', tt).load()

        tkstep = TK_FX[ii][m][tt]
        center_lon, center_lat = tkstep[2], tkstep[1]
        lons, lats, grid = cg.get_centered_lonlat(
            center_lon, center_lat, crad, gsize, True, 'new', 0
        )
        dlon = np.deg2rad(lons - center_lon)
        grid[:, :, 0] %= 360
        result = extract_variable(dst, grid, dlon, FUXI_NAMES)
        return ii, m, tt, result
    except Exception as e:
        print(f'Failed on {ii}, {tkis[ii]}, {m},{tt}: {e}', flush=True)
        return ii, m, tt, None

#valid_points_GC = get_valid_points(TK_GC); 
valid_points_IF = get_valid_points(TK_IF)
valid_points_NG = get_valid_points(TK_NG)
valid_points_AF = get_valid_points(TK_AF)
valid_points_FX = get_valid_points(TK_FX)
#print(len(valid_points_GC))
print(len(valid_points_IF)); print(len(valid_points_NG)); print(len(valid_points_AF)); print(len(valid_points_FX))

import random
#random.shuffle(valid_points_GC); 
random.shuffle(valid_points_IF); random.shuffle(valid_points_NG); random.shuffle(valid_points_AF); random.shuffle(valid_points_FX)
NCPU = 36

'''# GenCast
GC_data = np.full(TK_GC.shape[:-1]+(gshape,gshape),np.nan,dtype=np.float32)
print('GC',TK_GC.shape,GC_data.shape)
with Pool(NCPU) as pool:
    for ii,m,tt,data_block in tqdm(pool.imap_unordered(process_point_GenCast,valid_points_GC),total=len(valid_points_GC)):
        if data_block is not None: GC_data[ii,m,tt] = data_block
np.save(outfile('GenCast'),GC_data); del GC_data; gc.collect()
'''

# IFS (still downloading)
if os.path.isfile(outfile('IFS')):
    print(f"Skipping IFS: {outfile('IFS')} already exists.", flush=True)
else:
    pregenerate_ifs_grib_indexes(valid_points_IF)
    if args.mean_t700: precompute_mean_caches('IFS', valid_points_IF)
    IF_data = np.full(TK_IF.shape[:-1]+(gshape,gshape), np.nan, dtype=np.float32)
    print('IFS', TK_IF.shape, IF_data.shape)
    with Pool(NCPU) as pool:
        for ii,m,tt,data_block in tqdm(pool.imap_unordered(process_point_IFS,valid_points_IF),total=len(valid_points_IF)):
            if data_block is not None: IF_data[ii,m,tt] = data_block
    np.save(outfile('IFS'), IF_data); del IF_data; gc.collect()

# NGCM
if os.path.isfile(outfile('NGCM')):
    print(f"Skipping NGCM: {outfile('NGCM')} already exists.", flush=True)
else:
    if args.mean_t700: precompute_mean_caches('NGCM', valid_points_NG)
    NG_data = np.full(TK_NG.shape[:-1]+(gshape,gshape), np.nan, dtype=np.float32)
    print('NG', TK_NG.shape, NG_data.shape)
    with Pool(NCPU) as pool:
        for ii,m,tt,data_block in tqdm(pool.imap_unordered(process_point_NGCM,valid_points_NG),total=len(valid_points_NG)):
            if data_block is not None: NG_data[ii,m,tt] = data_block
    np.save(outfile('NGCM'), NG_data); del NG_data; gc.collect()

# AIFS
if os.path.isfile(outfile('AIFS')):
    print(f"Skipping AIFS: {outfile('AIFS')} already exists.", flush=True)
else:
    if args.mean_t700: precompute_mean_caches('AIFS', valid_points_AF)
    AF_data = np.full(TK_AF.shape[:-1]+(gshape,gshape), np.nan, dtype=np.float32)
    print('AF', TK_AF.shape, AF_data.shape)
    with Pool(NCPU) as pool:
        for ii,m,tt,data_block in tqdm(pool.imap_unordered(process_point_AIFS,valid_points_AF),total=len(valid_points_AF)):
            if data_block is not None: AF_data[ii,m,tt] = data_block
    np.save(outfile('AIFS'), AF_data); del AF_data; gc.collect()

# FUXI
if os.path.isfile(outfile('FUXI')):
    print(f"Skipping FUXI: {outfile('FUXI')} already exists.", flush=True)
else:
    if args.mean_t700: precompute_mean_caches('FUXI', valid_points_FX)
    FX_data = np.full(TK_FX.shape[:-1]+(gshape,gshape), np.nan, dtype=np.float32)
    print('FX', TK_FX.shape, FX_data.shape)
    with Pool(NCPU) as pool:
        for ii,m,tt,data_block in tqdm(pool.imap_unordered(process_point_FUXI,valid_points_FX),total=len(valid_points_FX)):
            if data_block is not None: FX_data[ii,m,tt] = data_block
    np.save(outfile('FUXI'), FX_data); del FX_data; gc.collect()
