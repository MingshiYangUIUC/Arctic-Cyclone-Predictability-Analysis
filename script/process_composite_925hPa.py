'''
925 hPa storm-centered composite generator
Author: Yang et al.
Description: Generate storm-centered composite fields for all cyclone tracks from models.
'''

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

with open('/glade/work/mingshiy/_GPU_work/GenCast/data/misc/track_subset_3d_990.pickle', 'rb') as handle:
    trackinfo = pickle.load(handle)

tki2label = {}
for i in range(3):
    for tk in trackinfo[i]:
        tki2label[str(tk[-1]).zfill(3)] = i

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


files = glob.glob('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tracks/era5data/era5*.txt')
files.sort()
tkis = [tk.split('_track.txt')[0][-3:] for tk in files]
tkis
labels = np.array([tki2label[tki] for tki in tkis]).astype(np.int64)
len(labels)

files = glob.glob('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tracks/era5data/shift*.txt')
files.sort()
shift = [np.loadtxt(f) for f in files]
shift = np.array(shift).astype(np.int64)
len(shift)

shift_broad = np.ones((97,24),dtype=np.int64)*shift[:,None]
shift_broad

# create array tracks, fill with nan if necessary
def align_track(tk,sh):
    out = np.zeros((15,4))*np.nan
    newtk = tk.copy()[:min(len(tk),15-sh)]
    #print(out.shape,newtk.shape,tk.shape)
    out[sh:sh+len(newtk)] = newtk
    return out


files = glob.glob('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tracks/era5data/era5_12h*.txt')
files.sort()
TK_E5 = [np.loadtxt(f) for f in files]
TK_E5 = [align_track(TK_E5[i],shift[i]) for i in range(len(TK_E5))]
TK_E5 = np.array(TK_E5)
TK_E5.shape


files = glob.glob('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tracks_dev7-100km_tuned/data/_membertrack_era5*track.txt')
files.sort()
TK_ER = [np.loadtxt(f) for f in files]
TK_ER = [align_track(TK_ER[i],shift[i]) for i in range(len(TK_ER))]
TK_ER = np.array(TK_ER)
TK_ER.shape

files = glob.glob('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tracks_dev7-100km_tuned/data/_membertrack_ifs*.txt')
files.sort()
TK_IF = [np.loadtxt(f) for f in files]
TK_IF = [tk[None,:] if len(tk.shape)==1 else tk for tk in TK_IF]
TK_IF = [align_track(TK_IF[i],shift_broad.flatten()[i]) for i in range(len(TK_IF))]
TK_IF = np.array(TK_IF).reshape((97,24,15,4))
TK_IF.shape

files = glob.glob('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tracks_dev7-100km_tuned/data/_membertrack_gc_*.txt')
files.sort()
TK_GC = [np.loadtxt(f) for f in files]
TK_GC = [tk[None,:] if len(tk.shape)==1 else tk for tk in TK_GC]
TK_GC = [align_track(TK_GC[i],shift_broad.flatten()[i]) for i in range(len(TK_GC))]
TK_GC = np.array(TK_GC).reshape((97,24,15,4))
TK_GC.shape

files = glob.glob('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tracks_dev8-100km_tuned/data/_membertrack_ngcm_*.txt')
files.sort()
TK_NG = [np.loadtxt(f) for f in files]
TK_NG = [tk[None,:] if len(tk.shape)==1 else tk for tk in TK_NG]
TK_NG = [align_track(TK_NG[i],shift_broad.flatten()[i]) for i in range(len(TK_NG))]
TK_NG = np.array(TK_NG).reshape((97,24,15,4))
TK_NG.shape


files = glob.glob('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tracks_dev8-100km_tuned_aifs/data/_membertrack_aifs_*.txt')
files.sort()
TK_AF = [np.loadtxt(f) for f in files]
TK_AF = [tk[None,:] if len(tk.shape)==1 else tk for tk in TK_AF]
TK_AF = [align_track(TK_AF[i],shift_broad.flatten()[i]) for i in range(len(TK_AF))]
TK_AF = np.array(TK_AF).reshape((97,24,15,4))
TK_AF.shape

TK_IF = np.load('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/filtered_tracks/TK_IFv2.npy',)
TK_GC = np.load('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/filtered_tracks/TK_GCv2.npy',)
TK_NG = np.load('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/filtered_tracks/TK_NGv2.npy',)
TK_AF = np.load('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/filtered_tracks/TK_AFv2.npy',)

# get ensemble track
def get_enstrack(TK):
    out = []
    for i, sample in enumerate(TK):
        slpm = np.nanmean(sample[:,:,-1],axis=0)
        posm = []
        for t in range(15):
            latlonlist = [(sample[_,t,1],sample[_,t,2]) for _ in range(len(sample))]
            llavg = average_lat_lon(latlonlist)
            posm.append(llavg)
        posm = np.array(posm)
        #print(slpm,posm)
        timem = TK_E5[i][:,0].copy()
        #print(timem)
        out.append(np.concatenate([timem[:,None],posm,slpm[:,None]],axis=1))
    out = np.array(out)
    return out

# get ensemble variance of slp
def get_ensvarslp(TK):
    out = []
    for i, sample in enumerate(TK):
        slpm = np.nanvar(sample[:,:,-1],axis=0)
        posm = []
        for t in range(15):
            latlonlist = [(sample[_,t,1],sample[_,t,2]) for _ in range(len(sample))]
            llavg = average_lat_lon(latlonlist)
            posm.append(llavg)
        posm = np.array(posm)
        #print(slpm,posm)
        timem = TK_E5[i][:,0].copy()
        #print(timem)
        out.append(np.concatenate([timem[:,None],posm,slpm[:,None]],axis=1))
    out = np.array(out)
    return out

TK_IFe = get_enstrack(TK_IF)
TK_GCe = get_enstrack(TK_GC)
TK_NGe = get_enstrack(TK_NG)
TK_AFe = get_enstrack(TK_AF)

TK_IFe_slpvar = get_ensvarslp(TK_IF)[:,:,-1]
TK_GCe_slpvar = get_ensvarslp(TK_GC)[:,:,-1]
TK_NGe_slpvar = get_ensvarslp(TK_NG)[:,:,-1]
TK_AFe_slpvar = get_ensvarslp(TK_AF)[:,:,-1]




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


tkis = sorted(list(tki2label.keys()))
#print(tkis)

#create composites

crad,gsize = 2500,100
gshape = crad//gsize*2+1





def get_valid_points(TK_XX):

    valid_points = []

    for ii in range(len(TK_XX)):
        tk = TK_XX[ii]
        tki = tkis[ii]
        for m, tkm in enumerate(tk):
            if np.sum(np.isnan(tkm)) == 60:
                continue
            for tt, tkstep in enumerate(tkm):
                if np.isnan(tkstep[1]):
                    #print(tkstep)
                    continue
                valid_points.append([ii,m,tt])
    return valid_points




def process_point_GenCast(args):
    ii, m, tt = args
    try:
        tki = tkis[ii]


        dsin = xr.open_dataset(glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/input/AC-263-cluster-tk{tki}*')[0])
        dsin = dsin.sel(batch=0,level=925).rename({'lon': 'longitude', 'lat': 'latitude'}).drop_vars('datetime')
        dsin = dsin.sel(time=dsin.time[1]) # second timestep is initialization time
        dsin = dsin[['geopotential','temperature','specific_humidity','u_component_of_wind','v_component_of_wind']]

        fname = f'/glade/work/mingshiy/_GPU_work/GenCast/data/output_tpu_925/pred-AC-263-cluster-tk{tki}-B{str(m//4).zfill(2)}.nc'
        ds = xr.open_dataset(fname).sel(sample=m % 4, batch=0).rename({'lon': 'longitude', 'lat': 'latitude'})

        ds = xr.concat([dsin,ds],dim='time').transpose('time','latitude','longitude')


        dst = ds.isel(time=tt)
        tkstep = TK_GC[ii][m][tt]

        center_lon, center_lat = tkstep[2], tkstep[1]
        lons, lats, grid = cg.get_centered_lonlat(center_lon, center_lat, crad, gsize, True, 'new', 0)
        dlon = np.deg2rad(lons - center_lon)
        grid[:, :, 0] %= 360

        result = np.full((gshape, gshape, 5), np.nan)

        result[:, :, 0] = interpolate_to_grid(dst['geopotential'], grid)[::-1, ::-1].T
        result[:, :, 1] = interpolate_to_grid(dst['temperature'], grid)[::-1, ::-1].T
        result[:, :, 2] = interpolate_to_grid(dst['specific_humidity'], grid)[::-1, ::-1].T

        interp_u = interpolate_to_grid(dst['u_component_of_wind'], grid).flatten()
        interp_v = interpolate_to_grid(dst['v_component_of_wind'], grid).flatten()
        u_trans = (interp_u * np.cos(dlon) - interp_v * np.sin(dlon)).reshape((gshape, gshape))
        v_trans = (interp_v * np.cos(dlon) + interp_u * np.sin(dlon)).reshape((gshape, gshape))

        result[:, :, 3] = u_trans[::-1, ::-1].T
        result[:, :, 4] = v_trans[::-1, ::-1].T

        ds.close()
        return ii, m, tt, result
    except Exception as e:
        print(f"Failed on {ii}, {tkis[ii]}, {m},{tt}: {e}")
        return ii, m, tt, None


def process_point_IFS(args):
    ii, m, tt = args
    #try:
    tki = tkis[ii]


    if m == 0:
        fname = glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ECMWF/PL925/AC-263-cluster-tk{tki}_CTRL_*168')[0]
        ds = xr.open_dataset(fname,engine='cfgrib')
    else:
        fname = glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ECMWF/PL925/AC-263-cluster-tk{tki}_ENS_*168')[0]
        ds = xr.open_dataset(fname,engine='cfgrib').sel(number=m)
    if len(ds.step) == 29:
        ds = ds.sel(step=ds.step[::2])
    #ds = ds.rename({'step':'time'})


    dst = ds.isel(step=tt)
    #print(dst)
    tkstep = TK_IF[ii][m][tt]

    center_lon, center_lat = tkstep[2], tkstep[1]
    lons, lats, grid = cg.get_centered_lonlat(center_lon, center_lat, crad, gsize, True, 'new', 0)
    dlon = np.deg2rad(lons - center_lon)
    grid[:, :, 0] %= 360

    result = np.full((gshape, gshape, 5), np.nan)

    result[:, :, 0] = interpolate_to_grid(dst['gh'], grid)[::-1, ::-1].T*9.81
    result[:, :, 1] = interpolate_to_grid(dst['t'], grid)[::-1, ::-1].T
    result[:, :, 2] = interpolate_to_grid(dst['q'], grid)[::-1, ::-1].T

    interp_u = interpolate_to_grid(dst['u'], grid).flatten()
    interp_v = interpolate_to_grid(dst['v'], grid).flatten()
    u_trans = (interp_u * np.cos(dlon) - interp_v * np.sin(dlon)).reshape((gshape, gshape))
    v_trans = (interp_v * np.cos(dlon) + interp_u * np.sin(dlon)).reshape((gshape, gshape))

    result[:, :, 3] = u_trans[::-1, ::-1].T
    result[:, :, 4] = v_trans[::-1, ::-1].T

    ds.close()
    return ii, m, tt, result
    #except Exception as e:
    #    print(f"Failed on {ii}, {tkis[ii]}, {m},{tt}: {e}")
    #    return ii, m, tt, None



def process_point_NGCM(args):
    ii, m, tt = args
    try:
        tki = tkis[ii]


        fname = glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ngcm_v1_925/AC-263-cluster-tk{tki}_predict-925*.nc')[0]
        ds = xr.open_dataset(fname).sel(member=m).transpose('time','latitude','longitude')


        dst = ds.isel(time=tt)
        tkstep = TK_NG[ii][m][tt]

        center_lon, center_lat = tkstep[2], tkstep[1]
        lons, lats, grid = cg.get_centered_lonlat(center_lon, center_lat, crad, gsize, True, 'new', 0)
        dlon = np.deg2rad(lons - center_lon)
        grid[:, :, 0] %= 360

        result = np.full((gshape, gshape, 5), np.nan)

        result[:, :, 0] = interpolate_to_grid(dst['geopotential'], grid)[::-1, ::-1].T
        result[:, :, 1] = interpolate_to_grid(dst['temperature'], grid)[::-1, ::-1].T
        result[:, :, 2] = interpolate_to_grid(dst['specific_humidity'], grid)[::-1, ::-1].T

        interp_u = interpolate_to_grid(dst['u_component_of_wind'], grid).flatten()
        interp_v = interpolate_to_grid(dst['v_component_of_wind'], grid).flatten()
        u_trans = (interp_u * np.cos(dlon) - interp_v * np.sin(dlon)).reshape((gshape, gshape))
        v_trans = (interp_v * np.cos(dlon) + interp_u * np.sin(dlon)).reshape((gshape, gshape))

        result[:, :, 3] = u_trans[::-1, ::-1].T
        result[:, :, 4] = v_trans[::-1, ::-1].T

        ds.close()
        return ii, m, tt, result
    except Exception as e:
        print(f"Failed on {ii}, {tkis[ii]}, {m},{tt}: {e}")
        return ii, m, tt, None


def process_point_AIFS(args):
    ii, m, tt = args
    try:
        tki = tkis[ii]

        #fs = [f'/glade/work/mingshiy/_GPU_work/GenCast/AIFS/lat_lon_data/r{tki}_e{str(m).zfill(2)}_{kw}.nc' \
        #    for kw in ['z_925','t_925','q_925','u_925','v_925']]
        fs = [f'/glade/work/mingshiy/_GPU_work/GenCast/AIFS/lat_lon_data/r{tki}_e{str(m).zfill(2)}_{kw}.nc' \
            for kw in ['z_925','u_925','v_925']]
        #print(fs[0])
        ds = [xr.open_dataset(f,engine='netcdf4') for f in fs]
        ds = xr.merge(ds)
        #print(ds)
        #ds = xr.open_dataset(fname).sel(member=m).transpose('time','latitude','longitude')


        dst = ds.isel(time=tt)
        tkstep = TK_AF[ii][m][tt]

        center_lon, center_lat = tkstep[2], tkstep[1]
        lons, lats, grid = cg.get_centered_lonlat(center_lon, center_lat, crad, gsize, True, 'new', 0)
        dlon = np.deg2rad(lons - center_lon)
        grid[:, :, 0] %= 360

        result = np.full((gshape, gshape, 5), np.nan)

        result[:, :, 0] = interpolate_to_grid(dst['z_925'], grid)[::-1, ::-1].T
        result[:, :, 1] = interpolate_to_grid(dst['t_925'], grid)[::-1, ::-1].T
        result[:, :, 2] = interpolate_to_grid(dst['q_925'], grid)[::-1, ::-1].T

        interp_u = interpolate_to_grid(dst['u_925'], grid).flatten()
        interp_v = interpolate_to_grid(dst['v_925'], grid).flatten()
        u_trans = (interp_u * np.cos(dlon) - interp_v * np.sin(dlon)).reshape((gshape, gshape))
        v_trans = (interp_v * np.cos(dlon) + interp_u * np.sin(dlon)).reshape((gshape, gshape))

        result[:, :, 3] = u_trans[::-1, ::-1].T
        result[:, :, 4] = v_trans[::-1, ::-1].T

        ds.close()
        #print('Success')
        return ii, m, tt, result
    except Exception as e:
        #print(ds, center_lon, center_lat)
        print(f"Failed on {ii}, {tkis[ii]}, {m},{tt}: {e}")
        return ii, m, tt, None


valid_points_GC = get_valid_points(TK_GC)
valid_points_IF = get_valid_points(TK_IF)
valid_points_NG = get_valid_points(TK_NG)
valid_points_AF = get_valid_points(TK_AF)

print(len(valid_points_GC))
print(len(valid_points_IF))
print(len(valid_points_NG))
print(len(valid_points_AF))

import random
random.shuffle(valid_points_GC)
random.shuffle(valid_points_IF)
random.shuffle(valid_points_NG)
random.shuffle(valid_points_AF)

NCPU = 48

# GenCast
GC_data = np.zeros((TK_GC.shape[:-1])+(gshape,gshape,5))*np.nan

print('GC', TK_GC.shape, GC_data.shape)
with Pool(NCPU) as pool:
    for ii, m, tt, data_block in tqdm(pool.imap_unordered(process_point_GenCast, valid_points_GC), total=len(valid_points_GC)):
        if data_block is not None:
            GC_data[ii, m, tt] = data_block

np.save('/glade/work/mingshiy/_GPU_work/GenCast/data/925_composite/GenCast-0713.npy',GC_data)
del GC_data
gc.collect()


# IFS
IF_data = np.zeros((TK_IF.shape[:-1])+(gshape,gshape,5))*np.nan

print('IFS', TK_IF.shape, IF_data.shape)
with Pool(NCPU) as pool:
    for ii, m, tt, data_block in tqdm(pool.imap_unordered(process_point_IFS, valid_points_IF), total=len(valid_points_IF)):
        if data_block is not None:
            IF_data[ii, m, tt] = data_block

np.save('/glade/work/mingshiy/_GPU_work/GenCast/data/925_composite/IFS-0713.npy',IF_data)
del IF_data
gc.collect()


# NGCM
NG_data = np.zeros((TK_NG.shape[:-1])+(gshape,gshape,5))*np.nan

print('NG', TK_NG.shape, NG_data.shape)
with Pool(NCPU) as pool:
    for ii, m, tt, data_block in tqdm(pool.imap_unordered(process_point_NGCM, valid_points_NG), total=len(valid_points_NG)):
        if data_block is not None:
            NG_data[ii, m, tt] = data_block

np.save('/glade/work/mingshiy/_GPU_work/GenCast/data/925_composite/NGCM-0713.npy',NG_data)
del NG_data
gc.collect()

AF_data = np.zeros((TK_AF.shape[:-1])+(gshape,gshape,5))*np.nan

print('AF', TK_AF.shape, AF_data.shape)
with Pool(NCPU) as pool:
    for ii, m, tt, data_block in tqdm(pool.imap_unordered(process_point_AIFS, valid_points_AF), total=len(valid_points_AF)):
        if data_block is not None:
            AF_data[ii, m, tt] = data_block

np.save('/glade/work/mingshiy/_GPU_work/GenCast/data/925_composite/AIFS-0713.npy',AF_data)
del AF_data
gc.collect()
