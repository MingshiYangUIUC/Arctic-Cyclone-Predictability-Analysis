# modules

print("Loading modules.",flush=True)
import glob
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
import math

import numpy as np
from matplotlib import pyplot as plt
import xarray as xr
import pandas as pd
import os
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.ndimage import minimum_filter, generate_binary_structure
from scipy import stats
from multiprocessing import Pool

import sys
sys.path.append('/glade/work/mingshiy/_GPU_work/GenCast/tracking/Version 13_2 Scripts')
import os
import numpy as np
from netCDF4 import Dataset
import xesmf as xe
import pandas as pd
import CycloneModule_12_4 as md
from datetime import datetime
import numpy as np
import warnings

from skimage.morphology import disk

np.seterr(all='ignore') # This mutes warnings from numpy
warnings.filterwarnings('ignore',category=DeprecationWarning)
warnings.filterwarnings('ignore',category=FutureWarning)
warnings.filterwarnings('ignore',category=UserWarning)
# get projection function

# Path Variables
outpath = '/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tmp6h/projected'  # Must match tmpprojdir below
if not os.path.isdir(outpath):
    os.makedirs(outpath)
suppath = '/glade/work/mingshiy/_GPU_work/GenCast/tracking/_projdata'

# File Variables:
try:
    minmember=int(sys.argv[1])
    maxmember=int(sys.argv[2])
    mtype=sys.argv[3]
    coarsen=int(sys.argv[4]) # downsample to ngcm's resolution!
    nobar=True
    tuning = False
except:
    minmember=12
    maxmember=24 # not included
    mtype = 'fuxi' # gc, ifs, aifs, ngcm, fuxi, era5
    coarsen=1
    nobar=False
    tuning = False

if mtype == 'era5':
    minmember=0
    maxmember=1


trackerfolder = f'tracks_6h_dev8-100km_tuned_{mtype}-523_genesisalign'



if mtype == 'era5':
    # New folder prevents previously generated tracks from being skipped.
    trackerfolder = 'tracks_6h_dev8-100km_tuning_genesisalign'

if 'tuning' in trackerfolder:
    tuning = True
else:
    tuning = False

force_regen = False


# Inputs for reprojection
xsize, ysize = 25000, -25000 # in meters
xsize, ysize = 100000, -100000 # in meters
nx, ny = 720, 720 # number of grid cells; use 180 by 180 for 100 km grid
nx, ny = 180, 180


print('Working on', mtype)
maxelev = 1500.
geo = xr.open_dataset('/glade/work/mingshiy/_GPU_work/GenCast/data/misc/geo.nc')['z'] / 9.81
elev = geo.sel(time=geo.time[0]).compute()
#print(elev)
#quit()

pi = minmember
mproc = False
nproc = 1

raref = f"dstmp_{mtype}-test"

var = "msl"
ncvar = "MSL"
nctvar = "time"
ncext = '.nc'

# Time Variables
ymin, ymax = 1900, 1900
mmin, mmax = 1, 1
dmin, dmax = 1, 8
timestep = 6 if mtype in ('era5', 'ifs', 'aifs', 'ngcm', 'fuxi') else 12  # 6-hourly tracking for ERA5, IFS, AIFS, NGCM, and FuXi
startdate = [1900,1,1] # The starting date for the reanalysis time steps
hrsoffset = 0 ############
start_date = datetime(1900, 1, 1)
mons = ["01","02","03","04","05","06","07","08","09","10","11","12"]
dpm = [31,28,31,30,31,30,31,31,30,31,30,31] # days per month (non leap year)

def parse_reference_date(time_units):
    # Split the string to extract the date and time
    # Assuming the format is always 'hours since YYYY-MM-DD HH:MM:SS'
    parts = time_units.split(' ')
    date_time_str = ' '.join(parts[2:])  # Join the date and time parts

    # Parse the date and time string into a datetime object
    new_ref_date = datetime.strptime(date_time_str, '%Y-%m-%d %H:%M:%S')
    return new_ref_date



# Obtain list of nc files:
print('Creating Regridder',flush=True)
os.chdir(outpath)
regen_refds = False
try:

    ref_netcdf = Dataset(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tmp/ref/{mtype}.nc','r')

    # Create latitude and longitude arrays:
    try:
        lons = ref_netcdf.variables['longitude'][:]
        lats = ref_netcdf.variables['latitude'][:]
    except:
        lons = ref_netcdf.variables['lon'][:]
        lats = ref_netcdf.variables['lat'][:]
    #print(lons,lats)
    outprjnc = Dataset(suppath+'/EASE2_N0_'+str(int(xsize/1000))+'km_Projection.nc','r')
    outlat = outprjnc['lat'][:].data
    outlon = outprjnc['lon'][:].data

    # Close reference netcdf:
    ref_netcdf.close()

    # Define Grids as Dictionaries
    grid_in = {'lon': np.r_[lons,lons[0]], 'lat': lats}
    grid_out = {'lon': outlon, 'lat': outlat}

    # Create Regridder
    regridder = xe.Regridder(grid_in, grid_out, 'bilinear')
except:
    print('Failed to generate regridder, will try after obtaining ref dataset',flush=True)
    regen_refds = True
    pass
print("Main Analysis",flush=True)

print("Step 2. Set up dates of analysis",flush=True)
years = range(ymin,ymax+1)
mos = range(mmin,mmax+1)
hrs = [h*timestep for h in range(int(24/timestep))]
hrs = list(np.arange(0,24,timestep)+hrsoffset)

ly = md.leapyearBoolean(years) # annual boolean for leap year or not leap year

# Start the reprojection loop
print("Step 3. Load, Reproject, and Save",flush=True)

def reproj(datapath='/glade/work/mingshiy/_GPU_work/GenCast/tracking/SLPdata/dstmp_ifs_ens-test000.nc'):

    y, Y = 1900, '1900'
    m, M = 1, '01'

    mlist, hlist = [], []

    nc = Dataset(datapath,'r')

    tstr = str(nc.variables['time'].units)
    #print(nc.variables['time'].calendar)
    #print(tstr)
    time_difference_hours = (pd.to_datetime(tstr.split()[2]) - start_date).total_seconds() / 3600
    #print(tstr, time_difference_hours)
    tlist = nc.variables[nctvar][:] + time_difference_hours
    #print(tlist)
    # Restrict days to those that exist:
    if m == 2 and ly[y-ymin] == 1 and dmax > dpm[m-1]:
        dmax1 = 29
    elif dmax > dpm[m-1]:
        dmax1 = dpm[m-1]
    else:
        dmax1 = dmax

    # For days that DO exist:
    for d in range(dmin,dmax1+1):
        timeD = md.daysBetweenDates(startdate,[y,m,d])*24

        #print(" " + Y + " " + M + " " + str(d))

        for h in hrs:
            # Establish Time
            timeH = timeD + h
            #print(timeH)
            # Read from netcdf array
            Tlistoffset = 0
            #print(tlist, timeH)
            #print(np.where(tlist == timeH),np.where(tlist == timeH)[0],len(np.where(tlist == timeH)[0]))
            if len(np.where(tlist == timeH)[0]) == 0:
                continue
            inArr = nc.variables[ncvar][np.where(tlist == timeH)[0][0],:,:]

            # Transform data
            outArr = regridder(np.c_[inArr,inArr[:,0]])
            outArr[outlat < 0] = np.nan # Limits to Northern Hemisphere

            # Add to list
            mlist.append(outArr)
            hlist.append(timeH)

    # ONLY IN ELSE STATEMENT
    # Write monthly data to netcdf file
    ra = os.path.split(datapath)[-1]
    output_proj = os.path.join(outpath, ra+"_EASE2_N0_"+str(int(xsize/1000))+"km_"+var+"_Hourly"+".nc")
    if mtype in ('era5', 'ifs', 'aifs', 'ngcm', 'fuxi'):
        expected_hours = np.arange(0, 169, 6)
        if len(hlist) != len(expected_hours) or not np.allclose(hlist, expected_hours):
            raise ValueError(f'{mtype.upper()} reprojection expected 29 steps at 0..168h, got {len(hlist)}: {hlist}')
    ncf = Dataset(output_proj, 'w')
    ncf.description = 'Mean sea-level pressure from ERA5. Projection specifications\
    for the EASE2 projection (Lambert Azimuthal Equal Area;\
    lat-origin = 90°N, lon-origin=0°, # cols = ' + str(nx) + ',\
    # rows = ' + str(ny) + ', dx = ' + str(xsize) + ', dy = ' + str(ysize) + ', units = meters'
    ncf.source = 'netCDF4 python module'

    ncf.createDimension('time', len(mlist))
    ncf.createDimension('x', nx)
    ncf.createDimension('y', ny)
    ncft = ncf.createVariable('time', int, ('time',))
    ncfx = ncf.createVariable('x', np.float64, ('x',))
    ncfy = ncf.createVariable('y', np.float64, ('y',))
    ncfArr = ncf.createVariable(ncvar, np.float64, ('time','y','x'))

    try:
        ncft.units = nc.variables[nctvar].units
    except:
        ncft.units = 'hours since 1900-01-01 00:00:00.0'

    ncfx.units = 'm'
    ncfy.units = 'm'
    ncfArr.units = 'Pa'

    # For x and y, note that the upper left point is the edge of the grid cell, but
    ## for this we really want the center of the grid cell, hence dividing by 2.
    ncft[:] = np.array(hlist) - time_difference_hours
    ncfx[:] = np.arange(-xsize*(nx-1)/2, xsize*(nx-1)/2+xsize, xsize)
    ncfy[:] = np.arange(-ysize*(ny-1)/2, ysize*(ny-1)/2+ysize, ysize)
    ncfArr[:] = np.array(mlist)

    ncf.close()
    nc.close()
    print(f'Reproj Done: {output_proj} ({len(hlist)} timesteps)', flush=True)
    pass
        

# get tracker function


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = np.deg2rad(lat1), np.deg2rad(lon1), np.deg2rad(lat2), np.deg2rad(lon2)
    dlat = lat2 - lat1 
    dlon = lon2 - lon1 
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a)) 
    distance = 6371 * c
    return distance

def get_bearing(lat1,lon1,lat2,lon2):
    dLon = (lon2 - lon1)
    dLon = np.deg2rad(dLon)
    lat1 = np.deg2rad(lat1)
    lat2 = np.deg2rad(lat2)
    x = np.cos(lat2) * np.sin(dLon)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dLon)
    brng = np.arctan2(x,y)
    brng = np.rad2deg(brng)

    return brng

def p1top2(lat1,lon1,d,brng):# d in km
    brng = np.deg2rad(brng)
    R = 6371 #Radius of the Earth

    lat1 = np.deg2rad(lat1)
    lon1 = np.deg2rad(lon1)

    lat2 = np.arcsin(np.sin(lat1)*np.cos(d/R) +np.cos(lat1)*np.sin(d/R)*np.cos(brng))

    lon2 = lon1 + np.arctan2(np.sin(brng)*np.sin(d/R)*np.cos(lat1),np.cos(d/R)-np.sin(lat1)*np.sin(lat2))

    lat2 = np.rad2deg(lat2)
    lon2 = np.rad2deg(lon2)

    return lat2,lon2

def align_era5_track_6h(TK_E5, init_timestamp, horizon_hours=168):
    """Align the original 3-hour ERA5 reference track with 6-hour forecast times.

    Genesis can be on the initialization time or between forecast steps.
    The first track point is the first available +0/+6/+12/... step at or
    after genesis, and predshift is its *6-hour timestep index*.
    """
    init_dt = pd.to_datetime(str(init_timestamp), format='%Y%m%d%H')
    forecast_times = pd.date_range(init_dt, periods=horizon_hours // 6 + 1, freq='6h')
    reference_times = pd.to_datetime([str(int(t)) for t in TK_E5[:, 0]], format='%Y%m%d%H')

    # Find the first forecast step on or after genesis (ceil to a 6-h step).
    predshift = int(forecast_times.searchsorted(reference_times[0], side='left'))
    if predshift >= len(forecast_times):
        raise ValueError(f'ERA5 genesis {reference_times[0]} is after the forecast window')

    # Select by actual timestamps, not a fixed [::2] slice. Stop at the
    # first missing 6-hourly reference point so output timestamps remain exact.
    ref_lookup = {pd.Timestamp(dt): k for k, dt in enumerate(reference_times)}
    ref_indices = []
    for forecast_dt in forecast_times[predshift:]:
        if forecast_dt not in ref_lookup:
            break
        ref_indices.append(ref_lookup[forecast_dt])

    if not ref_indices:
        raise ValueError(f'No ERA5 reference point at {forecast_times[predshift]} '
                         f'(genesis={reference_times[0]}, init={init_dt})')

    TK_E5s = TK_E5[ref_indices]
    aligned_times = reference_times[ref_indices]
    if len(aligned_times) > 1 and not (np.diff(aligned_times.values) == np.timedelta64(6, 'h')).all():
        raise ValueError('Reference ERA5 track is not consecutive at 6-hour intervals')

    print(f'ERA5 genesis={reference_times[0]}, init={init_dt}, '
          f'first 6h track point={aligned_times[0]}, '
          f'predshift={predshift}, reference points={len(TK_E5s)}', flush=True)
    return predshift, TK_E5s


def run_tracker(local_mins,SLP, LAT, LON, TK_E5s,s, pred,verbose=False):
    maxspeed = 150*(3*math.log(12,6)+2)/12
    maxdist = 6 * 150 #maxspeed
    besttrack = []
    local_mins_slp = SLP[0][local_mins[0]]
    local_mins_lat = LAT[local_mins[0]]
    local_mins_lon = LON[local_mins[0]]

    distance = haversine(TK_E5s[0][1],TK_E5s[0][2],local_mins_lat,local_mins_lon)

    '''candidates = []
    for sd in np.argsort(distance):
        bestlat,bestlon = local_mins_lat[sd], local_mins_lon[sd]
        bestslp = local_mins_slp[np.argmin(distance)]
        if distance[sd] <= maxdist and elev.sel(latitude=bestlat, longitude=bestlon,method='nearest').values <= maxelev:
            candidates.append([bestlat, bestlon])
            break
        if distance[sd] > maxdist:
            break
    if len(candidates) > 0:
        bestlat, bestlon = candidates[0]
    else:
        break'''
    try:
        bestlat,bestlon = local_mins_lat[np.argmin(distance)], local_mins_lon[np.argmin(distance)]
    except:
        print(distance, local_mins_lat,local_mins)
        quit()
    bestslp = local_mins_slp[np.argmin(distance)]
    if verbose:
        print(0,bestlat,bestlon,bestslp,distance[np.argmin(distance)],flush=True)
    besttrack.append([bestlat,bestlon])
    for i in range(1,len(local_mins)):
        local_mins_slp = SLP[i][local_mins[i]]
        local_mins_lat = LAT[local_mins[i]]
        local_mins_lon = LON[local_mins[i]]
        if pred >= 1: # predict
            if i > 2 or (i > 1 and pred == 2): # predict by speed
                lat1,lon1 = bestlat, bestlon # current point
                lat0,lon0 = besttrack[-2][0],besttrack[-2][1] # last point
                d = haversine(lat1,lon1,lat0,lon0)
                b = get_bearing(lat1,lon1,lat0,lon0)
                #print(lat1,lon1,lat0,lon0, d, b)
                plat, plon = p1top2(lat1,lon1,d*0.75,b+180) # next point
                clat,clon = lat1,lon1 # current point

                '''elif i == 0: # initial point, use second point as prediction
                lat1,lon1 = TK_E5s[1][1],TK_E5s[1][2] # next point
                lat0,lon0 = TK_E5s[0][1],TK_E5s[0][2] # current point
                plat, plon = lat1, lon1 # next point
                #plat,plon = bestlat,bestlon
                clat,clon = lat0,lon0 # current point'''
            else: # no predict initially
                if i > 1:
                    clat,clon = bestlat,bestlon
                else:
                    clat,clon = TK_E5s[0][1],TK_E5s[0][2]
                plat,plon = bestlat,bestlon
        else:
            if i > 1:
                clat,clon = bestlat,bestlon
            else:
                clat,clon = TK_E5s[0][1],TK_E5s[0][2]
            plat,plon = bestlat,bestlon
        distance = haversine(plat,plon,local_mins_lat,local_mins_lon)
        #print(distance)
        #d2 = haversine(TK_E5s[i,1],TK_E5s[i,2],local_mins_lat,local_mins_lon)
        #distance = [distance[i]+d2[i] for i in range(len(distance))]
        candidates = []
        for sd in np.argsort(distance):
            bestlat,bestlon = local_mins_lat[sd], local_mins_lon[sd]
            bestslp = local_mins_slp[np.argmin(distance)]
            propd = haversine(bestlat,bestlon,clat,clon)
            if distance[sd] <= maxdist and propd <= maxdist and elev.sel(latitude=bestlat, longitude=bestlon,method='nearest').values <= maxelev:
                candidates.append([bestlat, bestlon])
                break
            if distance[sd] > maxdist:
                break
        if len(candidates) > 0:
            bestlat, bestlon = candidates[0]
        else:
            break
        #bestlat,bestlon = local_mins_lat[np.argmin(distance)], local_mins_lon[np.argmin(distance)]
        #bestslp = local_mins_slp[np.argmin(distance)]
        #print(distance[np.argmin(distance)])
        #propd = haversine(bestlat,bestlon,clat,clon)
        #if distance[np.argmin(distance)] > maxdist or propd > maxdist:
        #    break
        if verbose:
            print(i,bestlat,bestlon,bestslp,distance[np.argmin(distance)],flush=True)
        besttrack.append([bestlat,bestlon])
    besttrack = np.array(besttrack)

    # read back actual location (non-smoothed)
    local_mins_orig = []
    for slp in SLP:
        smoothed_array = slp
        #footprint = np.ones((s,s), dtype=bool)
        radius = (s - 1) // 2
        footprint = disk(radius).astype(bool)
        local_min = minimum_filter(smoothed_array, footprint=footprint) == smoothed_array
        #minima_locations = np.argwhere(local_min)
        local_mins_orig.append(local_min)
    corrected_track = []
    for i, (lat, lon) in enumerate(besttrack):
        local_mins_lat = LAT[local_mins_orig[i]]
        local_mins_lon = LON[local_mins_orig[i]]
        local_mins_slp = SLP[i][local_mins_orig[i]]
        distance = haversine(lat,lon,local_mins_lat,local_mins_lon)
        bestlat,bestlon = local_mins_lat[np.argmin(distance)], local_mins_lon[np.argmin(distance)]
        bestslp = local_mins_slp[np.argmin(distance)]
        corrected_track.append([bestlat,bestlon,bestslp])
    return np.array(corrected_track)



projds = xr.open_dataset(f'/glade/work/mingshiy/_GPU_work/GenCast/tracking/_projdata/EASE2_N0_{int(xsize//1000)}km_Projection.nc', mode="r")
LAT = projds['lat'].values
LON = projds['lon'].values % 360
projds.close()


idxshift = 300
misc_dir = '/glade/work/mingshiy/_GPU_work/GenCast/data/misc'

tidx = np.load(
    f'{misc_dir}/AC-523-cluster_timestep_start_47r3plus.npy'
)
with open(
    f'{misc_dir}/track_subset_3d_990_523_exc263_shift{idxshift}.pickle',
    'rb',
) as handle:
    trackinfo = pickle.load(handle)

# Initialization timestamps for each of the three groups.
all_idx = [
    [str(tidx[int(t[2]) - idxshift]) for t in group]
    for group in trackinfo[:3]
]
print(*(len(group) for group in all_idx))

# Flatten track entries, preserving original shifted IDs.
trackinfo = trackinfo[0] + trackinfo[1] + trackinfo[2]

idxs = np.array([str(int(t[2])).zfill(3) for t in trackinfo]).astype(np.int64)
idxs_sort = np.sort(idxs)

tasks = [
    (i, n)
    for i in idxs_sort
    for n in range(minmember, maxmember)
]
print(f'Total tasks: {len(tasks)}', flush=True)


#quit()
# load original member
# preprocess


tmpdir = f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tmp6h/reproj-{mtype}-{pi}.nc'
tmpprojdir = f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tmp6h/projected/reproj-{mtype}-{pi}.nc'

os.makedirs('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tmp6h/projected',exist_ok=True)

try:
    if not os.path.isdir(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/{trackerfolder}'):
        os.mkdir(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/{trackerfolder}')

    if not os.path.isdir(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/{trackerfolder}/data'):
        os.mkdir(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/{trackerfolder}/data')
    if not os.path.isdir(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/{trackerfolder}/plot'):
        os.mkdir(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/{trackerfolder}/plot')
except:
    pass

for itask, task in enumerate(tasks):
    tki, n = task

    fileid = f'_membertrack_{mtype}_{tki}_{str(n).zfill(2)}'

    if not force_regen and os.path.isfile(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/{trackerfolder}/data/{fileid}_track.txt'):
        print('Track exists. Continue...',flush=True)
        continue
    else:
        print(f'#####\nDoing member {n} for track {tki}\n#####',flush=True)

    T00 = time.perf_counter()
    if mtype == 'gc':
        b = n // 4
        member = n % 4
        finput = glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/input/AC-263-cluster-tk{tki}*')[0]
        fpred = f'/glade/work/mingshiy/_GPU_work/GenCast/data/output_tpu_msl/pred-AC-263-cluster-tk{tki}-B{str(b).zfill(2)}.nc'
        dsin = xr.open_dataset(fpred, mode="r")['mean_sea_level_pressure']
        dsin = dsin.drop_vars('batch')
        dsin_0 = xr.open_dataset(finput, mode="r")['mean_sea_level_pressure'].sel(batch=0)
        dsin_0 = dsin_0.sel(time=dsin_0.time[1]).compute()
        dsin_0 = dsin_0.drop_vars(['batch','datetime'])
        dsin_0 = dsin_0.expand_dims(time=[dsin_0.time.values])
        ds = dsin.sel(sample=dsin.sample[member]).compute()
        ds = xr.concat([dsin_0,ds],dim='time')
        new_t = pd.date_range(pd.to_datetime('1900-01-01T00'),pd.to_datetime('1900-01-01T00') + pd.Timedelta(days=7),freq='12h')
        ds['time'] = new_t
        ds = ds.rename({'lat':'latitude','lon':'longitude'})
        ds = xr.Dataset({'MSL':ds})
        #ds.to_netcdf(tmpdir)
        #ds.close()


    elif mtype == 'ifs':
        filein = glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ECMWF/AC-523-cluster-tk{tki}_ENS_*_000-168')[0]
        T0 = filein.split('ENS_')[1][:10]
        #n = 1
        if n == 0: # use ctrl dataset
            print('Ctrl',flush=True)
            ds = xr.open_dataset(f'/glade/work/mingshiy/_GPU_work/GenCast/data/ECMWF/CTRL_{T0[:6]}_000-168',engine='cfgrib')['msl']
            ds = ds.sel(time=f'{T0[:4]}-{T0[4:6]}-{T0[6:8]}T{T0[8:10]}')
        else: # ensemble
            print('Ensemble',flush=True)
            ds = xr.open_dataset(filein,engine='cfgrib')['msl']
            ds = ds.sel(number=n)
        #print(ds.values[0])
        ds['longitude'] = ds['longitude'] % 360
        ds = ds.sel(longitude=np.sort(ds.longitude))
        ds = ds.sel(latitude=np.sort(ds.latitude)[::-1])
        ds = ds.sel(latitude=slice(90,0))
        ds = ds.drop_vars(['meanSea','time','number','valid_time'])
        # IFS MSL should already contain 29 consecutive 6-hourly steps, including +0h.
        expected_steps = np.arange(0, 169, 6)
        actual_steps = np.asarray(ds.step.values / np.timedelta64(1, 'h'), dtype=float)
        if len(actual_steps) != len(expected_steps) or not np.allclose(actual_steps, expected_steps):
            raise ValueError(f'IFS forecast steps are not 0..168h every 6h: {actual_steps}')
        new_t = pd.date_range(pd.to_datetime('1900-01-01T00'),pd.to_datetime('1900-01-01T00') + pd.Timedelta(days=7),freq='6h')
        ds['step'] = new_t
        ds = ds.rename({'step':'time'})
        ds = xr.Dataset({'MSL':ds})
        #print(ds)
        #ds.to_netcdf(tmpdir)
        #ds.close()

        
    elif mtype == 'ngcm':
        file = glob.glob(f'/glade/work/mingshiy/_GPU_work/NeuralGCM/nGCM_run/ACcluster/output_6h_523/AC-523-cluster-tk{tki}*_predict-msl*.nc')
        if len(file) == 0:
            print(f'NeuralGCM MSL file missing for track {tki}', flush=True)
            continue
        ds = xr.open_dataset(file[0],mode='r')
        ds = ds.sel(member=n)

        # NeuralGCM MSL is expected at +0,+6,...,+168 h (29 states).
        # Validate the source time axis before replacing it with the standard 1900 epoch.
        expected_leads = np.arange(0, 169, 6)
        if ds.sizes['time'] != 29:
            raise ValueError(f'NeuralGCM track {tki} member {n}: expected 29 6-hourly states, '
                             f'found {ds.sizes["time"]} in {file[0]}')
        raw_times = ds['time'].values
        if np.issubdtype(raw_times.dtype, np.datetime64):
            source_times = pd.DatetimeIndex(raw_times)
            init_dt = pd.to_datetime(str(tidx[int(tki)-idxshift]), format='%Y%m%d%H')
            actual_leads = (source_times - init_dt) / pd.Timedelta(hours=1)
            normalized_times = pd.date_range('1900-01-01', periods=29, freq='6h')
            if not (np.allclose(actual_leads, expected_leads) or
                    source_times.equals(normalized_times)):
                raise ValueError(f'NeuralGCM track {tki} member {n}: input times do not '
                                 f'correspond to +0..+168h from {init_dt}: {source_times}')
        elif np.issubdtype(raw_times.dtype, np.timedelta64):
            actual_leads = raw_times / np.timedelta64(1, 'h')
            if not np.allclose(actual_leads, expected_leads):
                raise ValueError(f'NeuralGCM track {tki} member {n}: invalid lead times: {actual_leads}')
        elif np.issubdtype(raw_times.dtype, np.number):
            if not np.allclose(raw_times, expected_leads):
                raise ValueError(f'NeuralGCM track {tki} member {n}: invalid numeric lead times: {raw_times}')
        else:
            raise ValueError(f'NeuralGCM track {tki} member {n}: unsupported time dtype {raw_times.dtype}')

        ds = ds.rename({'mean_sea_level_pressure':'MSL'})
        # 90 degree as average
        dss = ds.sel(latitude=ds.latitude.max())
        dss['latitude'] = 90.00
        dss['MSL'] = dss['MSL'] * 0 + dss['MSL'].mean(dim='longitude')
        ds = xr.concat([dss,ds],dim='latitude')
        ds = ds.sel(latitude=np.flip(np.sort(ds.latitude)))
        ds = ds.transpose("time", "latitude", "longitude")
        new_t = pd.date_range(pd.to_datetime('1900-01-01T00'),pd.to_datetime('1900-01-01T00') + pd.Timedelta(days=7),freq='6h')
        ds['time'] = new_t
        #ds.to_netcdf(tmpdir)
        #ds.close()
    
    elif mtype == 'fuxi':
        # FuXi-ENS NetCDF: msl(time=1, step=29, member=24, lat=721, lon=1440).
        # One source file contains all ensemble members of one cyclone case.
        files = sorted(glob.glob(
            f'/glade/work/mingshiy/_GPU_work/FUXI/fuxidata/output_523/'
            f'AC-523-cluster-tk{tki}_predict*.nc'
        ))
        if not files:
            print(f'FuXi MSL file missing for track {tki}', flush=True)
            continue
        if len(files) != 1:
            raise ValueError(f'Expected one FuXi file for track {tki}, got {len(files)}: {files}')

        expected_leads = np.arange(0, 169, 6)
        with xr.open_dataset(files[0]) as src:
            if src.sizes.get('time') != 1 or src.sizes.get('step') != 29 or src.sizes.get('member') != 24:
                raise ValueError(f'FuXi track {tki}: unexpected dimensions {dict(src.sizes)}')
            if 'lead_hours' not in src:
                raise ValueError(f'FuXi track {tki}: missing lead_hours coordinate')
            actual_leads = np.asarray(src['lead_hours'].values)
            if not np.array_equal(actual_leads, expected_leads):
                raise ValueError(f'FuXi track {tki}: expected lead_hours 0..168 by 6h; got {actual_leads}')

            # The source initialization, not the artificial 1900 time axis,
            # determines where the ERA5 genesis falls within the forecast.
            source_init = src.attrs.get('initialization_time_utc')
            if source_init is None:
                source_init = src['time'].values[0]
            fuxi_init = pd.Timestamp(source_init)
            if pd.isna(fuxi_init) or fuxi_init.minute != 0 or fuxi_init.second != 0:
                raise ValueError(f'FuXi track {tki}: invalid initialization {source_init}')
            fuxi_init_timestamp = fuxi_init.strftime('%Y%m%d%H')

            # Select just MSL and one positional member (n = 0..23).
            # .load() keeps the extracted data available after closing the file.
            msl = src['msl'].isel(time=0, member=n, drop=True)#.load()

        ds = msl.rename({'step': 'time', 'lat': 'latitude', 'lon': 'longitude'})
        ds = ds.sortby('latitude', ascending=False)
        ds = ds.assign_coords(longitude=ds.longitude % 360).sortby('longitude')
        ds = ds.assign_coords(time=pd.date_range('1900-01-01', periods=29, freq='6h'))
        ds = ds.transpose('time', 'latitude', 'longitude').to_dataset(name='MSL')
        print(f'FuXi track {tki}, member {n}: init={fuxi_init_timestamp}, '
              f'leads=+0..168h, MSL shape={ds.MSL.shape}', flush=True)

    elif mtype == 'aifs':
        file = glob.glob(f'/glade/work/mingshiy/_GPU_work/GenCast/AIFS/lat_lon_data_6h_523/r{tki}_e{str(n).zfill(2)}_msl.nc')
        if len(file) == 0:
            print('File not exist')
            continue
        ds = xr.open_dataset(file[0], mode='r')
        ds = ds.rename({'msl': 'MSL'})
        ds = ds.sel(latitude=np.flip(np.sort(ds.latitude)))
        ds = ds.transpose('time', 'latitude', 'longitude')

        # Do not silently relabel +6..168h as +0..162h, or a different start as +0h.
        # Expected AIFS archive: 29 valid times, initialization through day 7, every 6h.
        aifs_init = pd.to_datetime(str(tidx[int(tki)-idxshift]), format='%Y%m%d%H')
        expected_leads = np.arange(0, 169, 6)
        if ds.sizes['time'] != len(expected_leads):
            raise ValueError(f'AIFS track {tki} member {n}: expected 29 steps (+0..+168h), '
                             f'found {ds.sizes["time"]} in {file[0]}. '
                             'Check whether the +0h initial state was included.')
        raw_times = ds['time'].values
        if np.issubdtype(raw_times.dtype, np.datetime64):
            original_times = pd.DatetimeIndex(raw_times)
            actual_leads = (original_times - aifs_init) / pd.Timedelta(hours=1)
            if not np.allclose(actual_leads, expected_leads):
                # A previously normalized file with an artificial 1900 epoch is also OK.
                normalized_times = pd.date_range('1900-01-01', periods=29, freq='6h')
                if not original_times.equals(normalized_times):
                    raise ValueError(f'AIFS track {tki} member {n}: timestamps do not match '
                                     f'initialization {aifs_init}: {original_times}')
        elif np.issubdtype(raw_times.dtype, np.timedelta64):
            actual_leads = raw_times / np.timedelta64(1, 'h')
            if not np.allclose(actual_leads, expected_leads):
                raise ValueError(f'AIFS track {tki} member {n}: invalid forecast leads: {actual_leads}')
        elif np.issubdtype(raw_times.dtype, np.number):
            if not np.allclose(raw_times, expected_leads):
                raise ValueError(f'AIFS track {tki} member {n}: numeric time coordinate '
                                 f'does not contain 0..168h at 6h intervals: {raw_times}')
        else:
            raise ValueError(f'AIFS time coordinate has unsupported dtype: {raw_times.dtype}')
        new_t = pd.date_range('1900-01-01', periods=29, freq='6h')
        ds = ds.assign_coords(time=new_t)

    elif mtype == 'era5':
        if n != 0:
            print('No ens member')
            continue
        
        init_index = int(tki) - idxshift
        if not 0 <= init_index < len(tidx):
            raise IndexError(f'Track {tki}: invalid timestep-array index {init_index}')

        T0 = str(tidx[init_index])
        init_time = pd.to_datetime(T0, format='%Y%m%d%H')

        # 29 timestamps: initialization through +168 hours.
        trange = pd.date_range(init_time, periods=29, freq='6h')

        m1 = trange[0].strftime('%Y%m')
        m2 = trange[-1].strftime('%Y%m')
        print(trange[0],trange[-1])

        if m1 == m2:
            ds = xr.open_dataset(f'/glade/work/mingshiy/AC_Tracking/2019-2024/alexcrawford0927-cyclonetracking-461c83b/SLPdata/monthly-{m1}-msl.nc',mode='r')['MSL']
            ds = ds.sel(time=trange)#.compute()
        else:
            ms = np.array([int(tr.strftime('%m')) for tr in trange])
            #print(ms)
            tidx1 = trange[:np.argmax(ms==int(m2[4:]))]
            tidx2 = trange[np.argmax(ms==int(m2[4:])):]
            #print(tidx1,tidx2)
            ds1 = xr.open_dataset(f'/glade/work/mingshiy/AC_Tracking/2019-2024/alexcrawford0927-cyclonetracking-461c83b/SLPdata/monthly-{m1}-msl.nc',mode='r')['MSL']
            ds2 = xr.open_dataset(f'/glade/work/mingshiy/AC_Tracking/2019-2024/alexcrawford0927-cyclonetracking-461c83b/SLPdata/monthly-{m2}-msl.nc',mode='r')['MSL']
            print('Part 1')
            ds1 = ds1.sel(time=tidx1)#.compute()
            print('Part 2')
            ds2 = ds2.sel(time=tidx2)#.compute()
            ds = xr.concat([ds1,ds2],dim='time')
        #quit()
        #ds = ds.drop_vars(['utc_date'])
        #ds = ds.sel(time=trange)#.compute()
        #print(ds)

        new_t = pd.date_range(
            pd.to_datetime('1900-01-01T00'),
            pd.to_datetime('1900-01-01T00') + pd.Timedelta(days=7),
            freq='6h'
        )

        ds['time'] = new_t
        #print(ds)
        #quit()
        ds = xr.Dataset({'MSL':ds})
        #ds.to_netcdf(tmpdir)
        #ds.close()


    # regrid to common grid?
    if coarsen:
        newgrid_lat = np.load('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/data/cache/ngcm_lat.npy',mmap_mode='r')
        newgrid_lon = np.load('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/data/cache/ngcm_lon.npy',mmap_mode='r')
        newgrid_lat = newgrid_lat.copy()
        newgrid_lon = newgrid_lon.copy()
        # Your high-res data
        # ds is already present.

        # Define your target coarse lat/lon grid (not necessarily 4x coarser)
        ds = ds.assign_coords({
            'latitude': ds['latitude'],
            'longitude': ds['longitude']
        })
        ds['latitude'].attrs = {'standard_name': 'latitude', 'units': 'degrees_north'}
        ds['longitude'].attrs = {'standard_name': 'longitude', 'units': 'degrees_east'}
        #print(ds)
        #quit()
        lons,lats = ds.longitude.values, ds.latitude.values
        grid_in = {'lon': np.r_[lons,lons[0]], 'lat': lats}
        grid_out = {'lon': newgrid_lon, 'lat': newgrid_lat}

        # Create the regridder only if not already defined
        if 'regridder_coarse' not in globals():
            regridder_coarse = xe.Regridder(grid_in, grid_out, method='bilinear',)


        # Apply it
        #np.c_[inArr,inArr[:,0]]
        ds = xr.concat([ds, ds.sel(longitude=ds.longitude[0])],dim='longitude')
        ds = regridder_coarse(ds)
        #print(ds)
        print('Coarsen Done',flush=True)

    # only first pi generate refds (pi==0), others wait for data
    ds.to_netcdf(tmpdir)
    ds.close()
    del ds
    if regen_refds:
        if pi == 0:
            print(f'Process 0 Regenerate reference dataset',flush=True)
            time.sleep(1.0)
            subprocess.run(f'cp {tmpdir} /glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tmp/ref/{mtype}.nc',shell=True,check=False)
            time.sleep(1.0)
        else: # other process wait for file
            while True:
                if os.path.isfile(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tmp/ref/{mtype}.nc'):
                    print(f'Process {pi} detected reference dataset',flush=True)
                    break
                time.sleep(1.0)
        pass

    T01 = time.perf_counter()

    if regen_refds:
        print('Regenerating regridder',flush=True)

        ref_netcdf = Dataset(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/tmp/ref/{mtype}.nc','r')
        
        # Create latitude and longitude arrays:
        try:
            lons = ref_netcdf.variables['longitude'][:]
            lats = ref_netcdf.variables['latitude'][:]
        except:
            lons = ref_netcdf.variables['lon'][:]
            lats = ref_netcdf.variables['lat'][:]
        #print(lons,lats)
        outprjnc = Dataset(suppath+'/EASE2_N0_'+str(int(xsize/1000))+'km_Projection.nc','r')
        outlat = outprjnc['lat'][:].data
        outlon = outprjnc['lon'][:].data

        # Close reference netcdf:
        ref_netcdf.close()

        # Define Grids as Dictionaries
        grid_in = {'lon': np.r_[lons,lons[0]], 'lat': lats}
        grid_out = {'lon': outlon, 'lat': outlat}

        # Create Regridder
        regridder = xe.Regridder(grid_in, grid_out, 'bilinear')
        print('Recreated regridder',flush=True)
        regen_refds = False

    # reproject
    for f in glob.glob(tmpdir):
        reproj(f)
    T02 = time.perf_counter()
    # track

    print(f'Tracking on {tki} {n}',flush=True)
    #print(idxs, tki)
    #quit()
    itk_info = np.arange(len(idxs))[idxs==tki][0]
    #print(itk_info)
    TK_E5 = trackinfo[itk_info][1]
    print(TK_E5[0][0])

    tki = idxs[itk_info]
    
    print(tki)

    #quit()


    # Match 3-hourly ERA5 reference track to actual 6-hourly forecast times.
    # Genesis at +0, +3/+6, or +9/+12 maps to forecast step 0, 1, or 2.
    tstart = tidx[int(tki)-idxshift]


    if mtype in ('era5', 'ifs', 'aifs', 'ngcm', 'fuxi'):
        # IFS and ERA5 parse initialization time from their source files (T0).
        # FuXi uses its source-file initialization; AIFS and NeuralGCM use tidx.
        init_timestamp = (T0 if mtype in ('era5', 'ifs') else
                          fuxi_init_timestamp if mtype == 'fuxi' else tstart)
        if int(tstart) != int(init_timestamp):
            print(f'WARNING: tidx init {tstart} differs from {mtype.upper()} data init '
                  f'{init_timestamp}; aligning to data init.', flush=True)
        predshift, TK_E5s = align_era5_track_6h(TK_E5, init_timestamp)
    else:
        # Preserve the original 12-hourly logic for other models for now.
        estart = int(TK_E5[0][0])
        predshift = 1 if tstart < estart else 0
        hour_E5 = TK_E5[:, 0] % 100
        E5_shift = np.flatnonzero(hour_E5 % 12 == 0)[0]
        TK_E5s = TK_E5[E5_shift::4]

    projected_file = f'{tmpprojdir}_EASE2_N0_{int(xsize//1000)}km_msl_Hourly.nc'
    print(f'Reading projected SLP: {projected_file}', flush=True)
    ds = xr.open_dataset(projected_file, mode="r")
    if mtype in ('era5', 'ifs', 'aifs', 'ngcm', 'fuxi'):
        expected_times = pd.date_range('1900-01-01', periods=29, freq='6h')
        actual_times = pd.DatetimeIndex(ds['time'].values)
        if not actual_times.equals(expected_times):
            raise ValueError(f'{mtype.upper()} projected SLP time axis is not 0..168h every 6h: {actual_times}')
    SLP = (ds['MSL'].values / 100)[predshift:]
    ds.close()
    if len(SLP) == 0:
        raise ValueError(f'No projected SLP timesteps after predshift={predshift}')

    '''if mtype == 'era5':
        params = np.array([(s,g,pred) for s in (3,5,7,11,15,21,31,41) for g in (0,0.25,0.5,1,2,4,8) for pred in (1,0)])
    else: # use era5 param
        pfile = f'_membertrack_era5_{tki}_{str(n).zfill(2)}'
        with open(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/{trackerfolder}/data/{pfile}_params.txt','r') as fin:
            param = fin.readlines()
        params = np.array([(int(float(s)),float(g),int(float(pred))) for s, g, pred in [param]])'''
    
    if not tuning or mtype != 'era5':
        #params = np.array([(s,g,pred) for s in (15,) for g in (0.25,) for pred in (2,1,0)])
        #params = np.array([(s,g,pred) for s in (5,) for g in (0.25,) for pred in (2,)])
        params = np.array([(s,g,pred) for s in (5,) for g in (0,) for pred in (2,)])
        firstpt=2
    else:
        if xsize // 1000 == 25:
            params = np.array([(s,g,pred) for s in (5,7,11,15,25,41) for g in (0,0.1,0.25,1,4,8) for pred in (2,0)])
        elif xsize // 1000 == 100:
            params = np.array([(s,g,pred) for s in (3,5,7,) for g in (0,) for pred in (2,1,0)])
        firstpt=99
    
    btracks = []
    dists = []
    if nobar:
        loop = lambda x: x  # no progress bar
    else:
        loop = tqdm         # use tqdm progress bar
    #for ii in tqdm(range(len(params))):
    #for ii in range(len(params)):
    for ii in loop(range(len(params))):
        p = params[ii]
        s, g, pred = int(p[0]),p[1], p[2]
        local_mins = []
        for slp in SLP:
            smoothed_array = gaussian_filter(slp, g)
            radius = (s - 1) // 2
            footprint = disk(radius).astype(bool)
            #footprint = np.ones((s,s), dtype=bool)
            local_min = minimum_filter(smoothed_array, footprint=footprint) == smoothed_array
            local_mins.append(local_min)
        besttrack = run_tracker(local_mins,SLP, LAT, LON, TK_E5s, s, pred)
        minlen = min(len(TK_E5s),len(besttrack))
        
        btracks.append(besttrack[:minlen])
        dist = [haversine(besttrack[:minlen,0][i],
                            besttrack[:minlen,1][i],
                            TK_E5s[:minlen,1][i],
                            TK_E5s[:minlen,2][i]) for i in range(minlen)]
        # only consider first N points, so we do not guess...
        
        calcdist = True
        # get max displacements
        max_south = np.nanmin(besttrack[:min(minlen,14)][:,0]) - besttrack[0][0]
        max_north = np.nanmax(besttrack[:min(minlen,14)][:,0]) - besttrack[0][0]
        start = besttrack[0][0]
        #print(start, max_south, max_north)
        # propagation direction constraint
        
        if start < 65 and max_south < -10:
            calcdist = False
        elif start >= 65:
            if max_south < -30:
                calcdist = False
        
        if not calcdist:
            dist = 99999
        else:
            dist = [haversine(besttrack[:minlen,0][i],
                            besttrack[:minlen,1][i],
                            TK_E5s[:minlen,1][i],
                            TK_E5s[:minlen,2][i]) for i in range(min(firstpt,minlen))]
            # scale dist based on track length, shorter track get multiplied
            dist = np.mean(dist)
            #dist = max(dist,250) * min(len(TK_E5s), SLP.shape[0]) / (len(besttrack) + 1e-6)
            lent = min(len(besttrack),len(TK_E5s))#lent = len(besttrack)
            lenb = min(len(TK_E5s), SLP.shape[0])
            # weight based on lent, lenb
            dist = dist * lent + 4000 * (lenb - lent)
        dists.append(dist)
        del local_mins
    dists = np.array(dists)



    T03 = time.perf_counter()

    plat,plon = np.mean(TK_E5[:,1]), stats.circmean(TK_E5[:,2],high=360,low=0)
    #print(plat,plon)

    fig, ax = plt.subplots(figsize=(8,8),
            subplot_kw={'projection': ccrs.LambertAzimuthalEqualArea(central_latitude=90,central_longitude=-0)})
    rotated_pole0 = ccrs.RotatedPole(pole_longitude=plon, pole_latitude=plat)
    ax.set_extent([-180, 181, 65, 90], rotated_pole0)
    ax.coastlines()
    ax.gridlines()

    # ERA5, IFS, AIFS, NGCM, and FuXi use 6-hourly aligned reference and forecast tracks.
    # Show the original 3-hourly ERA5 track faintly for context.
    if mtype in ('era5', 'ifs', 'aifs', 'ngcm', 'fuxi'):
        ax.plot(TK_E5[:,2], TK_E5[:,1], transform=ccrs.Geodetic(),
                color='tab:blue', linestyle='--', linewidth=0.9, alpha=0.25, label='Original ERA5 (3h)')
        ax.plot(TK_E5s[:,2], TK_E5s[:,1], transform=ccrs.Geodetic(),
                color='tab:orange', linestyle='-', marker='o', markersize=3.5,
                linewidth=1.7, alpha=0.9, label='ERA5 reference (6h)', zorder=8)
    else:
        ax.plot(TK_E5[:,2], TK_E5[:,1], transform=ccrs.Geodetic(), marker='*', alpha=0.5)
        ax.plot(TK_E5s[:,2], TK_E5s[:,1], transform=ccrs.Geodetic(), marker='*', alpha=0.75)

    for i, besttrack in enumerate(btracks):
        if i == np.argmin(dists):
            if mtype in ('era5', 'ifs', 'aifs', 'ngcm', 'fuxi'):
                tracked_label = f'Tracked {mtype.upper()} (6h)'
                ax.plot(besttrack[:,1], besttrack[:,0], transform=ccrs.Geodetic(),
                        color='tab:green', linestyle='-', marker='o', markersize=3.5,
                        linewidth=1.7, alpha=0.95, label=tracked_label, zorder=10)
            else:
                ax.plot(besttrack[:,1], besttrack[:,0], transform=ccrs.Geodetic(),
                        marker='X', alpha=0.75, label=params[i], zorder=10)
            plotted_track = besttrack.copy()
            plotted_track = np.append(TK_E5s[:len(plotted_track),0][:,None], plotted_track, axis=1)
            best_param = params[i]
            print(plotted_track.shape, flush=True)
        else:
            if params[i][-1] == 1:
                ax.plot(besttrack[:,1], besttrack[:,0], transform=ccrs.Geodetic(),
                        marker='*', linestyle='dashed', alpha=0.25, color='gray', zorder=-10)
            else:
                ax.plot(besttrack[:,1], besttrack[:,0], transform=ccrs.Geodetic(),
                        marker='*', linestyle='dotted', alpha=0.25, color='gray', zorder=-10)
    ax.legend()

    plt.savefig(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/{trackerfolder}/plot/{fileid}_track.png', bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots()
    if mtype in ('era5', 'ifs', 'aifs', 'ngcm', 'fuxi'):
        # The first plotted 6-hour point may be at +0, +6, or +12 hours.
        ref_hours = (predshift + np.arange(len(TK_E5s))) * 6
        track_hours = (predshift + np.arange(len(plotted_track))) * 6
        ax.plot(ref_hours, TK_E5s[:, -1], color='tab:orange', marker='o', markersize=3,
                linewidth=1.5, label='ERA5 reference (6h)')
        tracked_label = f'Tracked {mtype.upper()} (6h)'
        ax.plot(track_hours, plotted_track[:, -1], color='tab:green', marker='o', markersize=3,
                linewidth=1.5, label=tracked_label)
        ax.set_xlabel('Forecast lead time (h)')
        ax.set_ylabel('MSL pressure (hPa)')
        ax.set_xticks(np.arange(0, 169, 12))
        ax.set_xlim(0, 168)
        ax.legend()
    else:
        ax.plot(TK_E5s[:,-1])
        ax.plot(plotted_track[:,-1])
    plt.savefig(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/{trackerfolder}/plot/{fileid}_slp.png', bbox_inches='tight')
    plt.close()

    with open(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/{trackerfolder}/data/{fileid}_track.txt','w') as fout:
        for d in plotted_track:
            fout.write(f'{int(d[0])} {round(d[1]*4)/4} {round(d[2]*4)/4} {round(d[3],5)}\n')

    if mtype == 'era5' and tuning:
        with open(f'/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/{trackerfolder}/data/{fileid}_params.txt','w') as fout:
            for ii in np.argsort(dists):
                pp, dd = params[ii], dists[ii]
                fout.write(f'{pp}, {round(dd,1)}\n')

    gc.collect()
    T04 = time.perf_counter()
    print(f'Elapsed: PP {round(T01-T00,1)}s, Reproj {round(T02-T01,1)}s, Track {round(T03-T02,1)}s.',flush=True)

    #quit()

