#!/usr/bin/env python3
"""Align original ERA5 and existing model cyclone tracks to 29 forecast lead times.

Every output has 29 rows: +0,+6,...,+168 hours from each track's initialization.
Missing times (including pre-genesis and post-lysis) get NaN for lat/lon/SLP.
The timestamp column always records the actual valid time as YYYYMMDDHH.
Original ERA5 reference comes from track_subset_3d_990.pickle (3-hourly),
not from ERA5 retracking files. Existing model tracks are read as four-column
text files created by the AC tracker; their content is never interpolated.

Example:
 python align_ac_tracks_to_init_6h.py \
   --tracking-root /glade/work/mingshiy/_GPU_work/GenCast/actrack_simple \
   --output-dir /glade/work/mingshiy/_GPU_work/GenCast/actrack_simple/aligned_6h

Override --track-pickle and --init-npy if desired. Run with --help for options.
"""
from __future__ import annotations

import argparse
import csv
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

TRACK_FILE_PATTERN = re.compile(r"_membertrack_(?P<model>[A-Za-z0-9]+)_(?P<id>\d+)_(?P<member>\d+)_track\.txt$")
DEFAULT_DATA = Path('/glade/work/mingshiy/_GPU_work/GenCast/data/misc')
DEFAULT_ROOT = Path('/glade/work/mingshiy/_GPU_work/GenCast/actrack_simple')


def parse_stamp(value):
    """Convert integer-like YYYYMMDDHH into a pandas Timestamp."""
    return pd.to_datetime(str(int(value)).zfill(10), format='%Y%m%d%H', errors='raise')


def forecast_axis(init_stamp):
    return pd.date_range(parse_stamp(init_stamp), periods=29, freq='6h')


def normalize_track(rows, times, *, label):
    """Reindex without interpolating; reference data can be 3-hourly.

    rows: (N, 4) [datetime YYYYMMDDHH, lat, lon, SLP_hPa].
    """
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] < 4:
        raise ValueError(f'{label}: expected >=4 columns, got {rows.shape}')
    if not np.all(np.isfinite(rows[:, 0])):
        raise ValueError(f'{label}: invalid timestamp')
    valid_times = pd.DatetimeIndex([parse_stamp(x) for x in rows[:, 0]])
    if valid_times.has_duplicates:
        repeated = valid_times[valid_times.duplicated()].unique().tolist()
        raise ValueError(f'{label}: duplicate timestamp(s) {repeated}')
    frame = pd.DataFrame(rows[:, 1:4], index=valid_times, columns=['lat', 'lon', 'slp'])
    frame = frame.reindex(times)
    # Timestamp is never NaN so the output is usable by existing track readers.
    return np.column_stack([np.asarray([int(t.strftime('%Y%m%d%H')) for t in times], dtype=np.float64),
                            frame.to_numpy(dtype=np.float64)])


def write_track(destination, rows):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('w') as out:
        for stamp, lat, lon, slp in rows:
            out.write(f'{int(stamp)} {lat:.6f} {lon:.6f} {slp:.6f}\n')


def read_track(filename):
    rows = np.loadtxt(filename, ndmin=2)
    return rows


def get_reference_tracks(pickle_file):
    with pickle_file.open('rb') as f:
        by_type = pickle.load(f)
    # Original tracker used first occurrence of a track ID:
    # itk_info = np.arange(len(idxs))[idxs == tki][0]
    tracks = {}
    duplicates = Counter()
    for group in by_type:
        for entry in group:
            track_id = int(entry[2])
            duplicates[track_id] += 1
            if track_id not in tracks:
                tracks[track_id] = np.asarray(entry[1], dtype=np.float64)
    repeated = {i: n for i, n in duplicates.items() if n > 1}
    if repeated:
        print(f'WARNING: {len(repeated)} duplicate track IDs in pickle; using first occurrence as existing tracker does.')
    return tracks


def find_model_tracks(root, folder_patterns):
    seen = set()
    for folder_pattern in folder_patterns:
        for folder in sorted(root.glob(folder_pattern)):
            if '-523' in str(folder):
                continue
            data_dir = folder / 'data' if (folder / 'data').is_dir() else folder
            if not data_dir.is_dir():
                continue
            for p in sorted(data_dir.glob('_membertrack_*_track.txt')):
                if p not in seen:
                    seen.add(p)
                    yield folder.name, p


def process(args):
    init_dates = np.load(args.init_npy)
    reference = get_reference_tracks(args.track_pickle)
    output_dir = args.output_dir
    summary = []

    # Reference: downsample the ORIGINAL 3-hourly ERA5 track, never reconstructed
    # from the ERA5 retracking output. Reindex onto initialization + 0..168h.
    for track_id, ref_rows in sorted(reference.items()):
        if track_id >= len(init_dates):
            raise ValueError(f'Track ID {track_id} exceeds init-array bounds')
        times = forecast_axis(init_dates[track_id])
        aligned = normalize_track(ref_rows, times, label=f'ERA5 original {track_id:03d}')
        write_track(output_dir / 'era5_original' / f'era5_original_tk{track_id:03d}_6h_init.txt', aligned)
        summary.append(('era5_original', 'original', track_id, 0, int(np.isfinite(aligned[:, 1]).sum()),
                        29 - int(np.isfinite(aligned[:, 1]).sum())))

    # Model tracks: use their saved REAL timestamps rather than assuming the
    # first output row belongs to lead 0. Thus +0/+6/+12 genesis alignment is
    # preserved, and everything preceding genesis stays NaN.
    n_model = 0
    for folder_name, input_file in find_model_tracks(args.tracking_root, args.folders):
        match = TRACK_FILE_PATTERN.match(input_file.name)
        if match is None:
            continue
        model = match.group('model')
        track_id = int(match.group('id'))
        member = int(match.group('member'))
        if track_id not in reference:
            print(f'WARNING: skipping {input_file}: ID not present in reference pickle')
            continue
        times = forecast_axis(init_dates[track_id])
        track = read_track(input_file)
        aligned = normalize_track(track, times, label=str(input_file))
        out_file = output_dir / 'models' / folder_name / input_file.name
        write_track(out_file, aligned)
        populated = int(np.isfinite(aligned[:, 1]).sum())
        summary.append((model, folder_name, track_id, member, populated, 29 - populated))
        n_model += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'alignment_summary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'source_folder', 'track_id', 'member', 'valid_steps', 'nan_steps'])
        writer.writerows(summary)
    print(f'Wrote {len(reference)} ERA5 reference tracks and {n_model} model tracks to {output_dir}')
    if n_model == 0:
        print('WARNING: No model track files found. Check --tracking-root and --folders.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tracking-root', type=Path, default=DEFAULT_ROOT,
                        help='Parent directory containing tracks_6h* tracker output folders')
    parser.add_argument('--folders', action='append', default=None,
                        help='Glob for track output folders (repeatable); default tracks_6h*genesisalign')
    parser.add_argument('--track-pickle', type=Path, default=DEFAULT_DATA / 'track_subset_3d_990.pickle')
    parser.add_argument('--init-npy', type=Path, default=DEFAULT_DATA / 'AC-263-cluster_timestep_start.npy')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_ROOT / 'tracks_6h_dev8-100km_aligned')
    args = parser.parse_args()
    if args.folders is None:
        args.folders = ['tracks_6h*genesisalign']
    process(args)


if __name__ == '__main__':
    main()
