#!/usr/bin/env python3
"""Precompute 500-km wind and 700-hPa temperature-gradient diagnostics for 197 cases.

Order of operations for 500-km diagnostics (as in composite_analysis_6H_wind500_523.ipynb):
    member u925, v925 -> hypot(u, v) -> spatial mean within 500 km
    member t700 (instantaneous or 6–168 h mean) -> horizontal gradient magnitude
    (K / 100 km) -> 500-km mean
    -> ensemble mean (only after the nonlinear member-wise diagnostic)

Source composites are (track, member, lead, y, x) on a 25-km grid, with the
cyclone center at pixel (100, 100). Tracks are concatenated 263 then 523.
The 2D day-1.5 composite uses a pooled member-track wind-speed mean:
    hypot(U,V) for each member and cyclone -> mean across valid member-track pairs
Outputs (4, y, x) for All, Type I, Type II, Type III.
The plot-extract task creates compact center SLP arrays, selected Figure 11
case snapshots, and the Day-1.75 cyclone-level wind cache for the R2 notebook.
Run with --help for options. Outputs are saved separately for each model.
"""
import argparse
import os
from pathlib import Path
import numpy as np
from numba import njit

ROOT = Path('/glade/work/mingshiy/_GPU_work/GenCast')
COMPOSITES = ROOT / 'data/all_composite'
TRACKS = ROOT / 'actrack_simple/analysis/combined_tracks'
OUTPUT = COMPOSITES / 'derived'

# Original notebook filenames, plus a configurable FuXi prefix.
PREFIXES = {'ERA5': 'ERA5', 'IFS': 'IFS', 'NGCM': 'NGCM', 'AIFS': 'AIFS', 'FUXI': 'FUXI'}
TRACK_NAMES = {'ERA5': 'E5', 'IFS': 'IF', 'NGCM': 'NG', 'AIFS': 'AF', 'FUXI': 'FX'}

@njit(nogil=True)
def _wind500_batch(u, v, mask, result):
    """Read only the central 41x41 cells; ignore NaNs in either component."""
    for i in range(u.shape[0]):
        for m in range(u.shape[1]):
            for t in range(u.shape[2]):
                total, nvalid = 0.0, 0
                for iy in range(41):
                    for ix in range(41):
                        if not mask[iy, ix]: continue
                        uu, vv = u[i, m, t, iy + 80, ix + 80], v[i, m, t, iy + 80, ix + 80]
                        if np.isfinite(uu) and np.isfinite(vv):
                            total += np.sqrt(uu*uu + vv*vv)
                            nvalid += 1
                if nvalid: result[i, m, t] = total / nvalid



@njit(nogil=True)
def _tgrad500_batch(temp, mask, result, spacing_km):
    """Centered horizontal T gradient (K/100 km) on the 25-km Cartesian grid.

    The 500-km circular mask has radius 20 grid cells. Neighbors are read
    directly from the original field; invalid center/neighbor values are skipped.
    """
    scale = 100.0 / (2.0 * spacing_km)
    for i in range(temp.shape[0]):
        for m in range(temp.shape[1]):
            for t in range(temp.shape[2]):
                total, nvalid = 0.0, 0
                for iy in range(41):
                    for ix in range(41):
                        if not mask[iy, ix]: continue
                        y, x = iy + 80, ix + 80
                        left, right = temp[i, m, t, y, x-1], temp[i, m, t, y, x+1]
                        up, down = temp[i, m, t, y-1, x], temp[i, m, t, y+1, x]
                        if (np.isfinite(left) and np.isfinite(right)
                                and np.isfinite(up) and np.isfinite(down)):
                            gx = (right - left) * scale
                            gy = (down - up) * scale
                            total += np.sqrt(gx * gx + gy * gy)
                            nvalid += 1
                if nvalid: result[i, m, t] = total / nvalid


def process_tgrad500(model, counts, source, destination, batch_size, overwrite, tgrad_source="instant"):
    """Save member-level and ensemble-mean gradients using instant or time-mean T700."""
    if tgrad_source not in ("instant", "mean6-168h"):
        raise ValueError(f"Unknown T700 source: {tgrad_source}")
    prefix = PREFIXES[model]
    tag = f'6H_197_{prefix}'
    suffix = '_mean6-168h' if tgrad_source == 'mean6-168h' else ''
    out_member = destination / f'{tag}_membertgrad700{suffix}_500km.npy'
    out_mean = destination / f'{tag}_ensmeantgrad700{suffix}_500km.npy'
    if not overwrite and out_member.exists() and out_mean.exists():
        print(f'[{model}] TGRAD SKIP: outputs already exist', flush=True)
        return True

    stems = [('263', '6H_', counts[0]), ('523', '6H-523_', counts[1])]
    paths = [source / f'{stem}{prefix}_t700{suffix}_crad2500_gsize25.npy' for _, stem, _ in stems]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        print(f'[{model}] TGRAD SKIP: missing inputs:\n  ' + '\n  '.join(missing), flush=True)
        return False

    yy, xx = np.mgrid[-20:21, -20:21]
    mask = xx*xx + yy*yy <= 400
    outputs = []
    for (segment, _, expected), path in zip(stems, paths):
        temp = np.load(path, mmap_mode='r')
        if temp.ndim != 5 or temp.shape[0] != expected or min(temp.shape[-2:]) < 201:
            raise ValueError(f'{model} {segment}: expected (track,member,lead,201,201), got {temp.shape}')
        if temp.shape[-2:] != (201, 201):
            raise ValueError(f'{model} {segment}: expected 25-km 201x201 grid, got {temp.shape[-2:]}')
        out = np.full(temp.shape[:3], np.nan, dtype=np.float32)
        print(f'[{model}] TGRAD {segment}: {temp.shape}', flush=True)
        for start in range(0, expected, batch_size):
            stop = min(start + batch_size, expected)
            _tgrad500_batch(temp[start:stop], mask, out[start:stop], 25.0)
            if stop == expected or start // batch_size % 10 == 0:
                print(f'[{model}] TGRAD {segment}: {stop}/{expected}', flush=True)
        outputs.append(out)
        del temp

    if outputs[0].shape[1:] != outputs[1].shape[1:]:
        raise ValueError(f'{model}: 263/523 member or lead dimensions mismatch')
    members = np.concatenate(outputs, axis=0)
    valid = np.isfinite(members)
    count = valid.sum(axis=1)
    ensmean = np.divide(np.nansum(members, axis=1), count,
                        out=np.full(members.shape[::2], np.nan, dtype=np.float32), where=count > 0)
    atomic_save(out_member, members)
    atomic_save(out_mean, ensmean)
    print(f'[{model}] TGRAD SAVED {out_member.name}: {members.shape}; {out_mean.name}: {ensmean.shape}', flush=True)
    return True


def load_combined_tracks(folder):
    labels = np.concatenate([np.load(folder / f'labels_{tag}.npy') for tag in ('263', '523')])
    tracks = {}
    counts = [len(np.load(folder / f'labels_{tag}.npy', mmap_mode='r')) for tag in ('263', '523')]
    for model, short in TRACK_NAMES.items():
        parts = [np.load(folder / f'TK_{short}-{tag}.npy') for tag in ('263', '523')]
        for tag, array, n in zip(('263', '523'), parts, counts):
            if array.shape[0] != n: raise ValueError(f'TK_{short}-{tag}: {array.shape[0]} tracks, labels have {n}')
        tracks[model] = np.concatenate(parts, axis=0)
    print(f'Combined track labels: {counts[0]} + {counts[1]} = {len(labels)}')
    for model, array in tracks.items(): print(f'  TK_{TRACK_NAMES[model]}: {array.shape}')
    return labels, tracks, counts


def atomic_save(path, array):
    tmp = path.with_suffix('.partial.npy')
    try:
        with open(tmp, 'wb') as f: np.save(f, array)
        os.replace(tmp, path)
    finally:
        if tmp.exists(): tmp.unlink()


def process_model(model, counts, tracks, source, destination, batch_size, overwrite):
    prefix = PREFIXES[model]
    stems = [('263', '6H_', counts[0]), ('523', '6H-523_', counts[1])]
    paths = [(source / f'{stem}{prefix}_u925_crad2500_gsize25.npy',
              source / f'{stem}{prefix}_v925_crad2500_gsize25.npy') for _, stem, _ in stems]
    missing = [str(f) for pair in paths for f in pair if not f.exists()]
    if missing:
        print(f'[{model}] SKIP: missing input(s):\n  ' + '\n  '.join(missing), flush=True)
        return False

    tag = f'6H_197_{prefix}'
    out_member = destination / f'{tag}_memberwind_500km.npy'
    out_mean = destination / f'{tag}_ensmeanwind_500km.npy'
    if not overwrite and out_member.exists() and out_mean.exists():
        print(f'[{model}] SKIP: outputs already exist (pass --overwrite to recompute)', flush=True)
        return True

    yy, xx = np.mgrid[-20:21, -20:21]
    mask = (xx*xx + yy*yy <= 20*20)
    results = []
    for (subset, _, expected), (u_path, v_path) in zip(stems, paths):
        u, v = np.load(u_path, mmap_mode='r'), np.load(v_path, mmap_mode='r')
        if u.shape != v.shape: raise ValueError(f'{model} {subset}: u/v mismatch: {u.shape} vs {v.shape}')
        if u.ndim != 5 or min(u.shape[-2:]) < 121:
            raise ValueError(f'{model} {subset}: expected (track,member,lead,y,x), y/x >= 121, got {u.shape}')
        if len(u) != expected: raise ValueError(f'{model} {subset}: {len(u)} composite tracks, expected {expected}')

        out = np.full(u.shape[:3], np.nan, dtype=np.float32)
        print(f'[{model}] {subset}: u/v={u.shape}; processing {len(u)} cyclones', flush=True)
        for start in range(0, len(u), batch_size):
            end = min(start + batch_size, len(u))
            _wind500_batch(u[start:end], v[start:end], mask, out[start:end])
            if (end == len(u)) or (start // batch_size % 10 == 0):
                print(f'[{model}] {subset}: {end}/{len(u)}', flush=True)
        results.append(out)
        del u, v

    if results[0].shape[1:] != results[1].shape[1:]:
        raise ValueError(f'{model}: 263/523 member or lead dimensions differ: {results[0].shape}, {results[1].shape}')
    members = np.concatenate(results, axis=0)
    with np.errstate(invalid='ignore'):
        valid = np.isfinite(members)
        count = valid.sum(axis=1)
        summed = np.nansum(members, axis=1)
        ensmean = np.divide(summed, count, out=np.full_like(summed, np.nan), where=count > 0)
    atomic_save(out_member, members)
    atomic_save(out_mean, ensmean)
    print(f'[{model}] SAVED member={members.shape} -> {out_member.name}; mean={ensmean.shape} -> {out_mean.name}', flush=True)
    return True



def process_2d_composite(model, counts, labels_by_segment, source, destination, day, grid_km, overwrite):
    """Precompute mean wind magnitude over all valid member-track pairs.

    Read one cyclone and lead at a time via memmap to limit memory usage.
    ERA5 has one member; ensemble forecasts use their own member counts.
    """
    prefix = PREFIXES[model]
    day_tag = f'{day:g}'.replace('.', 'p')
    outfile = destination / f'6H_197_{prefix}_meanwind2d_day{day_tag}_gsize{grid_km}.npy'
    if outfile.exists() and not overwrite:
        print(f'[{model}] 2D SKIP: {outfile.name} already exists', flush=True)
        return True
    if grid_km < 25 or grid_km % 25:
        raise ValueError(f'--plot-grid-km must be an integer multiple of 25, got {grid_km}')
    lead_exact = day * 4
    if day < 0 or not np.isclose(lead_exact, round(lead_exact)):
        raise ValueError(f'--composite-day must be a nonnegative multiple of 0.25 days: {day}')
    lead = round(lead_exact)
    stride = grid_km // 25
    stems = [('263', '6H_', counts[0]), ('523', '6H-523_', counts[1])]
    paths = [(source / f'{stem}{prefix}_u925_crad2500_gsize25.npy',
              source / f'{stem}{prefix}_v925_crad2500_gsize25.npy') for _, stem, _ in stems]
    missing = [str(path) for pair in paths for path in pair if not path.exists()]
    if missing:
        print(f'[{model}] 2D SKIP: missing input(s):\n  ' + '\n  '.join(missing), flush=True)
        return False
    group_sum = group_count = None
    for (segment, _, expected), (u_path, v_path), labels in zip(stems, paths, labels_by_segment):
        u, v = np.load(u_path, mmap_mode='r'), np.load(v_path, mmap_mode='r')
        if u.ndim == 6 and u.shape[-1] == 1: u = u[..., 0]
        if v.ndim == 6 and v.shape[-1] == 1: v = v[..., 0]
        if u.shape != v.shape: raise ValueError(f'{model} {segment}: U/V shapes differ: {u.shape} vs {v.shape}')
        if u.ndim != 5 or u.shape[0] != expected:
            raise ValueError(f'{model} {segment}: expected ({expected},member,lead,y,x), got {u.shape}')
        if lead >= u.shape[2]: raise ValueError(f'{model} {segment}: Day {day:g} exceeds {u.shape[2]} forecast leads')
        ny, nx = u.shape[-2:]
        if (ny - 1) % stride or (nx - 1) % stride:
            raise ValueError(f'{model} {segment}: grid {ny}x{nx} incompatible with {grid_km}-km spacing')
        shape = ((ny - 1) // stride + 1, (nx - 1) // stride + 1)
        if group_sum is None:
            group_sum = np.zeros((4, *shape), dtype=np.float64)
            group_count = np.zeros((4, *shape), dtype=np.int32)
        elif group_sum.shape[1:] != shape:
            raise ValueError(f'{model}: 263 and 523 sampled grids differ')
        print(f'[{model}] 2D {segment}: {u.shape} -> {shape}, lead index {lead}', flush=True)
        for k, typ in enumerate(labels):
            if int(typ) not in (0, 1, 2): raise ValueError(f'Invalid cyclone type {typ} at {segment} index {k}')
            uu = np.asarray(u[k, :, lead, ::stride, ::stride], dtype=np.float64)
            vv = np.asarray(v[k, :, lead, ::stride, ::stride], dtype=np.float64)
            speed = np.hypot(uu, vv)  # (member, y, x)
            valid = np.isfinite(speed)
            speed_sum = np.where(valid, speed, 0.0).sum(axis=0)
            speed_count = valid.sum(axis=0)
            for g in (0, int(typ) + 1):
                group_sum[g] += speed_sum
                group_count[g] += speed_count
        print(f'[{model}] 2D {segment}: processed {expected} cyclones', flush=True)
        del u, v
    fields = np.divide(group_sum, group_count,
                       out=np.full_like(group_sum, np.nan), where=group_count > 0)
    atomic_save(outfile, fields.astype(np.float32))
    print(f'[{model}] 2D SAVED: {fields.shape} -> {outfile}', flush=True)
    return True


# Fixed R2 manuscript selections (match CASE_ROWS and the final diagnostic).
R2_CASE_ROWS = ((14, 3.0, 'Type I'), (18, 3.0, 'Type II'), (79, 1.25, 'Type III'))
R2_CACHE_DAY, R2_GRID_KM = 1.75, 25


def _open_plot_source(path, expected):
    a = np.load(path, mmap_mode='r')
    if a.ndim == 6 and a.shape[-1] == 1: a = a[..., 0]
    if a.ndim != 5 or a.shape[0] != expected:
        raise ValueError(f'{path.name}: expected ({expected},member,lead,y,x), got {a.shape}')
    return a


def _plot_to_hpa(arr):
    # Identical to the notebook's to_hpa, including the finite-value unit heuristic.
    arr = np.asarray(arr, dtype=float)
    valid = arr[np.isfinite(arr)]
    if valid.size == 0: return arr
    return arr / 100.0 if np.nanmedian(np.abs(valid)) > 2000 else arr


def process_plot_extract(model, counts, source, destination, overwrite):
    """Extract only the data used by Figures 11/12 and retained 2D diagnostics.

    Preserve source dtypes and pressure units. No interpolation or rounding.
    Center SLP retains every case, member and lead in separate 263/523 files.
    Case snapshots retain raw z925/u925/v925 of the median-central-SLP member.
    The wind cache uses the original notebook's member-wise float32 arithmetic.
    """
    prefix = PREFIXES[model]
    stems = [('263', '6H_', counts[0]), ('523', '6H-523_', counts[1])]
    center_dir = destination / 'center_slp'
    snapshot_dir = destination / 'case_snapshots'
    cache_dir = destination / 'cyclone_wind2d'
    for folder in (center_dir, snapshot_dir, cache_dir): folder.mkdir(parents=True, exist_ok=True)

    # Center SLP for Figure 12, fixed-day/peak diagnostics and member selection.
    centers = {}
    for segment, stem, ncases in stems:
        src = source / f'{stem}{prefix}_SLP-0713_2500-25.npy'
        dst = center_dir / f'{stem}{prefix}_centerSLP-0713_2500-25.npy'
        if overwrite or not dst.exists():
            a = _open_plot_source(src, ncases)
            atomic_save(dst, a[:, :, :, a.shape[-2]//2, a.shape[-1]//2])
            del a
            print(f'[{model}] CENTER SLP SAVED: {dst.name}', flush=True)
        else:
            print(f'[{model}] CENTER SLP SKIP: {dst.name}', flush=True)
        centers[segment] = np.load(dst, mmap_mode='r')
        if centers[segment].ndim != 3 or centers[segment].shape[0] != ncases:
            raise ValueError(f'{dst.name}: unexpected center SLP shape {centers[segment].shape}')
    if centers['263'].shape[1:] != centers['523'].shape[1:]:
        raise ValueError(f'{model}: 263/523 center SLP member or lead dimensions differ')

    # Figure 11: same median selection and first-member tie break as the notebook.
    # The member index is encoded in each filename, so the notebook can select
    # the member itself from center SLP and cannot silently use another member.
    slp = centers['263']
    selections = []
    for case, day, _ in R2_CASE_ROWS:
        idx = round(day * 4)
        if case >= slp.shape[0] or idx >= slp.shape[2]:
            raise ValueError(f'{model}: case {case}, Day {day:g} unavailable')
        pressure = _plot_to_hpa(slp[case, :, idx])
        valid = np.flatnonzero(np.isfinite(pressure))
        if valid.size == 0:
            print(f'[{model}] CASE {case}: no finite central SLP; no snapshot required', flush=True)
            continue
        median_value = np.median(pressure[valid])
        midx = int(valid[np.argmin(abs(pressure[valid] - median_value))])
        selections.append((case, idx, midx))

    fields = ('z925', 'u925', 'v925')
    jobs = [(case, idx, midx, field, snapshot_dir / f'6H_{prefix}_case{case}_step{idx}_member{midx}_{field}_gsize25.npy')
            for case, idx, midx in selections for field in fields]
    if any(overwrite or not dst.exists() for _, _, _, _, dst in jobs):
        arrays = {field: _open_plot_source(source / f'6H_{prefix}_{field}_crad2500_gsize25.npy', counts[0])
                  for field in fields}
        slp_path = source / f'6H_{prefix}_SLP-0713_2500-25.npy'
        raw_slp = _open_plot_source(slp_path, counts[0]) if slp_path.exists() else None
        if any(a.shape[:3] != slp.shape or a.shape != arrays['z925'].shape for a in arrays.values()):
            raise ValueError(f'{model}: inconsistent case-study composite shapes')
        if raw_slp is not None and raw_slp.shape != arrays['z925'].shape:
            raise ValueError(f'{model}: SLP and case-study composite shapes differ')
        for case, idx, midx, field, dst in jobs:
            if overwrite or not dst.exists():
                atomic_save(dst, arrays[field][case, midx, idx])
                print(f'[{model}] SNAPSHOT SAVED: {dst.name}', flush=True)
        del arrays, raw_slp
    else:
        print(f'[{model}] SNAPSHOTS SKIP: all selected fields already exist (or no valid member)', flush=True)

    # Diagnostic cache: exactly the former notebook cache-or-recompute workflow.
    day, grid_km = R2_CACHE_DAY, R2_GRID_KM
    day_tag = f'{day:g}'.replace('.', 'p')
    outfile = cache_dir / f'6H_197_{prefix}_cyclonewind2d_day{day_tag}_gsize{grid_km}.npy'
    if outfile.exists() and not overwrite:
        cached = np.load(outfile, mmap_mode='r')
        if cached.ndim != 3 or cached.shape[0] != sum(counts):
            raise ValueError(f'{outfile.name}: unexpected cache shape {cached.shape}')
        print(f'[{model}] CYCLONE WIND2D SKIP: {outfile.name}', flush=True)
        return True

    lead, stride = round(day * 4), grid_km // 25
    results = []
    for segment, stem, ncases in stems:
        u = _open_plot_source(source / f'{stem}{prefix}_u925_crad2500_gsize25.npy', ncases)
        v = _open_plot_source(source / f'{stem}{prefix}_v925_crad2500_gsize25.npy', ncases)
        if u.shape != v.shape or lead >= u.shape[2]:
            raise ValueError(f'{model} {segment}: inconsistent wind shapes or unavailable lead')
        shape = u[:, 0, lead, ::stride, ::stride].shape[-2:]
        out = np.full((ncases, *shape), np.nan, dtype=np.float32)
        for i in range(ncases):
            uu = np.asarray(u[i, :, lead, ::stride, ::stride], dtype=np.float32)
            vv = np.asarray(v[i, :, lead, ::stride, ::stride], dtype=np.float32)
            speed = np.hypot(uu, vv)
            valid = np.isfinite(speed)
            count = valid.sum(axis=0)
            out[i] = np.divide(np.where(valid, speed, 0).sum(axis=0), count,
                               out=np.full(shape, np.nan, dtype=np.float32), where=count > 0)
        results.append(out)
        print(f'[{model}] CYCLONE WIND2D {segment}: {out.shape}', flush=True)
        del u, v
    combined = np.concatenate(results, axis=0)
    atomic_save(outfile, combined)
    print(f'[{model}] CYCLONE WIND2D SAVED: {combined.shape} -> {outfile}', flush=True)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--composites', type=Path, default=COMPOSITES)
    ap.add_argument('--tracks', type=Path, default=TRACKS)
    ap.add_argument('--output', type=Path, default=OUTPUT)
    ap.add_argument('--models', nargs='+', choices=tuple(PREFIXES), default=list(PREFIXES))
    ap.add_argument('--fuxi-prefix', default='FUXI', help='FuXi source filename prefix (default: FUXI)')
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--task', choices=('all', 'wind500', 'composite2d', 'tgrad500', 'plot-extract'), default='all',
                    help='Choose precomputation (plot-extract: compact center SLP, Figure 11 snapshots, diagnostic wind cache; all includes plot-extract)')
    ap.add_argument('--tgrad-source', choices=('instant', 'mean6-168h', 'both'), default='instant',
                    help='T700 source for tgrad500: instantaneous, 6–168 h temporal mean, or both (default: instant)')
    ap.add_argument('--composite-day', type=float, default=1.5,
                    help='2D composite lead day (default: 1.5)')
    ap.add_argument('--plot-grid-km', type=int, default=25,
                    help='2D output grid spacing (25 or 100, default: 25)')
    args = ap.parse_args()
    if args.batch_size < 1: ap.error('--batch-size must be at least 1')
    PREFIXES['FUXI'] = args.fuxi_prefix
    args.output.mkdir(parents=True, exist_ok=True)

    if args.task == 'plot-extract':
        # This extraction needs only the original case counts/order, not track arrays.
        labels_by_segment = [np.load(args.tracks / f'labels_{seg}.npy') for seg in ('263', '523')]
        labels = np.concatenate(labels_by_segment)
        counts = [len(part) for part in labels_by_segment]
    else:
        labels, tracks, counts = load_combined_tracks(args.tracks)
    label_path = args.output / '6H_197_labels.npy'
    if args.task == 'plot-extract' and label_path.exists() and not args.overwrite:
        if not np.array_equal(np.load(label_path), labels):
            raise ValueError(f'{label_path}: existing labels differ from 263+523 labels; verify case order before overwriting')
    else:
        atomic_save(label_path, labels)
    labels_by_segment = [np.load(args.tracks / f'labels_{seg}.npy') for seg in ('263', '523')]
    if args.task in ('all', 'plot-extract'):
        for case, _, name in R2_CASE_ROWS:
            if case >= counts[0] or int(labels_by_segment[0][case]) != ('Type I', 'Type II', 'Type III').index(name):
                raise ValueError(f'Case {case}: original 263 label does not match {name}')
    extraction_failed = []
    for model in args.models:
        if args.task in ('all', 'wind500'):
            process_model(model, counts, tracks, args.composites, args.output, args.batch_size, args.overwrite)
        if args.task in ('all', 'tgrad500'):
            for tsource in (('instant', 'mean6-168h') if args.tgrad_source == 'both' else (args.tgrad_source,)):
                
                process_tgrad500(model, counts, args.composites, args.output, args.batch_size, args.overwrite, tsource)
        if args.task in ('all', 'composite2d'):
            process_2d_composite(model, counts, labels_by_segment, args.composites, args.output,
                                 args.composite_day, args.plot_grid_km, args.overwrite)
        if args.task in ('all', 'plot-extract'):
            try:
                process_plot_extract(model, counts, args.composites, args.output, args.overwrite)
            except FileNotFoundError as exc:
                print(f'[{model}] PLOT EXTRACT MISSING: {exc}', flush=True)
                extraction_failed.append(model)
    if extraction_failed:
        raise SystemExit(f'Plot extraction incomplete for: {", ".join(extraction_failed)}')

if __name__ == '__main__': main()
