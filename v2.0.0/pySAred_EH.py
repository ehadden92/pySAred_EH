# SPDX-License-Identifier: GPL-3.0-only
# Original pySAred v1.5.3 by Dr. Alexey Klechikov (MIT).
# pySAred_EH extensions by Dr. Elhoucine Hadden, 2025–2026.
# Copyright 2025–2026 Elhoucine Hadden (original EH contributions).
# Modified 2026-12-29 for version 2.0.0, sample geometry and illumination defaults. See NOTICE.md for GPL section 7(b) and 7(c) terms.
# Distributed without warranty. See LICENSE and LICENSE-upstream-MIT.txt.
# GPL section 7(b),(c): preserve the two author credits above for the material
# retained, do not misrepresent its origin, and mark modified versions as such.
#
# Original software (MIT)
# Copyright 2026 Alexey Klechikov
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

from PySide6 import QtCore, QtGui, QtWidgets
import numpy as np
import os, sys, pkgutil, platform
# No external native HDF5 plugins are required for supported self-contained scans.
os.environ['HDF5_PLUGIN_PRELOAD'] = '::'
import h5py
from datetime import datetime
import pyqtgraph as pg
from scipy.interpolate import griddata

# --- Matplotlib Qt backend for interactive plot in Monitors/Time tab ---
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)
import matplotlib.pyplot as _plt

# --- helper: safe x-range for preview lines (handles empty arrays) ---
def _safe_xrange_from(seq, fallback=(0.0, 1.0)):
    try:
        a = np.asarray(seq)
        if a.size:
            lo = np.nanmin(a)
            hi = np.nanmax(a)
            return np.array([lo, hi])
    except Exception:
        pass
    return np.array(list(fallback))





# --- unified helpers: avoid ambiguous truth-value for numpy arrays ---
try:
    first_non_none
except NameError:
    def first_non_none(*args):
        for a in args:
            if a is not None:
                return a
        return None
try:
    _first_not_none
except NameError:
    def _first_not_none(*args):
        return first_non_none(*args)

# --- safe 'is empty' for arrays/lists/None ---
def _is_empty(obj):
    try:
        import numpy as _np
        if obj is None:
            return True
        a = _np.asarray(obj)
        return a.size == 0
    except Exception:
        try:
            return len(obj) == 0
        except Exception:
            return False

# --- helper: safe xrange for preview/2D lines when input may be empty ---
def _safe_xrange_from(seq, fallback=(0.0, 1.0)):
    import numpy as _np
    try:
        a = _np.asarray(seq)
        if a.size:
            lo = _np.nanmin(a)
            hi = _np.nanmax(a)
            return _np.array([lo, hi])
    except Exception:
        pass
    return _np.array(list(fallback))


def _half_open_interval_overlap(left_a, right_a, left_b, right_b):
    """Return the overlap of two half-open integer intervals, or ``None``.

    pySAred slices detector columns as ``array[:, left:right]``.  Therefore,
    touching boundaries (for example [10, 20) and [20, 30)) do not overlap.
    """
    left_a, right_a = int(left_a), int(right_a)
    left_b, right_b = int(left_b), int(right_b)
    overlap_left = max(left_a, left_b)
    overlap_right = min(right_a, right_b)
    if overlap_left < overlap_right:
        return overlap_left, overlap_right
    return None


def _unsupported_edge_trim_recommendation(unsupported_rows, n_rows):
    """Summarize edge trimming needed to remove unsupported scan rows.

    The returned counts are recommendations only.  They describe how many
    leading and trailing scan points contain at least one unsupported cell.
    """
    n_rows = max(0, int(n_rows))
    rows = sorted({
        int(row) for row in (unsupported_rows or [])
        if 0 <= int(row) < n_rows
    })
    row_set = set(rows)

    start_points = 0
    while start_points < n_rows and start_points in row_set:
        start_points += 1

    end_points = 0
    while end_points < (n_rows - start_points) and (n_rows - 1 - end_points) in row_set:
        end_points += 1

    edge_rows = set(range(start_points))
    if end_points:
        edge_rows.update(range(n_rows - end_points, n_rows))
    interior_rows = [row for row in rows if row not in edge_rows]

    return {
        "total_rows": n_rows,
        "unsupported_rows": rows,
        "recommended_remove_start_points": start_points,
        "recommended_remove_end_points": end_points,
        "unsupported_interior_rows": interior_rows,
        "edge_trim_removes_all_unsupported_rows": not interior_rows,
    }


def _compact_index_ranges(indices):
    """Format integer indices as compact inclusive ranges."""
    values = sorted({int(value) for value in (indices or [])})
    if not values:
        return "none"
    ranges = []
    first = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(first) if first == previous else f"{first}-{previous}")
        first = previous = value
    ranges.append(str(first) if first == previous else f"{first}-{previous}")
    return ", ".join(ranges)


def _curvature_correct_slice_float64(source_slice, curvature_rad, detector_x=None, reference_x=None):
    """Correct one detector window by column-wise 1D interpolation in scan index.

    The raw value at scan index ``i`` and detector coordinate ``x`` is treated as
    lying at corrected scan coordinate ``i + d(x)``, where

        d(x) = (x - reference_x) * tan(curvature_rad).

    Therefore the corrected value on the original scan grid ``j`` is obtained by
    sampling the raw column at ``j - d(x)``.  Detector columns are never
    interpolated or shifted in x.  Unsupported source coordinates are represented
    by NaN and a separate Boolean validity mask; they are never replaced by zero
    or by uncorrected measurements.

    Parameters
    ----------
    source_slice : array-like, shape (N, W)
        Y-integrated detector counts for N scan points and W detector columns.
    curvature_rad : float
        Curvature parameter in radians.
    detector_x : array-like, optional
        Absolute detector-column coordinates for the W columns.  If omitted,
        local coordinates 0..W-1 are used.
    reference_x : float, optional
        Common detector-coordinate reference.  If omitted, the true centre of
        the supplied detector columns is used.

    Returns
    -------
    corrected : numpy.ndarray
        Float64 corrected array with the same shape as ``source_slice``.  Cells
        outside interpolation support are NaN.
    valid_mask : numpy.ndarray
        Boolean array of the same shape; True exactly where interpolation is
        supported.
    info : dict
        Diagnostics used by the warning dialog and reduction summary.
    """
    source = np.asarray(source_slice)
    if source.ndim != 2:
        raise ValueError("Curvature correction expects a two-dimensional detector slice.")

    source_float = np.asarray(source, dtype=np.float64)
    n_rows, n_cols = source_float.shape
    curvature = float(curvature_rad)

    if detector_x is None:
        detector_x = np.arange(n_cols, dtype=np.float64)
    else:
        detector_x = np.asarray(detector_x, dtype=np.float64).reshape(-1)
        if detector_x.size != n_cols:
            raise ValueError(
                "detector_x must contain exactly one coordinate per detector column."
            )
    if detector_x.size and not np.all(np.isfinite(detector_x)):
        raise ValueError("Detector-column coordinates must be finite.")

    if reference_x is None:
        if detector_x.size:
            reference_x = 0.5 * (float(detector_x[0]) + float(detector_x[-1]))
        else:
            reference_x = 0.0
    reference_x = float(reference_x)
    if not np.isfinite(reference_x):
        raise ValueError("Curvature reference detector coordinate must be finite.")

    corrected = source_float.copy()
    valid_mask = np.ones(source_float.shape, dtype=bool)
    info = {
        "applied": False,
        "method": "column-wise 1D linear interpolation on float64",
        "geometry": "d(x)=(x-x_c)*tan(kappa); corrected(j,x)=raw(j-d(x),x)",
        "boundary_policy": "exclude unsupported cells from ROI sums; retain and flag partial scan points",
        "interpolation_sign": "sample raw source at j-d(x)",
        "reference_x": reference_x,
        "unsupported_cells": 0,
        "unsupported_rows": [],
        "total_rows": int(n_rows),
        "recommended_remove_start_points": 0,
        "recommended_remove_end_points": 0,
        "unsupported_interior_rows": [],
        "edge_trim_removes_all_unsupported_rows": True,
        "min_displacement_rows": 0.0,
        "max_displacement_rows": 0.0,
        "max_abs_relative_displacement_rows": 0.0,
        "supported_cells_per_row": [int(n_cols)] * int(n_rows),
    }

    if not np.isfinite(curvature):
        raise ValueError("Sample curvature must be finite.")
    if curvature == 0.0 or n_rows == 0 or n_cols == 0:
        return corrected, valid_mask, info

    tan_curvature = float(np.tan(curvature))
    if not np.isfinite(tan_curvature):
        raise ValueError("Sample curvature is too close to an odd multiple of pi/2.")

    displacement = (detector_x - reference_x) * tan_curvature
    if displacement.size:
        info["min_displacement_rows"] = float(np.min(displacement))
        info["max_displacement_rows"] = float(np.max(displacement))
        info["max_abs_relative_displacement_rows"] = float(np.max(np.abs(displacement)))

    scan_index = np.arange(n_rows, dtype=np.float64)
    corrected = np.full(source_float.shape, np.nan, dtype=np.float64)
    valid_mask = np.zeros(source_float.shape, dtype=bool)

    # Each detector column is an independent 1D interpolation problem.  This is
    # the direct centred formulation of the intended shear and requires no
    # global offset, enlarged target grid, recentering, or crop.
    for col, shift in enumerate(displacement):
        source_query = scan_index - float(shift)
        supported = (source_query >= 0.0) & (source_query <= float(n_rows - 1))
        valid_mask[:, col] = supported
        if np.any(supported):
            corrected[supported, col] = np.interp(
                source_query[supported], scan_index, source_float[:, col]
            )

    unsupported = ~valid_mask
    unsupported_rows = np.flatnonzero(np.any(unsupported, axis=1)).astype(int).tolist()
    info["applied"] = True
    info["unsupported_cells"] = int(np.count_nonzero(unsupported))
    info["supported_cells_per_row"] = np.count_nonzero(valid_mask, axis=1).astype(int).tolist()
    info.update(_unsupported_edge_trim_recommendation(unsupported_rows, n_rows))
    return corrected, valid_mask, info


# Numerical core embedded in the standalone application.
from scipy.sparse import csr_matrix as _csr_matrix
from scipy.integrate import quad as _quad
import hashlib as _hashlib
import json as _json
import tempfile as _tempfile

EH_VERSION = '2.0.0'
_CREDIT = ('Original pySAred v1.5.3 by Dr. Alexey Klechikov. '
           'pySAred_EH extensions by Dr. Elhoucine Hadden.')
_RELEASES = 'https://github.com/ehadden92/pySAred_EH/releases'


def _open_scan(path, mode='r'):
    """Only self-contained HDF5 inputs. Check links before reading datasets."""
    if mode != 'r' or not os.path.isfile(path):
        raise ValueError('Select a regular scan file for reading.')
    stream = h5py.File(path, 'r')
    try:
        def check_link(name, link):
            if isinstance(link, h5py.ExternalLink):
                return True

        import math
        total_bytes=0
        def check_object(name, obj):
            nonlocal total_bytes
            if isinstance(obj, h5py.Dataset):
                if obj.is_virtual or obj.external:
                    raise ValueError('Virtual or external HDF5 storage is unsupported.')
                if obj.shape is None:return
                total_bytes+=math.prod(obj.shape)*obj.dtype.itemsize
                if total_bytes>128*1024**3:
                    raise ValueError('Combined logical datasets exceed 128 GiB.')
                if math.prod(obj.shape)*obj.dtype.itemsize > 64 * 1024**3:
                    raise ValueError('Logical dataset exceeds 64 GiB.')

        if stream.visititems_links(check_link):
            raise ValueError('External HDF5 links are unsupported. Use a self-contained scan.')
        stream.visititems(check_object)
        return stream
    except BaseException:
        stream.close()
        raise


def _leaf(name):
    """Reject directory components on both POSIX and Windows."""
    import ntpath
    if (not isinstance(name, str) or name in ('', '.', '..') or
            ntpath.basename(name) != name or ':' in name or
            any(ord(c) < 32 for c in name) or name.endswith((' ', '.'))):
        raise ValueError('Expected a plain filename.')
    stem = name.partition('.')[0].rstrip(' ').upper()
    if (stem in {'CON','PRN','AUX','NUL','CONIN$','CONOUT$'} or
            (stem[:3] in ('COM','LPT') and len(stem)==4 and stem[-1] in '0123456789¹²³') or
            any(char in name for char in '<>"|?*')):
        raise ValueError('Reserved or invalid portable filename.')
    return name


def _local_file(directory, name):
    candidate = os.path.join(directory, _leaf(name))
    if os.path.islink(candidate) or os.path.dirname(os.path.realpath(candidate)) != os.path.realpath(directory):
        raise ValueError('Select a local file in the summary directory.')
    return candidate


def _check_archive(path):
    import zipfile
    import math
    if not os.path.isfile(path) or os.path.getsize(path)>512*1024**2:
        raise ValueError('Select a regular covariance archive up to 512 MiB.')
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        names = {m.filename for m in members}
        if (len(members) > 256 or len(names) != len(members) or
                sum(m.file_size for m in members) > 512 * 1024**2 or
                any(not _leaf(m.filename).endswith('.npy') for m in members)):
            raise ValueError('Invalid or oversized legacy covariance archive.')
        for member in members:
            if member.flag_bits & 1 or member.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED):
                raise ValueError('Unsupported compression in covariance archive.')
            with archive.open(member) as stream:
                fmt=np.lib.format
                version=fmt.read_magic(stream)
                if version not in ((1,0),(2,0)):
                    raise ValueError('Unsupported legacy array format.')
                read=fmt.read_array_header_1_0 if version==(1,0) else fmt.read_array_header_2_0
                shape,order,dtype=read(stream,max_header_size=10000)
                if (dtype.hasobject or dtype.itemsize<1 or len(shape)>8 or
                    any(d<0 or d>512*1024**2 for d in shape) or
                    math.prod(shape)*dtype.itemsize!=member.file_size-stream.tell()):
                    raise ValueError('Invalid legacy array dimensions or data type.')


def _portable_recipe(value, field=None):
    """Remove machine-specific locations without editing live reduction settings."""
    if isinstance(value, dict):
        if "kind" in value and "path" in value:
            # This path identifies a dataset inside the HDF5 file.
            return value.copy()
        return {k: _portable_recipe(v, k) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_portable_recipe(v, field) for v in value]
    if isinstance(value, str) and field in ('source_file', 'path', 'source_path', 'file_path'):
        import ntpath
        return ntpath.basename(value)
    return value

_SQ8LN2 = float(np.sqrt(8.0 * np.log(2.0)))


def _positive_number(value, name, allow_zero=False):
    value = float(value)
    if not np.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f'{name} must be finite and {"nonnegative" if allow_zero else "positive"}.')
    return value


def _aligned_series(values, n, name, default=None, allow_trailing=False):
    if values is None:
        if default is None:
            raise ValueError(f'{name} is missing; select a recorded channel or enter its calibrated value.')
        values = default
    a = np.asarray(values, dtype=float).reshape(-1)
    if a.size == 1:
        a = np.full(n, float(a[0]))
    elif allow_trailing and a.size == n + 1:
        a = a[:n]
    if a.size != n or not np.all(np.isfinite(a)):
        raise ValueError(f'{name} must contain {n} finite values (or one constant); found {a.size}.')
    return a


def _validate_roi(roi, shape, name='ROI'):
    if len(roi) != 4:
        raise ValueError(f'{name} needs y_top, y_bottom, x_left, x_right.')
    if any(float(v) != int(v) for v in roi):
        raise ValueError(f'{name} bounds must be integer pixel indices.')
    yt, yb, xl, xr = map(int, roi)
    h, w = map(int, shape)
    if not (0 <= yt < yb <= h and 0 <= xl < xr <= w):
        raise ValueError(f'{name} must be a nonempty half-open window inside detector {h} x {w}.')
    return yt, yb, xl, xr


def _resampling_operator(n, shift):
    """Linear interpolation at j-shift; no extrapolation or edge substitution."""
    shift = float(shift)
    if not np.isfinite(shift):
        raise ValueError('Curvature displacement must be finite.')
    u = np.arange(n, dtype=float) - shift
    valid = (u >= 0) & (u <= n - 1)
    rows = np.flatnonzero(valid)
    lo = np.floor(u[valid]).astype(int)
    f = u[valid] - lo
    hi = np.minimum(lo + 1, n - 1)
    a = _csr_matrix((np.r_[1-f, f], (np.r_[rows, rows], np.r_[lo, hi])), shape=(n, n))
    a.eliminate_zeros()
    return a, valid


# Angular shear is expressed in signed degrees per detector column.  The
# historical kappa remains an input convention, not a physical angle/pixel.
_ANGULAR_CURVATURE = 'angular-linear-v1'


def _reference_angle_step(theta):
    d=np.diff(np.asarray(theta,float))
    d=d[np.isfinite(d)&(d!=0)]
    if not len(d):return None
    if np.allclose(d,d[0],rtol=1e-6,atol=1e-10):return float(d[0])
    return float(np.copysign(np.median(np.abs(d)),d[0]))


def _curvature_active(settings):
    return bool(settings.get('curvature_shear_deg_per_pixel',0.) if settings.get('curvature_convention')=='angular' else settings['curvature'])


def _validate_curvature_settings(settings):
    alg=settings.get('curvature_algorithm')
    keys=('curvature_convention','curvature_shear_deg_per_pixel','curvature_reference_step_deg','curvature_max_gap_deg')
    if alg is None:
        if any(k in settings for k in keys):raise ValueError('Curvature settings require a recognized algorithm.')
        return
    if alg!=_ANGULAR_CURVATURE or settings.get('curvature_convention') not in ('radians','angular'):raise ValueError('Unknown curvature algorithm or input convention.')
    for key in keys[1:]:
        v=settings.get(key)
        if v is not None and (isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v)):raise ValueError('Invalid curvature setting: '+key)
    if settings.get('curvature_reference_step_deg')==0 or (settings.get('curvature_max_gap_deg') is not None and settings['curvature_max_gap_deg']<=0):raise ValueError('Reference step must be nonzero; gap limit must be positive.')
    if settings['curvature_convention']=='angular':
        if settings.get('curvature_shear_deg_per_pixel') is None or settings['curvature']!=0:raise ValueError('Direct shear requires a finite value and no radian parameter.')
    elif settings.get('curvature_shear_deg_per_pixel') is not None:raise ValueError('Radian mode cannot also specify direct shear.')


def _angular_curvature_spec(settings,theta,breaks=()):
    if settings.get('curvature_algorithm')!=_ANGULAR_CURVATURE:return None
    _validate_curvature_settings(settings)
    t=np.asarray(theta,float)
    step=settings.get('curvature_reference_step_deg')
    if step is None:step=_reference_angle_step(t)
    convention=settings['curvature_convention']
    if convention=='radians':
        if settings['curvature'] and step is None:raise ValueError('No nonzero angle increment; enter a signed reference step or direct angular shear.')
        shear=0. if not settings['curvature'] else float(step*np.tan(settings['curvature']))
    else:shear=float(settings['curvature_shear_deg_per_pixel'])
    if not np.isfinite(shear):raise ValueError('Angular shear is not finite.')
    return dict(algorithm=_ANGULAR_CURVATURE,convention=convention,reference_step_deg=step,
        angular_shear_deg_per_pixel=shear,max_gap_deg=settings.get('curvature_max_gap_deg'),
        acquisition_breaks=sorted(set(int(b) for b in breaks if 0<int(b)<len(t))))


def _angular_segments(theta,breaks=(),max_gap=None):
    """Disjoint acquisition-order monotonic runs. No pooling of repeated rows."""
    t=np.asarray(theta,float)
    boundaries=set(int(b) for b in breaks if 0<int(b)<len(t))
    direction=0
    for i,d in enumerate(np.diff(t),1):
        sign=int(np.sign(d))
        if i in boundaries or not sign or (direction and sign!=direction) or (max_gap is not None and abs(d)>max_gap):
            boundaries.add(i);direction=0
        else:direction=sign
    return np.split(np.arange(len(t)),sorted(boundaries))


def _angular_resampling_operator(theta,shift_deg,breaks=(),max_gap=None,segments=None):
    """Sparse linear operator on measured angles; no extrapolation or crossing a break."""
    t=np.asarray(theta,float);n=len(t)
    if not np.isfinite(shift_deg) or not np.all(np.isfinite(t)):raise ValueError('Nonfinite angular curvature coordinates.')
    if shift_deg==0:return _resampling_operator(n,0.)
    segments=_angular_segments(t,breaks,max_gap) if segments is None else segments
    rr=[];cc=[];ww=[];valid=np.zeros(n,bool)
    for indices in segments:
        if len(indices)<2:continue
        axis=t[indices];direction=1 if axis[-1]>axis[0] else -1
        u=direction*axis
        q=u-direction*shift_deg
        # The exact regular-grid formula is an algebraically equivalent
        # fast path, with the same boundary policy and native row identities.
        step=axis[1]-axis[0]
        if np.allclose(np.diff(axis),step,rtol=0,atol=8*np.finfo(float).eps*max(1.,np.max(np.abs(axis)))):
            a,v=_resampling_operator(len(indices),shift_deg/step)
            coo=a.tocoo();rr.extend(indices[coo.row]);cc.extend(indices[coo.col]);ww.extend(coo.data);valid[indices]=v;continue
        good=(q>=u[0])&(q<=u[-1]);rows=np.flatnonzero(good)
        if not len(rows):continue
        right=np.clip(np.searchsorted(u,q[rows],side='left'),1,len(u)-1);left=right-1
        fraction=(q[rows]-u[left])/(u[right]-u[left])
        rr.extend(indices[rows]);rr.extend(indices[rows]);cc.extend(indices[left]);cc.extend(indices[right]);ww.extend(1-fraction);ww.extend(fraction);valid[indices[rows]]=True
    a=_csr_matrix((ww,(rr,cc)),shape=(n,n));a.eliminate_zeros()
    return a,valid


def _nomad_curvature_breaks(resolver,pol):
    if not getattr(resolver,'is_nomad_nxs',lambda:False)():return []
    frames=_nomad_frame_indices(resolver,pol)
    missing=_nomad_acquisition_info(resolver)['excluded_indices']
    return [i for i in range(1,len(frames)) if np.any((missing>frames[i-1])&(missing<frames[i]))]


def _reduce_count_profiles(projection, signal, background=None, exposure=None,
                           monitor_poisson=False, curvature=0., background_used=None,
                           theta=None, background_projection=None, background_area_scale=None, allow_column_overlap=False, angular_spec=None):
    """Rates and full first-order covariance from ORIGINAL detector counts.

    All rows retain their native index. Invalid full-support rows remain
    identifiable, and partial results are never rescaled to a full peak ROI.
    """
    p = np.asarray(projection, dtype=float)
    if p.ndim != 2 or not p.shape[0] or not p.shape[1]:
        raise ValueError('Expected a nonempty scan-point by detector-column count array.')
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError('Original detector counts must be finite and nonnegative.')
    bp=p if background_projection is None else np.asarray(background_projection,float)
    if bp.shape!=p.shape or np.any(~np.isfinite(bp)) or np.any(bp<0):raise ValueError('Background projection must match the source scan/column grid.')
    n, width = p.shape
    sl, sr = map(int, signal)
    _validate_roi((0, 1, sl, sr), (1, width), 'Signal ROI')
    if background is not None:
        bl, br = map(int, background)
        _validate_roi((0, 1, bl, br), (1, width), 'Background ROI')
        if _half_open_interval_overlap(sl, sr, bl, br) is not None and not allow_column_overlap:
            raise ValueError('Signal and background ROIs must not overlap.')
    used = np.zeros(n, bool) if background_used is None else np.asarray(background_used, bool)
    if used.shape != (n,) or (np.any(used) and background is None):
        raise ValueError('Background-use mask does not match the scan and ROI.')
    exposure = _aligned_series(exposure, n, 'Exposure', default=1.)
    if np.any(exposure <= 0):
        raise ValueError('Each monitor or counting time must be strictly positive.')
    curvature = float(curvature)
    if not np.isfinite(curvature) or abs(curvature) >= np.pi/2 - 1e-8:
        raise ValueError('Curvature must be finite and strictly between -pi/2 and pi/2.')
    if angular_spec is None and curvature and theta is not None and n > 1:
        grid = _aligned_series(theta, n, 'Angle grid')
        steps = np.diff(grid)
        if np.any(steps == 0) or not np.allclose(steps, steps[0], rtol=1e-6, atol=1e-10):
            raise ValueError('Scan-index curvature requires a uniform nonzero angle step. Use zero curvature for this grid.')
    angular=angular_spec is not None
    if angular:
        grid=_aligned_series(theta,n,'Angle grid')
        shear=float(angular_spec['angular_shear_deg_per_pixel'])
        segments=_angular_segments(grid,angular_spec['acquisition_breaks'],angular_spec['max_gap_deg'])
        angular_spec=dict(angular_spec,segments=[g.tolist() for g in segments])
    xc = (sl + sr - 1) / 2.
    rate = np.zeros(n)
    covariance = np.zeros((n, n))
    monitor_jac = np.zeros((n, n))
    signal_support = np.zeros(n, int)
    background_support = np.zeros(n, int)
    count_image = p.copy()
    validity = np.ones(p.shape, bool)
    operators = []
    roles = [('signal', sl, sr, 1.)]
    if background is not None:
        roles.append(('background', bl, br, -((sr-sl)/(br-bl) if background_area_scale is None else _positive_number(background_area_scale,'Background area scale'))))
    for role, left, right, coefficient in roles:
        for x in range(left, right):
            shift = (x - xc) * (shear if angular else np.tan(curvature))
            a, valid = (_angular_resampling_operator(grid,shift,segments=segments) if angular else _resampling_operator(n, shift))
            validity[:, x] = valid
            count_image[:, x] = np.asarray(a @ p[:, x]).reshape(-1)
            count_image[~valid, x] = np.nan
            if role == 'signal':
                signal_support += valid
                weights = np.full(n, coefficient)
            else:
                background_support += valid
                weights = coefficient * used.astype(float)
            op = a.multiply(weights[:, None]).tocsr()
            counts = p[:, x] if role=='signal' else bp[:,x]
            rate += np.asarray(op @ (counts / exposure)).reshape(-1)
            covariance += (op.multiply((counts / exposure**2)[None, :]) @ op.T).toarray()
            monitor_jac += op.multiply((counts / exposure)[None, :]).toarray()
            operators.append((x, float(shift)))
    detector_covariance=covariance.copy() if monitor_poisson else covariance
    if monitor_poisson:
        covariance += (monitor_jac / exposure[None, :]) @ monitor_jac.T
    signal_full = signal_support == sr-sl
    background_full = np.ones(n, bool) if background is None else background_support == br-bl
    full = signal_full & (~used | background_full)
    calculable = (signal_support > 0) & (~used | (background_support > 0))
    rate[~calculable] = np.nan
    return dict(rate=rate, covariance=(covariance+covariance.T)/2,
                full_support=full, calculable=calculable, signal_support=signal_support,
                background_support=background_support, background_used=used,
                count_image=count_image, validity=validity, exposure=exposure,
                angular_curvature=angular_spec, shift_units='degrees' if angular else 'scan indices', monitor_jacobian=monitor_jac, detector_covariance=detector_covariance,
                source_columns=np.array([v[0] for v in operators], int),
                shifts=np.array([v[1] for v in operators]), reference_x=xc,
                background_scale=0. if background is None else (sr-sl)/(br-bl) if background_area_scale is None else float(background_area_scale))


def _normalize_reduction(rate, covariance, divisor, db_rate=None, db_variance=None, db_groups=None):
    y = np.asarray(rate, float).copy()
    c = np.asarray(covariance, float).copy()
    n = len(y)
    divisor = _aligned_series(divisor, n, 'Scale/footprint divisor')
    if np.any(divisor <= 0):
        raise ValueError('Scale and used footprint fractions must be positive.')
    y /= divisor
    c /= np.outer(divisor, divisor)
    if db_rate is not None:
        d = _aligned_series(db_rate, n, 'Direct-beam rate')
        v = _aligned_series(db_variance, n, 'Direct-beam variance')
        if np.any(d <= 0) or np.any(v < 0):
            raise ValueError('Direct beam must be positive, with nonnegative variance.')
        groups = np.asarray(db_groups if db_groups is not None else np.arange(n), dtype=str)
        if groups.shape != (n,):
            raise ValueError('Direct-beam groups do not match data rows.')
        shared = groups[:, None] == groups[None, :]
        db_cov = np.sqrt(np.outer(v, v)) * shared
        c = c / np.outer(d, d) + np.outer(y/d**2, y/d**2) * db_cov
        y /= d
    c = (c+c.T)/2
    return y, c


def _slit_halfwidths_checked(s1, s2, l1, l2):
    s1 = _positive_number(s1, 'S1 opening')
    s2 = _positive_number(s2, 'S2 opening')
    l1 = _positive_number(l1, 'S1 to sample')
    l2 = _positive_number(l2, 'S2 to sample', allow_zero=True)
    if l1 <= l2:
        raise ValueError('Need S1-sample > S2-sample >= 0.')
    return abs(l1*s2-l2*s1)/(2*(l1-l2)), (l1*s2+l2*s1)/(2*(l1-l2))


def _segment_capture(a, x1, x2):
    a = max(0., float(a))
    t = min(a, x2)
    if np.isclose(x1, x2, rtol=1e-13, atol=0.):
        return t/x2
    return float(np.clip(2*(t-max(t-x1, 0.)**2/(2*(x2-x1)))/(x1+x2), 0., 1.))


def _shape_capture(theta_deg, length, shape, s1, s2, l1, l2):
    theta = float(theta_deg)
    if not np.isfinite(theta) or not 0 <= theta <= 90:
        raise ValueError('Footprint angle must lie between 0 and 90 degrees.')
    length = _positive_number(length, 'Longitudinal sample size')
    x1, x2 = _slit_halfwidths_checked(s1, s2, l1, l2)
    a = length*np.sin(np.deg2rad(theta))/2
    if a == 0:
        return 0.
    if shape == 'Disk / Ellipse':
        transitions = [np.arccos(v/a) for v in (x1, x2) if 0 < v < a]
        return float(_quad(lambda phi: _segment_capture(a*np.cos(phi), x1, x2)*np.cos(phi),
                           0, np.pi/2, points=transitions, epsabs=1e-10, epsrel=1e-9, limit=120)[0])
    if shape == 'Square rotated by 45° / Diamond':
        transitions = [1-v/a for v in (x1, x2) if 0 < v < a]
        return float(_quad(lambda u: _segment_capture(a*(1-u), x1, x2), 0, 1,
                           points=transitions, epsabs=1e-10, epsrel=1e-9, limit=120)[0])
    return _segment_capture(a, x1, x2)


_FOOTPRINT_LEGACY = 'v160_full_width'
_FOOTPRINT_FINITE = 'finite_uniform'
_FOOTPRINT_AUTO = 'file_uniform_parallel'
_FOOTPRINT_PATHS = 'file_uniform_two_slit_paths'
_FOOTPRINT_NORMALIZATIONS = ('conditional', 'full_beam')


def _footprint_parameters(settings):
    """Validate the spatial model without inferring an unmeasured beam height.

    The historical calculation is a conditional full-sample-width average.
    Absence of the new settings always selects that exact v160 model.
    """
    mode = settings.get('footprint_coverage', _FOOTPRINT_LEGACY)
    normalization = settings.get('footprint_normalization', 'conditional')
    if mode not in (_FOOTPRINT_LEGACY, _FOOTPRINT_FINITE, _FOOTPRINT_AUTO, _FOOTPRINT_PATHS):
        raise ValueError('Unknown transverse footprint coverage model.')
    if normalization not in _FOOTPRINT_NORMALIZATIONS:
        raise ValueError('Unknown footprint normalization convention.')
    if mode == _FOOTPRINT_LEGACY:
        if normalization != 'conditional':
            raise ValueError('Full-beam normalization requires the finite uniform-beam model and measured dimensions.')
        return dict(coverage=mode, normalization=normalization,
                    beam_transverse_width_mm=None, sample_transverse_size_mm=None,
                    illuminated_sample_fraction=1., transverse_intercepted_fraction=None,
                    profile='Uniform weighting over the complete sample transverse span; beam extent is unspecified.',
                    centring='Longitudinal and transverse beam/sample centres coincide.',
                    calibration_uncertainty_included=False)
    if mode in (_FOOTPRINT_AUTO, _FOOTPRINT_PATHS):
        sample = settings.get('sample_transverse_size_mm')
        if sample is not None:
            if isinstance(sample, (bool, np.bool_)):
                raise ValueError('Transverse sample size must be a positive number.')
            sample = _positive_number(sample, 'Transverse sample size')
        if sample is None and settings.get('footprint', False) and (
                settings.get('shape') != 'Segment / Rectangle / Square' or normalization == 'full_beam'):
            raise ValueError('Enter the physical transverse sample size for this shape/normalization.')
        if settings.get('beam_transverse_width_mm') is not None:
            raise ValueError('File-derived beam mode does not accept a manual beam dimension.')
        if mode == _FOOTPRINT_PATHS:
            return dict(coverage=mode, normalization=normalization,
                    beam_transverse_width_mm=None, sample_transverse_size_mm=sample,
                    illuminated_sample_fraction=None, transverse_intercepted_fraction=None,
                    profile='Trapezoidal spatial profile from equally populated allowed paths between the two recorded vertical apertures.',
                    centring='The transmitted beam is assumed centred on the sample after alignment.',
                    vertical_divergence='Included in spatial propagation from the two-slit path distribution; not a measured monochromator distribution.',
                    calibration_uncertainty_included=False)
        return dict(coverage=mode, normalization=normalization,
                    beam_transverse_width_mm=None, sample_transverse_size_mm=sample,
                    illuminated_sample_fraction=None, transverse_intercepted_fraction=None,
                    profile='Uniform vertical intensity; height derived per acquired observation from recorded vertical apertures.',
                    centring='The transmitted beam is assumed centred on the sample after alignment.',
                    vertical_divergence='Neglected: parallel vertical projection of recorded apertures.',
                    calibration_uncertainty_included=False)
    for key in ('beam_transverse_width_mm', 'sample_transverse_size_mm'):
        if settings.get(key) is None or isinstance(settings.get(key), (bool, np.bool_)):
            raise ValueError('Finite uniform-beam correction requires positive beam and transverse sample sizes.')
    beam = _positive_number(settings.get('beam_transverse_width_mm'), 'Beam transverse size at sample')
    sample = _positive_number(settings.get('sample_transverse_size_mm'), 'Transverse sample size')
    m = beam/sample if beam < sample else 1.
    transmission = sample/beam if beam > sample else 1.
    if not (np.isfinite(m) and m > 0 and np.isfinite(transmission) and transmission > 0):
        raise ValueError('Beam/sample transverse size ratio is outside the numerical range.')
    return dict(coverage=mode, normalization=normalization,
                beam_transverse_width_mm=beam, sample_transverse_size_mm=sample,
                illuminated_sample_fraction=m, transverse_intercepted_fraction=transmission,
                profile='Centred uniform finite beam at the sample plane; full width, not FWHM of a nonuniform profile.',
                centring='Longitudinal and transverse beam/sample centres coincide.',
                calibration_uncertainty_included=False)


def _shape_capture_finite(theta_deg, length, shape, s1, s2, l1, l2,
                          beam_width, sample_width, normalization='conditional'):
    """Uniform finite transverse illumination, with an explicit flux reference.

    t is a unit coordinate over the illuminated half-strip.  Integrating on
    [0,1] avoids division of two vanishing integrals for a very narrow beam.
    The complete-width conditional case delegates to the unchanged v160 core.
    """
    pars = _footprint_parameters(dict(footprint_coverage=_FOOTPRINT_FINITE,
        footprint_normalization=normalization, beam_transverse_width_mm=beam_width,
        sample_transverse_size_mm=sample_width))
    theta = float(theta_deg)
    if not np.isfinite(theta) or not 0 <= theta <= 90:
        raise ValueError('Footprint angle must lie between 0 and 90 degrees.')
    length = _positive_number(length, 'Longitudinal sample size')
    if shape not in ('Segment / Rectangle / Square', 'Disk / Ellipse', 'Square rotated by 45° / Diamond'):
        raise ValueError('Unknown sample shape.')
    m = pars['illuminated_sample_fraction']
    if m == 1. or shape == 'Segment / Rectangle / Square':
        value = _shape_capture(theta, length, shape, s1, s2, l1, l2)
    else:
        x1, x2 = _slit_halfwidths_checked(s1, s2, l1, l2)
        a = length*np.sin(np.deg2rad(theta))/2
        if a == 0:
            value = 0.
        elif shape == 'Disk / Ellipse':
            points = []
            for v in (x1, x2):
                if 0 < v < a:
                    z = v/a
                    t = np.sqrt(max(0., (1-z)*(1+z)))/m
                    if 0 < t < 1:
                        points.append(t)
            value = _quad(lambda t: _segment_capture(a*np.sqrt(max(0., (1-m*t)*(1+m*t))), x1, x2),
                          0., 1., points=points, epsabs=1e-10, epsrel=1e-9, limit=120)[0]
        else:
            points = [(1-v/a)/m for v in (x1, x2) if 0 < v < a and 0 < (1-v/a)/m < 1]
            value = _quad(lambda t: _segment_capture(a*(1-m*t), x1, x2),
                          0., 1., points=points, epsabs=1e-10, epsrel=1e-9, limit=120)[0]
    if normalization == 'full_beam':
        value *= pars['transverse_intercepted_fraction']
    if not np.isfinite(value) or value < -1e-12 or value > 1+1e-12:
        raise ValueError('Nonphysical finite-beam capture fraction.')
    return float(np.clip(value, 0., 1.))


def _capture_from_settings(theta_deg, s1, s2, settings):
    if settings.get('footprint_coverage') in (_FOOTPRINT_AUTO, _FOOTPRINT_PATHS):
        raise ValueError('File-derived footprint needs the acquired-observation beam geometry.')
    if settings.get('footprint_coverage', _FOOTPRINT_LEGACY) == _FOOTPRINT_LEGACY:
        _footprint_parameters(settings)
        return _shape_capture(theta_deg, settings['sample_length'], settings['shape'],
                              s1, s2, settings['l1'], settings['l2'])
    return _shape_capture_finite(theta_deg, settings['sample_length'], settings['shape'],
        s1, s2, settings['l1'], settings['l2'], settings.get('beam_transverse_width_mm'),
        settings.get('sample_transverse_size_mm'), settings.get('footprint_normalization', 'conditional'))


def _footprint_description(settings):
    p = _footprint_parameters(settings)
    coverage = ('Uniform full-sample-width chord average (unchanged v160 model)' if p['coverage'] == _FOOTPRINT_LEGACY
                else 'File-derived two-slit vertical profile; equally populated geometrically allowed paths' if p['coverage'] == _FOOTPRINT_PATHS
                else 'File-derived uniform finite beam; parallel vertical aperture projection' if p['coverage'] == _FOOTPRINT_AUTO
                else 'Uniform finite-transverse-beam chord average at the sample plane')
    basis = ('conditional on incident flux within the transverse sample span' if p['normalization'] == 'conditional'
             else 'fraction of the full incident beam, including transverse losses')
    return coverage + '; ' + basis + '. One selected footprint divisor only.'


def _footprint_summary_lines(settings, beam_geometry=None):
    p = _footprint_parameters(settings)
    lines = ['Footprint correction applied: '+str(bool(settings.get('footprint', False))),
             'Footprint model: '+_footprint_description(settings),
             'Transverse direction on SuperAdam: vertical at the sample plane.',
             'Beam and sample are assumed centred. '+('Allowed vertical paths are equally populated; the sample-plane profile is generally trapezoidal.' if p['coverage']==_FOOTPRINT_PATHS else 'The transverse intensity is assumed uniform.')]
    if p['coverage'] == _FOOTPRINT_FINITE:
        lines += ['Full transverse beam size B_y at sample (mm): '+str(p['beam_transverse_width_mm']),
                  'Transverse sample size D_y (mm): '+str(p['sample_transverse_size_mm']),
                  'Illuminated fraction of the transverse sample span: '+str(p['illuminated_sample_fraction']),
                  'Incident flux fraction within the transverse sample span T_y: '+str(p['transverse_intercepted_fraction'])]
    elif p['coverage'] in (_FOOTPRINT_AUTO, _FOOTPRINT_PATHS):
        lines += ['Beam dimensions are read from the raw-file apertures; no manual beam dimension is used.',
                  ('Vertical divergence is included in the propagated spatial profile under the equal-path-population assumption.' if p['coverage']==_FOOTPRINT_PATHS else 'Vertical intensity is assumed uniform and vertical divergence is neglected.'),
                  'Transverse sample size D_y (mm): '+str(p['sample_transverse_size_mm']),
                  'Sample shape is selected by the user; no shape or correction-mode recommendation is made.']
        if beam_geometry and beam_geometry.get('available'):
            for key, label in [('transverse_width_mm', 'Vertical beam height B_y (mm)'),
                               ('longitudinal_support_width_mm', 'Horizontal beam support width (mm)')]:
                values=np.asarray(beam_geometry[key],float)
                lines += [label+': '+str(float(values.min()))+' to '+str(float(values.max()))]
            if p['coverage']==_FOOTPRINT_PATHS:
                values=np.asarray(beam_geometry['transverse_plateau_width_mm'],float)
                lines += ['Vertical plateau width (mm): '+str(float(values.min()))+' to '+str(float(values.max())),
                          'Transverse interception is the integral of the predicted vertical profile over the sample span, not the sample/beam support-width ratio.',
                          'The spatial profile does not include vertical angle effects on intrinsic reflection or detector acceptance.']
            if beam_geometry.get('sources'):
                lines += ['Vertical aperture sources and per-observation dimensions are recorded in the recipe and metadata.']
            for note in beam_geometry.get('notes',[]):lines.append('Beam assumption: '+note)
        elif beam_geometry:
            lines += ['Vertical beam geometry unavailable: '+beam_geometry.get('reason','unknown')]
    else:
        lines += ['The transverse beam extent and T_y are unspecified in the v160 model; uniform weighting over the complete sample span is assumed.']
    lines += ['The direct-beam checkbox does not select the footprint normalization convention.',
              'Counting covariance excludes beam/sample calibration uncertainty. The spatial footprint does not model finite detector acceptance or conditional angular resolution.']
    return lines


def _finite_footprint_requested(settings):
    return settings.get('footprint_coverage', _FOOTPRINT_LEGACY) in (_FOOTPRINT_FINITE, _FOOTPRINT_AUTO, _FOOTPRINT_PATHS)


def _auto_beam_requested(settings):
    return settings.get('footprint_coverage') in (_FOOTPRINT_AUTO, _FOOTPRINT_PATHS)


def _two_slit_vertical_requested(settings):
    return settings.get('footprint_coverage') == _FOOTPRINT_PATHS


def _shape_capture_vertical_profile(theta_deg,length,shape,s1,s2,l1,l2,
                                    vertical_plateau_halfwidth,vertical_support_halfwidth,
                                    sample_width,normalization='conditional'):
    """Average the chord response with a normalized vertical trapezoid.

    Integration uses a unit coordinate over the intercepted half-span.
    The conditional denominator is at least 1/2, including triangular and
    very narrow sample-span limits. Full flux additionally multiplies by T_y.
    """
    theta=float(theta_deg)
    if not np.isfinite(theta) or not 0<=theta<=90:raise ValueError('Footprint angle must lie between 0 and 90 degrees.')
    length=_positive_number(length,'Longitudinal sample size');sample=_positive_number(sample_width,'Transverse sample size')
    y1=_positive_number(vertical_plateau_halfwidth,'Vertical plateau half-width',True)
    y2=_positive_number(vertical_support_halfwidth,'Vertical support half-width')
    if y1>y2:raise ValueError('Vertical plateau cannot exceed support.')
    if normalization not in _FOOTPRINT_NORMALIZATIONS:raise ValueError('Unknown footprint normalization convention.')
    if shape not in ('Segment / Rectangle / Square','Disk / Ellipse','Square rotated by 45° / Diamond'):raise ValueError('Unknown sample shape.')
    x1,x2=_slit_halfwidths_checked(s1,s2,l1,l2)
    z=min(sample/2,y2);m=2*z/sample;a=length*np.sin(np.deg2rad(theta))/2
    transmission=_segment_capture(sample/2,y1,y2)
    rectangular=np.isclose(y1,y2,rtol=1e-13,atol=0.)
    if rectangular:
        return _shape_capture_finite(theta,length,shape,s1,s2,l1,l2,2*y2,sample,normalization)
    if a==0:return 0.
    if shape=='Segment / Rectangle / Square':value=_segment_capture(a,x1,x2)
    elif z<=y1:
        value=_shape_capture_finite(theta,length,shape,s1,s2,l1,l2,2*z,sample,'conditional')
    else:
        delta=y2-y1
        mean_weight=1.-((z-y1)/delta)*((z-y1)/(2*z))
        def weight(t):return 1. if z*t<=y1 else (y2-z*t)/delta
        if shape=='Disk / Ellipse':
            def halfchord(t):return a*np.sqrt(max(0.,(1-m*t)*(1+m*t)))
            points=[np.sqrt(max(0.,(1-v/a)*(1+v/a)))/m for v in (x1,x2) if 0<v<a]
        else:
            def halfchord(t):return a*(1-m*t)
            points=[(1-v/a)/m for v in (x1,x2) if 0<v<a]
        points=sorted(set(t for t in points+[y1/z] if 0<t<1))
        value=_quad(lambda t:weight(t)*_segment_capture(halfchord(t),x1,x2),0.,1.,points=points,epsabs=1e-10,epsrel=1e-9,limit=160)[0]/mean_weight
    if normalization=='full_beam':value*=transmission
    if not np.isfinite(value) or value< -1e-12 or value>1+1e-12:raise ValueError('Nonphysical two-slit vertical capture fraction.')
    return float(np.clip(value,0.,1.))


def _beam_unit_factor(unit, legacy=False):
    if isinstance(unit,(bytes,np.bytes_)):unit=unit.decode('utf-8','strict')
    unit=str(unit or '').strip().lower()
    factors={'mm':1.,'millimeter':1.,'millimetre':1.,'m':1000.,'cm':10.,'um':.001,'µm':.001,'μm':.001}
    if unit in factors:return factors[unit],None
    if unit=='' or (legacy and unit=='0'):
        return 1.,'Known instrument aperture fields with an absent/legacy placeholder unit are interpreted in mm.'
    raise ValueError('Unsupported vertical-aperture unit: '+repr(unit))


def _recorded_vertical_field(resolver, which, component, pol, n):
    """Recorded actual widths/centres only; no target or ROI-derived value."""
    nomad=bool(resolver.is_nomad_nxs())
    source=None;values=None;unit=None
    if nomad:
        aliases=(f's{which}v',f's{which}vg') if component=='width' else (f's{which}vo',)
        matches=[]
        for c in _nomad_scanned_columns(resolver):
            name=_nomad_norm_label(c['name']);label=_nomad_norm_label(c['label']);prop=_nomad_norm_label(c['property'])
            wanted=('width','gap','height') if component=='width' else ('center','centre','position')
            if name in aliases and (prop in wanted or label in wanted or prop==''):
                matches.append(c)
            elif label in tuple(a+component for a in aliases):matches.append(c)
        if len(matches)>1:raise ValueError('Ambiguous recorded vertical aperture '+str(which)+' '+component+'.')
        if matches:
            c=matches[0];values=_nomad_prepare_variable(resolver,c['values'],pol);unit=c['unit']
            source=dict(kind='per_frame_scanned_vertical_'+component,index=c['index'],name=c['name'],label=c['label'])
        else:
            path=f'SUPERADAM/VirtualSlit/s{which}v_actual_'+('width' if component=='width' else 'center')
            ds=resolver.SCAN.get(path)
            if isinstance(ds,h5py.Dataset):
                values=_nomad_prepare_variable(resolver,np.asarray(ds[()]).reshape(-1),pol)
                unit=ds.attrs.get('units','');source=dict(kind='recorded_actual_vertical_'+component,path=ds.name)
    else:
        mnemonic=f's{which}vg' if component=='width' else f's{which}vo'
        inst=resolver.INST
        ds=inst.get('motors/'+mnemonic+'/value') if inst is not None else None
        if isinstance(ds,h5py.Dataset):
            values=np.asarray(ds[()]);unit=ds.attrs.get('units','');source=dict(kind='legacy_actual_vertical_'+component,path=ds.name)
        elif mnemonic in resolver._motors_by_mnemonics():
            values=resolver._motors_by_mnemonics()[mnemonic];unit='';source=dict(kind='legacy_motor_table',mnemonic=mnemonic)
    if source is None:return None,None,None
    factor,note=_beam_unit_factor(unit,legacy=not nomad)
    values=_aligned_series(np.asarray(values,float)*factor,n,'Recorded vertical '+component)
    if component=='width' and np.any(values<=0):raise ValueError('Recorded vertical aperture widths must be positive in every acquired observation.')
    source.update(source_unit=unit.decode() if isinstance(unit,(bytes,np.bytes_)) else str(unit or ''),unit='mm')
    return values,source,note


def _beam_geometry_two_slit(resolver,pol,n,settings,s1,s2):
    """Independent uniform coordinates at both slits, propagated to sample."""
    l1,l2=settings['l1'],settings['l2'];separation=l1-l2
    outer=np.array([2*_slit_halfwidths_checked(a,b,l1,l2)[1] for a,b in zip(s1,s2)])
    inner=np.array([2*_slit_halfwidths_checked(a,b,l1,l2)[0] for a,b in zip(s1,s2)])
    try:
        mini=resolver.instrument_name()=='MiniADAM';first,last=(3,4) if mini else (1,2)
        down,ds,dn=_recorded_vertical_field(resolver,last,'width',pol,n)
        up,us,un=_recorded_vertical_field(resolver,first,'width',pol,n)
        if down is None or up is None:
            raise ValueError('Two-slit vertical propagation requires both recorded vertical openings (S'+str(first)+' and S'+str(last)+'). The parallel-aperture approximation remains available when explicitly selected.')
        limits=np.array([_slit_halfwidths_checked(a,b,l1,l2) for a,b in zip(up,down)])
        sigma_slope=np.hypot(up,down)/(np.sqrt(12.)*separation)
        if np.any(~np.isfinite(sigma_slope)):raise ValueError('Vertical divergence exceeds the finite numerical range.')
        c1,cs1,cn1=_recorded_vertical_field(resolver,first,'center',pol,n)
        c2,cs2,cn2=_recorded_vertical_field(resolver,last,'center',pol,n)
        sources=[us,ds];notes=[x for x in (un,dn,cn1,cn2) if x]
        centre=None;mean_slope=None
        if c1 is not None and c2 is not None:
            sources += [cs1,cs2];centre=((l1*c2-l2*c1)/separation).tolist();mean_slope=((c2-c1)/separation).tolist()
            if not np.all(np.isfinite(centre)) or not np.all(np.isfinite(mean_slope)):raise ValueError('Invalid projected vertical centre.')
            notes.append('Recorded vertical centres are treated as positions in a common instrument reference. The predicted profile is centred on the aligned sample; no beam/sample offset is inferred.')
        else:notes.append('Recorded aperture centres are incomplete. Beam/sample centring is assumed from alignment; no absolute vertical beam position is inferred.')
        return dict(available=True,model='recorded_apertures_uniform_paths_v1',instrument=resolver.instrument_name(),
                    transverse_width_mm=(2*limits[:,1]).tolist(),transverse_plateau_width_mm=(2*limits[:,0]).tolist(),
                    longitudinal_support_width_mm=outer.tolist(),longitudinal_plateau_width_mm=inner.tolist(),
                    vertical_slope_sigma=sigma_slope.tolist(),projected_vertical_centre_mm=centre,vertical_mean_slope=mean_slope,
                    sources=sources,notes=list(dict.fromkeys(notes)),
                    vertical_divergence='Included through the spatial distribution of equally populated allowed paths. Slope RMS is an untruncated two-slit estimate, approximately angular RMS in radians at small slopes.',
                    vertical_profile='Centred trapezoid from independent uniform positions in both apertures',
                    sample_centring='Transmitted beam assumed centred on sample after alignment')
    except (ValueError,TypeError,KeyError) as ex:
        if settings.get('footprint') and (settings.get('shape')!='Segment / Rectangle / Square' or settings.get('footprint_normalization')=='full_beam'):
            raise ValueError('Cannot apply the two-slit vertical shape correction: '+str(ex)) from ex
        return dict(available=False,model='recorded_apertures_uniform_paths_v1',reason=str(ex),
                    longitudinal_support_width_mm=outer.tolist(),longitudinal_plateau_width_mm=inner.tolist(),
                    notes=['No missing vertical opening or divergence has been invented. A conditional rectangle response does not depend on the vertical profile.'])


def _beam_geometry_from_resolver(resolver,pol,n,settings,s1,s2):
    """Finite uniform, vertically parallel instrument approximation."""
    if not _auto_beam_requested(settings):return None
    if _two_slit_vertical_requested(settings):return _beam_geometry_two_slit(resolver,pol,n,settings,s1,s2)
    outer=np.array([2*_slit_halfwidths_checked(a,b,settings['l1'],settings['l2'])[1] for a,b in zip(s1,s2)])
    inner=np.array([2*_slit_halfwidths_checked(a,b,settings['l1'],settings['l2'])[0] for a,b in zip(s1,s2)])
    try:
        mini=resolver.instrument_name()=='MiniADAM';first,last=(3,4) if mini else (1,2)
        downstream,dsrc,dnote=_recorded_vertical_field(resolver,last,'width',pol,n)
        if downstream is None:raise ValueError('No recorded downstream vertical opening (S'+str(last)+') was found.')
        upstream,usrc,unote=_recorded_vertical_field(resolver,first,'width',pol,n)
        sources=[dsrc];notes=[x for x in (dnote,unote) if x];height=downstream.copy()
        if upstream is not None:
            sources.append(usrc)
            c1,cs1,cn1=_recorded_vertical_field(resolver,first,'center',pol,n)
            c2,cs2,cn2=_recorded_vertical_field(resolver,last,'center',pol,n)
            if c1 is None or c2 is None:
                height=np.minimum(upstream,downstream)
                notes.append('Aperture centres are assumed aligned because both calibrated centre records are not available.')
            else:
                sources += [cs1,cs2];notes += [x for x in (cn1,cn2) if x]
                height=np.minimum(c1+upstream/2,c2+downstream/2)-np.maximum(c1-upstream/2,c2-downstream/2)
                notes.append('Recorded vertical centres are treated as positions in a common instrument reference.')
        else:
            notes.append('Upstream vertical opening is not recorded; the downstream aperture is assumed uniformly filled and not clipped upstream.')
        if np.any(~np.isfinite(height)) or np.any(height<=0):raise ValueError('Recorded vertical aperture projections do not have a positive overlap.')
        return dict(available=True,model='recorded_apertures_parallel_vertical_v1',instrument=resolver.instrument_name(),
                    transverse_width_mm=height.tolist(),longitudinal_support_width_mm=outer.tolist(),
                    longitudinal_plateau_width_mm=inner.tolist(),sources=sources,notes=list(dict.fromkeys(notes)),
                    vertical_divergence='Neglected',vertical_profile='Uniform',sample_centring='Transmitted beam assumed centred on sample after alignment')
    except (ValueError,TypeError,KeyError) as ex:
        if settings.get('footprint') and (settings.get('shape')!='Segment / Rectangle / Square' or settings.get('footprint_normalization')=='full_beam'):
            raise ValueError('Cannot apply the file-derived shape correction: '+str(ex)) from ex
        return dict(available=False,model='recorded_apertures_parallel_vertical_v1',reason=str(ex),
                    longitudinal_support_width_mm=outer.tolist(),longitudinal_plateau_width_mm=inner.tolist(),
                    notes=['No vertical beam size has been invented. A conditional rectangle response does not depend on vertical size.'])


def _beam_geometry_for_aggregate(dataset,pol,settings):
    if not _auto_beam_requested(settings):return None
    records=[]
    for source in dataset.sources:
        with _open_scan(source['path'],'r') as f:
            resolver=H5Resolver(f[source['entry']]);channel=source['channels'][pol]
            # Honor the exact validated mapping, including older NeXus files.
            key=os.path.abspath(source['path']);previous=_copy.deepcopy(_NOMAD_UNPACK_CONFIG_BY_FILE.get(key));present=key in _NOMAD_UNPACK_CONFIG_BY_FILE
            try:
                if source['unpack_config'] is not None:_NOMAD_UNPACK_CONFIG_BY_FILE[key]=source['unpack_config']
                record=_beam_geometry_from_resolver(resolver,pol,len(channel['theta']),settings,channel['s1'],channel['s2'])
            finally:
                if present:_NOMAD_UNPACK_CONFIG_BY_FILE[key]=previous
                else:_NOMAD_UNPACK_CONFIG_BY_FILE.pop(key,None)
            records.append(dict(source_sha256=source['sha256'],geometry=record))
    observations=dataset.channels[pol]['observations']
    available=all(r['geometry']['available'] for r in records)
    result=dict(available=available,model='recorded_apertures_uniform_paths_v1' if _two_slit_vertical_requested(settings) else 'recorded_apertures_parallel_vertical_v1',sources=records,
                notes=list(dict.fromkeys(note for r in records for note in r['geometry'].get('notes',[]))))
    for field in ('longitudinal_support_width_mm','longitudinal_plateau_width_mm'):
        result[field]=[records[v[3]]['geometry'][field][v[4]] for v in observations]
    if available:result['transverse_width_mm']=[records[v[3]]['geometry']['transverse_width_mm'][v[4]] for v in observations]
    else:result['reason']='; '.join(dict.fromkeys(r['geometry'].get('reason','') for r in records if not r['geometry']['available']))
    if available and _two_slit_vertical_requested(settings):
        for field in ('transverse_plateau_width_mm','vertical_slope_sigma'):
            result[field]=[records[v[3]]['geometry'][field][v[4]] for v in observations]
    if settings.get('curvature') and dataset.curvature_mode!='individual' and available:
        groups=_aggregate_groups(dataset.channels[pol]['theta'],_AGGREGATE_GRID_TOL)
        heights=np.asarray(result['transverse_width_mm'])
        if any(np.ptp(heights[g])>1e-8 for g in groups):
            raise ValueError('Raw pooling with curvature requires matching vertical beam heights at coincident native targets. Use individual curvature correction or compatible sources.')
        if _two_slit_vertical_requested(settings):
            plateau=np.asarray(result['transverse_plateau_width_mm'])
            if any(np.ptp(plateau[g])>1e-8 for g in groups):
                raise ValueError('Raw pooling with curvature requires matching vertical profile shapes at coincident native targets. Use individual curvature correction or compatible sources.')
    return result


def _footprint_predictions(theta,s1,s2,settings,beam_geometry=None):
    if settings['sample_length'] is None:return np.ones(len(theta))
    if not _auto_beam_requested(settings):
        return np.array([_capture_from_settings(max(0.,th),a,b,settings) for th,a,b in zip(theta,s1,s2)])
    _footprint_parameters(settings)
    sample=settings.get('sample_transverse_size_mm');normalization=settings.get('footprint_normalization','conditional')
    if settings['shape']=='Segment / Rectangle / Square' and normalization=='conditional':
        return np.array([_shape_capture(max(0.,th),settings['sample_length'],settings['shape'],a,b,settings['l1'],settings['l2']) for th,a,b in zip(theta,s1,s2)])
    if sample is None or not beam_geometry or not beam_geometry.get('available'):
        if settings.get('footprint'):raise ValueError('The selected shape correction requires recorded vertical apertures and the transverse sample size.')
        return np.full(len(theta),np.nan)
    heights=np.asarray(beam_geometry['transverse_width_mm'],float)
    if heights.shape!=(len(theta),):raise ValueError('Beam dimensions do not align with the acquired observations.')
    if _two_slit_vertical_requested(settings):
        plateau=np.asarray(beam_geometry['transverse_plateau_width_mm'],float)
        if plateau.shape!=(len(theta),):raise ValueError('Vertical profiles do not align with acquired observations.')
        return np.array([_shape_capture_vertical_profile(max(0.,th),settings['sample_length'],settings['shape'],a,b,settings['l1'],settings['l2'],p/2,h/2,sample,normalization)
                         for th,a,b,p,h in zip(theta,s1,s2,plateau,heights)])
    return np.array([_shape_capture_finite(max(0.,th),settings['sample_length'],settings['shape'],a,b,settings['l1'],settings['l2'],height,sample,normalization)
                     for th,a,b,height in zip(theta,s1,s2,heights)])


def _beam_geometry_digest(geometry):
    return _hashlib.sha256(_json.dumps(geometry,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _resolution_sigma_q(theta_deg, wavelength, relative_wavelength_fwhm, s1, s2, l1, l2,
                        rounded_sared=False):
    """Gaussian-equivalent RMS of uniform two-slit phase space plus wavelength.

    This is the UNTRUNCATED incident distribution. Sample/detector acceptance
    and the subsequent interpolation operator must be included in a forward
    model when important. The number 0.68 is the rounded value of FWHM/sqrt(12).
    """
    _slit_halfwidths_checked(s1, s2, l1, l2)
    wavelength = _positive_number(wavelength, 'Wavelength')
    relative_wavelength_fwhm = _positive_number(relative_wavelength_fwhm, 'Relative wavelength FWHM', True)
    theta = np.deg2rad(float(theta_deg))
    if not np.isfinite(theta) or abs(theta) >= np.pi/2:
        raise ValueError('Resolution needs a finite incidence angle strictly within +/-90 degrees.')
    coefficient = .68/_SQ8LN2 if rounded_sared else 1/np.sqrt(12.)
    sigma_angle = coefficient*np.sqrt(s1*s1+s2*s2)/(l1-l2)
    sigma_lambda_rel = relative_wavelength_fwhm/_SQ8LN2
    return float(4*np.pi/wavelength*np.sqrt(np.cos(theta)**2*sigma_angle**2 +
                                          np.sin(theta)**2*sigma_lambda_rel**2))


def _coordinate_resolution(sigma_q, theta_deg, wavelength, coordinate, convention='sigma'):
    sigma_q = np.asarray(sigma_q, float)
    if coordinate == 'Qz':
        width = sigma_q.copy()
    else:
        jac = 4*np.pi/wavelength*np.cos(np.deg2rad(theta_deg))
        if np.any(jac <= 0):
            raise ValueError('Angle resolution conversion has a singular Jacobian.')
        width = sigma_q/jac
        if coordinate == 'Degrees':
            width = np.rad2deg(width)
    return width * (_SQ8LN2 if convention == 'FWHM' else 1.)


def _select_reduction_rows(n, left=0, right=0, skip_first=False, full_support=None,
                           calculable=None, include_partial=False, values=None,
                           keep_negative=True, remove_zero=False, physical=None):
    if any(int(v) != v or int(v) < 0 for v in (left, right)):
        raise ValueError('Skip fields must be nonnegative integer COUNTS.')
    if left+right > n:
        raise ValueError('The requested skip counts exceed the scan length.')
    keep = (np.arange(n) >= left) & (np.arange(n) < n-right)
    if n and skip_first:
        keep[0] = False
    if calculable is not None:
        keep &= np.asarray(calculable, bool)
    if full_support is not None and not include_partial:
        keep &= np.asarray(full_support, bool)
    if physical is not None:
        keep &= np.asarray(physical, bool)
    if values is not None:
        v = np.asarray(values, float)
        keep &= np.isfinite(v)
        if not keep_negative:
            keep &= v >= 0
        if remove_zero:
            keep &= v != 0
    return keep


def _atomic_json(path, value):
    parent = os.path.dirname(os.path.abspath(path))
    fd, tmp = _tempfile.mkstemp(prefix='.pysared_', suffix='.json', dir=parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            _json.dump(value, f, indent=2, allow_nan=False)
        os.replace(tmp, path)
    except Exception:
        try: os.unlink(tmp)
        except OSError: pass
        raise


def _file_sha256(path):
    h = _hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


# --- BEGIN: HDF5 schema resolver (SuperADAM + MiniADAM) ---
# Display geometry only. The quantitative reduction arrays are never modified.
from scipy.spatial import cKDTree as _cKDTree
from matplotlib.colors import Normalize as _Normalize, LogNorm as _LogNorm
from matplotlib.path import Path as _MplPath
from matplotlib.lines import Line2D as _Line2D
import matplotlib.patheffects as _path_effects


def _display_edges(values):
    a=np.asarray(values,float).reshape(-1)
    if len(a)<2 or not np.all(np.isfinite(a)):
        raise ValueError('At least two finite distinct scan angles are needed for an angular mesh.')
    d=np.diff(a)
    if not (np.all(d>0) or np.all(d<0)):
        raise ValueError('An angular mesh requires monotonically ordered, distinct scan angles. Use the existing view for repeated or reversed scans.')
    return np.r_[a[0]-d[0]/2,(a[:-1]+a[1:])/2,a[-1]+d[-1]/2]


def _mesh_row_edges(theta,tth,max_width=None):
    theta=np.asarray(theta,float);tth=np.asarray(tth,float)
    a=_display_edges(theta)
    b=np.r_[tth[0]-(tth[1]-tth[0])/2,(tth[:-1]+tth[1:])/2,tth[-1]+(tth[-1]-tth[-2])/2]
    if max_width is None:
        return a,b,np.arange(len(theta))
    cap=_positive_number(max_width,'Maximum angular display-bin width')/2
    low=theta+np.clip(a[:-1]-theta,-cap,cap)
    high=theta+np.clip(a[1:]-theta,-cap,cap)
    tl=tth+(b[:-1]-tth)*(low-theta)/(a[:-1]-theta)
    th=tth+(b[1:]-tth)*(high-theta)/(a[1:]-theta)
    ae,be,rows=[low[0]],[tl[0]],[]
    for i in range(len(theta)):
        ae.append(high[i]);be.append(th[i]);rows.append(i)
        if i+1<len(theta) and not np.isclose(high[i],low[i+1],rtol=0,atol=1e-12):
            ae.append(low[i+1]);be.append(tl[i+1]);rows.append(-1)
    return np.asarray(ae),np.asarray(be),np.asarray(rows,int)


def _map_coordinates(theta,tth,pixels,settings,reference_x,flip,mode):
    theta=np.asarray(theta,float).reshape(-1)
    tth=np.asarray(tth,float).reshape(-1)
    pixels=np.asarray(pixels,float).reshape(-1)
    delta=-np.rad2deg(np.arctan((pixels-reference_x)*settings['detector_active_width_mm']/settings['_detector_columns']/settings['detector_distance']))
    if flip:delta=-delta
    ai=np.broadcast_to(theta[:,None],(len(theta),len(pixels)))
    af=(tth-settings['detector_2theta_offset_deg']-theta)[:,None]+delta[None,:]
    if mode=='Alpha_i vs. Alpha_f':return ai,af
    k=2*np.pi/settings['wavelength']
    return k*(np.cos(np.deg2rad(af))-np.cos(np.deg2rad(ai))),k*(np.sin(np.deg2rad(af))+np.sin(np.deg2rad(ai)))


def _quad_validity(x,y):
    xx=np.stack([x[:-1,:-1],x[:-1,1:],x[1:,1:],x[1:,:-1]],axis=-1)
    yy=np.stack([y[:-1,:-1],y[:-1,1:],y[1:,1:],y[1:,:-1]],axis=-1)
    dx=np.roll(xx,-1,axis=-1)-xx;dy=np.roll(yy,-1,axis=-1)-yy
    cross=dx*np.roll(dy,-1,axis=-1)-dy*np.roll(dx,-1,axis=-1)
    area=np.sum(xx*np.roll(yy,-1,axis=-1)-yy*np.roll(xx,-1,axis=-1),axis=-1)/2
    tol=max(float(np.ptp(x))*float(np.ptp(y))*1e-14,np.finfo(float).tiny)
    convex=np.all(cross>=-tol,axis=-1)|np.all(cross<=tol,axis=-1)
    return np.all(np.isfinite(xx)&np.isfinite(yy),axis=-1)&convex&(np.abs(area)>tol),xx,yy


def _mesh_geometry(result,settings,mode,step=1,flip=False,max_width=None):
    counts=np.asarray(result['core']['count_image'],float)
    n,width=counts.shape
    step=max(1,int(step));bounds=np.r_[np.arange(0,width,step),width]
    means=np.column_stack([np.mean(counts[:,l:r],axis=1) for l,r in zip(bounds[:-1],bounds[1:])])
    if mode=='Pixel vs. Point':
        rows=np.arange(n);a=np.arange(n+1,dtype=float);b=None
        x=np.broadcast_to(bounds[None,:],(n+1,len(bounds))).astype(float)
        y=np.broadcast_to(a[:,None],x.shape)
    elif mode=='Pixel vs. Theta':
        a,b,rows=_mesh_row_edges(result['theta'],result['tth'],max_width)
        x=np.broadcast_to(bounds[None,:],(len(a),len(bounds))).astype(float)
        y=np.broadcast_to(a[:,None],x.shape)
    else:
        a,b,rows=_mesh_row_edges(result['theta'],result['tth'],max_width)
        settings=dict(settings,_detector_columns=width)
        x,y=_map_coordinates(a,b,bounds-.5,settings,result['core']['reference_x'],flip,mode)
    values=np.full((len(rows),len(bounds)-1),np.nan)
    valid_rows=rows>=0;values[valid_rows]=means[rows[valid_rows]]
    geometrical,xx,yy=_quad_validity(x,y)
    if mode=='Qx vs. Qz':
        delta=-np.rad2deg(np.arctan((bounds-.5-result['core']['reference_x'])*settings['detector_active_width_mm']/width/settings['detector_distance']))
        if flip:delta=-delta
        sums=(b-settings['detector_2theta_offset_deg'])[:,None]+delta[None,:]
        corners=np.stack([sums[:-1,:-1],sums[:-1,1:],sums[1:,1:],sums[1:,:-1]],axis=-1)
        geometrical &= ~((corners.min(axis=-1)<0)&(corners.max(axis=-1)>0))
    support=np.isfinite(values)&geometrical
    return dict(x=x,y=y,values=values,support=support,rows=rows,column_bounds=bounds,
                theta_edges=a,tth_edges=b,quad_x=xx,quad_y=yy,step=step,mode=mode)


def _array_digest(values,precision=10):
    a=np.asarray(values)
    h=_hashlib.sha256(str(a.shape).encode())
    if np.issubdtype(a.dtype,np.integer) or a.dtype==bool:
        h.update(np.asarray(a,dtype='<i8').tobytes())
    else:
        for start in range(0,a.size,4096):
            h.update(('\n'.join(format(float(v),f'.{precision}g') if v else '0' for v in a.reshape(-1)[start:start+4096])+'\n').encode())
    return h.hexdigest()


def _curvature_fingerprint(spec):
    def canonical(v):
        if isinstance(v,float):return format(v,'.12g')
        if isinstance(v,dict):return {k:canonical(x) for k,x in v.items()}
        if isinstance(v,list):return [canonical(x) for x in v]
        return v
    return _hashlib.sha256(_json.dumps(canonical(spec),sort_keys=True,allow_nan=False).encode()).hexdigest()


def _numeric_fingerprint(result):
    mask=result['mask'];cov=result['covariance'][np.ix_(mask,mask)]
    columns=[result['coordinate'][mask],result['y'][mask],np.sqrt(np.maximum(0,np.diag(cov)))]
    if result['metadata']['settings']['resolution_column']:columns.append(result['resolution'][mask])
    proof=dict(precision_significant_digits=10,data=_array_digest(np.column_stack(columns)),covariance=_array_digest(cov),
                channel_rows=_array_digest(np.flatnonzero(mask)),raw_frames=_array_digest(result['raw_frame_indices'][mask]))
    if result['metadata'].get('angular_curvature') is not None:
        proof['angular_curvature']=_curvature_fingerprint(result['metadata']['angular_curvature'])
    if _auto_beam_requested(result['metadata']['settings']):
        proof['beam_geometry']=_beam_geometry_digest(result['metadata']['beam_geometry'])
    return proof


import copy as _copy

_SUMMARY_SCHEMA='pysared.reduction-summary'
_SUMMARY_ENGINE='EH-quantitative-2'
_SUMMARY_FINITE_ENGINE='EH-uniform-beam-quantitative-1'
_SUMMARY_AUTO_ENGINE='EH-file-beam-quantitative-1'
_SUMMARY_PATH_ENGINE='EH-two-slit-beam-quantitative-1'
_RECIPE_BEGIN='=== BEGIN PYSA RED RECIPE JSON ==='
_RECIPE_END='=== END PYSA RED RECIPE JSON ==='
_SETTING_NUMBERS=('wavelength','relative_wavelength_fwhm','l1','l2','detector_distance','offset','curvature','background_skip','scale','db_attenuator','detector_active_width_mm','detector_2theta_offset_deg')
_SETTING_BOOLEANS=('footprint','background','direct_beam','resolution_column','rounded_sared','skip_first','keep_negative','include_partial','remove_zero')


def _recipe_checksum(recipe):
    clean={k:v for k,v in recipe.items() if k!='recipe_sha256'}
    return _hashlib.sha256(_json.dumps(clean,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _normal_settings(settings):
    clean = {k:v for k,v in settings.items() if k not in ('version','mode')}
    if not _finite_footprint_requested(clean):
        for key in ('footprint_coverage', 'footprint_normalization', 'beam_transverse_width_mm', 'sample_transverse_size_mm'):
            clean.pop(key, None)
    else:
        clean.setdefault('footprint_normalization', 'conditional')
    return clean


def _summary_engine_for_channels(channels):
    if any(_two_slit_vertical_requested(c['settings']) for c in channels):return _SUMMARY_PATH_ENGINE
    if any(_auto_beam_requested(c['settings']) for c in channels):return _SUMMARY_AUTO_ENGINE
    return _SUMMARY_FINITE_ENGINE if any(_finite_footprint_requested(c['settings']) for c in channels) else _SUMMARY_ENGINE


def _validate_recipe(recipe):
    if not isinstance(recipe,dict) or recipe.get('schema')!=_SUMMARY_SCHEMA or recipe.get('schema_version')!=1:
        raise ValueError('Unsupported or incomplete reduction-summary format.')
    if recipe.get('engine') not in ('EH-quantitative-1',_SUMMARY_ENGINE,_SUMMARY_FINITE_ENGINE,_SUMMARY_AUTO_ENGINE,_SUMMARY_PATH_ENGINE):
        raise ValueError('This summary uses an incompatible reduction engine. Use its original compatible application.')
    if recipe.get('recipe_sha256')!=_recipe_checksum(recipe):
        raise ValueError('The reduction recipe checksum does not match. The summary may have been edited or damaged.')
    source=recipe.get('source',{})
    if not isinstance(source.get('sha256'),str) or len(source['sha256'])!=64 or any(c not in '0123456789abcdef' for c in source['sha256']):
        raise ValueError('The summary lacks a valid raw-file SHA256.')
    channels=recipe.get('channels')
    if not isinstance(channels,list) or not 1<=len(channels)<=4 or any(not isinstance(c,dict) for c in channels) or len({c.get('pol') for c in channels})!=len(channels):
        raise ValueError('The summary has invalid or duplicate channels.')
    for channel in channels:
        if channel.get('pol') not in ('uu','dd','du','ud'):raise ValueError('Unknown polarization label in summary.')
        settings=channel.get('settings',{})
        _footprint_parameters(settings)
        _validate_curvature_settings(settings)
        if settings.get('footprint_coverage') == _FOOTPRINT_FINITE:
            for key in ('beam_transverse_width_mm', 'sample_transverse_size_mm'):
                if isinstance(settings.get(key), bool) or not isinstance(settings.get(key), (int, float)):
                    raise ValueError('Invalid numeric finite-beam summary setting: '+key)
        if _auto_beam_requested(settings):
            required_engine=_SUMMARY_PATH_ENGINE if _two_slit_vertical_requested(settings) else _SUMMARY_AUTO_ENGINE
            if recipe.get('engine') != required_engine:
                raise ValueError('File-derived beam settings require a compatible file-beam reduction engine.')
            geometry=channel.get('beam_geometry')
            model='recorded_apertures_uniform_paths_v1' if _two_slit_vertical_requested(settings) else 'recorded_apertures_parallel_vertical_v1'
            if not isinstance(geometry,dict) or geometry.get('model')!=model:
                raise ValueError('A file-beam summary requires its recorded beam geometry.')
            if channel.get('expected',{}).get('beam_geometry')!=_beam_geometry_digest(geometry):
                raise ValueError('The recorded beam geometry verification does not match.')
        elif settings.get('footprint_coverage') == _FOOTPRINT_FINITE and recipe.get('engine') != _SUMMARY_FINITE_ENGINE:
            raise ValueError('Finite-beam settings require a compatible finite-beam reduction engine.')
        for key in _SETTING_NUMBERS:
            value=settings.get(key)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value):
                raise ValueError('Missing or invalid summary setting: '+key)
        for key in _SETTING_BOOLEANS:
            if not isinstance(settings.get(key),bool):raise ValueError('Missing or invalid Boolean summary setting: '+key)
        for key in ('left','right'):
            value=settings.get(key)
            if isinstance(value,bool) or not isinstance(value,int) or value<0:raise ValueError('Invalid skip count in summary.')
        for key in ('sample_length','s1_override','s2_override'):
            value=settings.get(key)
            if value is not None:
                if isinstance(value,bool) or not isinstance(value,(int,float)):raise ValueError('Invalid numeric summary setting: '+key)
                _positive_number(value,key)
        for key in ('wavelength','l1','detector_distance','scale','db_attenuator','detector_active_width_mm'):_positive_number(settings[key],key)
        if settings['l1']<=settings['l2'] or settings['l2']<0 or settings['relative_wavelength_fwhm']<0 or abs(settings['curvature'])>=np.pi/2-1e-8:
            raise ValueError('Invalid physical domain in summary.')
        if settings.get('normalization') not in ('none','time','monitor') or settings.get('monitor_channel') not in ('Monitor1','Monitor2'):
            raise ValueError('Unknown exposure selection in summary.')
        if settings.get('coordinate') not in ('Qz','Degrees','Radians') or settings.get('width_convention') not in ('sigma','FWHM'):
            raise ValueError('Unknown coordinate or resolution convention in summary.')
        if settings.get('shape') not in ('Segment / Rectangle / Square','Disk / Ellipse','Square rotated by 45° / Diamond'):
            raise ValueError('Unknown sample shape in summary.')
        if settings['footprint'] and settings.get('sample_length') is None:raise ValueError('A footprint-corrected recipe requires sample length.')
        roi=channel.get('roi')
        if not isinstance(roi,list) or len(roi)!=4 or any(isinstance(v,bool) or not isinstance(v,int) for v in roi):
            raise ValueError('Missing or invalid ROI in summary.')
        bg=channel.get('background_roi')
        if settings['background'] and (not isinstance(bg,list) or len(bg)!=2 or any(isinstance(v,bool) or not isinstance(v,int) for v in bg)):
            raise ValueError('Missing background ROI in summary.')
        expected=channel.get('expected',{})
        angular_info=channel.get('angular_curvature')
        if angular_info is not None and (not isinstance(angular_info,dict) or expected.get('angular_curvature')!=_curvature_fingerprint(angular_info)):
            raise ValueError('Angular curvature verification does not match the recorded plan.')
        for key in ('data','covariance','channel_rows','raw_frames'):
            if not isinstance(expected.get(key),str) or len(expected[key])!=64 or any(c not in '0123456789abcdef' for c in expected[key]):raise ValueError('Missing numerical verification fingerprint: '+key)
        refs=channel.get('direct_beam_references',{})
        if settings['direct_beam'] and not refs:raise ValueError('Direct-beam recipe has no reference statistics.')
        for ref in refs.values():
            for key in ('counts','exposure','rate','variance'):
                value=ref.get(key)
                if isinstance(value,bool) or not isinstance(value,(float,int)) or not np.isfinite(value):raise ValueError('Invalid pooled direct-beam statistic: '+key)
            if ref['counts']<=0 or ref['exposure']<=0 or ref['rate']<=0 or ref['variance']<0:raise ValueError('Nonpositive direct-beam reference in summary.')
            rate=ref['counts']/ref['exposure']
            variance=ref['counts']/ref['exposure']**2+(rate**2/ref['exposure'] if settings['normalization']=='monitor' else 0)
            if ref.get('normalization')!=settings['normalization'] or not np.isclose(rate,ref['rate'],rtol=1e-10,atol=0) or not np.isclose(variance,ref['variance'],rtol=1e-10,atol=0):
                raise ValueError('Direct-beam statistics conflict with their recorded exposure model.')
    for channel in channels:
        full=channel.get('background_detector_roi')
        if full is not None and (not isinstance(full,list) or len(full)!=4 or any(isinstance(v,bool) or not isinstance(v,int) for v in full)):
            raise ValueError('Invalid background detector rectangle in summary.')
    first=channels[0]
    if any(_normal_settings(c['settings'])!=_normal_settings(first['settings']) or c['roi']!=first['roi'] or _recipe_background_rect(c)!=_recipe_background_rect(first) for c in channels):
        raise ValueError('This summary has per-channel settings that cannot be represented by one file reduction.')
    return recipe


def _read_summary_text(path):
    if not os.path.isfile(path):
        raise ValueError('Select a regular summary file.')
    limit=32*1024*1024
    if os.path.getsize(path)>limit:
        raise ValueError('Summary exceeds 32 MiB.')
    with open(path,'rb') as f:
        raw=f.read(limit+1)
    if len(raw)>limit:raise ValueError('Summary exceeds 32 MiB.')
    return raw.decode('utf-8-sig')


def _unique_recipe_fields(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('Duplicate recipe field.')
        result[key]=value
    return result


def _finite_recipe_number(value):
    number=float(value)
    if not np.isfinite(number):raise ValueError('Non-finite recipe number.')
    return number


def _parse_summary_object(text):
    try:
        return _json.loads(text,object_pairs_hook=_unique_recipe_fields,
                           parse_float=_finite_recipe_number,parse_constant=_finite_recipe_number)
    except RecursionError as exc:
        raise ValueError('Summary structure is too deeply nested.') from exc


def _read_reduction_recipe(path):
    text=_read_summary_text(path)
    if _RECIPE_BEGIN in text:
        if text.count(_RECIPE_BEGIN)!=1 or text.count(_RECIPE_END)!=1:raise ValueError('Ambiguous recipe block in summary.')
        text=text.split(_RECIPE_BEGIN,1)[1].split(_RECIPE_END,1)[0].strip()
    try:recipe=_parse_summary_object(text)
    except (ValueError,TypeError):
        raise ValueError('This older text summary does not contain a complete importable recipe. For EH 1.3.0, use its metadata JSON with the matching data/covariance files. No missing settings will be guessed.')
    if not isinstance(recipe,dict):raise ValueError('The reduction summary must contain a JSON object.')
    if recipe.get('schema')==_SUMMARY_SCHEMA:return _validate_recipe(recipe)
    if recipe.get('version') not in ('1.3.0','1.4.0','1.4.1','1.4.2','1.5.0','1.6.0') or not isinstance(recipe.get('settings'),dict):
        raise ValueError('This legacy summary version is not compatible with automatic reproduction.')
    # Version 1.3 metadata can be verified using its authenticated output files.
    directory=os.path.dirname(os.path.abspath(path))
    companions=[]
    for key in ('data_file','covariance_file'):
        name=recipe.get(key,'')
        if not name or os.path.basename(name)!=name:raise ValueError('Invalid legacy companion filename.')
        candidate=_local_file(directory,name)
        if os.path.isfile(candidate) and os.path.getsize(candidate)>512*1024**2:raise ValueError('Legacy companion exceeds 512 MiB.')
        if not os.path.isfile(candidate):raise ValueError('Legacy metadata requires its matching data and covariance files. New summaries are self-contained recipes.')
        if _file_sha256(candidate)!=recipe.get('data_sha256' if key=='data_file' else 'covariance_sha256'):
            raise ValueError('Legacy output companion hash mismatch.')
        companions.append(candidate)
    _check_archive(companions[1])
    if os.path.getsize(companions[0])>32*1024**2:raise ValueError('Legacy DAT exceeds 32 MiB.')
    with open(companions[0], 'rb') as raw:
        data=np.loadtxt(raw,ndmin=2)
    with np.load(companions[1],allow_pickle=False) as side:
        settings=recipe['settings'];indices=side['original_indices'];theta=side['theta']
        coordinate=side['q'] if settings['coordinate']=='Qz' else theta if settings['coordinate']=='Degrees' else np.deg2rad(theta)
        columns=[coordinate[indices],side['full_rate'][indices],np.sqrt(np.maximum(0,np.diag(side['covariance'])))]
        if settings['resolution_column']:
            width=_coordinate_resolution(side['sigma_q'],theta,settings['wavelength'],settings['coordinate'],settings['width_convention'])
            columns.append(width[indices])
        unrounded=np.column_stack(columns)
        if data.shape!=unrounded.shape or not np.allclose(data,unrounded,rtol=6e-12,atol=0):
            raise ValueError('Legacy text values conflict with their authenticated unrounded sidecar.')
        # Hash unrounded sidecar values. Rounding the 12-digit text to ten
        # digits can otherwise cross a rounding boundary in a few entries.
        expected=dict(precision_significant_digits=10,data=_array_digest(unrounded),covariance=_array_digest(side['covariance']),
                      channel_rows=_array_digest(indices),raw_frames=_array_digest(side['raw_frame_indices']))
    channel={key:_copy.deepcopy(recipe.get(key)) for key in ('pol','settings','roi','background_roi','background_detector_roi','nomad','direct_beam_references','beam_geometry')}
    channel['direct_beam_references']=channel.get('direct_beam_references') or {}
    channel['expected']=expected
    upgraded=dict(schema=_SUMMARY_SCHEMA,schema_version=1,engine=_summary_engine_for_channels([channel]),source=dict(name=os.path.basename(recipe['source_file']),sha256=recipe['source_sha256']),
                  application_version=recipe.get('version'),channels=[channel],legacy_metadata=True)
    upgraded['recipe_sha256']=_recipe_checksum(upgraded)
    return _validate_recipe(upgraded)



def _numerical_environment():
    import platform
    # Module versions remain available in bundles that omit distribution metadata.
    return dict(python=platform.python_version(),numpy=np.__version__,scipy=__import__('scipy').__version__,
                h5py=h5py.__version__,matplotlib=_plt.matplotlib.__version__,pyqtgraph=pg.__version__,
                qt=QtCore.qVersion(),pyside=QtCore.__version__,platform=platform.system())


def _rectangles_overlap(a,b):
    return max(a[0],b[0])<min(a[1],b[1]) and max(a[2],b[2])<min(a[3],b[3])


def _recipe_background_rect(channel):
    if not channel.get('settings',{}).get('background',False):return None
    full=channel.get('background_detector_roi')
    if full is not None:return list(full)
    bg=channel.get('background_roi');roi=channel.get('roi')
    return list(roi[:2])+list(bg) if bg is not None and roi is not None else None


def _suggest_background_rectangle(signal,shape,gap=30):
    yt,yb,left,right=map(int,signal);width=right-left;h,w=shape
    for a,b in [(left-gap-width,left-gap),(right+gap,right+gap+width)]:
        if 0<=a<b<=w:return [yt,yb,a,b]
    return None


class H5Resolver:
    """
    Unifies HDF5 layout differences between SuperADAM (NR/PNR) and MiniADAM (NR).
    All public methods return numpy arrays or h5py datasets compatible with current code.
    """

    def __init__(self, scan_group):
        # scan_group is /Sxxxxx for legacy HDF5 files and /entry0 for Nomad NeXus files.
        self.SCAN = scan_group
        self.INST = scan_group.get("instrument") if "instrument" in scan_group else None
        try:
            self.FILE_PATH = os.path.abspath(scan_group.file.filename)
        except Exception:
            self.FILE_PATH = ""

    # ---------- small helpers ----------
    def _ds(self, g, key):
        if g is None: return None
        try:
            return g.get(key)
        except Exception:
            return None

    def _as_str(self, x):
        if x is None: return None
        if isinstance(x, h5py.Dataset):
            v = x[()]
        else:
            v = x
        if isinstance(v, (bytes, np.bytes_)): return v.decode("utf-8", "ignore")
        return str(v)

    # ---------- instrument identity ----------
    def instrument_name(self):
        node = self._ds(self.SCAN, "instrument")
        name = None
        if isinstance(node, h5py.Dataset):
            name = self._as_str(node)
        else:
            for k in ("instrument", "name", "title"):
                ds = self._ds(node, k)
                if isinstance(ds, h5py.Dataset):
                    name = self._as_str(ds); break
            if name is None and node is not None:
                for k in ("instrument", "name", "title"):
                    if k in node.attrs:
                        v = node.attrs[k]
                        name = v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v)
                        break
        if not name: return "SuperADAM"
        return "MiniADAM" if "mini" in name.lower() else "SuperADAM"

    # ---------- counters / monitors / time ----------
    def _scalers_candidates(self):
        cands = []
        if self.INST is not None and "scalers" in self.INST:
            cands.append(self.INST["scalers"])
        gisans = self._ds(self.SCAN, "gisans")
        if gisans is not None:
            inst2 = self._ds(gisans, "instrument")
            if inst2 is not None and "scalers" in inst2:
                cands.append(inst2["scalers"])
        return cands

    def monitor_and_time(self, pol=None):
        # MiniADAM convenience 1D first
        if self.INST is not None and "scalers" in self.INST:
            mon1d = self._ds(self.INST["scalers"], "mon")
            sec1d = self._ds(self.INST["scalers"], "sec")
            if isinstance(mon1d, h5py.Dataset) and isinstance(sec1d, h5py.Dataset):
                return np.array(mon1d), np.array(sec1d)

        # matrix + mnemonics (SuperADAM; Mini can also ship a smaller table)
        for scalers in self._scalers_candidates():
            d = self._ds(scalers, "data")
            names = self._ds(scalers, "SPEC_counter_mnemonics")
            if not (isinstance(d, h5py.Dataset) and isinstance(names, h5py.Dataset)): 
                continue
            arr = np.array(d).T
            lbls = [self._as_str(x).strip().lower() for x in names]

            def col(label):
                label = label.lower()
                for i, nm in enumerate(lbls):
                    if label == nm or label in nm:
                        return arr[i]
                return None

            if pol in ("uu", "dd", "du", "ud"):
                # prefer per-channel m1..m4 if present
                mapping = {"uu": "m1", "dd": "m2", "du": "m3", "ud": "m4"}
                mon = col(mapping[pol]) or col("mon0") or col("mon") or col("monitor")
            else:
                mon = col("mon0") or col("mon") or col("monitor")

            sec = col("sec") or col("time") or col("seconds")

            if mon is not None and sec is not None:
                return mon, sec

        return None, None  # caller handles fallback

    # ---------- motors & slits ----------
    def _motors_by_mnemonics(self):
        out = {}
        motors = self._ds(self.INST, "motors") if self.INST is not None else None
        if motors is not None:
            data = self._ds(motors, "data")
            names = self._ds(motors, "SPEC_motor_mnemonics")
            if isinstance(data, h5py.Dataset) and isinstance(names, h5py.Dataset):
                M = np.array(data).T
                for idx, nm in enumerate(names):
                    out[self._as_str(nm).lower()] = M[idx]
        return out
    
    def motor_series(self, *aliases):
        table = self._motors_by_mnemonics()  # {mnemonic(lower): vector}

        # 1) If caller requested 'th', return exact 'th' immediately (no substring match!)
        if any(al.lower() == "th" for al in aliases):
            if "th" in table:
                return table["th"]

        # 2) Otherwise: match aliases by exact or underscore-delimited forms only
        def _match(nm, al):
            # Allow: 'alpha' == 'alpha', 'alpha_*', '*_alpha' (but never substring in the middle)
            return (nm == al) or nm.startswith(al + "_") or nm.endswith("_" + al)

        for al in (a.lower() for a in aliases):
            for nm, vec in table.items():
                if _match(nm, al):
                    return vec

        # 3) Fallback: direct group path lookup (unchanged)
        mgrp = self._ds(self._ds(self.INST, "motors"), aliases[0])
        val = self._ds(mgrp, "value") if mgrp is not None else None
        return np.array(val) if isinstance(val, h5py.Dataset) else None

    def th_list(self):
        return self.motor_series("th", "theta", "samth", "th_sam", "th_sample")

    def tth_list(self):
        v = self.motor_series("tth", "2th", "twotheta", "two_theta", "a2")
        if v is None:
            th = self.th_list()
            if th is not None: return 2*th  # sensible fallback
        return v

    def slit_lists(self):
        if self.instrument_name() == "MiniADAM":
            s1 = self.motor_series("s3hg", "s3h", "ap3hg", "slit3")
            s2 = self.motor_series("s4hg", "s4h", "ap4hg", "slit4")
        else:
            s1 = self.motor_series("s1hg", "s1h", "ap1hg", "slit1")
            s2 = self.motor_series("s2hg", "s2h", "ap2hg", "slit2")
        return s1, s2

    # ---------- polarisation & images ----------
    def pol_list(self):
        dets = self._ds(self.INST, "detectors")
        if dets is not None:
            keys = list(dets.keys())
            if any(k in keys for k in ("psd_uu", "psd_dd", "psd_du", "psd_ud")):
                return [p for p in ["uu", "dd", "du", "ud"] if f"psd_{p}" in keys]
        return ["uu"]  # NR

    def detector_stack(self, pol=None):
        dets = self._ds(self.INST, "detectors")
        # PNR case
        if pol in ("uu", "dd", "du", "ud") and dets is not None and f"psd_{pol}" in dets:
            ds = self._ds(dets[f"psd_{pol}"], "data")
            if isinstance(ds, h5py.Dataset): return ds
        # Super NR may have instrument/detectors/psd
        if dets is not None and "psd" in dets:
            ds = self._ds(dets["psd"], "data")
            if isinstance(ds, h5py.Dataset): return ds
        # GISANS NR
        gisans = self._ds(self.SCAN, "gisans")
        dnode = self._ds(gisans, "data")
        ds = self._ds(dnode, "data")
        if isinstance(ds, h5py.Dataset): return ds           # Super NR
        imgs = self._ds(dnode, "images")
        if isinstance(imgs, h5py.Dataset): return imgs       # Mini NR
        # Last resort: first 3D dataset under detectors
        if dets is not None:
            for k in dets:
                ds = self._ds(dets[k], "data")
                try:
                    if isinstance(ds, h5py.Dataset) and ds.ndim == 3:
                        return ds
                except Exception:
                    pass
        return None

    # ---------- ROI ----------
    def roi(self, images_hw=None):
        for scalers in self._scalers_candidates():
            roi_grp = self._ds(scalers, "roi")
            roi_ds = self._ds(roi_grp, "roi") if roi_grp is not None else None
            if isinstance(roi_ds, h5py.Dataset):
                arr = np.array(roi_ds).astype(int)
                if arr.size == 4:
                    return [int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3])]
        # synthesize default ROI if file ROI is absent
        if images_hw:
            H, W = images_hw
            y_mid = H // 2
            y_half = max(4, H // 20)
            x_left = max(0, W // 3)
            x_right = min(W, 2 * W // 3)
            return [y_mid - y_half, y_mid + y_half, x_left, x_right]
        return [0, -1, 0, -1]

    # ---------- optional 1D lineouts (PONOS/OSS) ----------
    def lineouts(self, pol=None):
        for gname in ("ponos", "oss"):
            grp = self._ds(self.SCAN, gname)
            data = self._ds(grp, "data") if grp is not None else None
            if data is None: 
                continue
            if gname == "ponos":
                if pol in ("uu", "dd", "du", "ud"):
                    ds = self._ds(data, f"data_{pol}")
                    if isinstance(ds, h5py.Dataset): return np.array(ds)
            else:  # oss
                ds = self._ds(data, "data")
                if isinstance(ds, h5py.Dataset): return np.array(ds)
        return None
# --- END: HDF5 schema resolver ---
# --- BEGIN: Safety patch to avoid numpy truth-value ambiguity and to robustly resolve monitors (MiniADAM/SuperADAM) ---
import numpy as _np, h5py as _h5py

def _safe_list_like(v):
    if v is None:
        return []
    if isinstance(v, _np.ndarray):
        return v.tolist()
    try:
        return list(v)
    except Exception:
        return [v]

def _first_not_none(*args):
    for a in args:
        if a is not None:
            return a
    return None

# Monkey-patch th_list/tth_list to always return Python lists (never numpy arrays or None)
if hasattr(H5Resolver, 'th_list'):
    _orig_th_list = H5Resolver.th_list
    def _th_list_wrapped(self):
        return _safe_list_like(_orig_th_list(self))
    H5Resolver.th_list = _th_list_wrapped

if hasattr(H5Resolver, 'tth_list'):
    _orig_tth_list = H5Resolver.tth_list
    def _tth_list_wrapped(self):
        return _safe_list_like(_orig_tth_list(self))
    H5Resolver.tth_list = _tth_list_wrapped

# Replace monitor_and_time with a safe, schema-aware implementation
def _monitor_and_time_safe(self, pol=None):
    # 1) MiniADAM convenience 1D scalers at /instrument/scalers/{mon,sec}
    if self.INST is not None and "scalers" in self.INST:
        scal = self.INST["scalers"]
        mon1d = scal.get("mon", None)
        sec1d = scal.get("sec", None)
        if isinstance(mon1d, _h5py.Dataset) and mon1d.ndim == 1:
            mon = _np.array(mon1d)
            sec = _np.array(sec1d) if isinstance(sec1d, _h5py.Dataset) and sec1d.ndim == 1 else None
            return mon, sec

    # 2) Matrix + mnemonics under /instrument/scalers or /gisans/instrument/scalers
    def _scaler_candidates():
        cands = []
        if self.INST is not None and "scalers" in self.INST:
            cands.append(self.INST["scalers"])
        gisans = self._ds(self.SCAN, "gisans")
        if gisans is not None:
            inst2 = self._ds(gisans, "instrument")
            if inst2 is not None and "scalers" in inst2:
                cands.append(inst2["scalers"])
        return cands

    for scal in _scaler_candidates():
        data = self._ds(scal, "data")
        names = self._ds(scal, "SPEC_counter_mnemonics")
        if isinstance(data, _h5py.Dataset) and isinstance(names, _h5py.Dataset):
            arr = _np.array(data)
            # orient to (nCounters, Nframes)
            arrT = arr.T if arr.ndim >= 2 else arr.reshape(1, -1)
            labels = [self._as_str(nm).strip().lower() for nm in names]
            # helper to fetch by label (returns 1D array or None)
            def col(label):
                if label is None:
                    return None
                try:
                    idx = labels.index(label)
                    return arrT[idx]
                except ValueError:
                    return None

            mon = None
            # prefer per-channel monitors on SuperADAM PNR
            if pol in ("uu", "dd", "du", "ud"):
                pol_map = {"uu":"m1","dd":"m2","du":"m3","ud":"m4"}
                mon = col(pol_map.get(pol))
                # treat all-zero as missing
                if isinstance(mon, _np.ndarray) and mon.size and not mon.any():
                    mon = None

            # fallbacks: mon0, mon, monitor
            for lbl in ("mon0","mon","monitor"):
                v = col(lbl)
                if v is not None and mon is None:
                    mon = v

            # time column
            sec = None
            for lbl in ("sec","time","seconds"):
                v = col(lbl)
                if v is not None:
                    sec = v; break

            if mon is not None or sec is not None:
                return mon, sec

    return None, None


H5Resolver.monitor_and_time = _monitor_and_time_safe
# --- END: Safety patch ---

# --- BEGIN: Nomad NeXus (.nxs) support for SuperADAM ---
class _H5InterleavedDetectorView:
    """Lightweight view of an HDF5 detector stack with optional spin splitting.

    Nomad currently stores non-spin-flip data in one detector dataset as
    up0, down0, up1, down1, ... .  The detector image axes in that file are
    (x, y), while pySAred expects (y, x).  This wrapper maps stack[i] to the
    requested spin frame and transposes detector axes on the fly without
    loading the whole detector stack into memory.
    """

    def __init__(self, dataset, offset=0, stride=2, transpose_yx=False):
        self._dataset = dataset
        self._offset = int(offset)
        self._stride = int(stride)
        self._transpose_yx = bool(transpose_yx)
        self._n = len(range(self._offset, int(dataset.shape[0]), self._stride))
        if self._transpose_yx and len(dataset.shape) >= 3:
            self.shape = (self._n, int(dataset.shape[2]), int(dataset.shape[1])) + tuple(dataset.shape[3:])
        else:
            self.shape = (self._n,) + tuple(dataset.shape[1:])
        self.ndim = len(self.shape)
        self.dtype = dataset.dtype

    def _map_first_index(self, idx):
        if isinstance(idx, (int, _np.integer)):
            i = int(idx)
            if i < 0:
                i += self._n
            return self._offset + self._stride * i
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self._n)
            return slice(self._offset + self._stride * start,
                         self._offset + self._stride * stop,
                         self._stride * step)
        arr = _np.asarray(idx)
        return self._offset + self._stride * arr

    def _transpose_result(self, arr, first_index_scalar):
        if not self._transpose_yx:
            return arr
        arr = _np.asarray(arr)
        if first_index_scalar:
            if arr.ndim >= 2:
                return _np.swapaxes(arr, 0, 1)
            return arr
        if arr.ndim >= 3:
            return _np.swapaxes(arr, 1, 2)
        return arr

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            mapped_first = self._map_first_index(key)
            arr = self._dataset[mapped_first]
            return self._transpose_result(arr, isinstance(key, (int, _np.integer)))

        if len(key) == 0:
            return self._dataset[key]

        first_key = key[0]
        mapped_first = self._map_first_index(first_key)
        first_scalar = isinstance(first_key, (int, _np.integer))

        if not self._transpose_yx or len(key) == 1:
            arr = self._dataset[(mapped_first,) + tuple(key[1:])]
            return self._transpose_result(arr, first_scalar)

        # pySAred keys after the frame index are in (y, x) order.  Nomad raw
        # detector frames are in (x, y), so swap those two selectors before
        # reading and then transpose the resulting array back for pySAred.
        y_sel = key[1] if len(key) > 1 else slice(None)
        x_sel = key[2] if len(key) > 2 else slice(None)
        rest = tuple(key[3:])
        raw_key = (mapped_first, x_sel, y_sel) + rest
        arr = self._dataset[raw_key]
        return self._transpose_result(arr, first_scalar)

    def __array__(self, dtype=None):
        arr = self._dataset[self._offset:self._offset + self._stride * self._n:self._stride, ...]
        arr = self._transpose_result(arr, first_index_scalar=False)
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        return arr


def _h5_scalar_value(ds, default=None):
    try:
        if not isinstance(ds, _h5py.Dataset):
            return default
        arr = _np.asarray(ds[()])
        if arr.size == 0:
            return default
        return arr.reshape(-1)[0]
    except Exception:
        return default


def _h5_text_value(value):
    try:
        if isinstance(value, _h5py.Dataset):
            value = value[()]
        if isinstance(value, _np.ndarray):
            if value.size == 0:
                return ""
            value = value.reshape(-1)[0]
        if isinstance(value, (_np.bytes_, bytes)):
            return value.decode("utf-8", "ignore")
        return str(value)
    except Exception:
        return ""


def _h5_1d_numeric(ds):
    if not isinstance(ds, _h5py.Dataset):
        return None
    try:
        return _np.asarray(ds[()], dtype=float).reshape(-1)
    except Exception:
        return None


def _nomad_norm_label(label):
    """Return a compact, case-insensitive key for Nomad scanned-variable labels."""
    txt = _h5_text_value(label).strip().lower()
    return "".join(ch for ch in txt if ch.isalnum())


def _nomad_label_keys(label):
    txt = _h5_text_value(label).strip()
    low = txt.lower()
    variants = (txt, low, low.replace(" ", "_"), low.replace("-", "_"), _nomad_norm_label(txt))
    keys = []
    for key in variants:
        if key and key not in keys:
            keys.append(key)
    return keys


_NOMAD_TH_ALIASES = (
    "th", "theta", "sample_theta", "sample theta", "sampletheta",
    "samth", "th_sam", "th_sample",
)
_NOMAD_TTH_ALIASES = (
    "tth", "2th", "two_theta", "two theta", "twotheta", "a2",
)
_NOMAD_MONITOR_ALIASES = (
    # New Nomad/SuperADAM interface writes the real monitor as Monitor1.
    "Monitor1", "monitor1", "monitor_1", "monitor 1", "mon1", "m1",
    # Keep older/generic names for compatibility with intermediate files.
    "monitor", "mon", "mon0", "monitorcount", "monitor_count", "monitor count",
)
_NOMAD_TOTALSUM_ALIASES = (
    "totalsum", "total_sum", "total sum", "TotalSum",
    "TotalCount", "totalcount", "total_count", "total count",
    "detsum", "det_sum", "detector_sum", "detector sum",
)
_NOMAD_ROISUM_ALIASES = (
    "roisum", "roi_sum", "roi sum", "roi", "roi1", "roi_1",
)
_NOMAD_TIME_ALIASES = (
    "Time", "time", "sec", "secs", "second", "seconds",
    "duration", "preset", "counttime", "count_time", "count time",
)

# User-configurable Nomad detector/scanned-variable unpacking.
# The labels are the names pySAred uses internally and in exported file names.
# For 2-state NSF, uu means I+ (= uu + ud) and dd means I- (= dd + du).
_NOMAD_DEFAULT_UNPACK_ORDERS = {
    "none": ["uu"],
    "nsf_2": ["uu", "dd"],
    "pnr_4": ["uu", "ud", "dd", "du"],
}
_NOMAD_MODE_LABELS = {
    "none": "No unpacking / NR",
    "nsf_2": "2-state NSF unpacking",
    "pnr_4": "4-state PNR unpacking",
}
_NOMAD_ALLOWED_COMPONENT_LABELS = ("uu", "ud", "du", "dd")
_NOMAD_UNPACK_CONFIG_BY_FILE = {}


def _nomad_file_key_from_path(path):
    try:
        return os.path.abspath(str(path))
    except Exception:
        return str(path)


def _nomad_file_key(self):
    try:
        if getattr(self, "FILE_PATH", ""):
            return _nomad_file_key_from_path(self.FILE_PATH)
        return _nomad_file_key_from_path(self.SCAN.file.filename)
    except Exception:
        return ""


def _nomad_mode_from_n_components(n_components):
    try:
        n_components = int(n_components)
    except Exception:
        n_components = 1
    if n_components == 4:
        return "pnr_4"
    if n_components == 2:
        return "nsf_2"
    return "none"


def _nomad_default_order_for_mode(mode):
    return list(_NOMAD_DEFAULT_UNPACK_ORDERS.get(str(mode), _NOMAD_DEFAULT_UNPACK_ORDERS["none"]))


def _nomad_normalize_unpack_config(config, detected_components=None, detected_reason=""):
    config = dict(config or {})
    mode = str(config.get("mode", "auto")).strip().lower()
    if mode == "auto":
        mode = _nomad_mode_from_n_components(detected_components or 1)
    if mode not in _NOMAD_DEFAULT_UNPACK_ORDERS:
        mode = "none"

    expected_n = len(_NOMAD_DEFAULT_UNPACK_ORDERS[mode])
    order = config.get("order", None)
    if order is None:
        order = _nomad_default_order_for_mode(mode)
    else:
        order = [str(x).strip().lower() for x in order if str(x).strip()]

    valid = []
    for label in order:
        if label in _NOMAD_ALLOWED_COMPONENT_LABELS and label not in valid:
            valid.append(label)
    if len(valid) != expected_n:
        valid = _nomad_default_order_for_mode(mode)

    return {
        "mode": mode,
        "mode_label": _NOMAD_MODE_LABELS.get(mode, mode),
        "order": valid,
        "n_components": len(valid),
        "source": str(config.get("source", "auto")),
        "user_confirmed": bool(config.get("user_confirmed", False)),
        "detected_components": int(detected_components or config.get("detected_components", len(valid)) or len(valid)),
        "detected_reason": str(detected_reason or config.get("detected_reason", "")),
    }


def _nomad_get_unpack_config_for_path(path):
    return _NOMAD_UNPACK_CONFIG_BY_FILE.get(_nomad_file_key_from_path(path))


def _nomad_set_unpack_config_for_path(path, config):
    key = _nomad_file_key_from_path(path)
    cfg = _nomad_normalize_unpack_config(config,
                                         config.get("detected_components") if isinstance(config, dict) else None,
                                         config.get("detected_reason", "") if isinstance(config, dict) else "")
    cfg["source"] = str(config.get("source", "user") if isinstance(config, dict) else "user")
    cfg["user_confirmed"] = bool(config.get("user_confirmed", True) if isinstance(config, dict) else True)
    _NOMAD_UNPACK_CONFIG_BY_FILE[key] = cfg
    return cfg


def _nomad_is_nomad(self):
    try:
        return (
            isinstance(self.SCAN, _h5py.Group)
            and "data_scan" in self.SCAN
            and "SUPERADAM" in self.SCAN
            and isinstance(self.SCAN.get("data_scan/detector_data/data"), _h5py.Dataset)
        )
    except Exception:
        return False


def _nomad_dataset(self, rel_path):
    try:
        return self.SCAN.get(rel_path)
    except Exception:
        return None


def _nomad_detector_raw(self):
    return _nomad_dataset(self, "data_scan/detector_data/data")


def _nomad_scanned_table(self):
    data = _nomad_dataset(self, "data_scan/scanned_variables/data")
    labels = _nomad_dataset(self, "data_scan/scanned_variables/variables_names/label")
    if not (isinstance(data, _h5py.Dataset) and isinstance(labels, _h5py.Dataset)):
        return {}, []

    try:
        raw_names = _np.asarray(labels[()]).reshape(-1)
        names = [_h5_text_value(x).strip() for x in raw_names]
        names = [name for name in names if name]
    except Exception:
        names = []

    try:
        arr = _np.asarray(data[()])
    except Exception:
        return {}, names

    n_names = len(names)
    if n_names == 0:
        return {}, []

    # Nomad normally writes (nVariables, nFrames), but accept common variants:
    # (nFrames, nVariables), scalar/constant vectors, or an extra singleton dim.
    arr = _np.squeeze(arr)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        if n_names == 1:
            arr = arr.reshape(1, -1)
        elif arr.size == n_names:
            arr = arr.reshape(n_names, 1)
    elif arr.ndim == 2:
        if arr.shape[0] == n_names:
            pass
        elif arr.shape[1] == n_names:
            arr = arr.T
    else:
        matching_axes = [axis for axis, size in enumerate(arr.shape) if size == n_names]
        if matching_axes:
            arr = _np.moveaxis(arr, matching_axes[0], 0).reshape(n_names, -1)
        else:
            arr = arr.reshape(arr.shape[0], -1)

    out = {}
    if arr.ndim == 2 and arr.shape[0] == n_names:
        for name, vec in zip(names, arr):
            vec = _np.asarray(vec)
            # Register both the original/case-folded label and a compact key so
            # Monitor1, monitor_1, and "Monitor 1" resolve identically.
            for key in _nomad_label_keys(name):
                out.setdefault(key, vec)
    return out, names


def _nomad_total_steps(self):
    """Return the nominal number of angular points recorded by Nomad, if present."""
    for rel in ("data_scan/total_steps", "data_scan/actual_step"):
        v = _h5_scalar_value(_nomad_dataset(self, rel), None)
        if v is not None:
            try:
                iv = int(v)
                if iv > 0:
                    return iv
            except Exception:
                pass
    return 0


def _nomad_raw_variable_from_table(self, aliases):
    table, _labels = _nomad_scanned_table(self)
    for label in aliases:
        for key in _nomad_label_keys(label):
            vec = table.get(key)
            if vec is not None:
                return _np.asarray(vec).reshape(-1), label
    return None, None


def _nomad_values_repeat_in_groups(vec, group_size, nframes):
    try:
        arr = _np.asarray(vec, dtype=float).reshape(-1)
        group_size = int(group_size)
        if group_size <= 1 or len(arr) != int(nframes) or int(nframes) % group_size:
            return False
        arr = arr.reshape(int(nframes) // group_size, group_size)
        ref = arr[:, [0]]
        return bool(_np.allclose(arr, ref, equal_nan=True))
    except Exception:
        return False


def _nomad_detect_component_count(self):
    """Infer whether the raw Nomad frame stack looks like NR, 2-state NSF, or 4-state PNR."""
    raw = _nomad_detector_raw(self)
    if not isinstance(raw, _h5py.Dataset) or raw.ndim < 3:
        return 1, "No 3D detector stack was found."

    nframes = int(raw.shape[0])
    if nframes <= 1:
        return 1, "The detector stack has one frame."

    total_steps = _nomad_total_steps(self)
    if total_steps > 0:
        if nframes == total_steps:
            return 1, f"Detector frames ({nframes}) equal Nomad total_steps ({total_steps})."
        for n_components in (4, 2):
            if nframes == n_components * total_steps:
                return n_components, (
                    f"Detector frames ({nframes}) equal {n_components} x Nomad total_steps ({total_steps})."
                )

    # If total_steps is missing or inconclusive, use repeated th/tth values.
    for n_components in (4, 2):
        if nframes % n_components:
            continue
        for aliases in (_NOMAD_TH_ALIASES, _NOMAD_TTH_ALIASES):
            vec, label = _nomad_raw_variable_from_table(self, aliases)
            if vec is None:
                continue
            if _nomad_values_repeat_in_groups(vec, n_components, nframes):
                return n_components, (
                    f"Scanned variable '{label}' repeats in groups of {n_components} frames."
                )

    return 1, "No reliable repeated-frame pattern was detected."


def _nomad_unpack_config(self):
    detected_components, detected_reason = _nomad_detect_component_count(self)
    key = _nomad_file_key(self)
    stored = _NOMAD_UNPACK_CONFIG_BY_FILE.get(key)
    if stored is not None:
        cfg = dict(stored)
        cfg["detected_components"] = detected_components
        cfg["detected_reason"] = detected_reason
        return _nomad_normalize_unpack_config(cfg, detected_components, detected_reason)

    # Safe non-interactive default: use the detected mode.  GUI imports replace
    # this with a user-confirmed configuration before reduction/preview.
    return _nomad_normalize_unpack_config({
        "mode": _nomad_mode_from_n_components(detected_components),
        "source": "auto",
        "user_confirmed": False,
    }, detected_components, detected_reason)


def _nomad_component_order(self):
    return list(_nomad_unpack_config(self).get("order", ["uu"]))


def _nomad_component_count(self):
    return len(_nomad_component_order(self))


def _nomad_has_interleaved_spin_pairs(self):
    return _nomad_component_count(self) == 2


def _nomad_pol_offset(self, pol=None):
    order = _nomad_component_order(self)
    p = str(pol or order[0] if order else "uu").strip().lower()
    aliases = {
        "up": "uu", "spin_up": "uu", "spin-up": "uu", "spin up": "uu", "iplus": "uu", "i+": "uu",
        "down": "dd", "spin_down": "dd", "spin-down": "dd", "spin down": "dd", "iminus": "dd", "i-": "dd",
    }
    p = aliases.get(p, p)
    try:
        return order.index(p)
    except ValueError:
        return 0


def _nomad_npoints(self, pol=None):
    raw = _nomad_detector_raw(self)
    if isinstance(raw, _h5py.Dataset):
        nframes = int(raw.shape[0])
        n_components = _nomad_component_count(self)
        if n_components > 1:
            return len(range(_nomad_pol_offset(self, pol), nframes, n_components))
        return nframes
    steps = _nomad_total_steps(self)
    return int(steps) if steps else 0


def _nomad_prepare_variable(self, vec, pol=None):
    vec = _np.asarray(vec)
    if vec.ndim != 1:
        vec = vec.reshape(-1)

    raw = _nomad_detector_raw(self)
    n_components = _nomad_component_count(self)
    if n_components > 1 and isinstance(raw, _h5py.Dataset) and len(vec) == int(raw.shape[0]):
        return vec[_nomad_pol_offset(self, pol)::n_components]

    n = _nomad_npoints(self, pol)
    if n and len(vec) == 1:
        return _np.full(n, vec[0])
    return vec


def _nomad_unpack_summary(self):
    cfg = _nomad_unpack_config(self)
    raw = _nomad_detector_raw(self)
    nframes = int(raw.shape[0]) if isinstance(raw, _h5py.Dataset) else 0
    _table, labels = _nomad_scanned_table(self)
    order = list(cfg.get("order", ["uu"]))
    n_components = max(1, len(order))
    counts = {}
    for p in order:
        counts[p] = len(range(_nomad_pol_offset(self, p), nframes, n_components)) if nframes else 0
    return {
        "is_nomad": _nomad_is_nomad(self),
        "mode": cfg.get("mode", "none"),
        "mode_label": cfg.get("mode_label", _NOMAD_MODE_LABELS.get(cfg.get("mode", "none"), "No unpacking / NR")),
        "order": order,
        "n_components": n_components,
        "source": cfg.get("source", "auto"),
        "user_confirmed": bool(cfg.get("user_confirmed", False)),
        "detected_components": cfg.get("detected_components", n_components),
        "detected_reason": cfg.get("detected_reason", ""),
        "raw_frames": nframes,
        "total_steps": _nomad_total_steps(self),
        "points_per_component": counts,
        "frames_divisible_by_components": (nframes % n_components == 0) if nframes else True,
        "scanned_labels": list(labels),
    }


def _nomad_variable(self, name, pol=None):
    table, _labels = _nomad_scanned_table(self)
    vec = None
    for key in _nomad_label_keys(name):
        vec = table.get(key)
        if vec is not None:
            break
    if vec is None:
        return None
    return _nomad_prepare_variable(self, vec, pol)


def _nomad_find_variable(self, aliases, pol=None):
    for label in aliases:
        vec = _nomad_variable(self, label, pol)
        if vec is not None:
            return vec, label
    return None, None


def _nomad_scanned_variables(self, pol=None):
    """Return all Nomad scanned variables, split/broadcast as used by pySAred."""
    _table, labels = _nomad_scanned_table(self)
    out = {}
    for label in labels:
        vec = _nomad_variable(self, label, pol)
        if vec is not None:
            out[label] = vec
    return out


def _nomad_monitor_source(self, pol=None):
    mon, label = _nomad_find_variable(self, _NOMAD_MONITOR_ALIASES, pol)
    if mon is not None:
        return mon, "monitor", label

    mon, label = _nomad_find_variable(self, _NOMAD_TOTALSUM_ALIASES, pol)
    if mon is not None:
        return mon, "totalsum_fallback", label

    mon, label = _nomad_find_variable(self, _NOMAD_ROISUM_ALIASES, pol)
    if mon is not None:
        return mon, "roisum_fallback", label

    return _np.ones(_nomad_npoints(self, pol), dtype=float), "ones_fallback", None


def _nomad_clean_slit_values(values):
    """Return slit values as clean Python-style floats without float32 display noise.

    Nomad slit widths are stored as float32 in current files, so values such as
    0.2 can appear as 0.20000000298023224 when converted directly to Python
    float.  Rounding to 8 decimals is still far beyond the physical precision
    needed here and keeps DB matching/display stable.
    """
    try:
        arr = _np.asarray(values, dtype=float).reshape(-1)
        if arr.size == 0:
            return arr
        arr = _np.round(arr, 8)
        arr[_np.isclose(arr, 0.0, atol=1e-12)] = 0.0
        return arr.astype(float, copy=False)
    except Exception:
        return values


def _nomad_numeric_series_from_dataset(self, rel_path, pol=None, clean_slits=False):
    """Read a scalar or vector Nomad dataset as a 1D series for this component.

    Scalars and single-element datasets are broadcast to the number of angular
    points.  If a future Nomad writer stores frame-indexed slit values, the same
    user-selected unpacking order/stride used for detector frames is applied.
    """
    ds = _nomad_dataset(self, rel_path)
    if not isinstance(ds, _h5py.Dataset):
        return None
    try:
        vec = _np.asarray(ds[()], dtype=float).reshape(-1)
    except Exception:
        return None
    if vec.size == 0:
        return None

    raw = _nomad_detector_raw(self)
    n = _nomad_npoints(self, pol)

    # Per-frame values should be unpacked exactly like detector frames and
    # scanned variables.  Constant/single-value slit datasets are broadcast.
    if isinstance(raw, _h5py.Dataset) and vec.size == int(raw.shape[0]):
        vec = _np.asarray(_nomad_prepare_variable(self, vec, pol), dtype=float).reshape(-1)
    elif vec.size == 1 and n > 1:
        vec = _np.full(n, float(vec[0]), dtype=float)

    if clean_slits:
        vec = _nomad_clean_slit_values(vec)
    return _np.asarray(vec, dtype=float).reshape(-1)


def _nomad_constant_series(self, rel_path, pol=None):
    # Kept for duration/preset compatibility; now also accepts vector datasets.
    return _nomad_numeric_series_from_dataset(self, rel_path, pol, clean_slits=False)


def _nomad_slit_series(self, rel_path, pol=None):
    return _nomad_numeric_series_from_dataset(self, rel_path, pol, clean_slits=True)


def _nomad_monitor_message(self):
    if not _nomad_is_nomad(self):
        return ""
    _mon, source, label = _nomad_monitor_source(self, None)
    if source == "monitor":
        return ""
    if source == "totalsum_fallback":
        return (
            "Warning: Monitor1 was not found in this Nomad .nxs file under "
            "/entry0/data_scan/scanned_variables; pySAred is using "
            f"'{label}' as the monitor fallback for the current reduction."
        )
    if source == "roisum_fallback":
        return (
            "Warning: Monitor1 and totalsum were not found in this Nomad .nxs file under "
            "/entry0/data_scan/scanned_variables; pySAred is using "
            f"'{label}' as a last-resort monitor fallback for the current reduction."
        )
    return (
        "Warning: Monitor1, totalsum, and roisum were not found in this Nomad .nxs file under "
        "/entry0/data_scan/scanned_variables; pySAred will use 1 as a temporary monitor."
    )


# Keep references to the already safety-patched HDF5 methods and add Nomad in front.
_h5resolver_instrument_name_prev = H5Resolver.instrument_name
_h5resolver_th_list_prev = H5Resolver.th_list
_h5resolver_tth_list_prev = H5Resolver.tth_list
_h5resolver_slit_lists_prev = H5Resolver.slit_lists
_h5resolver_pol_list_prev = H5Resolver.pol_list
_h5resolver_detector_stack_prev = H5Resolver.detector_stack
_h5resolver_roi_prev = H5Resolver.roi
_h5resolver_monitor_and_time_prev = H5Resolver.monitor_and_time
_h5resolver_lineouts_prev = H5Resolver.lineouts


def _instrument_name_nomad(self):
    if _nomad_is_nomad(self):
        name = _h5_text_value(_nomad_dataset(self, "SUPERADAM/name")).strip()
        return name or "SuperADAM"
    return _h5resolver_instrument_name_prev(self)


def _th_list_nomad(self):
    if _nomad_is_nomad(self):
        th, _label = _nomad_find_variable(self, _NOMAD_TH_ALIASES, "uu")
        return _safe_list_like(th)
    return _h5resolver_th_list_prev(self)


def _tth_list_nomad(self):
    if _nomad_is_nomad(self):
        v, _label = _nomad_find_variable(self, _NOMAD_TTH_ALIASES, "uu")
        if v is None:
            th, _label = _nomad_find_variable(self, _NOMAD_TH_ALIASES, "uu")
            if th is not None:
                v = 2 * _np.asarray(th, dtype=float)
        return _safe_list_like(v)
    return _h5resolver_tth_list_prev(self)


def _slit_lists_nomad(self):
    if _nomad_is_nomad(self):
        s1 = _nomad_slit_series(self, "SUPERADAM/VirtualSlit/s1h_actual_width", "uu")
        s2 = _nomad_slit_series(self, "SUPERADAM/VirtualSlit/s2h_actual_width", "uu")
        return s1, s2
    return _h5resolver_slit_lists_prev(self)


def _pol_list_nomad(self):
    if _nomad_is_nomad(self):
        return _nomad_component_order(self)
    return _h5resolver_pol_list_prev(self)


def _detector_stack_nomad(self, pol=None):
    if _nomad_is_nomad(self):
        raw = _nomad_detector_raw(self)
        if not isinstance(raw, _h5py.Dataset):
            return None
        n_components = _nomad_component_count(self)
        return _H5InterleavedDetectorView(
            raw,
            offset=_nomad_pol_offset(self, pol),
            stride=n_components if n_components > 1 else 1,
            transpose_yx=True,
        )
    return _h5resolver_detector_stack_prev(self, pol)


def _roi_nomad(self, images_hw=None):
    if _nomad_is_nomad(self):
        vals = []
        for rel in (
            "SUPERADAM/Detector1/roi_y0",
            "SUPERADAM/Detector1/roi_y1",
            "SUPERADAM/Detector1/roi_x0",
            "SUPERADAM/Detector1/roi_x1",
        ):
            val = _h5_scalar_value(_nomad_dataset(self, rel), None)
            if val is None:
                vals = []
                break
            vals.append(int(_np.ceil(float(val))))
        if len(vals) == 4:
            return vals
    return _h5resolver_roi_prev(self, images_hw)


def _monitor_and_time_nomad(self, pol=None):
    if _nomad_is_nomad(self):
        mon, _source, _label = _nomad_monitor_source(self, pol)
        mon = _np.asarray(mon, dtype=float)

        sec, _label = _nomad_find_variable(self, _NOMAD_TIME_ALIASES, pol)
        if sec is None:
            sec = _nomad_constant_series(self, "duration", pol)
        if sec is None:
            sec = _nomad_constant_series(self, "preset", pol)
        if sec is None:
            sec = _np.ones_like(mon, dtype=float)
        sec = _np.asarray(sec, dtype=float)
        return mon, sec
    return _h5resolver_monitor_and_time_prev(self, pol)


def _lineouts_nomad(self, pol=None):
    if _nomad_is_nomad(self):
        # No separate PONOS/OSS lineouts are written by the current Nomad file.
        return None
    return _h5resolver_lineouts_prev(self, pol)


# Frame-aligned Nomad metadata. Device identities disambiguate duplicate labels.
def _nomad_scanned_columns(self):
    cached = getattr(self, '_nomad_columns_cache', None)
    if cached is not None:
        return cached
    data = _nomad_dataset(self, 'data_scan/scanned_variables/data')
    group = _nomad_dataset(self, 'data_scan/scanned_variables/variables_names')
    if not isinstance(data, _h5py.Dataset) or not isinstance(group, _h5py.Group):
        return []
    fields = {}
    for key in ('label', 'name', 'property', 'unit'):
        ds = group.get(key)
        fields[key] = [_h5_text_value(v).strip() for v in _np.asarray(ds).reshape(-1)] if isinstance(ds, _h5py.Dataset) else []
    n = max((len(v) for v in fields.values()), default=0)
    if not n:
        return []
    a = _np.asarray(data)
    if a.ndim > 2:
        a = _np.squeeze(a)
    if a.ndim == 1:
        a = a.reshape(1, -1) if n == 1 else a.reshape(n, 1)
    if a.ndim != 2:
        raise ValueError('Nomad scanned-variable data must be a two-dimensional table.')
    if a.shape[0] != n and a.shape[1] == n:
        a = a.T
    if a.shape[0] != n:
        raise ValueError('Nomad variable names do not match the scanned-variable table.')
    result = []
    for i, values in enumerate(a):
        row = {k: v[i] if i < len(v) else '' for k, v in fields.items()}
        row.update(index=i, values=_np.asarray(values).reshape(-1))
        result.append(row)
    self._nomad_columns_cache = result
    return result


def _nomad_scanned_table(self):
    columns = _nomad_scanned_columns(self)
    registered = {}
    for c in columns:
        for field in ('label', 'name'):
            for key in _nomad_label_keys(c[field]):
                registered.setdefault(key, {})[c['index']] = c['values']
    # An ambiguous bare label is deliberately not resolved to its first row.
    out = {k: next(iter(v.values())) for k, v in registered.items() if len(v) == 1}
    return out, [c['label'] for c in columns]


def _nomad_acquisition_info(self):
    cached = getattr(self, '_nomad_acquisition_cache', None)
    if cached is not None:
        return cached
    raw = _nomad_detector_raw(self)
    n = int(raw.shape[0]) if isinstance(raw, _h5py.Dataset) else 0
    columns = _nomad_scanned_columns(self)
    time, _ = _nomad_raw_variable_from_table(self, _NOMAD_TIME_ALIASES)
    excluded = []
    if time is not None and _np.asarray(time).size == n:
        time = _np.asarray(time, float)
        candidates = _np.isfinite(time) & (time == 0)
        counters = [c['values'] for c in columns if len(c['values']) == n and
                    any(_nomad_norm_label(c[k]).startswith(('monitor', 'totalcount', 'totalsum', 'roisum')) for k in ('label', 'name'))]
        for counter in counters:
            candidates &= _np.isfinite(counter) & (_np.asarray(counter) == 0)
        # A zero count is valid when exposure was recorded. Only explicit
        # zero-exposure placeholders with no recorded counts are omitted.
        for j in _np.flatnonzero(candidates):
            if not _np.any(raw[int(j)]):
                excluded.append(int(j))
    keep = _np.ones(n, bool)
    keep[excluded] = False
    info = dict(raw_frames=n, acquired_indices=_np.flatnonzero(keep), excluded_indices=_np.asarray(excluded, int))
    self._nomad_acquisition_cache = info
    return info


def _nomad_state_assignment(self):
    cached = getattr(self, '_nomad_states_cache', None)
    if cached is not None:
        return cached
    n = _nomad_acquisition_info(self)['raw_frames']
    indices = _nomad_acquisition_info(self)['acquired_indices']
    states, sources = [], []
    for i in (1, 2):
        matches = [c for c in _nomad_scanned_columns(self) if
                   _nomad_norm_label(c['name']) in (f'flipper{i}', f'flipperstate{i}') or
                   _nomad_norm_label(c['label']) in (f'state{i}', f'flipper{i}', f'flipperstate{i}')]
        if not matches:
            generic = [c for c in _nomad_scanned_columns(self) if _nomad_norm_label(c['label']) == 'state']
            matches = [generic[i-1]] if len(generic) == 2 else []
        if len(matches) != 1:
            info = dict(valid=False, reason=f'Flipper {i} state is missing or ambiguous.')
            self._nomad_states_cache = info
            return info
        c = matches[0]; v = _np.asarray(c['values'], float)
        if v.size == 1:
            v = _np.full(n, v[0])
        selected = v[indices] if v.size == n else _np.asarray([])
        if len(selected) != len(indices) or not len(indices) or not _np.all(_np.isfinite(selected)) or not _np.all((selected == 0) | (selected == 1)):
            info = dict(valid=False, reason=f'Flipper {i} has incomplete or nonbinary recorded states.')
            self._nomad_states_cache = info
            return info
        states.append(v)
        sources.append(dict(index=c['index'], label=c['label'], name=c['name']))
    labels = _np.full(n, '', dtype='<U2')
    labels[indices] = _np.asarray(['ud'[int(a)]+'ud'[int(b)] for a, b in zip(states[0][indices], states[1][indices])])
    order = [p for p in ('uu', 'dd', 'du', 'ud') if _np.any(labels[indices] == p)]
    info = dict(valid=True, reason='Recorded binary flipper states: 0=up, 1=down; first bit is incident, second is analysed.',
                labels=labels, order=order, columns=sources,
                sequence=list(dict.fromkeys(labels[indices].tolist())))
    self._nomad_states_cache = info
    return info


def _nomad_unpack_config(self):
    states = _nomad_state_assignment(self)
    if states['valid']:
        return dict(mode='recorded_states', mode_label='Recorded flipper states', order=states['order'],
                    n_components=len(states['order']), source='flipper_states', user_confirmed=True,
                    detected_components=len(states['order']), detected_reason=states['reason'])
    detected, reason = _nomad_detect_component_count(self)
    stored = _NOMAD_UNPACK_CONFIG_BY_FILE.get(_nomad_file_key(self))
    return _nomad_normalize_unpack_config(stored or dict(mode=_nomad_mode_from_n_components(detected), source='auto', user_confirmed=False), detected, reason)


def _nomad_frame_indices(self, pol=None):
    acquired = _nomad_acquisition_info(self)['acquired_indices']
    states = _nomad_state_assignment(self)
    order = _nomad_component_order(self)
    p = str(pol or order[0]).lower()
    p = {'up':'uu', 'down':'dd', 'i+':'uu', 'i-':'dd'}.get(p, p)
    if p not in order:
        p = order[0]
    if states['valid']:
        return acquired[states['labels'][acquired] == p]
    return acquired[acquired % len(order) == order.index(p)]


def _nomad_npoints(self, pol=None):
    return len(_nomad_frame_indices(self, pol))


def _nomad_prepare_variable(self, vec, pol=None):
    vec = _np.asarray(vec).reshape(-1)
    frames = _nomad_acquisition_info(self)['raw_frames']
    indices = _nomad_frame_indices(self, pol)
    if len(vec) == frames:
        return vec[indices]
    if len(vec) == 1:
        return _np.full(len(indices), vec[0])
    # Earlier writers sometimes recorded one shared motor value per spin group.
    components = _nomad_component_count(self)
    if not _nomad_state_assignment(self)['valid'] and components > 1 and len(vec) == (frames+components-1)//components:
        return vec[indices//components]
    return vec


def _nomad_unpack_summary(self):
    cfg = _nomad_unpack_config(self)
    acquisition = _nomad_acquisition_info(self)
    states = _nomad_state_assignment(self)
    order = cfg['order']; n = len(order)
    return dict(is_nomad=True, **cfg, raw_frames=acquisition['raw_frames'],
                acquired_frames=len(acquisition['acquired_indices']), excluded_unrecorded_frames=acquisition['excluded_indices'].tolist(),
                total_steps=_nomad_total_steps(self), points_per_component={p:len(_nomad_frame_indices(self,p)) for p in order},
                frames_divisible_by_components=len(acquisition['acquired_indices']) % n == 0,
                scanned_labels=[c['label'] for c in _nomad_scanned_columns(self)],
                flipper_state_columns=states.get('columns', []), recorded_state_order=states.get('sequence', []),
                state_detection_reason=states['reason'],
                channel_semantics='Recorded flipper configurations; interpretation as cross sections requires the appropriate polarizer/analyzer configuration.' if states['valid'] else 'User-confirmed legacy unpacking convention')


def _nomad_scanned_variables(self, pol=None):
    result = {}
    columns = _nomad_scanned_columns(self)
    for c in columns:
        name = c['label'] or c['name'] or f'variable_{c["index"]}'
        if sum(x['label'] == c['label'] for x in columns) > 1:
            name += ' ['+(c['name'] or str(c['index']))+']'
        result[name] = _nomad_prepare_variable(self, c['values'], pol)
    return result


def _nomad_slit_source(self, which, pol=None):
    columns = _nomad_scanned_columns(self)
    matches = [c for c in columns if _nomad_norm_label(c['name']) in (f's{which}h', f's{which}hg') and
               (_nomad_norm_label(c['property']) in ('', 'width', 'gap') or _nomad_norm_label(c['label']) == 'width')]
    if not matches:
        matches = [c for c in columns if _nomad_norm_label(c['label']) in (f's{which}h', f's{which}hg', f's{which}width')]
    if not matches:
        widths = [c for c in columns if _nomad_norm_label(c['label']) == 'width']
        if len(widths) == 2 and not any(_nomad_norm_label(c['name']) in ('s1h','s1hg','s2h','s2hg') for c in widths):
            matches = [widths[which-1]]
    if len(matches) > 1:
        raise ValueError(f'S{which} scanned slit width is ambiguous.')
    if matches:
        c = matches[0]
        unit=c['unit'].strip().lower()
        factors={'':1.,'mm':1.,'millimeter':1.,'millimetre':1.,'m':1000.,'um':.001,'µm':.001,'μm':.001}
        if unit not in factors:
            raise ValueError(f'S{which} slit width has unsupported unit {unit!r}; calibrated openings must be in mm.')
        values=_np.asarray(_nomad_prepare_variable(self,c['values'],pol),float)*factors[unit]
        return _nomad_clean_slit_values(values), dict(kind='per_frame_scanned_width', index=c['index'], label=c['label'], name=c['name'], source_unit=c['unit'] or 'mm', unit='mm')
    path=f'SUPERADAM/VirtualSlit/s{which}h_actual_width'
    return _nomad_numeric_series_from_dataset(self,path,pol,clean_slits=True),dict(kind='VirtualSlit_fallback', path=path, unit='mm')


def _nomad_slit_series(self, rel_path, pol=None):
    for which in (1, 2):
        if rel_path.endswith(f'/s{which}h_actual_width'):
            return _nomad_slit_source(self, which, pol)[0]
    return _nomad_numeric_series_from_dataset(self,rel_path,pol,clean_slits=True)


def _nomad_monitor_source(self, pol=None, channel=None):
    channel = channel or getattr(self, 'monitor_channel', 'Monitor1')
    aliases = _NOMAD_MONITOR_ALIASES if channel == 'Monitor1' else ('Monitor2', 'monitor_2', 'monitor 2', 'mon2')
    mon, label = _nomad_find_variable(self, aliases, pol)
    return (mon, 'monitor', label) if mon is not None else (None, 'missing', channel)


def _monitor_and_time_nomad(self, pol=None):
    if not _nomad_is_nomad(self):
        return _h5resolver_monitor_and_time_prev(self,pol)
    mon, _, _ = _nomad_monitor_source(self,pol)
    sec, _ = _nomad_find_variable(self,_NOMAD_TIME_ALIASES,pol)
    if sec is None:
        sec = first_non_none(_nomad_constant_series(self,'duration',pol),_nomad_constant_series(self,'preset',pol))
    return mon,sec


def _nomad_monitor_message(self):
    return ''  # Missing selected exposures are handled by quantitative validation.


def _detector_stack_nomad(self, pol=None):
    if not _nomad_is_nomad(self):
        return _h5resolver_detector_stack_prev(self,pol)
    raw = _nomad_detector_raw(self)
    return _H5InterleavedDetectorView(raw,transpose_yx=True,frame_indices=_nomad_frame_indices(self,pol)) if isinstance(raw,_h5py.Dataset) else None


class _H5InterleavedDetectorView:
    """Lazy detector view with one explicit native frame map for every channel."""
    def __init__(self,dataset,offset=0,stride=2,transpose_yx=False,frame_indices=None):
        self._dataset=dataset
        self._frames=_np.arange(offset,int(dataset.shape[0]),stride,dtype=int) if frame_indices is None else _np.asarray(frame_indices,dtype=int)
        self._transpose_yx=bool(transpose_yx)
        self._n=len(self._frames)
        self.shape=(self._n,int(dataset.shape[2]),int(dataset.shape[1])) if transpose_yx else (self._n,)+dataset.shape[1:]
        self.ndim=len(self.shape);self.dtype=dataset.dtype

    def __len__(self):
        return self._n

    def __getitem__(self,key):
        key=key if isinstance(key,tuple) else (key,)
        if not key:
            key=(slice(None),)
        first=key[0];mapped=self._frames[first]
        scalar=_np.ndim(mapped)==0
        spatial=list(key[1:])
        if self._transpose_yx:
            spatial += [slice(None)]*(2-len(spatial))
            spatial=[spatial[1],spatial[0]]
        if scalar:
            arr=self._dataset[(int(mapped),)+tuple(spatial)]
        else:
            mapped=_np.asarray(mapped).reshape(-1)
            unique,inverse=_np.unique(mapped,return_inverse=True)
            arr=_np.asarray(self._dataset[(unique,)+tuple(spatial)])[inverse]
        if self._transpose_yx and not any(isinstance(v,(int,_np.integer)) for v in spatial):
            arr=_np.swapaxes(arr,0 if scalar else 1,1 if scalar else 2)
        return arr

    def __array__(self,dtype=None,copy=None):
        a=self[:]
        return a.astype(dtype,copy=False) if dtype is not None else a


H5Resolver.is_nomad_nxs = _nomad_is_nomad
H5Resolver.nomad_unpack_config = _nomad_unpack_config
H5Resolver.nomad_unpack_summary = _nomad_unpack_summary
H5Resolver.nomad_variable = _nomad_variable
H5Resolver.nomad_scanned_variables = _nomad_scanned_variables
H5Resolver.nomad_monitor_source = _nomad_monitor_source
H5Resolver.nomad_monitor_message = _nomad_monitor_message
H5Resolver.instrument_name = _instrument_name_nomad
H5Resolver.th_list = _th_list_nomad
H5Resolver.tth_list = _tth_list_nomad
H5Resolver.slit_lists = _slit_lists_nomad
H5Resolver.pol_list = _pol_list_nomad
H5Resolver.detector_stack = _detector_stack_nomad
H5Resolver.roi = _roi_nomad
H5Resolver.monitor_and_time = _monitor_and_time_nomad
H5Resolver.lineouts = _lineouts_nomad
# --- END: Nomad NeXus (.nxs) support for SuperADAM ---



class Ui_MainWindow(QtWidgets.QMainWindow):

    def __create_element(self, object, geometry, objectName, text=None, font=None, placeholder=None, visible=None, stylesheet=None, checked=None, title=None, combo=None, enabled=None):

        object.setObjectName(objectName)

        if not geometry == [999, 999, 999, 999]: object.setGeometry(QtCore.QRect(geometry[0], geometry[1], geometry[2], geometry[3]))

        if not text == None: object.setText(text)
        if not title == None: object.setTitle(title)
        if not font == None: object.setFont(font)
        if not placeholder == None: object.setPlaceholderText(placeholder)
        if not visible == None: object.setVisible(visible)
        if not checked == None: object.setChecked(checked)
        if not enabled == None: object.setEnabled(enabled)

        if not stylesheet == None: object.setStyleSheet(stylesheet)

        if not combo == None:
            for i in combo: object.addItem(str(i))

    ##--> define user interface elements
    def setupUi(self, MainWindow):
        # To preserve original behavior set to True in order to skip first data point on export
        self.export_skip_first_point = True

        # Fonts
        font_headline = QtGui.QFont()
        font_headline.setPointSize(11 if platform.system() == 'Windows' else 12)
        font_headline.setBold(True)

        font_button = QtGui.QFont()
        font_button.setPointSize(10 if platform.system() == 'Windows' else 11)
        font_button.setBold(True)

        font_graphs = QtGui.QFont()
        font_graphs.setPixelSize(11 if platform.system() == 'Windows' else 12)
        font_graphs.setBold(False)

        font_ee = QtGui.QFont()
        font_ee.setPointSize(8 if platform.system() == 'Windows' else 10)
        font_ee.setBold(False)

        # Main Window
        MainWindow.setObjectName("MainWindow")
        MainWindow_size = [1180, 721] if platform.system() == 'Windows' else [1180, 701]
        MainWindow.resize(MainWindow_size[0], MainWindow_size[1])
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(MainWindow.sizePolicy().hasHeightForWidth())
        MainWindow.setSizePolicy(sizePolicy)
        # Allow the application window itself to fit on small laptop screens.
        # The full GUI content is kept scrollable via QScrollArea below.
        MainWindow.setMinimumSize(QtCore.QSize(700, 450))
        MainWindow.setTabShape(QtWidgets.QTabWidget.Rounded)
        MainWindow.setDockOptions(QtWidgets.QMainWindow.AllowNestedDocks|QtWidgets.QMainWindow.AllowTabbedDocks|QtWidgets.QMainWindow.AnimatedDocks)
        MainWindow.setWindowTitle("pySAred")

        # when we create .exe with pyinstaller, we need to store icon inside it. Then we find it inside unpacked temp directory.
        self.iconpath = ""  # no icon shipped
        MainWindow.setIconSize(QtCore.QSize(30, 30))
        self.centralwidget = QtWidgets.QWidget(MainWindow)
        self.centralwidget.setObjectName("centralwidget")
        # Keep the designed GUI workspace large enough that controls are not
        # crushed or hidden; small screens will access it through scrollbars.
        self.centralwidget.setMinimumSize(QtCore.QSize(1000, 650))

        # Block: .h5 files
        self.label_h5Scans = QtWidgets.QLabel(self.centralwidget)
        self.__create_element(self.label_h5Scans, [15, 5, 200, 20], "label_h5Scans", text=".h5 / .nxs files", font=font_headline, stylesheet="QLabel { color : blue; }")
        self.groupBox_data = QtWidgets.QGroupBox(self.centralwidget)
        self.__create_element(self.groupBox_data, [10, 11, 279, 667], "groupBox_data", font=font_ee)
        self.label_dataFiles = QtWidgets.QLabel(self.groupBox_data)
        self.__create_element(self.label_dataFiles, [10, 20, 121, 21], "label_dataFiles", text="Data", font=font_headline)
        self.tableWidget_scans = QtWidgets.QTableWidget(self.groupBox_data)
        self.__create_element(self.tableWidget_scans, [10, 45, 260, 342], "tableWidget_scans", font=font_ee)
        self.tableWidget_scans.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.tableWidget_scans.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.tableWidget_scans.setAutoScroll(True)
        self.tableWidget_scans.setEditTriggers(QtWidgets.QAbstractItemView.AllEditTriggers)
        self.tableWidget_scans.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.tableWidget_scans.setColumnCount(4)
        self.tableWidget_scans.setRowCount(0)
        headers_table_scans = ["Scan", "DB", "Scan_file_full_path"]
        for i in range(0,3):
            self.tableWidget_scans.setHorizontalHeaderItem(i, QtWidgets.QTableWidgetItem())
            self.tableWidget_scans.horizontalHeaderItem(i).setText(headers_table_scans[i])
        self.tableWidget_scans.horizontalHeader().setVisible(True)
        self.tableWidget_scans.verticalHeader().setVisible(False)
        self.tableWidget_scans.setColumnWidth(0, 200)
        self.tableWidget_scans.setColumnWidth(1, int(self.tableWidget_scans.width()) - int(self.tableWidget_scans.columnWidth(0)) - 2)
        self.tableWidget_scans.setColumnWidth(2, 0)
        self.pushButton_deleteScans = QtWidgets.QPushButton(self.groupBox_data)
        self.__create_element(self.pushButton_deleteScans, [10, 390, 81, 20], "pushButton_deleteScans", text="Delete scans", font=font_ee)
        self.pushButton_importScans = QtWidgets.QPushButton(self.groupBox_data)
        self.__create_element(self.pushButton_importScans, [189, 390, 81, 20], "pushButton_importScans", text="Import scans", font=font_ee)
        self.label_DB_files = QtWidgets.QLabel(self.groupBox_data)
        self.__create_element(self.label_DB_files, [10, 415, 191, 23], "label_DB_files", text="Direct Beam(s)", font=font_headline)
        self.checkBox_rearrangeDbAfter = QtWidgets.QCheckBox(self.groupBox_data)
        self.__create_element(self.checkBox_rearrangeDbAfter, [10, 435, 210, 20], "checkBox_rearrangeDbAfter", text="DB's were measured after the scans", font=font_ee)
        self.tableWidget_DB = QtWidgets.QTableWidget(self.groupBox_data)
        self.__create_element(self.tableWidget_DB, [10, 455, 260, 183], "tableWidget_DB", font=font_ee)
        self.tableWidget_DB.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.tableWidget_DB.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.tableWidget_DB.setAutoScroll(True)
        self.tableWidget_DB.setEditTriggers(QtWidgets.QAbstractItemView.AllEditTriggers)
        self.tableWidget_DB.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.tableWidget_DB.setColumnCount(2)
        self.tableWidget_DB.setRowCount(0)
        headers_table_db = ["Scan", "Path"]
        for i in range(0, 2):
            self.tableWidget_DB.setHorizontalHeaderItem(i, QtWidgets.QTableWidgetItem())
            self.tableWidget_DB.horizontalHeaderItem(i).setText(headers_table_db[i])
        self.tableWidget_DB.horizontalHeader().setVisible(False)
        self.tableWidget_DB.verticalHeader().setVisible(False)
        self.tableWidget_DB.setColumnWidth(0, self.tableWidget_DB.width())
        self.tableWidget_DB.setColumnWidth(1, 0)
        self.tableWidget_DB.setSortingEnabled(True)
        self.pushButton_deleteDB = QtWidgets.QPushButton(self.groupBox_data)
        self.__create_element(self.pushButton_deleteDB, [10, 640, 81, 20], "pushButton_deleteDB", text="Delete DB", font=font_ee)
        self.pushButton_importDB = QtWidgets.QPushButton(self.groupBox_data)
        self.__create_element(self.pushButton_importDB, [189, 640, 81, 20], "pushButton_importDB", text="Import DB", font=font_ee)

        # Block: Sample
        self.label_sample = QtWidgets.QLabel(self.centralwidget)
        self.__create_element(self.label_sample, [305, 5, 200, 20], "label_sample", text="Sample", font=font_headline, stylesheet="QLabel { color : blue; }")
        self.groupBox_sampleLen = QtWidgets.QGroupBox(self.centralwidget)
        self.__create_element(self.groupBox_sampleLen, [300, 11, 282, 102], "groupBox_sampleLen", font=font_ee)
        self.label_sampleLen = QtWidgets.QLabel(self.groupBox_sampleLen)
        self.__create_element(self.label_sampleLen, [10, 24, 131, 16], "label_sampleLen", text="Sample length (mm)", font=font_ee)
        self.lineEdit_sampleLen = QtWidgets.QLineEdit(self.groupBox_sampleLen)
        self.__create_element(self.lineEdit_sampleLen, [192, 22, 83, 21], "lineEdit_sampleLen", text="50")
        self.label_sampleShape = QtWidgets.QLabel(self.groupBox_sampleLen)
        self.__create_element(self.label_sampleShape, [10, 48, 131, 16], "label_sampleShape", text="Sample shape", font=font_ee)
        self.comboBox_sampleShape = QtWidgets.QComboBox(self.groupBox_sampleLen)
        self.__create_element(self.comboBox_sampleShape, [132, 46, 143, 21], "comboBox_sampleShape", font=font_ee, combo=["Segment / Rectangle / Square", "Disk / Ellipse", "Square rotated by 45° / Diamond"])
        self.label_sampleDy = QtWidgets.QLabel(self.groupBox_sampleLen)
        self.__create_element(self.label_sampleDy, [10, 72, 171, 16], "label_sampleDy", text="Transverse size D_y (mm)", font=font_ee, visible=False)
        self.lineEdit_sampleDy = QtWidgets.QLineEdit(self.groupBox_sampleLen)
        self.__create_element(self.lineEdit_sampleDy, [192, 70, 83, 21], "lineEdit_sampleDy", text="50", visible=False)

        # Block: Reductions and Instrument settings
        self.label_reductions = QtWidgets.QLabel(self.centralwidget)
        self.__create_element(self.label_reductions, [305, 65, 200, 16], "label_reductions", text="Reductions", font=font_headline, stylesheet="QLabel { color : blue; }")
        self.tabWidget_reductions = QtWidgets.QTabWidget(self.centralwidget)
        self.__create_element(self.tabWidget_reductions, [300, 87, 281, 226], "tabWidget_reductions", font=font_ee)
        self.tabWidget_reductions.setTabPosition(QtWidgets.QTabWidget.North)
        self.tabWidget_reductions.setTabShape(QtWidgets.QTabWidget.Rounded)
        self.tabWidget_reductions.setElideMode(QtCore.Qt.ElideNone)

        # Tab: Reductions
        self.tab_reductions = QtWidgets.QWidget()
        self.tab_reductions.setObjectName("tab_reductions")
        self.checkBox_reductions_divideByMonitorOrTime = QtWidgets.QCheckBox(self.tab_reductions)
        self.__create_element(self.checkBox_reductions_divideByMonitorOrTime, [10, 10, 131, 18], "checkBox_reductions_divideByMonitorOrTime", font=font_ee, text="Divide by")
        self.comboBox_reductions_divideByMonitorOrTime = QtWidgets.QComboBox(self.tab_reductions)
        self.__create_element(self.comboBox_reductions_divideByMonitorOrTime, [80, 9, 70, 20], "comboBox_reductions_divideByMonitorOrTime", font=font_ee, combo=["monitor", "time"])
        self.checkBox_reductions_normalizeByDB = QtWidgets.QCheckBox(self.tab_reductions)
        self.__create_element(self.checkBox_reductions_normalizeByDB, [10, 35, 181, 18], "checkBox_reductions_normalizeByDB", text="Normalize by direct beam", font=font_ee)
        # User will need Attenuator only with DB. Otherwice I hide this option and replace with Scale factor
        self.checkBox_reductions_attenuatorDB = QtWidgets.QCheckBox(self.tab_reductions)
        self.__create_element(self.checkBox_reductions_attenuatorDB, [10, 60, 161, 18], "checkBox_reductions_attenuatorDB", text="Direct beam attenuator", font=font_ee, checked=True, visible=False)
        self.lineEdit_reductions_attenuatorDB = QtWidgets.QLineEdit(self.tab_reductions)
        self.__create_element(self.lineEdit_reductions_attenuatorDB, [30, 85, 221, 20], "lineEdit_reductions_subtractBkg_Skip", text="", font=font_ee, placeholder="Attenuator correction factor [default 10]", visible=False)
        self.checkBox_reductions_scaleFactor = QtWidgets.QCheckBox(self.tab_reductions)
        self.__create_element(self.checkBox_reductions_scaleFactor, [10, 60, 161, 18], "checkBox_reductions_scaleFactor", text="Scale factor", font=font_ee, checked=False)
        self.lineEdit_reductions_scaleFactor = QtWidgets.QLineEdit(self.tab_reductions)
        self.__create_element(self.lineEdit_reductions_scaleFactor, [30, 85, 221, 20], "lineEdit_reductions_scaleFactor", text="",  font=font_ee, placeholder="Divide reflectivity curve by [default 10]")
        self.checkBox_reductions_subtractBkg = QtWidgets.QCheckBox(self.tab_reductions)
        self.__create_element(self.checkBox_reductions_subtractBkg, [10, 115, 231, 18], "checkBox_reductions_subtractBkg", text="Subtract background (using 1 ROI)", font=font_ee)
        self.lineEdit_reductions_subtractBkg_Skip = QtWidgets.QLineEdit(self.tab_reductions)
        self.__create_element(self.lineEdit_reductions_subtractBkg_Skip, [30, 140, 221, 20], "lineEdit_reductions_subtractBkg_Skip", text="", font=font_ee, placeholder="Skip background corr. at Qz < [default 0]")
        self.checkBox_reductions_overilluminationCorr = QtWidgets.QCheckBox(self.tab_reductions)
        self.__create_element(self.checkBox_reductions_overilluminationCorr, [10, 170, 181, 18], "checkBox_reductions_overilluminationCorr", text="Overillumination correction", font=font_ee)
        self.tabWidget_reductions.addTab(self.tab_reductions, "")
        self.tabWidget_reductions.setTabText(0, "Reductions")

        # Tab: Instrument settings
        self.tab_instrumentSettings = QtWidgets.QWidget()
        self.tab_instrumentSettings.setObjectName("tab_instrumentSettings")
        self.label_instrument_wavelength = QtWidgets.QLabel(self.tab_instrumentSettings)
        self.__create_element(self.label_instrument_wavelength, [10, 10, 111, 16], "label_instrument_wavelength", text="Wavelength (A)", font=font_ee)
        self.lineEdit_instrument_wavelength = QtWidgets.QLineEdit(self.tab_instrumentSettings)
        self.__create_element(self.lineEdit_instrument_wavelength, [225, 10, 41, 18], "lineEdit_instrument_wavelength", font=font_ee, text="5.183")
        self.label_instrument_wavelengthResolution = QtWidgets.QLabel(self.tab_instrumentSettings)
        self.__create_element(self.label_instrument_wavelengthResolution, [10, 33, 271, 16], "label_instrument_wavelengthResolution", text="Wavelength resolution (d_lambda/lambda)", font=font_ee)
        self.lineEdit_instrument_wavelengthResolution = QtWidgets.QLineEdit(self.tab_instrumentSettings)
        self.__create_element(self.lineEdit_instrument_wavelengthResolution, [225, 33, 41, 18], "lineEdit_instrument_wavelengthResolution", font=font_ee, text="0.004")
        self.label_instrument_distanceS1ToSample = QtWidgets.QLabel(self.tab_instrumentSettings)
        self.__create_element(self.label_instrument_distanceS1ToSample, [10, 56, 241, 16], "label_instrument_distanceS1ToSample", font=font_ee, text="Mono_slit to Samplle distance (mm)")
        self.lineEdit_instrument_distanceS1ToSample = QtWidgets.QLineEdit(self.tab_instrumentSettings)
        self.__create_element(self.lineEdit_instrument_distanceS1ToSample, [225, 56, 41, 18], "lineEdit_instrument_distanceS1ToSample", font=font_ee, text="2300")
        self.label_instrument_distanceS2ToSample = QtWidgets.QLabel(self.tab_instrumentSettings)
        self.__create_element(self.label_instrument_distanceS2ToSample, [10, 79, 241, 16], "label_instrument_distanceS2ToSample", font=font_ee, text="Sample_slit to Sample distance (mm)")
        self.lineEdit_instrument_distanceS2ToSample = QtWidgets.QLineEdit(self.tab_instrumentSettings)
        self.__create_element(self.lineEdit_instrument_distanceS2ToSample, [225, 79, 41, 18], "lineEdit_instrument_distanceS2ToSample", font=font_ee, text="290")
        self.label_instrument_distanceSampleToDetector = QtWidgets.QLabel(self.tab_instrumentSettings)
        self.__create_element(self.label_instrument_distanceSampleToDetector, [10, 102, 241, 16], "label_instrument_distanceSampleToDetector", font=font_ee, text="Sample to Detector distance (mm)")
        self.lineEdit_instrument_distanceSampleToDetector = QtWidgets.QLineEdit(self.tab_instrumentSettings)
        self.__create_element(self.lineEdit_instrument_distanceSampleToDetector, [225, 102, 41, 18], "lineEdit_instrument_distanceSampleToDetector", font=font_ee, text="2500")
        self.label_instrument_sampleCurvature = QtWidgets.QLabel(self.tab_instrumentSettings)
        self.__create_element(self.label_instrument_sampleCurvature, [10, 152, 241, 16], "label_instrument_sampleCurvature", font=font_ee, text="Sample curvature (in ROI) (SFM) (rad)")
        self.lineEdit_instrument_sampleCurvature = _PrecisionLineEdit(self.tab_instrumentSettings)
        self.__create_element(self.lineEdit_instrument_sampleCurvature, [225, 152, 41, 18], "lineEdit_instrument_sampleCurvature", font=font_ee, text="0")
        self.label_instrument_offsetFull = QtWidgets.QLabel(self.tab_instrumentSettings)
        self.__create_element(self.label_instrument_offsetFull, [10, 175, 241, 16], "label_instrument_offsetFull", font=font_ee, text="Sample angle offset (th - deg)")
        self.lineEdit_instrument_offsetFull = QtWidgets.QLineEdit(self.tab_instrumentSettings)
        self.__create_element(self.lineEdit_instrument_offsetFull, [225, 175, 41, 18], "lineEdit_instrument_offsetFull", font=font_ee, text="0")
        self.tabWidget_reductions.addTab(self.tab_instrumentSettings, "")
        self.tabWidget_reductions.setTabText(1, "Instrument / Corrections")

        # Tab: Export options
        self.tab_exportOptions = QtWidgets.QWidget()
        self.tab_exportOptions.setObjectName("tab_exportOptions")
        self.checkBox_export_addResolutionColumn = QtWidgets.QCheckBox(self.tab_exportOptions)
        self.__create_element(self.checkBox_export_addResolutionColumn, [10, 10, 260, 18], "checkBox_export_addResolutionColumn", text="Include ang. resolution column in the output file", font=font_ee, checked=True)
        self.checkBox_export_resolutionLikeSared = QtWidgets.QCheckBox(self.tab_exportOptions)
        self.__create_element(self.checkBox_export_resolutionLikeSared, [10, 35, 250, 18], "checkBox_export_resolutionLikeSared", text="Use original 'Sared' way for ang. resolution calc.", font=font_ee, checked=False)
        self.checkBox_export_removeZeros = QtWidgets.QCheckBox(self.tab_exportOptions)
        self.__create_element(self.checkBox_export_removeZeros, [10, 60, 250, 18], "checkBox_export_removeZeros", text="Remove zeros from reduced files", font=font_ee, checked=False)
        self.label_export_angle = QtWidgets.QLabel(self.tab_exportOptions)
        self.__create_element(self.label_export_angle, [10, 85, 70, 18], "label_export_angle", font=font_ee, text="Export angle:")
        self.comboBox_export_angle = QtWidgets.QComboBox(self.tab_exportOptions)
        self.__create_element(self.comboBox_export_angle, [85, 84, 70, 20], "comboBox_export_angle", font=font_ee, combo=["Qz", "Degrees", "Radians"])
        self.tabWidget_reductions.addTab(self.tab_exportOptions, "")
        self.tabWidget_reductions.setTabText(2, "Export")

        # Block: Save reduced files at
        self.label_saveAt = QtWidgets.QLabel(self.centralwidget)
        self.__create_element(self.label_saveAt, [305, 320, 200, 20], "label_saveAt", font=font_headline, text="Save reduced files at", stylesheet="QLabel { color : blue; }")
        self.groupBox_saveAt = QtWidgets.QGroupBox(self.centralwidget)
        self.__create_element(self.groupBox_saveAt, [299, 325, 282, 48], "groupBox_saveAt", font=font_ee, title="")
        self.lineEdit_saveAt = QtWidgets.QLineEdit(self.groupBox_saveAt)
        self.__create_element(self.lineEdit_saveAt, [10, 22, 225, 22], "lineEdit_saveAt", font=font_ee, text=self.dir_current)
        self.toolButton_saveAt = QtWidgets.QToolButton(self.groupBox_saveAt)
        self.__create_element(self.toolButton_saveAt, [248, 22, 27, 22], "toolButton_saveAt", font=font_ee, text="...")

        # Button: Clear
        self.pushButton_clear = QtWidgets.QPushButton(self.centralwidget)
        self.__create_element(self.pushButton_clear, [300, 380, 88, 30], "pushButton_clear", font=font_button, text="Clear all")

        # Button: Reduce all
        self.pushButton_reduceAll = QtWidgets.QPushButton(self.centralwidget)
        self.__create_element(self.pushButton_reduceAll, [493, 380, 88, 30], "pushButton_reduceAll", font=font_button, text="Reduce all")

        # Block: Recheck following files in SFM
        self.label_recheckFilesInSFM = QtWidgets.QLabel(self.centralwidget)
        self.__create_element(self.label_recheckFilesInSFM, [305, 490, 250, 20], "label_recheckFilesInSFM", font=font_headline, text="Recheck following files in SFM", stylesheet="QLabel { color : blue; }")
        self.groupBox_recheckFilesInSFM = QtWidgets.QGroupBox(self.centralwidget)
        self.__create_element(self.groupBox_recheckFilesInSFM, [299, 500, 282, 178], "groupBox_recheckFilesInSFM", font=font_ee, title="")
        self.listWidget_recheckFilesInSFM = QtWidgets.QListWidget(self.groupBox_recheckFilesInSFM)
        self.__create_element(self.listWidget_recheckFilesInSFM, [10, 27, 262, 143], "listWidget_recheckFilesInSFM")

        # Block: Single File Mode
        self.label_SFM = QtWidgets.QLabel(self.centralwidget)
        self.__create_element(self.label_SFM, [596, 5, 200, 20], "label_SFM", font=font_headline, text="Single File Mode (SFM)", stylesheet="QLabel { color : blue; }")
        self.groupBox_SFM_scan = QtWidgets.QGroupBox(self.centralwidget)
        self.__create_element(self.groupBox_SFM_scan, [591, 11, 472, 47 ], "groupBox_SFM_scan", font=font_ee)
        self.label_SFM_scan = QtWidgets.QLabel(self.groupBox_SFM_scan)
        self.__create_element(self.label_SFM_scan, [10, 24, 47, 16], "label_SFM_scan", font=font_ee, text="Scan")
        self.comboBox_SFM_scan = QtWidgets.QComboBox(self.groupBox_SFM_scan)
        self.__create_element(self.comboBox_SFM_scan, [40, 22, 300, 21], "comboBox_SFM_scan", font=font_ee)
        self.label_SFM_DB = QtWidgets.QLabel(self.groupBox_SFM_scan)
        self.__create_element(self.label_SFM_DB, [360, 24, 20, 16], "label_SFM_DB", font=font_ee, text="DB")
        self.comboBox_SFM_DB = QtWidgets.QComboBox(self.groupBox_SFM_scan)
        self.__create_element(self.comboBox_SFM_DB, [380, 22, 85, 21], "comboBox_SFM_DB", font=font_ee)
        pg.setConfigOption('background', (255, 255, 255))
        pg.setConfigOption('foreground', 'k')

        # Button: Reduce SFM
        self.pushButton_reduceSFM = QtWidgets.QPushButton(self.centralwidget)
        self.__create_element(self.pushButton_reduceSFM, [1070, 28, 100, 31], "pushButton_reduceSFM", font=font_button, text="Reduce SFM")

        # Block: Detector Images and Reflectivity preview
        self.tabWidget_SFM = QtWidgets.QTabWidget(self.centralwidget)
        self.__create_element(self.tabWidget_SFM, [592, 65, 578, 613], "tabWidget_SFM", font=font_ee)

        # Tab: Detector images
        linedit_size_X = 30
        linedit_size_Y = 18
        self.tab_SFM_detectorImage = QtWidgets.QWidget()
        self.tab_SFM_detectorImage.setObjectName("tab_SFM_detectorImage")
        self.graphicsView_SFM_detectorImage_roi = pg.PlotWidget(self.tab_SFM_detectorImage, viewBox=pg.ViewBox())
        self.__create_element(self.graphicsView_SFM_detectorImage_roi, [0, 450, 577, 90], "graphicsView_SFM_detectorImage_roi")
        self.graphicsView_SFM_detectorImage_roi.hideAxis("left")
        self.graphicsView_SFM_detectorImage_roi.getAxis("bottom").setTickFont(font_graphs)
        self.graphicsView_SFM_detectorImage_roi.getAxis("bottom").setStyle(tickTextOffset=10)
        self.graphicsView_SFM_detectorImage_roi.setMouseEnabled(y=False)
        self.graphicsView_SFM_detectorImage = pg.ImageView(self.tab_SFM_detectorImage, view=pg.PlotItem(viewBox=pg.ViewBox()))
        self.graphicsView_SFM_detectorImage.setGeometry(QtCore.QRect(0, 30, 577, 510))
        self.graphicsView_SFM_detectorImage.setObjectName("graphicsView_SFM_detectorImage")
        self.graphicsView_SFM_detectorImage.ui.histogram.hide()
        self.graphicsView_SFM_detectorImage.ui.menuBtn.hide()
        self.graphicsView_SFM_detectorImage.ui.roiBtn.hide()
        self.graphicsView_SFM_detectorImage.view.showAxis("left", False)
        self.graphicsView_SFM_detectorImage.view.showAxis("bottom", False)
        self.graphicsView_SFM_detectorImage.view.getViewBox().setXLink(self.graphicsView_SFM_detectorImage_roi)
        self.label_SFM_detectorImage_polarisation = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_polarisation, [180, 7, 60, 16], "label_SFM_detectorImage_polarisation", font=font_ee, text="Polarisation")
        self.comboBox_SFM_detectorImage_polarisation = QtWidgets.QComboBox(self.tab_SFM_detectorImage)
        self.__create_element(self.comboBox_SFM_detectorImage_polarisation, [240, 5, 40, 20], "comboBox_SFM_detectorImage_polarisation", font=font_ee)
        self.label_SFM_detectorImage_colorScheme = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_colorScheme, [295, 7, 60, 16], "label_SFM_detectorImage_colorScheme", font=font_ee, text="Colors")
        self.comboBox_SFM_detectorImage_colorScheme = QtWidgets.QComboBox(self.tab_SFM_detectorImage)
        self.__create_element(self.comboBox_SFM_detectorImage_colorScheme, [330, 5, 90, 20], "comboBox_SFM_detectorImage_colorScheme", font=font_ee, combo=["Green / Blue", "White / Black"])
        self.label_SFM_detectorImage_cursor = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_cursor, [430, 7, 40, 16], "label_SFM_detectorImage_cursor", font=font_ee, text="Cursor")
        self.horizontalSlider_SFM_detectorImage_index = QtWidgets.QSlider(self.tab_SFM_detectorImage)
        self.__create_element(self.horizontalSlider_SFM_detectorImage_index, [475, 5, 90, 20], "horizontalSlider_SFM_detectorImage_index")
        self.horizontalSlider_SFM_detectorImage_index.setOrientation(QtCore.Qt.Horizontal);self.horizontalSlider_SFM_detectorImage_index.setMinimumWidth(135)
        self.horizontalSlider_SFM_detectorImage_index.setMinimum(0)
        self.horizontalSlider_SFM_detectorImage_index.setMaximum(0)
        self.horizontalSlider_SFM_detectorImage_index.setSingleStep(1)
        self.horizontalSlider_SFM_detectorImage_index.setPageStep(1)
        self.horizontalSlider_SFM_detectorImage_index.setTracking(True)
        self.label_SFM_detectorImage_incidentAngle = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_incidentAngle, [570, 7, 100, 16], "label_SFM_detectorImage_incidentAngle", font=font_ee, text="Incident ang. (deg)")
        self.comboBox_SFM_detectorImage_incidentAngle = QtWidgets.QComboBox(self.tab_SFM_detectorImage)
        self.__create_element(self.comboBox_SFM_detectorImage_incidentAngle, [670, 5, 65, 20], "comboBox_SFM_detectorImage_incidentAngle", font=font_ee)
        self.pushButton_SFM_detectorImage_showIntegratedRoi = QtWidgets.QPushButton(self.tab_SFM_detectorImage)
        self.__create_element(self.pushButton_SFM_detectorImage_showIntegratedRoi, [745, 5, 120, 20], "pushButton_SFM_detectorImage_showIntegratedRoi", font=font_ee, text="Integrated ROI")
        self.label_SFM_detectorImage_roi = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_roi, [10, 545, 31, 16], "label_SFM_detectorImage_roi", font=font_ee, text="ROI (")
        self.checkBox_SFM_detectorImage_lockRoi = QtWidgets.QCheckBox(self.tab_SFM_detectorImage)
        self.__create_element(self.checkBox_SFM_detectorImage_lockRoi, [38, 545, 50, 16], "checkBox_SFM_detectorImage_lockRoi", text="lock):", font=font_ee)
        self.label_SFM_detectorImage_roiX_left = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_roiX_left, [85, 545, 51, 16], "label_SFM_detectorImage_roiX_left", font=font_ee, text="left")
        self.lineEdit_SFM_detectorImage_roiX_left = QtWidgets.QLineEdit(self.tab_SFM_detectorImage)
        self.__create_element(self.lineEdit_SFM_detectorImage_roiX_left, [115, 544, linedit_size_X, linedit_size_Y], "lineEdit_SFM_detectorImage_roiX_left", font=font_ee)
        self.label_SFM_detectorImage_roiX_right = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_roiX_right, [85, 565, 51, 16], "label_SFM_detectorImage_roiX_right", font=font_ee, text="right")
        self.lineEdit_SFM_detectorImage_roiX_right = QtWidgets.QLineEdit(self.tab_SFM_detectorImage)
        self.__create_element(self.lineEdit_SFM_detectorImage_roiX_right, [115, 564, linedit_size_X, linedit_size_Y], "lineEdit_SFM_detectorImage_roiX_right", font=font_ee)
        self.label_SFM_detectorImage_roiY_bottom = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_roiY_bottom, [155, 545, 51, 16], "label_SFM_detectorImage_roiY_bottom", font=font_ee, text="bottom")
        self.lineEdit_SFM_detectorImage_roiY_bottom = QtWidgets.QLineEdit(self.tab_SFM_detectorImage)
        self.__create_element(self.lineEdit_SFM_detectorImage_roiY_bottom, [195, 544, linedit_size_X, linedit_size_Y], "lineEdit_SFM_detectorImage_roiY_bottom", font=font_ee)
        self.label_SFM_detectorImage_roiY_top = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_roiY_top, [155, 565, 51, 16], "label_SFM_detectorImage_roiY_top", font=font_ee, text="top")
        self.lineEdit_SFM_detectorImage_roiY_top = QtWidgets.QLineEdit(self.tab_SFM_detectorImage)
        self.__create_element(self.lineEdit_SFM_detectorImage_roiY_top, [195, 564, linedit_size_X, linedit_size_Y], "lineEdit_SFM_detectorImage_roiY_top", font=font_ee)
        self.label_SFM_detectorImage_roi_bkg = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_roi_bkg, [245, 545, 47, 16], "label_SFM_detectorImage_roi_bkg", font=font_ee, text="BKG:")
        self.label_SFM_detectorImage_roi_bkgX_left = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_roi_bkgX_left, [270, 545, 51, 16], "label_SFM_detectorImage_roi_bkgX_left", font=font_ee, text="left")
        self.lineEdit_SFM_detectorImage_roi_bkgX_left = QtWidgets.QLineEdit(self.tab_SFM_detectorImage)
        self.__create_element(self.lineEdit_SFM_detectorImage_roi_bkgX_left, [300, 544, linedit_size_X, linedit_size_Y], "lineEdit_SFM_detectorImage_roi_bkgX_left", font=font_ee, enabled=False, stylesheet="color:rgb(0,0,0)")
        self.label_SFM_detectorImage_roi_bkgX_right = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_roi_bkgX_right, [270, 565, 51, 16], "label_SFM_detectorImage_roi_bkgX_right", font=font_ee, text="right")
        self.lineEdit_SFM_detectorImage_roi_bkgX_right = QtWidgets.QLineEdit(self.tab_SFM_detectorImage)
        self.__create_element(self.lineEdit_SFM_detectorImage_roi_bkgX_right, [300, 564, linedit_size_X, linedit_size_Y], "lineEdit_SFM_detectorImage_roi_bkgX_right", font=font_ee)
        self.label_SFM_detectorImage_time = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_time, [350, 545, 71, 16], "label_SFM_detectorImage_time", font=font_ee, text="Time (s):")
        self.lineEdit_SFM_detectorImage_time = QtWidgets.QLineEdit(self.tab_SFM_detectorImage)
        self.__create_element(self.lineEdit_SFM_detectorImage_time, [400, 544, linedit_size_X, linedit_size_Y], "lineEdit_SFM_detectorImage_time", font=font_ee, enabled=False, stylesheet="color:rgb(0,0,0)")
        self.label_SFM_detectorImage_slits = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_slits, [450, 545, 51, 16], "label_SFM_detectorImage_slits", font=font_ee, text="Slits (mm):")
        self.label_SFM_detectorImage_slits_s1hg = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_slits_s1hg, [505, 545, 41, 16], "label_SFM_detectorImage_slits_s1hg", font=font_ee, text="s1hg")
        self.lineEdit_SFM_detectorImage_slits_s1hg = QtWidgets.QLineEdit(self.tab_SFM_detectorImage)
        self.__create_element(self.lineEdit_SFM_detectorImage_slits_s1hg, [535, 544, linedit_size_X, linedit_size_Y], "lineEdit_SFM_detectorImage_slits_s1hg", font=font_ee, enabled=False, stylesheet="color:rgb(0,0,0)")
        self.label_SFM_detectorImage_slits_s2hg = QtWidgets.QLabel(self.tab_SFM_detectorImage)
        self.__create_element(self.label_SFM_detectorImage_slits_s2hg, [505, 565, 30, 16], "label_SFM_detectorImage_slits_s2hg", font=font_ee, text="s2hg")
        self.lineEdit_SFM_detectorImage_slits_s2hg = QtWidgets.QLineEdit(self.tab_SFM_detectorImage)
        self.__create_element(self.lineEdit_SFM_detectorImage_slits_s2hg, [535, 564, linedit_size_X, linedit_size_Y], "lineEdit_SFM_detectorImage_slits_s2hg", font=font_ee, enabled=False, stylesheet="color:rgb(0,0,0)")
        self.tabWidget_SFM.addTab(self.tab_SFM_detectorImage, "")
        self.tabWidget_SFM.setTabText(self.tabWidget_SFM.indexOf(self.tab_SFM_detectorImage), "Detector Image")

        # Tab: Reflectivity preview
        self.tab_SFM_reflectivityPreview = QtWidgets.QWidget()
        self.tab_SFM_reflectivityPreview.setObjectName("tabreflectivity_preview")
        self.graphicsView_SFM_reflectivityPreview = pg.PlotWidget(self.tab_SFM_reflectivityPreview)
        self.__create_element(self.graphicsView_SFM_reflectivityPreview, [0, 20, 577, 540], "graphicsView_SFM_reflectivityPreview")
        self.graphicsView_SFM_reflectivityPreview.getAxis("bottom").setTickFont(font_graphs)
        self.graphicsView_SFM_reflectivityPreview.getAxis("bottom").setStyle(tickTextOffset=10)
        self.graphicsView_SFM_reflectivityPreview.getAxis("left").setTickFont(font_graphs)
        self.graphicsView_SFM_reflectivityPreview.getAxis("left").setStyle(tickTextOffset=10)
        self.graphicsView_SFM_reflectivityPreview.showAxis("top")
        self.graphicsView_SFM_reflectivityPreview.getAxis("top").setTicks([])
        self.graphicsView_SFM_reflectivityPreview.showAxis("right")
        self.graphicsView_SFM_reflectivityPreview.getAxis("right").setTicks([])
        self.checkBox_SFM_reflectivityPreview_showOverillumination = QtWidgets.QCheckBox(self.tab_SFM_reflectivityPreview)
        self.__create_element(self.checkBox_SFM_reflectivityPreview_showOverillumination, [10, 6, 140, 18], "checkBox_SFM_reflectivityPreview_showOverillumination", text="Show Overillumination", font=font_ee)
        self.checkBox_SFM_reflectivityPreview_showZeroLevel = QtWidgets.QCheckBox(self.tab_SFM_reflectivityPreview)
        self.__create_element(self.checkBox_SFM_reflectivityPreview_showZeroLevel, [150, 6, 150, 18], "checkBox_SFM_reflectivityPreview_showZeroLevel", text="Show Zero level", font=font_ee)
        self.label_SFM_reflectivityPreview_view_reflectivity = QtWidgets.QLabel(self.tab_SFM_reflectivityPreview)
        self.__create_element(self.label_SFM_reflectivityPreview_view_reflectivity, [320, 7, 100, 16], "label_SFM_reflectivityPreview_view_reflectivity", text="View: Reflectivity", font=font_ee)
        self.comboBox_SFM_reflectivityPreview_view_reflectivity = QtWidgets.QComboBox(self.tab_SFM_reflectivityPreview)
        self.__create_element(self.comboBox_SFM_reflectivityPreview_view_reflectivity, [410, 5, 50, 20], "comboBox_SFM_reflectivityPreview_view_reflectivity", font=font_ee, combo=["Log", "Lin"])
        self.label_SFM_reflectivityPreview_view_angle = QtWidgets.QLabel(self.tab_SFM_reflectivityPreview)
        self.__create_element(self.label_SFM_reflectivityPreview_view_angle, [470, 7, 50, 16], "label_SFM_reflectivityPreview_view_angle", text="vs Angle", font=font_ee)
        self.comboBox_SFM_reflectivityPreview_view_angle = QtWidgets.QComboBox(self.tab_SFM_reflectivityPreview)
        self.__create_element(self.comboBox_SFM_reflectivityPreview_view_angle, [515, 5, 50, 20], "comboBox_SFM_reflectivityPreview_view_angle", font=font_ee, combo=["Qz", "Deg"])
        self.checkBox_SFM_reflectivityPreview_includeErrorbars = QtWidgets.QCheckBox(self.tab_SFM_reflectivityPreview)
        self.__create_element(self.checkBox_SFM_reflectivityPreview_includeErrorbars, [10, 565, 111, 18], "checkBox_SFM_reflectivityPreview_includeErrorbars", text="Include Error Bars", font=font_ee)
        self.label_SFM_reflectivityPreview_skipPoints_left = QtWidgets.QLabel(self.tab_SFM_reflectivityPreview)
        self.__create_element(self.label_SFM_reflectivityPreview_skipPoints_left, [372, 565, 100, 16], "label_SFM_reflectivityPreview_skipPoints_left", text="Points to skip:  left", font=font_ee)
        self.lineEdit_SFM_reflectivityPreview_skipPoints_left = QtWidgets.QLineEdit(self.tab_SFM_reflectivityPreview)
        self.__create_element(self.lineEdit_SFM_reflectivityPreview_skipPoints_left, [470, 565, linedit_size_X, linedit_size_Y], "lineEdit_SFM_reflectivityPreview_skipPoints_left", text="0", font=font_ee)
        self.label_SFM_reflectivityPreview_skipPoints_right = QtWidgets.QLabel(self.tab_SFM_reflectivityPreview)
        self.__create_element(self.label_SFM_reflectivityPreview_skipPoints_right, [510, 565, 80, 16], "label_SFM_reflectivityPreview_skipPoints_right", text="right", font=font_ee)
        self.lineEdit_SFM_reflectivityPreview_skipPoints_right = QtWidgets.QLineEdit(self.tab_SFM_reflectivityPreview)
        self.__create_element(self.lineEdit_SFM_reflectivityPreview_skipPoints_right, [535, 565, linedit_size_X, linedit_size_Y], "lineEdit_SFM_reflectivityPreview_skipPoints_right", text="0", font=font_ee)
        self.tabWidget_SFM.addTab(self.tab_SFM_reflectivityPreview, "")
        self.tabWidget_SFM.setTabText(self.tabWidget_SFM.indexOf(self.tab_SFM_reflectivityPreview), "Reflectivity preview")

        # Tab: Monitors / Time (preview + export)
        self.tab_SFM_monitors = QtWidgets.QWidget()
        self.tab_SFM_monitors.setObjectName("tab_SFM_monitors")

        # Table
        self.tableWidget_SFM_monitors = QtWidgets.QTableWidget(self.tab_SFM_monitors)
        self.__create_element(self.tableWidget_SFM_monitors, [0, 30, 577, 270], "tableWidget_SFM_monitors", font=font_ee)
        self.tableWidget_SFM_monitors.setColumnCount(0)
        self.tableWidget_SFM_monitors.setRowCount(0)
        self.tableWidget_SFM_monitors.verticalHeader().setVisible(False)
        self.tableWidget_SFM_monitors.horizontalHeader().setVisible(True)
        self.tableWidget_SFM_monitors.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.tableWidget_SFM_monitors.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.tableWidget_SFM_monitors.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectItems)
        self.tableWidget_SFM_monitors.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.tableWidget_SFM_monitors.horizontalHeader().setSectionsClickable(True)
        self.tableWidget_SFM_monitors.verticalHeader().setSectionsClickable(True)
        self.tableWidget_SFM_monitors.horizontalHeader().setHighlightSections(True)
        self.tableWidget_SFM_monitors.verticalHeader().setHighlightSections(True)
        self.tableWidget_SFM_monitors.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.tableWidget_SFM_monitors.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)

        # Caption + Export button
        self.label_SFM_monitors = QtWidgets.QLabel(self.tab_SFM_monitors)
        self.__create_element(self.label_SFM_monitors, [5, 6, 260, 18], "label_SFM_monitors", font=font_ee, text="Preview of monitor / time used by 'Divide by'")
        self.pushButton_SFM_monitors_export = QtWidgets.QPushButton(self.tab_SFM_monitors)
        self.__create_element(self.pushButton_SFM_monitors_export, [445, 2, 120, 25], "pushButton_SFM_monitors_export", font=font_button, text="Export as .dat")

        # -- Plot controls (below the table) --
        self.label_SFM_monitors_xaxis = QtWidgets.QLabel(self.tab_SFM_monitors)
        self.__create_element(self.label_SFM_monitors_xaxis, [5, 305, 20, 18], "label_SFM_monitors_xaxis", font=font_ee, text="X:")
        self.comboBox_SFM_monitors_xaxis = QtWidgets.QComboBox(self.tab_SFM_monitors)
        self.__create_element(self.comboBox_SFM_monitors_xaxis, [25, 303, 90, 22], "comboBox_SFM_monitors_xaxis", font=font_ee, combo=["Index", "th(deg)"])
        self.checkBox_SFM_monitors_logY = QtWidgets.QCheckBox(self.tab_SFM_monitors)
        self.__create_element(self.checkBox_SFM_monitors_logY, [125, 305, 70, 18], "checkBox_SFM_monitors_logY", font=font_ee, text="Log Y")
        self.pushButton_SFM_monitors_plot = QtWidgets.QPushButton(self.tab_SFM_monitors)
        self.__create_element(self.pushButton_SFM_monitors_plot, [200, 301, 100, 24], "pushButton_SFM_monitors_plot", font=font_button, text="Plot selection")
        # --- Y selector button (multi-column chooser) ---
        self.pushButton_SFM_monitors_chooseY = QtWidgets.QPushButton(self.tab_SFM_monitors)
        self.__create_element(self.pushButton_SFM_monitors_chooseY, [310, 301, 80, 24], "pushButton_SFM_monitors_chooseY", font=font_button, text="Y…")
        # --- Plot style ---
        self.label_SFM_monitors_style = QtWidgets.QLabel(self.tab_SFM_monitors)
        self.__create_element(self.label_SFM_monitors_style, [400, 305, 40, 18], "label_SFM_monitors_style", font=font_ee, text="Style:")
        self.comboBox_SFM_monitors_style = QtWidgets.QComboBox(self.tab_SFM_monitors)
        self.__create_element(self.comboBox_SFM_monitors_style, [440, 303, 135, 22], "comboBox_SFM_monitors_style", font=font_ee, combo=["line+scatter", "scatter", "line"])

        # --- separator line between controls and plot ---
        self.frame_SFM_monitors_sep = QtWidgets.QFrame(self.tab_SFM_monitors)
        self.frame_SFM_monitors_sep.setGeometry(QtCore.QRect(0, 327, 577, 2))
        self.frame_SFM_monitors_sep.setFrameShape(QtWidgets.QFrame.HLine)
        self.frame_SFM_monitors_sep.setFrameShadow(QtWidgets.QFrame.Sunken)

        # -- Plot widget --
        self.graphicsView_SFM_monitors_plot = pg.PlotWidget(self.tab_SFM_monitors)
        self.__create_element(self.graphicsView_SFM_monitors_plot, [0, 335, 577, 240], "graphicsView_SFM_monitors_plot")
        self.graphicsView_SFM_monitors_plot.getPlotItem().getAxis("bottom").setTickFont(font_graphs)
        self.graphicsView_SFM_monitors_plot.getPlotItem().getAxis("left").setTickFont(font_graphs)
        self.graphicsView_SFM_monitors_plot.getPlotItem().setLabel('bottom', 'Index')
        self.graphicsView_SFM_monitors_plot.getPlotItem().setLabel('left', 'Value')

        # --- Matplotlib canvas + toolbar for interactive plot (replacing pyqtgraph view here) ---
        self.canvas_SFM_monitors = FigureCanvas(_plt.Figure(figsize=(5.7, 2.4), dpi=100))
        self.canvas_SFM_monitors.setParent(self.tab_SFM_monitors)
        # place toolbar and canvas below the X/Y/Plot controls (controls end ~ y=305)
        self.toolbar_SFM_monitors = NavigationToolbar(self.canvas_SFM_monitors, self.tab_SFM_monitors)
        self.toolbar_SFM_monitors.setGeometry(QtCore.QRect(0, 334, 577, 24))
        self.canvas_SFM_monitors.setGeometry(QtCore.QRect(0, 360, 577, 220))

        # Default: hide the old pg plot; use Matplotlib instead
        try:
            self.graphicsView_SFM_monitors_plot.setVisible(False)
        except Exception:
            pass

        self.tabWidget_SFM.addTab(self.tab_SFM_monitors, "")
        self.tabWidget_SFM.setTabText(self.tabWidget_SFM.indexOf(self.tab_SFM_monitors), "Monitors / Time")

        # Tab: 2D Map
        self.tab_2Dmap = QtWidgets.QWidget()
        self.tab_2Dmap.setObjectName("tab_2Dmap")
        # scaling options are different for different views
        # "scale" for "Qx vs Qz"
        self.checkBox_SFM_2Dmap_flip = QtWidgets.QCheckBox(self.tab_2Dmap)
        self.__create_element(self.checkBox_SFM_2Dmap_flip, [10, 6, 160, 18], "checkBox_SFM_2Dmap_flip", text="Flip (when Analyzer used)", font=font_ee, visible=False)
        self.label_SFM_2Dmap_QxzThreshold = QtWidgets.QLabel(self.tab_2Dmap)
        self.__create_element(self.label_SFM_2Dmap_QxzThreshold, [5, 7, 220, 16], "label_SFM_2Dmap_QxzThreshold", text="Threshold for the view (number of neutrons):", font=font_ee, visible=False)
        self.comboBox_SFM_2Dmap_QxzThreshold = QtWidgets.QComboBox(self.tab_2Dmap)
        self.__create_element(self.comboBox_SFM_2Dmap_QxzThreshold, [230, 5, 40, 20], "comboBox_SFM_2Dmap_QxzThreshold", font=font_ee, visible=False, combo=[1, 2, 5, 10])
        self.label_SFM_2Dmap_view_scale = QtWidgets.QLabel(self.tab_2Dmap)
        self.__create_element(self.label_SFM_2Dmap_view_scale, [183, 7, 40, 16], "label_SFM_2Dmap_view_scale", text="View", font=font_ee)
        self.comboBox_SFM_2Dmap_view_scale = QtWidgets.QComboBox(self.tab_2Dmap)
        self.__create_element(self.comboBox_SFM_2Dmap_view_scale, [210, 5, 50, 20], "comboBox_SFM_2Dmap_view_scale", font=font_ee, combo=["Log", "Lin"])
        self.label_SFM_2Dmap_polarisation = QtWidgets.QLabel(self.tab_2Dmap)
        self.__create_element(self.label_SFM_2Dmap_polarisation, [284, 7, 71, 16], "label_SFM_2Dmap_polarisation", text="Polarisation", font=font_ee)
        self.comboBox_SFM_2Dmap_polarisation = QtWidgets.QComboBox(self.tab_2Dmap)
        self.__create_element(self.comboBox_SFM_2Dmap_polarisation, [344, 5, 40, 20], "comboBox_SFM_2Dmap_polarisation", font=font_ee)
        self.label_SFM_2Dmap_axes = QtWidgets.QLabel(self.tab_2Dmap)
        self.__create_element(self.label_SFM_2Dmap_axes, [405, 7, 71, 16], "label_SFM_2Dmap_axes", text="Axes", font=font_ee)
        self.comboBox_SFM_2Dmap_axes = QtWidgets.QComboBox(self.tab_2Dmap)
        self.__create_element(self.comboBox_SFM_2Dmap_axes, [435, 5, 130, 20], "comboBox_SFM_2Dmap_axes", font=font_ee, combo=["Pixel vs. Point", "Alpha_i vs. Alpha_f", "Qx vs. Qz"])
        self.graphicsView_SFM_2Dmap = pg.ImageView(self.tab_2Dmap, view=pg.PlotItem())
        self.__create_element(self.graphicsView_SFM_2Dmap, [0, 30, 577, 522], "graphicsView_SFM_2Dmap")
        self.graphicsView_SFM_2Dmap.ui.menuBtn.hide()
        self.graphicsView_SFM_2Dmap.ui.roiBtn.hide()
        colmap = pg.ColorMap(np.array([0, 0.3333, 0.6666, 1]), np.array([[0, 0, 0, 255],[185, 0, 0, 255],[255, 220, 0, 255], [255, 255, 255, 255]], dtype=np.ubyte))
        self.graphicsView_SFM_2Dmap.setColorMap(colmap)
        self.graphicsView_SFM_2Dmap.view.showAxis("left")
        self.graphicsView_SFM_2Dmap.view.getAxis("left").setTickFont(font_graphs)
        self.graphicsView_SFM_2Dmap.view.getAxis("left").setStyle(tickTextOffset=10)
        self.graphicsView_SFM_2Dmap.view.showAxis("bottom")
        self.graphicsView_SFM_2Dmap.view.getAxis("bottom").setTickFont(font_graphs)
        self.graphicsView_SFM_2Dmap.view.getAxis("bottom").setStyle(tickTextOffset=10)
        self.graphicsView_SFM_2Dmap.view.showAxis("top")
        self.graphicsView_SFM_2Dmap.view.getAxis("top").setTicks([])
        self.graphicsView_SFM_2Dmap.view.showAxis("right")
        self.graphicsView_SFM_2Dmap.view.getAxis("right").setTicks([])
        self.graphicsView_SFM_2Dmap.getView().getViewBox().invertY(b=False)

        # 2D map for "Qx vs Qz" is a plot, compared to "Pixel vs Points" which is Image.
        # I rescale graphicsView_SFM_2Dmap_Qxz_theta to show/hide it
        self.graphicsView_SFM_2Dmap_Qxz_theta = pg.PlotWidget(self.tab_2Dmap)
        self.__create_element(self.graphicsView_SFM_2Dmap_Qxz_theta, [0, 0, 0, 0], "graphicsView_SFM_2Dmap_Qxz_theta")
        self.graphicsView_SFM_2Dmap_Qxz_theta.getAxis("bottom").setTickFont(font_graphs)
        self.graphicsView_SFM_2Dmap_Qxz_theta.getAxis("bottom").setStyle(tickTextOffset=10)
        self.graphicsView_SFM_2Dmap_Qxz_theta.getAxis("left").setTickFont(font_graphs)
        self.graphicsView_SFM_2Dmap_Qxz_theta.getAxis("left").setStyle(tickTextOffset=10)
        self.graphicsView_SFM_2Dmap_Qxz_theta.showAxis("top")
        self.graphicsView_SFM_2Dmap_Qxz_theta.getAxis("top").setTicks([])
        self.graphicsView_SFM_2Dmap_Qxz_theta.showAxis("right")
        self.graphicsView_SFM_2Dmap_Qxz_theta.getAxis("right").setTicks([])

        # Lower points (top row)
        self.label_SFM_2Dmap_lowerNumberOfPointsBy = QtWidgets.QLabel(self.tab_2Dmap)
        self.__create_element(self.label_SFM_2Dmap_lowerNumberOfPointsBy, [5, 30, 211, 16], "label_SFM_2Dmap_lowerNumberOfPointsBy",
                            text="Lower the number of points by factor", font=font_ee, visible=True)
        self.comboBox_SFM_2Dmap_lowerNumberOfPointsBy = QtWidgets.QComboBox(self.tab_2Dmap)
        self.__create_element(self.comboBox_SFM_2Dmap_lowerNumberOfPointsBy, [195, 28, 40, 20], "comboBox_SFM_2Dmap_lowerNumberOfPointsBy",
                            font=font_ee, visible=True, combo=[5, 4, 3, 2, 1])

        # Rescale image (top row, to the right)
        self.label_SFM_2Dmap_rescaleImage_x = QtWidgets.QLabel(self.tab_2Dmap)
        self.__create_element(self.label_SFM_2Dmap_rescaleImage_x, [260, 30, 85, 16], "label_SFM_2Dmap_rescaleImage_x",
                            text="Rescale image: x", font=font_ee)
        self.horizontalSlider_SFM_2Dmap_rescaleImage_x = QtWidgets.QSlider(self.tab_2Dmap)
        self.__create_element(self.horizontalSlider_SFM_2Dmap_rescaleImage_x, [350, 28, 90, 22], "horizontalSlider_SFM_2Dmap_rescaleImage_x")
        self.horizontalSlider_SFM_2Dmap_rescaleImage_x.setOrientation(QtCore.Qt.Horizontal)
        self.horizontalSlider_SFM_2Dmap_rescaleImage_x.setMinimum(1)
        self.horizontalSlider_SFM_2Dmap_rescaleImage_x.setMaximum(15)
        self.horizontalSlider_SFM_2Dmap_rescaleImage_x.setValue(1)

        self.label_SFM_2Dmap_rescaleImage_y = QtWidgets.QLabel(self.tab_2Dmap)
        self.__create_element(self.label_SFM_2Dmap_rescaleImage_y, [445, 30, 20, 16], "label_SFM_2Dmap_rescaleImage_y",
                            text="y", font=font_ee)
        self.horizontalSlider_SFM_2Dmap_rescaleImage_y = QtWidgets.QSlider(self.tab_2Dmap)
        self.__create_element(self.horizontalSlider_SFM_2Dmap_rescaleImage_y, [465, 28, 90, 22], "horizontalSlider_SFM_2Dmap_rescaleImage_y")
        self.horizontalSlider_SFM_2Dmap_rescaleImage_y.setOrientation(QtCore.Qt.Horizontal)
        self.horizontalSlider_SFM_2Dmap_rescaleImage_y.setMinimum(1)
        self.horizontalSlider_SFM_2Dmap_rescaleImage_y.setMaximum(15)
        self.horizontalSlider_SFM_2Dmap_rescaleImage_y.setValue(1)

        # Export 2D map (we’ll move it to the top row in resizeEvent; this initial pos is OK)
        self.pushButton_SFM_2Dmap_export = QtWidgets.QPushButton(self.tab_2Dmap)
        self.__create_element(self.pushButton_SFM_2Dmap_export, [445, 555, 120, 25], "pushButton_SFM_2Dmap_export",
                            text="Export 2D map", font=font_button)

        self.tabWidget_SFM.addTab(self.tab_2Dmap, "")
        self.tabWidget_SFM.setTabText(self.tabWidget_SFM.indexOf(self.tab_2Dmap), "2D map")


        # StatusBar
        # Put the whole GUI inside a scroll area so that all controls remain
        # reachable on small laptop screens.
        self.scrollArea_main = QtWidgets.QScrollArea(MainWindow)
        self.scrollArea_main.setObjectName("scrollArea_main")
        self.scrollArea_main.setWidgetResizable(True)
        self.scrollArea_main.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.scrollArea_main.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.scrollArea_main.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scrollArea_main.setWidget(self.centralwidget)
        MainWindow.setCentralWidget(self.scrollArea_main)
        self.statusbar = QtWidgets.QStatusBar(MainWindow)
        self.statusbar.setObjectName("statusbar")
        MainWindow.setStatusBar(self.statusbar)

        # MenuBar
        self.menubar = QtWidgets.QMenuBar(MainWindow)
        self.__create_element(self.menubar, [0, 0, 1000, 21], "menubar")
        self.menu_help = QtWidgets.QMenu(self.menubar)
        self.__create_element(self.menu_help, [999, 999, 999, 999], "menu_help", title="Help")
        MainWindow.setMenuBar(self.menubar)
        self.action_version = QtGui.QAction(MainWindow)
        self.__create_element(self.action_version, [999, 999, 999, 999], "action_version", text="About pySAred_EH")
        self.menu_help.addAction(self.action_version)
        self.menubar.addAction(self.menu_help.menuAction())

        self.tabWidget_reductions.setCurrentIndex(0)

        QtCore.QMetaObject.connectSlotsByName(MainWindow)
    ##<--

# The detector active width is an instrument constant, not a reduction input.
_DETECTOR_ACTIVE_WIDTH_MM = 300.0


def _native_plot_export_dialog(exporter, filter=None, opts=None):
    """Use the OS save browser, retaining pyqtgraph's format/extension handling."""
    import importlib
    from types import SimpleNamespace
    module=importlib.import_module('pyqtgraph.exporters.Exporter')
    parent=None
    try:
        widget=exporter.item.getViewWidget()
        if widget is not None:parent=widget.window()
    except (AttributeError,RuntimeError):pass
    if parent is None:parent=QtWidgets.QApplication.activeWindow()
    directory=module.LastExportDirectory
    if not directory or not os.path.isdir(directory):
        directory=''
        if parent is not None and hasattr(parent,'lineEdit_saveAt'):
            candidates=[parent.lineEdit_saveAt.text(),getattr(parent,'dir_current','')]
            directory=next((str(p) for p in candidates if p and os.path.isdir(p)),'')
        if not directory:directory=QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DocumentsLocation)
    filters=filter if isinstance(filter,str) else ';;'.join(filter or [])
    filename,selected=QtWidgets.QFileDialog.getSaveFileName(parent,'Export figure or plot data',directory,filters)
    if not filename:return
    # fileSaveFinished uses these two attributes and preserves the original
    # extension policy, last directory and exporter-specific options.
    exporter.fileDialog=SimpleNamespace(opts=dict(opts or {}),selectedNameFilter=lambda:selected)
    try:
        try:
            exporter.fileSaveFinished(filename)
        except ValueError as error:
            from pyqtgraph.exporters import SVGExporter
            if not isinstance(exporter, SVGExporter) or 'unpack' not in str(error):
                raise
            from PySide6 import QtSvg
            if not filename.lower().endswith('.svg'):
                filename += '.svg'
            params = exporter.parameters()
            size = QtCore.QSize(round(params['width']), round(params['height']))
            device = QtCore.QBuffer()
            if not device.open(QtCore.QIODevice.WriteOnly):
                raise OSError('Cannot initialise SVG output')
            generator = QtSvg.QSvgGenerator()
            generator.setOutputDevice(device)
            generator.setSize(size)
            target = QtCore.QRectF(0, 0, size.width(), size.height())
            generator.setViewBox(target)
            painter = QtGui.QPainter(generator)
            try:
                painter.fillRect(target, params['background'])
                exporter.setExportMode(True, {'antialias': True, 'painter': painter})
                exporter.getScene().render(painter, target, QtCore.QRectF(exporter.getSourceRect()))
            finally:
                exporter.setExportMode(False)
                painter.end()
            data = bytes(device.data())
            device.close()
            if b'<svg' not in data:
                raise ValueError('Empty SVG export')
            dest = QtCore.QSaveFile(filename)
            if not dest.open(QtCore.QIODevice.WriteOnly) or dest.write(data) != len(data) or not dest.commit():
                raise OSError('Could not write SVG')
            module.LastExportDirectory = os.path.dirname(filename)
    except Exception as ex:QtWidgets.QMessageBox.warning(parent,'Export failed',str(ex),QtWidgets.QMessageBox.Ok)


def _install_native_plot_export_dialog():
    from pyqtgraph.exporters.Exporter import Exporter
    Exporter.fileSaveDialog=_native_plot_export_dialog


class _DetectorImageFitFilter(QtCore.QObject):
    def __init__(self,owner):
        super().__init__(owner);self.owner=owner

    def eventFilter(self,watched,event):
        if event.type() in (QtCore.QEvent.Show,QtCore.QEvent.Resize) and self.owner._detector_fit_pending:
            self.owner._queue_detector_fit()
        return False


_install_native_plot_export_dialog()


_AGGREGATE_ENGINE='EH-aggregate-1'
_AGGREGATE_FINITE_ENGINE='EH-uniform-beam-aggregate-1'
_AGGREGATE_FINITE_INDIVIDUAL_ENGINE='EH-uniform-beam-aggregate-2'
_AGGREGATE_AUTO_ENGINE='EH-file-beam-aggregate-1'
_AGGREGATE_AUTO_INDIVIDUAL_ENGINE='EH-file-beam-aggregate-2'
_AGGREGATE_PATH_ENGINE='EH-two-slit-beam-aggregate-1'
_AGGREGATE_PATH_INDIVIDUAL_ENGINE='EH-two-slit-beam-aggregate-2'


def _aggregate_engine_for_channels(channels, individual=False):
    if any(_two_slit_vertical_requested(c['settings']) for c in channels):
        return _AGGREGATE_PATH_INDIVIDUAL_ENGINE if individual else _AGGREGATE_PATH_ENGINE
    if any(_auto_beam_requested(c['settings']) for c in channels):
        return _AGGREGATE_AUTO_INDIVIDUAL_ENGINE if individual else _AGGREGATE_AUTO_ENGINE
    if any(_finite_footprint_requested(c['settings']) for c in channels):
        return _AGGREGATE_FINITE_INDIVIDUAL_ENGINE if individual else _AGGREGATE_FINITE_ENGINE
    return _AGGREGATE_INDIVIDUAL_ENGINE if individual else _AGGREGATE_ENGINE

_AGGREGATE_SCHEMA='pysared.aggregate-summary'
_AGGREGATE_MAX_EPSILON_DEG=0.0006
_AGGREGATE_GRID_TOL=1e-10
_AGGREGATE_REGISTRY={}


def _aggregate_groups(theta,epsilon=1e-8,bin_width=None,origin=0.):
    """Deterministic union grouping. Every observation occurs exactly once."""
    x=np.asarray(theta,float).reshape(-1);epsilon=float(epsilon)
    if not len(x) or np.any(~np.isfinite(x)):raise ValueError('No finite sample angles to combine.')
    if not np.isfinite(epsilon) or not 0<=epsilon<=_AGGREGATE_MAX_EPSILON_DEG:raise ValueError('Epsilon must be between 0 and 0.0006 degrees.')
    order=np.argsort(x,kind='stable');groups=[]
    if bin_width is not None:
        width=_positive_number(bin_width,'Theta bin width');origin=float(origin)
        if not np.isfinite(origin):raise ValueError('Bin origin must be finite.')
        with np.errstate(over='ignore',invalid='ignore'):
            scaled=(x-origin)/width
        if np.any(~np.isfinite(scaled)) or np.any(abs(scaled)>=2**62):raise ValueError('Theta bin width is too small for safe bin indexing.')
        ids=np.floor(scaled).astype(np.int64)
        for key in np.unique(ids[order]):groups.append(order[ids[order]==key])
    else:
        start=0
        while start<len(order):
            end=start+1
            while end<len(order) and x[order[end]]-x[order[start]]<=epsilon:end+=1
            groups.append(order[start:end]);start=end
    flat=np.concatenate(groups)
    if not np.array_equal(np.sort(flat),np.arange(len(x))):raise ValueError('Internal grouping error: source observations must occur exactly once.')
    return [np.asarray(g,int) for g in groups]


def _aggregate_reference_terms(n,settings,footprint,s1,s2,pol,references,db_name,owner):
    base=settings['scale']*footprint;rates=np.ones(n);keys=np.full(n,'',object);variances={}
    if settings['direct_beam']:
        if not db_name:raise ValueError('Select a shared independent direct-beam reference.')
        for j,(a,b) in enumerate(zip(s1,s2)):
            plain=owner._slit_db_key(db_name,a,b)
            key=plain+'|pol='+pol if plain+'|pol='+pol in references else plain
            if key not in references:raise ValueError('No shared direct-beam reference for '+pol+' at slit openings '+str((a,b)))
            ref=references[key]
            if ref['rate']<=0 or ref['variance']<0:raise ValueError('Invalid shared direct-beam statistics.')
            keys[j]=key;rates[j]=ref['rate']*settings['db_attenuator']
            variances[key]=float(ref['variance'])*settings['db_attenuator']**2
    return base,rates,keys,variances


def _aggregate_pool_math(net,variance,exposure,gain,groups,monitor_poisson=False,reference_keys=None,reference_rates=None,reference_variances=None,normalize=True,curved=None):
    """Original-count pooling and first-order covariance, including weight derivatives.

    gain = scale * capture fraction * independent reference rate.
    With normalization, R_B=sum(N_i)/sum(E_i*gain_i). With a native
    shear, its numerator is sum(E_j*F_j), where F is the sheared rate.
    The monitor derivative includes both the rate and bin-weight dependence.
    """
    net=np.asarray(net,float);variance=np.asarray(variance,float);e=np.asarray(exposure,float);gain=np.asarray(gain,float)
    n=len(net);nb=len(groups)
    if n*nb>16000000:raise ValueError('This combination exceeds the safe dense-covariance memory limit. Use fewer sources or wider output bins.')
    if any(v.shape!=(n,) for v in (variance,e,gain)):raise ValueError('Aggregation arrays have different lengths.')
    if np.any(~np.isfinite(e)) or np.any(e<=0) or np.any(~np.isfinite(gain)) or np.any(gain<=0):raise ValueError('Aggregation requires positive finite exposure and correction factors.')
    if np.any(~np.isfinite(variance)) or np.any(variance<0):raise ValueError('Invalid original-count variance.')
    membership=np.zeros((nb,n))
    for b,indices in enumerate(groups):membership[b,indices]=1
    if not np.all(membership.sum(axis=0)==1):raise ValueError('Aggregation must use every native observation exactly once.')
    if curved is None:
        f=net/e;det_variance=variance/e**2;monitor_rate_jac=None
    else:
        f=np.asarray(curved['rate'],float);monitor_rate_jac=np.asarray(curved['monitor_jacobian'],float)
    safe_f=np.nan_to_num(f,nan=0.)
    if normalize:
        denom=membership@(e*gain);num=membership@(e*safe_f);y=num/denom
        transform=membership*e[None,:]/denom[:,None]
    else:
        denom=np.ones(nb);num=membership@(safe_f/gain);y=num.copy();transform=membership/gain[None,:]
    if np.any(~np.isfinite(denom)) or np.any(denom<=0) or np.any(~np.isfinite(num)) or np.any(~np.isfinite(transform)):raise ValueError('Aggregation exposure or correction arithmetic overflowed/underflowed.')
    if curved is None:covariance=(transform*det_variance[None,:])@transform.T
    else:covariance=transform@curved['detector_covariance']@transform.T
    jm=None
    if monitor_poisson:
        if not normalize:raise ValueError('Poisson monitor propagation requires monitor normalization.')
        if monitor_rate_jac is None:
            # Unwarped numerator is sum original net counts, independent of E.
            jm=-y[:,None]*membership*gain[None,:]/denom[:,None]
        else:
            dnum=membership*safe_f[None,:]-(membership*e[None,:])@monitor_rate_jac/e[None,:]
            jm=dnum/denom[:,None]-y[:,None]*membership*gain[None,:]/denom[:,None]
        covariance+=(jm*e[None,:])@jm.T
    ref_jac={}
    if reference_keys is not None:
        keys=np.asarray(reference_keys,object);rr=np.asarray(reference_rates,float)
        for key in sorted(set(keys)-{''}):
            belongs=keys==key
            if normalize:jac=-y*(membership@(e*gain/rr*belongs))/denom
            else:jac=-(membership@(safe_f/gain/rr*belongs))
            ref_jac[key]=jac;covariance+=np.outer(jac,jac)*float(reference_variances[key])
    covariance=(covariance+covariance.T)/2
    return dict(y=y,covariance=covariance,transform=transform,denominator=denom,reference_jacobian=ref_jac,monitor_jacobian=jm)


def _aggregate_shear_core(projection,signal,background,exposure,curvature,background_used,theta,bg_projection=None,area_scale=None,angular_spec=None):
    return _reduce_count_profiles(projection,signal,background,exposure,False,curvature,background_used,theta,
        background_projection=bg_projection,background_area_scale=area_scale,allow_column_overlap=bg_projection is not None,angular_spec=angular_spec)


def _aggregate_resolution(q,sigma_q,weights,groups):
    q=np.asarray(q,float);sig=np.asarray(sigma_q,float);w=np.asarray(weights,float)
    if np.any(~np.isfinite(q)) or np.any(~np.isfinite(sig)) or np.any(sig<0) or np.any(~np.isfinite(w)) or np.any(w<=0):raise ValueError('Invalid native coordinates, widths or exposure weights.')
    means=[];widths=[];spreads=[];local=[]
    for g in groups:
        total=np.sum(w[g])
        if not np.isfinite(total) or total<=0:raise ValueError('Invalid total exposure for the resolution mixture.')
        z=w[g]/total;mean=float(z@q[g]);means.append(mean)
        widths.append(float(np.sqrt(z@(sig[g]**2+(q[g]-mean)**2))))
        spreads.append(float(np.ptp(q[g])));local.append(z)
    return np.asarray(means),np.asarray(widths),np.asarray(spreads),local


def _aggregate_small_metadata(root):
    """Read only relevant small fields. Never include contact/person metadata."""
    values={}
    detector_fields=['distance','gain_setting','acquisition_mode','angular_calibration_applied','countrate_correction_applied','flatfield_applied','pixel_mask_applied','dead_time','x_pixel_offset','y_pixel_offset','x_pixel_size','y_pixel_size','attenuator','attenuation']
    paths=['instrument/monochromator/wavelength',
        'sample/name','sample/description','sample/type','sample/temperature','sample/magnetic_field',
        'sample/temperature_setpoint','sample/magnetic_field_setpoint','sample/humidity_setpoint',
        'entry_identifier','start_time','end_time','experiment_identifier']
    paths += ['instrument/detectors/psd/'+name for name in detector_fields]
    paths += ['SUPERADAM/Detector1/'+name for name in ['sample_distance','type','height','angular_width','data_ordering','gain','attenuator','attenuation']]
    paths += ['SUPERADAM/MeasurementType']
    paths += ['SUPERADAM/MeasurementType/'+name for name in ['subType','typeEnvEch','typeGroupInst','typeOfMeasure','typeOfSample','typePorteEch']]
    for name in paths:
        item=root.get(name)
        if isinstance(item,h5py.Group):item=item.get('value')
        if isinstance(item,h5py.Dataset) and item.size<=8:
            a=np.asarray(item[()])
            if a.dtype.kind in 'SO U'.replace(' ',''):value=_h5_text_value(item).strip()
            elif a.size==1:
                value=float(a.reshape(-1)[0])
                if not np.isfinite(value):continue
            else:continue
            if value!='':values[name]=value
    static=['s1vg','s2vg','s1ho','s2ho','s1vo','s2vo','pol_ang','pol_tr','ana_ang','ana_tr','fil_ang','fil_tr','d_ang','d_tr']
    for name in static:
        item=root.get('instrument/motors/'+name+'/value')
        if item is None:item=root.get('SUPERADAM/'+name+'/value')
        if isinstance(item,h5py.Dataset) and item.size:
            a=np.asarray(item[()],float).reshape(-1)
            if np.all(np.isfinite(a)):
                if np.ptp(a)<1e-8:values['motor:'+name]=float(a[0])
                else:values['dynamic-motor:'+name]=True
    for name in ['s1b','s1t','s2b','s2t']:
        item=root.get('SUPERADAM/'+name+'/value')
        if isinstance(item,h5py.Dataset) and item.size:
            a=np.asarray(item[()],float).reshape(-1)
            if np.all(np.isfinite(a)) and np.ptp(a)<1e-8:values['motor:'+name]=float(a[0])
            else:values['dynamic-motor:'+name]=True
    return values


def _aggregate_monitor_origin(resolver,pol=None):
    """Identity of the actual legacy monitor field, not numerical array equality."""
    if resolver.is_nomad_nxs():return 'nxs:'+str(getattr(resolver,'monitor_channel','Monitor1')),False
    if resolver.INST is not None and 'scalers' in resolver.INST:
        scal=resolver.INST['scalers'];mon=scal.get('mon')
        if isinstance(mon,h5py.Dataset) and mon.ndim==1:return mon.name,mon.size==1
    candidates=[]
    if resolver.INST is not None and 'scalers' in resolver.INST:candidates.append(resolver.INST['scalers'])
    other=resolver.SCAN.get('gisans/instrument/scalers')
    if isinstance(other,h5py.Group):candidates.append(other)
    for scal in candidates:
        data=scal.get('data');names=scal.get('SPEC_counter_mnemonics')
        if not isinstance(data,h5py.Dataset) or not isinstance(names,h5py.Dataset):continue
        labels=[resolver._as_str(v).strip().lower() for v in names];array=np.asarray(data).T
        prefer={'uu':'m1','dd':'m2','du':'m3','ud':'m4'}.get(pol)
        if prefer in labels and np.any(array[labels.index(prefer)]):label=prefer
        else:label=next((v for v in ('mon0','mon','monitor') if v in labels),None)
        if label is not None:return data.name+'[counter='+label+']',array.shape[-1]==1
    return 'unverified-monitor',False


class AggregateDataset:
    """Virtual union of unchanged raw files; detector frames are summed lazily."""
    def __init__(self,paths,owner,epsilon=1e-8,bin_width=None,mode=None,attestation='',selection_report=None):
        self.owner=owner;self.epsilon=float(epsilon);self.bin_width=bin_width;self.origin=0.;self.sources=[];self.channels={};self.report=[];self.selection_report=selection_report or []
        self.attestation=str(attestation).strip();self.mode=mode;self._stats_cache={};self._temporary=_tempfile.TemporaryDirectory(prefix='pysared_aggregate_')
        if len(paths)>1000:raise ValueError('At most 1000 raw sources can be selected in one aggregation.')
        self.path=os.path.join(self._temporary.name,'combined_preview.h5');settings=owner._read_reduction_settings(True)
        for path in sorted(set(os.path.abspath(p) for p in paths)):
            if hasattr(owner,'_aggregate_validation_progress'):owner._aggregate_validation_progress(path)
            try:source=self.inspect(path,owner,settings);self.sources.append(source);self.report.append(dict(path=path,status='candidate',reasons=[]))
            except Exception as ex:self.report.append(dict(path=path,status='rejected',reasons=[str(ex)]))
        if not self.sources:raise ValueError('No readable compatible raw files were selected.')
        seen=set();acquisitions=set();reference=self.sources[0];accepted=[]
        for source in self.sources:
            reasons=[]
            if source['sha256'] in seen:reasons.append('Duplicate raw file contents (SHA256).')
            seen.add(source['sha256'])
            uid=source['metadata'].get('entry_identifier');start=source['metadata'].get('start_time')
            identity=(source['instrument'],str(uid),str(start)) if uid and start else None
            if identity is not None and identity in acquisitions:reasons.append('Duplicate acquisition identity and start time.')
            if identity is not None:acquisitions.add(identity)
            for key in ('family','instrument','shape','pols'):
                if source[key]!=reference[key]:reasons.append('Different '+key+': '+str(source[key])+' versus '+str(reference[key]))
            notes=[]
            for key in sorted(set(reference['metadata'])&set(source['metadata'])):
                if key.startswith('motor:') or key.startswith('instrument/') or key.startswith('SUPERADAM/') or key.endswith('_setpoint'):
                    a,b=reference['metadata'][key],source['metadata'][key]
                    equal=np.isclose(a,b,rtol=0,atol=1e-7) if isinstance(a,(int,float)) and isinstance(b,(int,float)) else str(a).strip()==str(b).strip()
                    if not equal:reasons.append('Different recorded configuration '+key+': '+str(b)+' versus '+str(a))
                elif key in ('sample/name','sample/temperature','sample/magnetic_field') and source['metadata'][key]!=reference['metadata'][key]:notes.append('Review differing sample log '+key+': '+str(source['metadata'][key])+' versus '+str(reference['metadata'][key]))
            missing=set(reference['metadata'])^set(source['metadata'])
            if any(k.startswith(('motor:','instrument/','SUPERADAM/')) for k in missing):notes.append('Some recorded configuration fields are absent in one source; common apparatus configuration needs confirmation.')
            if not any('attenu' in k.lower() for k in source['metadata']):notes.append('Attenuator state not recorded: confirm common transmission configuration.')
            status=next(r for r in self.report if r['path']==source['path']);status['reasons']=reasons;status['notes']=notes;status['status']='rejected' if reasons else 'compatible'
            if not reasons:accepted.append(source)
        self.accepted=accepted
        if len(accepted)!=len(self.sources) or any(r['status']=='rejected' for r in self.report):
            raise AggregateValidationError(self.report)
        self.sources=accepted
        has_spin_flip=bool(set(reference['pols'])&{'du','ud'})
        inferred='PNR' if has_spin_flip else 'NR' if len(reference['pols'])==1 else 'NSF' if len(reference['pols'])==2 else 'PNR'
        if mode not in (None,'NR','NSF','PNR'):raise ValueError('Unknown declared acquisition mode.')
        if mode=='NR' and (len(reference['pols'])!=1 or has_spin_flip):raise ValueError('Declared NR requires a single recorded channel without a spin-flip label.')
        if mode=='NSF' and not set(reference['pols']).issubset({'uu','dd'}):raise ValueError('Declared NSF cannot include spin-flip channels.')
        self.mode=inferred if mode is None else mode
        for pol in reference['pols']:
            observations=[]
            for source_id,source in enumerate(self.sources):
                channel=source['channels'][pol]
                for j in range(len(channel['theta'])):observations.append((float(channel['theta'][j]),source['sha256'],int(channel['raw'][j]),source_id,j))
            observations.sort();theta=np.array([v[0] for v in observations]);groups=_aggregate_groups(theta,self.epsilon,self.bin_width,self.origin)
            channel=dict(observations=observations,theta=theta,groups=groups)
            channel['tth']=np.array([self.sources[v[3]]['channels'][pol]['tth'][v[4]] for v in observations])
            channel['s1']=np.array([self.sources[v[3]]['channels'][pol]['s1'][v[4]] for v in observations]);channel['s2']=np.array([self.sources[v[3]]['channels'][pol]['s2'][v[4]] for v in observations])
            for b,g in enumerate(groups):
                residual=channel['tth'][g]-2*theta[g]
                collimation=np.ptp(channel['s1'][g])>1e-8 or np.ptp(channel['s2'][g])>1e-8
                tracking=np.ptp(residual)>max(1e-7,2*self.epsilon)
                if collimation or tracking:
                    anchor=min(g,key=lambda i:observations[int(i)][3])
                    checks={'different slit openings':[i for i in g if abs(channel['s1'][i]-channel['s1'][anchor])>1e-8 or abs(channel['s2'][i]-channel['s2'][anchor])>1e-8],
                        'incompatible theta/2theta tracking':[i for i in g if abs((channel['tth'][i]-2*theta[i])-(channel['tth'][anchor]-2*theta[anchor]))>max(1e-7,2*self.epsilon)]}
                    if collimation and not checks['different slit openings']:checks['different slit openings']=list(g)
                    if tracking and not checks['incompatible theta/2theta tracking']:checks['incompatible theta/2theta tracking']=list(g)
                    for reason,bad in checks.items():
                        for si in {observations[int(i)][3] for i in bad}:
                            report=next(r for r in self.report if r['path']==self.sources[si]['path']);report['status']='rejected'
                            failures=report.setdefault('group_failure_bins',{});failures.setdefault(pol+': '+reason,[]).append(b)
            self.channels[pol]=channel
        for report in self.report:
            for reason,bins in report.get('group_failure_bins',{}).items():report['reasons'].append(reason+' in output bins '+_compact_index_ranges(bins)+'. Reduce bin width or keep the measurement separate.')
        if any(r['status']=='rejected' for r in self.report):raise AggregateValidationError(self.report)
        self.curvature_eligible=self._curvature_eligible()
        self._write_view_cache();_AGGREGATE_REGISTRY[os.path.abspath(self.path)]=self

    @staticmethod
    def _inspect_active(path,owner,settings):
        before=os.stat(path);sha=owner._file_hash_cached(path)
        with _open_scan(path,'r') as f:
            if f.attrs.get('pysared_derived_aggregate',False):raise ValueError('Select original raw files, not a derived aggregation cache.')
            entries=[v for v in f.values() if isinstance(v,h5py.Group) and ('instrument/detectors' in v or 'data_scan/detector_data/data' in v)]
            if len(entries)!=1:raise ValueError('Aggregation requires exactly one supported acquisition entry per raw file; no extra entry can be silently omitted.')
            root=entries[0];entry=root.name;r=H5Resolver(root);nomad=r.is_nomad_nxs();family='Nomad NeXus' if nomad else 'legacy HDF5'
            if nomad and not owner._configure_nomad_file(path):raise ValueError('Polarization mapping was not confirmed.')
            pols=sorted(r.pol_list(),key=lambda p:({'uu':0,'dd':1,'du':2,'ud':3}.get(p,9),p));channels={};shape=None
            for pol in pols:
                stack=r.detector_stack(pol if len(pols)>1 else None)
                if stack is None or not len(stack):raise ValueError('Empty detector channel '+pol)
                n,h,w=stack.shape
                if shape is None:shape=(h,w)
                if shape!=(h,w):raise ValueError('Different detector dimensions between channels.')
                th,tth,s1,s2,e=owner._channel_series(r,pol,n,settings)
                if np.any(s1<=0) or np.any(s2<=0):raise ValueError('Nonpositive recorded slit openings.')
                raw=_nomad_frame_indices(r,pol) if nomad else np.arange(n)
                r.monitor_channel='Monitor1';m1,times=r.monitor_and_time(pol if len(pols)>1 else None)
                m1=np.full(n,np.nan) if m1 is None else _aligned_series(m1,n,'Monitor 1')
                times=np.full(n,np.nan) if times is None else _aligned_series(times,n,'Counting time')
                m2=np.full(n,np.nan)
                if nomad:
                    r.monitor_channel='Monitor2';v,source,label=_nomad_monitor_source(r,pol)
                    if source=='monitor':m2=_aligned_series(v,n,'Monitor 2')
                r.monitor_channel='Monitor1';origin,scalar=_aggregate_monitor_origin(r,pol if len(pols)>1 else None)
                if len(raw)!=n or len(set(np.asarray(raw,int).tolist()))!=n:raise ValueError('Ambiguous or duplicated source-frame mapping.')
                channels[pol]=dict(theta=th,tth=tth,s1=s1,s2=s2,m1=m1,m2=m2,time=times,raw=np.asarray(raw,int),monitor_origin=origin,scalar_monitor=scalar)
            if nomad:
                allraw=np.concatenate([c['raw'] for c in channels.values()])
                if len(allraw)!=len(np.unique(allraw)):raise ValueError('A NeXus detector frame is assigned to multiple polarization states.')
            metadata=_aggregate_small_metadata(root);roi=list(r.roi(shape));info=r.nomad_unpack_summary() if nomad else None
            if nomad and len(pols)>1 and info.get('source')!='flipper_states' and not info.get('user_confirmed'):raise ValueError('The NeXus polarization mapping needs explicit confirmation before aggregation.')
            for key in metadata:
                if key.startswith('dynamic-motor:') and not (_auto_beam_requested(settings) and key.split(':',1)[1] in ('s1vg','s2vg','s3vg','s4vg')):
                    raise ValueError('Recorded optics '+key.split(':',1)[1]+' varies within this file; source-aware merging of that optical motion is not supported.')
                if key.endswith(('countrate_correction_applied','flatfield_applied')) and str(metadata[key]).strip().lower() not in ('0','0.0','false','no',''):
                    raise ValueError('This file declares already corrected detector counts ('+key+'); an original-count Poisson variance model cannot be assumed.')
            instrument=str(r.instrument_name()).strip().lower().replace(' ','')
        after=os.stat(path)
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Raw file changed during validation.')
        return dict(path=os.path.abspath(path),name=os.path.basename(path),entry=entry,sha256=sha,stat=(after.st_size,after.st_mtime_ns),family=family,instrument=instrument,shape=shape,pols=pols,channels=channels,roi=roi,metadata=metadata,nomad=info)

    @staticmethod
    def inspect(path,owner,settings):
        path=os.path.abspath(path);present=path in _NOMAD_UNPACK_CONFIG_BY_FILE;previous=_copy.deepcopy(_NOMAD_UNPACK_CONFIG_BY_FILE.get(path))
        try:
            replay=getattr(owner,'_aggregate_replay_configs',{})
            if path in replay:
                if replay[path] is None:_NOMAD_UNPACK_CONFIG_BY_FILE.pop(path,None)
                else:_NOMAD_UNPACK_CONFIG_BY_FILE[path]=_copy.deepcopy(replay[path])
            result=AggregateDataset._inspect_active(path,owner,settings);result['unpack_config']=_copy.deepcopy(_NOMAD_UNPACK_CONFIG_BY_FILE.get(path));return result
        finally:
            if present:_NOMAD_UNPACK_CONFIG_BY_FILE[path]=previous
            else:_NOMAD_UNPACK_CONFIG_BY_FILE.pop(path,None)

    def _curvature_eligible(self):
        for pol in self.channels:
            first=self.sources[0]['channels'][pol];theta=first['theta'];step=np.diff(theta)
            if len(theta)<2 or np.any(step==0) or not np.allclose(step,step[0],rtol=1e-6,atol=1e-10):return False
            for source in self.sources[1:]:
                c=source['channels'][pol]
                if len(c['theta'])!=len(theta) or any(not np.allclose(c[k],first[k],rtol=0,atol=_AGGREGATE_GRID_TOL) for k in ('theta','tth','s1','s2')):return False
        return True

    def assert_unchanged(self):
        for source in self.sources:
            st=os.stat(source['path'])
            if (st.st_size,st.st_mtime_ns)!=tuple(source['stat']) or self.owner._file_hash_cached(source['path'])!=source['sha256']:raise ValueError('A source file changed. Rebuild and validate the aggregation.')

    def descriptor(self):
        return dict(epsilon_theta_deg=self.epsilon,bin_width_theta_deg=self.bin_width,bin_origin_theta_deg=self.origin,
            binning_coordinate='recorded sample theta in degrees',mode=self.mode,attestation=self.attestation,
            selected_sources=[dict(name=s['name'],path=s['path'],sha256=s['sha256'],family=s['family'],instrument=s['instrument'],nomad=s['nomad'],unpack_config=s['unpack_config'],recorded_configuration=s['metadata']) for s in self.sources],
            validation=self.report,selection_report=self.selection_report,curvature_eligible=self.curvature_eligible)

    def _write_view_cache(self):
        with h5py.File(self.path,'w') as f:
            f.attrs['pysared_derived_aggregate']=True;r=f.create_group('S_AGGREGATE');ins=r.create_group('instrument');ins['name']=np.bytes_('SuperADAM')
            motors=ins.create_group('motors');first=next(iter(self.channels.values()));ng=len(first['groups'])
            for name,key in [('th','theta'),('tth','tth'),('s1hg','s1'),('s2hg','s2')]:motors.create_group(name)['value']=np.array([np.mean(first[key][g]) for g in first['groups']])
            scal=ins.create_group('scalers');scal['SPEC_counter_mnemonics']=np.asarray(['mon0','m1','m2','m3','m4','sec'],dtype='S')
            scal['data']=np.ones((ng,6));scal.create_group('roi')['roi']=self.sources[0]['roi']
            det=ins.create_group('detectors')
            for pol,c in self.channels.items():
                name='psd' if len(self.channels)==1 else 'psd_'+pol;det.create_group(name).create_dataset('data',shape=(len(c['groups']),*self.sources[0]['shape']),dtype='float64',chunks=(1,min(64,self.sources[0]['shape'][0]),min(64,self.sources[0]['shape'][1])),fillvalue=0)

    def frame(self,pol,index,y=slice(None),x=slice(None)):
        self.assert_unchanged();c=self.channels[pol];result=None
        for k in c['groups'][int(index)]:
            v=c['observations'][int(k)];source=self.sources[v[3]]
            with _open_scan(source['path'],'r') as f:
                a=np.asarray(_aggregate_source_stack(source,pol,f)[v[4],y,x],float)
            if np.any(~np.isfinite(a)) or np.any(a<0):raise ValueError('Invalid original detector counts.')
            result=a.copy() if result is None else result+a
        if result is None:raise ValueError('Empty aggregate detector frame.')
        if np.any(~np.isfinite(result)) or np.any(result>=2**53):raise ValueError('Count sum reaches the exact float64 integer precision limit.')
        return result

    def statistics(self,pol,roi,bg):
        self.assert_unchanged();key=(pol,tuple(roi),None if bg is None else tuple(bg))
        if key in self._stats_cache:return self._stats_cache[key]
        nobs=len(self.channels[pol]['observations']);needed=nobs*self.sources[0]['shape'][1]*8*(2 if bg is not None else 1)
        if needed>256*1024**2:raise ValueError('Native count projections exceed the safe memory budget. Use a smaller source group.')
        yt,yb,left,right=roi;records={}
        for si,source in enumerate(self.sources):
            with _open_scan(source['path'],'r') as f:
                stack=_aggregate_source_stack(source,pol,f);n=len(stack)
                p=np.empty((n,stack.shape[2]));bp=None if bg is None or bg[:2]==list(roi[:2]) else np.empty_like(p)
                for j in range(n):
                    a=np.asarray(stack[j,yt:yb,:],float)
                    if np.any(~np.isfinite(a)) or np.any(a<0) or np.any(a!=np.floor(a)):raise ValueError('Aggregation requires original nonnegative integer detector counts, not weighted/corrected intensities.')
                    p[j]=a.sum(axis=0)
                    if bp is not None:
                        a=np.asarray(stack[j,bg[0]:bg[1],:],float)
                        if np.any(~np.isfinite(a)) or np.any(a<0) or np.any(a!=np.floor(a)):raise ValueError('Background aggregation requires original integer detector counts.')
                        bp[j]=a.sum(axis=0)
                if np.any(~np.isfinite(p)) or np.any(p<0) or np.any(p>=2**53) or (bp is not None and (np.any(~np.isfinite(bp)) or np.any(bp<0) or np.any(bp>=2**53))):raise ValueError('Invalid detector counts or count precision limit exceeded.')
                records[si]=(p,bp)
        c=self.channels[pol];obs=c['observations'];p=np.array([records[v[3]][0][v[4]] for v in obs])
        bp=None if bg is None else np.array([(records[v[3]][0] if records[v[3]][1] is None else records[v[3]][1])[v[4]] for v in obs])
        arrays={k:np.array([self.sources[v[3]]['channels'][pol][k][v[4]] for v in obs]) for k in ('m1','m2','time')}
        result=dict(projection=p,background_projection=bp,**arrays)
        if len(self._stats_cache)>3:self._stats_cache.clear()
        self._stats_cache[key]=result;return result

    def close(self):
        _AGGREGATE_REGISTRY.pop(os.path.abspath(self.path),None);self._temporary.cleanup()


class AggregateValidationError(ValueError):
    def __init__(self,report):
        self.report=report
        super().__init__('; '.join(os.path.basename(r['path'])+': '+', '.join(r['reasons']) for r in report if r['status']=='rejected'))


def _aggregate_source_stack(source,pol,file):
    if source['family']=='Nomad NeXus':
        raw=file[source['entry']+'/data_scan/detector_data/data']
        return _H5InterleavedDetectorView(raw,transpose_yx=True,frame_indices=source['channels'][pol]['raw'])
    return H5Resolver(file[source['entry']]).detector_stack(pol if len(source['pols'])>1 else None)


def _aggregate_individual_reduction(owner,source,settings,db_name):
    path=source['path'];present=path in _NOMAD_UNPACK_CONFIG_BY_FILE;previous=_copy.deepcopy(_NOMAD_UNPACK_CONFIG_BY_FILE.get(path))
    try:
        if source['unpack_config'] is None:_NOMAD_UNPACK_CONFIG_BY_FILE.pop(path,None)
        else:_NOMAD_UNPACK_CONFIG_BY_FILE[path]=_copy.deepcopy(source['unpack_config'])
        return GUI._compute_scan_reduction(owner,path,settings,True,db_name)
    finally:
        if present:_NOMAD_UNPACK_CONFIG_BY_FILE[path]=previous
        else:_NOMAD_UNPACK_CONFIG_BY_FILE.pop(path,None)


class _AggregateDetectorStack:
    def __init__(self,dataset,pol):self.dataset=dataset;self.pol=pol;self.shape=(len(dataset.channels[pol]['groups']),*dataset.sources[0]['shape'])
    def __len__(self):return self.shape[0]
    def __getitem__(self,index):
        if isinstance(index,tuple):row=index[0];y=index[1] if len(index)>1 else slice(None);x=index[2] if len(index)>2 else slice(None)
        else:row=index;y=x=slice(None)
        if isinstance(row,(int,np.integer)):return self.dataset.frame(self.pol,int(row),y,x)
        ids=np.arange(len(self))[row];return np.asarray([self.dataset.frame(self.pol,int(i),y,x) for i in np.atleast_1d(ids)])


_detector_stack_before_aggregation=H5Resolver.detector_stack
def _detector_stack_with_aggregation(self,pol=None):
    path=getattr(self,'FILE_PATH',None)
    # Resolver stores its NXentry under `g` in legacy versions.
    if path is None:
        for value in self.__dict__.values():
            if isinstance(value,h5py.Group):path=os.path.abspath(value.file.filename);break
    dataset=_AGGREGATE_REGISTRY.get(path)
    if dataset is not None:return _AggregateDetectorStack(dataset,pol or next(iter(dataset.channels)))
    stack = _detector_stack_before_aggregation(self,pol)
    if stack is not None:
        if len(stack.shape)!=3 or stack.shape[1]*stack.shape[2]>16777216:
            raise ValueError('Expected detector frames with at most 16 megapixels.')
    return stack
H5Resolver.detector_stack=_detector_stack_with_aggregation

_monitor_time_before_aggregation=H5Resolver.monitor_and_time
def _monitor_time_with_aggregation(self,pol=None):
    dataset=_AGGREGATE_REGISTRY.get(getattr(self,'FILE_PATH',''))
    if dataset is None:return _monitor_time_before_aggregation(self,pol)
    pol=pol or next(iter(dataset.channels));key='m2' if getattr(self,'monitor_channel','Monitor1')=='Monitor2' else 'm1'
    result=next((r for r in dataset.owner._sfm_results if r['pol']==pol and r['metadata']['source_file']==dataset.path),None)
    if result is not None:return result['monitor2'] if key=='m2' else result['monitor1'],result['aggregate_times']
    channel=dataset.channels[pol];arrays=[]
    for field in (key,'time'):
        native=np.array([dataset.sources[v[3]]['channels'][pol][field][v[4]] for v in channel['observations']])
        arrays.append(np.array([native[g].sum() if np.all(np.isfinite(native[g])) else np.nan for g in channel['groups']]))
    return tuple(arrays)
H5Resolver.monitor_and_time=_monitor_time_with_aggregation


def _aggregate_calculate_pooled(owner,dataset,settings,db_name=''):
    dataset.assert_unchanged()
    if not dataset.attestation:raise ValueError('Confirm and describe the common sample state before reducing combined data.')
    if _curvature_active(settings) and not dataset.curvature_eligible:raise ValueError('Nonzero curvature requires all selected files to share the same regular native angle grid and geometry. Use zero curvature or combine compatible repeats only.')
    results=[];roi=owner._signal_detector_roi();h,width=dataset.sources[0]['shape'];_validate_roi(roi,(h,width))
    bg=owner._background_detector_roi(roi,(h,width),strict=True) if settings['background'] else None
    if bg is not None and _rectangles_overlap(roi,bg):raise ValueError('Signal and background rectangles share detector pixels.')
    scale_bg=None if bg is None else (roi[1]-roi[0])*(roi[3]-roi[2])/((bg[1]-bg[0])*(bg[3]-bg[2]))
    for pol,c in dataset.channels.items():
        stats=dataset.statistics(pol,roi,bg);obs=c['observations'];n=len(obs);p=stats['projection'];bp=stats['background_projection']
        norm=settings['normalization'];monitor_poisson=norm=='monitor';normalize=norm!='none'
        exposure=stats['m1'] if monitor_poisson and settings['monitor_channel']=='Monitor1' else stats['m2'] if monitor_poisson else stats['time'] if norm=='time' else np.ones(n)
        if np.any(~np.isfinite(exposure)) or np.any(exposure<=0):raise ValueError('Every contributing acquired frame needs positive recorded '+(settings['monitor_channel'] if monitor_poisson else 'counting time')+'.')
        if monitor_poisson and (np.any(exposure!=np.floor(exposure)) or np.any(exposure>=2**53)):raise ValueError('Poisson monitor propagation requires original integer monitor counts within the exact accumulation range.')
        if monitor_poisson and any(s['channels'][pol]['scalar_monitor'] and len(s['channels'][pol]['theta'])>1 for s in dataset.sources):raise ValueError('A single monitor scalar cannot be assumed to provide independent acquired-frame exposures. Use recorded per-frame counts or counting time.')
        theta_raw=c['theta'].copy();theta=theta_raw-settings['offset'];tth=c['tth'];s1=c['s1'];s2=c['s2'];q=4*np.pi/settings['wavelength']*np.sin(np.deg2rad(theta))
        if np.any(abs(theta)>=90):raise ValueError('Effective angles must lie strictly inside +/-90 degrees.')
        beam_geometry=_beam_geometry_for_aggregate(dataset,pol,settings)
        predicted=_footprint_predictions(theta,s1,s2,settings,beam_geometry)
        physical=(theta>0)&(predicted>0) if settings['footprint'] else np.ones(n,bool)
        footprint=np.where(physical,predicted,1.) if settings['footprint'] else np.ones(n)
        base,ref_rates,ref_keys,ref_vars=_aggregate_reference_terms(n,settings,footprint,s1,s2,pol,owner._db_details,db_name,owner)
        for ref in owner._db_details.values():
            if settings['direct_beam'] and any(ref.get('path')==s['path'] or ref.get('source_sha256')==s['sha256'] for s in dataset.sources):raise ValueError('A source scan cannot also be its independent direct-beam reference.')
        gain=base*ref_rates;sig=np.array([_resolution_sigma_q(th,settings['wavelength'],settings['relative_wavelength_fwhm'],a,b,settings['l1'],settings['l2'],settings['rounded_sared']) for th,a,b in zip(theta,s1,s2)])
        used=np.full(n,bg is not None)&(q>settings['background_skip']);signal=p[:,roi[2]:roi[3]].sum(axis=1)
        bcounts=np.zeros(n) if bg is None else bp[:,bg[2]:bg[3]].sum(axis=1)
        net=signal-(0. if bg is None else scale_bg)*bcounts*used
        variance=signal+(0. if bg is None else scale_bg**2)*bcounts*used
        full=np.ones(n,bool);calculable=np.ones(n,bool);validity=np.ones(p.shape,bool);native_core=None
        original_obs=obs;original_groups=c['groups'];original_arrays=dict(theta=theta_raw,q=q,sigma_q=sig,exposure=exposure,gain=gain)
        if _curvature_active(settings):
            # Match the exact native grid first, then shear. Coarse bins are
            # formed after the native correction, never in the new row grid.
            native_groups=_aggregate_groups(theta_raw,_AGGREGATE_GRID_TOL)
            if dataset.sources[0]['channels'][pol]['theta'][1]<dataset.sources[0]['channels'][pol]['theta'][0]:native_groups=native_groups[::-1]
            if len(native_groups)>4096:raise ValueError('The native curvature grid exceeds the safe dense-covariance limit (4096 rows).')
            p=np.array([p[g].sum(axis=0) for g in native_groups]);bp=None if bp is None else np.array([bp[g].sum(axis=0) for g in native_groups])
            native_first=np.array([g[0] for g in native_groups]);exposure=np.array([exposure[g].sum() for g in native_groups]) if normalize else np.ones(len(native_groups))
            theta_raw=theta_raw[native_first];theta=theta_raw-settings['offset'];q=q[native_first];tth=tth[native_first];s1=s1[native_first];s2=s2[native_first];sig=sig[native_first]
            gain=gain[native_first];base=base[native_first];ref_rates=ref_rates[native_first];ref_keys=ref_keys[native_first];footprint=footprint[native_first];predicted=predicted[native_first];physical=physical[native_first];used=used[native_first]
            native_core=_aggregate_shear_core(p,roi[2:4],None if bg is None else bg[2:4],exposure,settings['curvature'],used,theta_raw,bp,scale_bg,angular_spec=_angular_curvature_spec(settings,theta_raw))
            net=native_core['rate']*exposure;variance=np.maximum(0,np.diag(native_core['detector_covariance']))*exposure**2
            full=native_core['full_support'];calculable=native_core['calculable'];validity=native_core['validity']
            groups=_aggregate_groups(theta_raw,dataset.epsilon,dataset.bin_width,dataset.origin)
            atom_sources=native_groups
        else:groups=c['groups'];atom_sources=[np.array([j]) for j in range(n)]
        pooled=_aggregate_pool_math(net,variance,exposure,gain,groups,monitor_poisson,ref_keys,ref_rates,ref_vars,normalize,native_core)
        # Equivalent resolution is a second moment of the exposure/response
        # mixture, not the chosen bin width and not a new independent error.
        if normalize:position_weights=exposure*gain
        else:
            candidate=stats['m1'] if np.all(np.isfinite(stats['m1'])&(stats['m1']>0)) else stats['time']
            if np.any(~np.isfinite(candidate)) or np.any(candidate<=0):candidate=np.ones(n)
            position_weights=np.array([candidate[g].sum() for g in atom_sources])
        qb,sigma_b,spread_q,weights=_aggregate_resolution(q,sig,position_weights,groups)
        native_sigma_theta=_coordinate_resolution(sig,theta,settings['wavelength'],'Degrees','sigma')
        thb,sigma_theta_b,_,_=_aggregate_resolution(theta,native_sigma_theta,position_weights,groups);rawb=thb+settings['offset']
        tthb=np.array([w@tth[g] for g,w in zip(groups,weights)]);s1b=np.array([s1[g[0]] for g in groups]);s2b=np.array([s2[g[0]] for g in groups])
        full_b=np.array([np.all(full[g]) for g in groups]);calc_b=np.array([np.all(calculable[g]) for g in groups]);physical_b=np.array([np.all(physical[g]) for g in groups])
        y=pooled['y'];y[~calc_b]=np.nan;cov=pooled['covariance'];nb=len(groups)
        mask=_select_reduction_rows(nb,settings['left'],settings['right'],settings['skip_first'],full_b,calc_b,settings['include_partial'],y,settings['keep_negative'],settings['remove_zero'],physical_b)
        image=p if native_core is None else native_core['count_image']
        display_counts=np.array([np.nansum(image[g],axis=0) for g in groups]);support=np.array([np.all(validity[g],axis=0) for g in groups]);display_counts[~support]=np.nan
        projection=np.array([p[g].sum(axis=0) for g in groups]);bg_projection=None if bp is None else np.array([bp[g].sum(axis=0) for g in groups])
        if np.any(~np.isfinite(projection)) or np.any(projection>=2**53) or (bg_projection is not None and (np.any(~np.isfinite(bg_projection)) or np.any(bg_projection>=2**53))):raise ValueError('Pooled counts exceed the exact accumulation range.')
        counts_by_group=[];members=[];kernels=[]
        for g,w in zip(groups,weights):
            member=np.concatenate([atom_sources[j] for j in g]);members.append(member.tolist())
            counts_by_group.append(len(member))
            kernels.append(dict(q=q[g].tolist(),sigma_q=sig[g].tolist(),theta=theta[g].tolist(),sigma_theta=native_sigma_theta[g].tolist(),weight=w.tolist()))
        def pooled_aux(key):
            arr=stats[key];return np.array([arr[g].sum() if np.all(np.isfinite(arr[g])) else np.nan for g in (np.asarray(v,int) for v in members)])
        m1b=pooled_aux('m1');m2b=pooled_aux('m2');times_b=pooled_aux('time')
        exposure_b=np.array([exposure[g].sum() for g in groups]) if normalize else np.ones(nb)
        fp=np.array([w@footprint[g] for g,w in zip(groups,weights)]);pf=np.array([w@predicted[g] for g,w in zip(groups,weights)])
        background_used_b=np.array([np.any(used[g]) for g in groups])
        core=dict(rate=y.copy(),covariance=cov,full_support=full_b,calculable=calc_b,signal_support=np.where(full_b,roi[3]-roi[2],np.where(calc_b,1,0)),background_support=np.where(full_b,0 if bg is None else bg[3]-bg[2],0),background_used=background_used_b,
            count_image=display_counts,validity=support,exposure=exposure_b,angular_curvature=None if native_core is None else native_core.get('angular_curvature'),source_columns=np.arange(width),shifts=np.zeros(width),reference_x=(roi[2]+roi[3]-1)/2,background_scale=0 if bg is None else scale_bg)
        coordinate=qb if settings['coordinate']=='Qz' else thb if settings['coordinate']=='Degrees' else np.deg2rad(thb)
        resolution=sigma_b.copy() if settings['coordinate']=='Qz' else sigma_theta_b.copy() if settings['coordinate']=='Degrees' else np.deg2rad(sigma_theta_b)
        if settings['width_convention']=='FWHM':resolution*=_SQ8LN2
        identities=[dict(source_sha256=dataset.sources[v[3]]['sha256'],raw_frame=int(v[2]),channel=pol) for v in original_obs]
        mapping=dict(observations=identities,bins=members)
        mapping_sha=_hashlib.sha256(_json.dumps(mapping,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        kernel_sha=_hashlib.sha256(_json.dumps([[[format(float(v),'.10g') for v in k[name]] for name in ('q','sigma_q','theta','sigma_theta','weight')] for k in kernels],separators=(',',':')).encode()).hexdigest()
        aggregation=dict(descriptor=dataset.descriptor(),membership=mapping,membership_sha256=mapping_sha,resolution_kernel=kernels,kernel_sha256=kernel_sha,
            theta_span_deg=[float(np.ptp(c['theta'][g])) for g in (np.asarray(v,int) for v in members)],q_span=spread_q.tolist(),observations_per_bin=counts_by_group,
            near_coincident=[bool(np.ptp(c['theta'][np.asarray(v,int)])<=dataset.epsilon) for v in members],
            normalization='Original net-count sum / sum(exposure * per-observation correction)' if normalize else 'Sum of individually correction-divided counts',
            position_weight='selected exposure times correction response' if normalize else 'Monitor 1 if complete, otherwise time, otherwise equal',
            coordinate_policy='Q and theta centroids and equivalent widths are calculated in their own coordinates. Finite-bin centroids need not satisfy Q=4pi*sin(mean theta)/lambda.',
            sigma_theta_deg=sigma_theta_b.tolist(),
            curvature='Native regular-grid correction before optional binning' if _curvature_active(settings) else 'No curvature',
            resolution_scope='Instrumental equivalent sigma plus actual grouping spread. Empirical shear is not a calibrated bending-resolution model.')
        metadata=dict(version=EH_VERSION,source_file=dataset.path,source_sha256=owner._file_hash_cached(dataset.path),application_sha256=owner._file_hash_cached(__file__),pol=pol,settings=dict(settings),roi=list(roi),background_roi=None if bg is None else list(bg[2:]),background_detector_roi=bg,background_area_scale=core['background_scale'],reference_detector_column=core['reference_x'],angular_curvature=core.get('angular_curvature'),
            exported_original_indices=np.flatnonzero(mask).tolist(),partial_original_indices=np.flatnonzero(~full_b).tolist(),required_unsupported_original_indices=np.flatnonzero(~calc_b).tolist(),exported_raw_frame_indices=np.flatnonzero(mask).tolist(),
            reduction_engine=_aggregate_engine_for_channels([dict(settings=settings)]),aggregation=aggregation,direct_beam_references={k:owner._db_details[k] for k in ref_vars},
            resolution_width=settings['width_convention'],resolution_coordinate=settings['coordinate'],resolution_model='Equivalent RMS of native instrumental widths and actual exposure/response-weighted bin positions',
            covariance_model='Original detector Poisson counts, selected monitor derivatives including bin weights, and shared independent reference covariance',
            footprint_model=_footprint_description(settings),footprint_assumptions=_footprint_parameters(settings),beam_geometry=beam_geometry,roi_origin='common signal/background rectangles on every unchanged source',
            row_index_definition='virtual output bin. Membership maps each source SHA256/channel/raw-frame exactly once',scan_grid_uniform=bool(nb<2 or np.allclose(np.diff(rawb),np.diff(rawb)[0],rtol=1e-6,atol=1e-10)))
        if np.any(~np.isfinite(cov)) or np.any(~np.isfinite(y[calc_b])) or np.any(~np.isfinite(qb)) or np.any(~np.isfinite(sigma_b)):raise ValueError('Non-finite aggregate arithmetic prevents a valid reduction.')
        result=dict(pol=pol,n=nb,mask=mask,q=qb,theta=thb,theta_raw=rawb,tth=tthb,y=y,covariance=cov,sigma_q=sigma_b,coordinate=coordinate,resolution=resolution,core=core,
            projection=projection,background_projection=bg_projection,s1=s1b,s2=s2b,footprint=fp,predicted_footprint=pf,metadata=metadata,monitor1=m1b,monitor2=m2b,raw_frame_indices=np.arange(nb),aggregate_times=times_b,
            aggregate_native_q=q,aggregate_native_sigma_q=sig,aggregate_member_theta=c['theta'],aggregate_counts_per_bin=np.asarray(counts_by_group),aggregate_kernel=kernels,
            aggregate_source_projection=stats['projection'],aggregate_source_background_projection=stats['background_projection'],aggregate_source_monitor1=stats['m1'],aggregate_source_monitor2=stats['m2'],aggregate_source_time=stats['time'])
        factors={}
        for key,jac in pooled['reference_jacobian'].items():factors['reference:'+key]=jac*np.sqrt(ref_vars[key])
        if monitor_poisson:
            for native_index,source_indices in enumerate(atom_sources):
                for index in source_indices:
                    v=original_obs[int(index)];source=dataset.sources[v[3]];channel=source['channels'][pol]
                    origin='nxs:'+settings['monitor_channel'] if source['family']=='Nomad NeXus' else channel['monitor_origin']
                    key='sample-monitor:'+source['sha256']+':'+origin+':'+str(v[2])
                    contribution=pooled['monitor_jacobian'][:,native_index]*np.sqrt(original_arrays['exposure'][int(index)])
                    factors[key]=factors.get(key,np.zeros(nb))+contribution
        result['aggregate_shared_factors']=factors
        results.append(result)
    dataset.assert_unchanged();return results


def _aggregate_joint_statistics(results):
    channels=[r['pol'] for r in results];offsets=np.r_[0,np.cumsum([int(r['mask'].sum()) for r in results])]
    occurrence={}
    for r in results:
        for key in r.get('aggregate_shared_factors',{}):occurrence[key]=occurrence.get(key,0)+1
    keys=sorted(k for k,count in occurrence.items() if count>1);factors=np.zeros((int(offsets[-1]),len(keys)))
    for i,r in enumerate(results):
        for j,key in enumerate(keys):
            vector=r.get('aggregate_shared_factors',{}).get(key)
            if vector is not None:factors[offsets[i]:offsets[i+1],j]=np.asarray(vector)[r['mask']]
    fingerprint=dict(channels=channels,offsets=offsets.tolist(),factor_ids=keys,factors=_array_digest(factors),rows=[np.flatnonzero(r['mask']).tolist() for r in results])
    # The low-rank representation remains exact when a dense joint matrix
    # would exceed the stated memory budget.
    covariance=np.empty((0,0))
    if offsets[-1]<=4096:
        covariance=np.zeros((int(offsets[-1]),int(offsets[-1])))
        for i,r in enumerate(results):covariance[offsets[i]:offsets[i+1],offsets[i]:offsets[i+1]]=r['covariance'][np.ix_(r['mask'],r['mask'])]
        for i in range(len(results)):
            for j in range(i):
                cross=factors[offsets[i]:offsets[i+1]]@factors[offsets[j]:offsets[j+1]].T
                covariance[offsets[i]:offsets[i+1],offsets[j]:offsets[j+1]]=cross;covariance[offsets[j]:offsets[j+1],offsets[i]:offsets[i+1]]=cross.T
    return dict(channels=np.asarray(channels),offsets=offsets,factor_ids=np.asarray(keys,dtype=str),factors=factors,covariance=covariance,fingerprint=fingerprint)


def _write_aggregate_joint(path,results):
    joint=_aggregate_joint_statistics(results);directory=os.path.dirname(os.path.abspath(path));os.makedirs(directory,exist_ok=True)
    fd,temp=_tempfile.mkstemp(prefix='.pysared_joint_',suffix='.npz',dir=directory);os.close(fd)
    try:
        with open(temp,'wb') as file:np.savez_compressed(file,channels=joint['channels'],offsets=joint['offsets'],factor_ids=joint['factor_ids'],shared_factors=joint['factors'],covariance=joint['covariance'],selected_bin_indices=np.concatenate([np.flatnonzero(r['mask']) for r in results]))
        os.replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)
    return joint['fingerprint']


def _read_aggregate_recipe(path):
    text=_read_summary_text(path)
    if _RECIPE_BEGIN in text:
        if text.count(_RECIPE_BEGIN)!=1 or text.count(_RECIPE_END)!=1:
            raise ValueError('Ambiguous recipe block in summary.')
        text=text.split(_RECIPE_BEGIN,1)[1].split(_RECIPE_END,1)[0].strip()
    try:recipe=_parse_summary_object(text)
    except _json.JSONDecodeError:return None
    if not isinstance(recipe,dict):return None
    if recipe.get('schema')!=_AGGREGATE_SCHEMA:
        if 'aggregation' in recipe:raise ValueError('For a combined reduction, load its complete aggregation summary, not a single-channel metadata sidecar.')
        return None
    individual=recipe.get('engine') in (_AGGREGATE_INDIVIDUAL_ENGINE,_AGGREGATE_FINITE_INDIVIDUAL_ENGINE,_AGGREGATE_AUTO_INDIVIDUAL_ENGINE,_AGGREGATE_PATH_INDIVIDUAL_ENGINE) and recipe.get('schema_version')==2
    if not individual and (recipe.get('engine') not in (_AGGREGATE_ENGINE,_AGGREGATE_FINITE_ENGINE,_AGGREGATE_AUTO_ENGINE,_AGGREGATE_PATH_ENGINE) or recipe.get('schema_version')!=1):raise ValueError('Incompatible aggregation summary engine.')
    if recipe.get('recipe_sha256')!=_recipe_checksum(recipe):raise ValueError('Aggregation summary checksum does not match.')
    descriptor=recipe.get('aggregation',{});sources=descriptor.get('selected_sources',[])
    if individual:
        if descriptor.get('curvature_mode')!='individual':raise ValueError('Individual engine requires individual curvature mode.')
        step=descriptor.get('curvature_reference_step_deg')
        if step is not None and (not np.isfinite(float(step)) or float(step)==0):raise ValueError('Invalid individual reference theta step.')
        overrides=descriptor.get('curvature_overrides',{})
        if not isinstance(overrides,dict):raise ValueError('Invalid source curvature overrides.')
        for value in overrides.values():_checked_curvature(value)
    elif descriptor.get('curvature_mode','pool')!='pool':raise ValueError('Legacy pooling recipe cannot request individual correction.')
    if not sources or len(sources)>1000:raise ValueError('Invalid source-file list in aggregation summary.')
    for source in sources:
        sha=source.get('sha256','')
        if not isinstance(sha,str) or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):raise ValueError('Missing source SHA256.')
    epsilon=float(descriptor.get('epsilon_theta_deg',-1))
    if not 0<=epsilon<=_AGGREGATE_MAX_EPSILON_DEG:raise ValueError('Invalid epsilon in aggregation summary.')
    if descriptor.get('bin_width_theta_deg') is not None:_positive_number(descriptor['bin_width_theta_deg'],'Bin width')
    if descriptor.get('bin_origin_theta_deg')!=0. or descriptor.get('binning_coordinate')!='recorded sample theta in degrees':raise ValueError('This aggregation engine requires zero-origin bins in recorded theta degrees.')
    if not descriptor.get('attestation','').strip():raise ValueError('Aggregation summary has no common-state declaration.')
    channels=recipe.get('channels',[])
    # Reuse the established settings/reference/ROI validation contract.
    proof=dict(schema=_SUMMARY_SCHEMA,schema_version=1,engine=_summary_engine_for_channels(channels),source=dict(name='virtual',sha256='0'*64),channels=channels)
    proof['recipe_sha256']=_recipe_checksum(proof);_validate_recipe(proof)
    if any(_two_slit_vertical_requested(c['settings']) for c in channels) and recipe.get('engine') not in (_AGGREGATE_PATH_ENGINE,_AGGREGATE_PATH_INDIVIDUAL_ENGINE):
        raise ValueError('Two-slit vertical settings require a compatible two-slit aggregation engine.')
    if any(c['settings'].get('footprint_coverage')==_FOOTPRINT_AUTO for c in channels) and recipe.get('engine') not in (_AGGREGATE_AUTO_ENGINE,_AGGREGATE_AUTO_INDIVIDUAL_ENGINE):
        raise ValueError('File-derived beam settings require a compatible file-beam aggregation engine.')
    if any(c['settings'].get('footprint_coverage') == _FOOTPRINT_FINITE for c in channels) and recipe.get('engine') not in (_AGGREGATE_FINITE_ENGINE,_AGGREGATE_FINITE_INDIVIDUAL_ENGINE):
        raise ValueError('Finite-beam settings require a compatible finite-beam aggregation engine.')
    for channel in channels:
        for key in (('membership_sha256','kernel_sha256','validity_sha256','curvature_plan_sha256') if individual else ('membership_sha256','kernel_sha256')):
            value=channel.get(key,'')
            if not isinstance(value,str) or len(value)!=64:raise ValueError('Missing aggregation verification '+key)
        if individual:
            support=channel.get('individual_support');plan=channel.get('individual_curvature_plan')
            if not isinstance(support,dict) or not isinstance(plan,dict):raise ValueError('Individual summary lacks source support or applied curvature plan.')
            if _hashlib.sha256(_json.dumps(support,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=channel['validity_sha256']:raise ValueError('Individual support record checksum failed.')
            if _hashlib.sha256(_json.dumps(plan,sort_keys=True,allow_nan=False).encode()).hexdigest()!=channel['curvature_plan_sha256']:raise ValueError('Individual curvature plan checksum failed.')
    if not isinstance(recipe.get('joint_statistical_fingerprint'),dict):raise ValueError('Missing joint-channel statistical verification.')
    return recipe


def _aggregate_export_arrays(result):
    if 'aggregation' not in result['metadata']:return {}
    kernels=result['aggregate_kernel'];offsets=np.r_[0,np.cumsum([len(k['q']) for k in kernels])]
    extras={}
    if 'aggregate_source_valid' in result:
        a=result['metadata']['aggregation'];extras=dict(aggregate_source_valid=result['aggregate_source_valid'],aggregate_source_corrected_rate=result['aggregate_source_corrected_rate'],aggregate_validity_json=np.asarray(_json.dumps(a['validity'],sort_keys=True)),aggregate_curvature_plan_json=np.asarray(_json.dumps(a['curvature_plan'],sort_keys=True)))
    return dict(aggregate_membership_json=np.asarray(_json.dumps(result['metadata']['aggregation']['membership'],sort_keys=True)),
        aggregate_kernel_offsets=offsets,aggregate_kernel_q=np.concatenate([k['q'] for k in kernels]),aggregate_kernel_sigma_q=np.concatenate([k['sigma_q'] for k in kernels]),aggregate_kernel_theta=np.concatenate([k['theta'] for k in kernels]),aggregate_kernel_sigma_theta=np.concatenate([k['sigma_theta'] for k in kernels]),aggregate_kernel_weights=np.concatenate([k['weight'] for k in kernels]),
        aggregate_source_theta=result['aggregate_member_theta'],aggregate_source_projection_counts=result['aggregate_source_projection'],
        aggregate_source_background_counts=result['aggregate_source_background_projection'] if result['aggregate_source_background_projection'] is not None else np.empty((0,0)),
        aggregate_source_monitor1=result['aggregate_source_monitor1'],aggregate_source_monitor2=result['aggregate_source_monitor2'],aggregate_source_time=result['aggregate_source_time'],observations_per_bin=result['aggregate_counts_per_bin'],**extras)


def _save_summary_text(path, contents):
    """Replace one complete, reloadable summary without exposing a partial write."""
    payload = contents.encode('utf-8')
    if len(payload) > 32 * 1024 * 1024:
        raise ValueError('Summary exceeds the 32 MiB import limit.')
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temp = _tempfile.mkstemp(prefix='.pysared_recipe_', dir=directory)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _write_aggregate_summary(owner,path,results,outputs):
    if not results:raise ValueError('No combined reduction to save.')
    channels=[]
    for result in results:
        meta=result['metadata'];aggregation=meta['aggregation']
        channels.append(dict(pol=result['pol'],export_metadata=result['export_metadata'],settings=meta['settings'],roi=meta['roi'],background_roi=meta['background_roi'],background_detector_roi=meta['background_detector_roi'],
            direct_beam_references=meta['direct_beam_references'],nomad=None,expected=_numeric_fingerprint(result),membership_sha256=aggregation['membership_sha256'],kernel_sha256=aggregation['kernel_sha256'],footprint_assumptions=_footprint_parameters(meta['settings']),beam_geometry=meta.get('beam_geometry'),angular_curvature=meta.get('angular_curvature')))
        if 'validity_sha256' in aggregation:channels[-1].update(validity_sha256=aggregation['validity_sha256'],curvature_plan_sha256=aggregation['curvature_plan_sha256'],individual_support=aggregation['validity'],individual_curvature_plan=aggregation['curvature_plan'])
    individual=owner.dataset.curvature_mode=='individual'
    recipe=dict(schema=_AGGREGATE_SCHEMA,schema_version=2 if individual else 1,engine=_aggregate_engine_for_channels(channels,individual),application_version=EH_VERSION,application_sha256=owner._file_hash_cached(__file__),environment=_numerical_environment(),created=datetime.now().astimezone().isoformat(timespec='seconds'),
        aggregation=owner.dataset.descriptor(),channels=channels,name=owner.lineEdit_aggregate_name.text(),joint_statistics_file=getattr(owner,'_aggregate_joint_filename',None),joint_statistical_fingerprint=_aggregate_joint_statistics(results)['fingerprint'],
        display=dict(renderer=owner.comboBox_2D_renderer.currentText(),axes=owner.comboBox_SFM_2Dmap_axes.currentText(),scale=owner.comboBox_SFM_2Dmap_view_scale.currentText(),colormap=owner.comboBox_2D_colormap.currentText(),
            vmin=owner.lineEdit_2D_vmin.text(),vmax=owner.lineEdit_2D_vmax.text(),max_angular_bin=owner.lineEdit_2D_gap.text(),detector_column_bin=int(owner.comboBox_SFM_2Dmap_lowerNumberOfPointsBy.currentText()),pixel_angle_sign=-1,flip=owner.checkBox_SFM_2Dmap_flip.isChecked(),show_rois=owner.checkBox_2D_rois.isChecked(),show_map_background_roi=owner.checkBox_2D_background_roi.isChecked(),show_detector_background_roi=owner.checkBox_detector_background_roi.isChecked(),
            background_detector_roi=owner._background_detector_roi(strict=False),background_follow_signal_height=owner.checkBox_background_follow_signal_y.isChecked(),polarization=owner.comboBox_SFM_2Dmap_polarisation.currentText()))
    recipe=_portable_recipe(recipe)
    recipe['attribution']=_CREDIT
    recipe['recipe_sha256']=_recipe_checksum(recipe)
    text=_json.dumps(recipe,indent=2,allow_nan=False)+'\n'
    lines=['pySAred EH '+EH_VERSION+' reproducible aggregation summary',_CREDIT,'Engine: '+recipe['engine'],
        'Original raw files are unchanged. Reproduction requires every source file below.','Common sample-state declaration: '+owner.dataset.attestation,
        'Grouping coordinate: recorded sample theta, degrees. Occupied bins form the union of the inputs.',
        'Epsilon (degrees): '+str(owner.dataset.epsilon),'Optional bin width (degrees): '+str(owner.dataset.bin_width),
        'Bin origin (degrees): 0. Left boundaries included, right boundaries excluded.',
        'Each acquired source/channel/raw-frame occurs once. Export filters and curvature support are applied afterwards.',
        'Resolution: equivalent instrumental sigma plus actual grouping spread. Full mixture components are saved in the covariance companion.',
        'Each source is corrected on its own regular native grid before valid-point pooling. Reference step, native overrides, exclusions and support are retained.' if individual else 'Curvature is applied only on a common regular native grid, before optional binning.',
        'Monitor weight derivatives and shared independent reference covariance are retained.','']
    if individual:lines+=['Reference signed theta step (deg): '+str(owner.dataset.curvature_reference_step),'Native file overrides (by original SHA256): '+_json.dumps(owner.dataset.curvature_overrides,sort_keys=True),'Incomplete targets contribute neither signal nor exposure. Their original inputs can still support another valid corrected target.','']
    if len(results)>1:lines+=['The joint statistics companion retains shared sample-monitor and reference correlations between polarization channels. For large outputs, shared low-rank factors are saved instead of a dense matrix.','']
    for s in owner.dataset.sources:lines+=['Source: '+s['name'],'SHA256: '+s['sha256']]
    for r,out in zip(results,outputs):
        lines+=['','Channel: '+r['pol'],'Output: '+os.path.basename(out),'Input observations: '+str(len(r['metadata']['aggregation']['membership']['observations'])),'Output bins: '+str(r['n']),'Exported bins: '+str(int(r['mask'].sum())),'Settings: '+_json.dumps(r['metadata']['settings'],sort_keys=True)]
        lines += _footprint_summary_lines(r['metadata']['settings'],r['metadata'].get('beam_geometry'))
        if individual:
            a=r['metadata']['aggregation'];v=a['validity'];lines+=['Usable corrected targets: '+str(int(r['aggregate_source_valid'].sum())),'Excluded corrected target indices: '+_compact_index_ranges(v['excluded_observations']),'Bins with no usable target: '+_compact_index_ranges(v['empty_after_correction'])]
            for source in owner.dataset.sources:
                p=a['curvature_plan']['sources'][source['sha256']][r['pol']];lines+=['Applied native correction '+source['name']+': '+_json.dumps(p,sort_keys=True)]
    human='\n'.join(lines)+'\n'+_RECIPE_BEGIN+'\n'+text+_RECIPE_END+'\n'
    _save_summary_text(path, human)



_AGGREGATE_INDIVIDUAL_ENGINE='EH-raw-aggregate-2'


def _native_theta_step(theta):
    theta=np.asarray(theta,float);steps=np.diff(theta)
    if len(steps)<1 or np.any(~np.isfinite(steps)) or steps[0]==0 or not np.allclose(steps,steps[0],rtol=1e-6,atol=1e-10):return None
    return float(steps[0])


def _checked_curvature(value):
    value=float(value)
    if not np.isfinite(value) or abs(value)>=np.pi/2-1e-8:raise ValueError('Curvature must be finite and strictly inside +/-pi/2.')
    return value


_aggregate_init_v150=AggregateDataset.__init__
def _aggregate_init_v160(self,*args,curvature_mode='pool',curvature_reference_step=None,curvature_overrides=None,**kwargs):
    if curvature_mode not in ('pool','individual'):raise ValueError('Unknown aggregation curvature mode.')
    self.curvature_mode=curvature_mode;self.curvature_reference_step=None;self.curvature_reference_source=None;self.curvature_overrides={}
    try:
        _aggregate_init_v150(self,*args,**kwargs)
        if curvature_mode=='pool' and (curvature_reference_step is not None or curvature_overrides):raise ValueError('Per-source curvature settings require individual correction mode.')
        if curvature_mode=='individual':
            if curvature_reference_step is None:
                supplied=args[0] if args else kwargs.get('paths',[]);order={os.path.abspath(p):i for i,p in enumerate(supplied)}
                for source in sorted(self.sources,key=lambda s:order.get(s['path'],len(order))):
                    for pol,channel in source['channels'].items():
                        step=_native_theta_step(channel['theta'])
                        if step is not None:
                            self.curvature_reference_step=step;self.curvature_reference_source=dict(sha256=source['sha256'],channel=pol);break
                    if self.curvature_reference_step is not None:break
            else:
                step=float(curvature_reference_step)
                if not np.isfinite(step) or step==0:raise ValueError('Reference theta step must be finite and nonzero (signed degrees).')
                self.curvature_reference_step=step
            remaining=dict(curvature_overrides or {})
            for source in self.sources:
                keys=[key for key in (source['sha256'],source['path']) if key in remaining]
                if len(keys)>1:raise ValueError('Duplicate curvature override for one source.')
                if keys:self.curvature_overrides[source['sha256']]=_checked_curvature(remaining.pop(keys[0]))
            if remaining:raise ValueError('Curvature override does not identify a selected original source.')
    except Exception:
        if hasattr(self,'_temporary'):self.close()
        raise
AggregateDataset.__init__=_aggregate_init_v160


_aggregate_descriptor_v150=AggregateDataset.descriptor
def _aggregate_descriptor_v160(self):
    value=_aggregate_descriptor_v150(self)
    if self.curvature_mode=='individual':value.update(curvature_mode='individual',curvature_reference_step_deg=self.curvature_reference_step,curvature_reference_source=self.curvature_reference_source,curvature_overrides=self.curvature_overrides,invalid_policy='Only fully supported, calculable and physical corrected source targets contribute. All original inputs remain available to interpolation and its covariance.')
    return value
AggregateDataset.descriptor=_aggregate_descriptor_v160


_monitor_time_v150=H5Resolver.monitor_and_time
def _individual_raw_view_exposure(self,pol=None):
    dataset=_AGGREGATE_REGISTRY.get(getattr(self,'FILE_PATH',''))
    if dataset is None or dataset.curvature_mode!='individual':return _monitor_time_v150(self,pol)
    # Detector image is an unchanged raw union view. Its exposure labels must
    # describe those same raw members, not the later usable-target selection.
    pol=pol or next(iter(dataset.channels));channel=dataset.channels[pol];key='m2' if getattr(self,'monitor_channel','Monitor1')=='Monitor2' else 'm1';out=[]
    for field in (key,'time'):
        native=np.array([dataset.sources[v[3]]['channels'][pol][field][v[4]] for v in channel['observations']]);out.append(np.array([native[g].sum() if np.all(np.isfinite(native[g])) else np.nan for g in channel['groups']]))
    return tuple(out)
H5Resolver.monitor_and_time=_individual_raw_view_exposure


def _equivalent_curvature_plan(actual, recorded):
    """Allow only roundoff in derived trigonometric values of a checksum-verified plan."""
    import math
    if actual.get('algorithm')==_ANGULAR_CURVATURE:
        return _curvature_fingerprint(actual)==_curvature_fingerprint(recorded)
    normalized = _copy.deepcopy(actual)
    for source, channels in normalized['sources'].items():
        for pol, entry in channels.items():
            saved = recorded.get('sources', {}).get(source, {}).get(pol, {})
            fields = ['angular_shear_deg_per_column']
            if entry['origin'] != 'native override':
                fields.append('native_curvature')
            for field in fields:
                x, y = entry[field], saved.get(field)
                if type(y) is not float or not math.isfinite(y):
                    return False
                if x != y and (not x or not y or abs(x-y) > 2 * math.ulp(x)):
                    return False
                entry[field] = y
    return _json.dumps(normalized, sort_keys=True) == _json.dumps(recorded, sort_keys=True)


def _individual_curvature_plan(dataset,shared):
    settings=shared if isinstance(shared,dict) else None
    if settings is not None and settings.get('curvature_algorithm')==_ANGULAR_CURVATURE:
        reference=settings.get('curvature_reference_step_deg')
        if reference is None:reference=dataset.curvature_reference_step
        if reference is None:
            reference=next((step for source in dataset.sources for c in source['channels'].values() if (step:=_reference_angle_step(c['theta'])) is not None),None)
        if settings['curvature_convention']=='angular':shear=float(settings['curvature_shear_deg_per_pixel'])
        elif not settings['curvature']:shear=0.
        elif reference is None:raise ValueError('Enter an explicit signed reference step or direct angular shear.')
        else:shear=float(reference*np.tan(settings['curvature']))
        plan={}
        for source in dataset.sources:
            channels={}
            for pol,c in source['channels'].items():
                step=_reference_angle_step(c['theta']);override=dataset.curvature_overrides.get(source['sha256'])
                if override is not None:
                    if override and step is None:raise ValueError('Native radian override needs a nonzero reference angular step.')
                    native_shear=0. if not override else float(step*np.tan(override))
                else:native_shear=shear
                kappa=float(override) if override is not None else (float(np.arctan(native_shear/step)) if step else 0.)
                native=dict(settings,curvature=0.,curvature_convention='angular',curvature_shear_deg_per_pixel=native_shear,curvature_reference_step_deg=step)
                info=source.get('nomad') or {};missing=np.asarray(info.get('excluded_unrecorded_frames',[]),int)
                raw=np.asarray(c.get('raw_indices',c.get('raw',[])))
                breaks=[i for i in range(1,len(raw)) if np.any((missing>raw[i-1])&(missing<raw[i]))]
                spec=_angular_curvature_spec(native,c['theta'],breaks)
                spec['segments']=[g.tolist() for g in _angular_segments(c['theta'],breaks,spec['max_gap_deg'])]
                channels[pol]=dict(native_theta_step_deg=step,native_curvature=kappa,angular_shear_deg_per_column=native_shear,
                    origin='native override' if override is not None else 'shared angular shear',angular_curvature=spec)
            plan[source['sha256']]=channels
        return dict(shared_curvature=settings['curvature'],reference_theta_step_deg=reference,sources=plan,algorithm=_ANGULAR_CURVATURE,shared_angular_shear_deg_per_pixel=shear)
    if settings is not None:shared=settings['curvature']
    shared=_checked_curvature(shared);plan={};report=_copy.deepcopy(dataset.report)
    for source in dataset.sources:
        channels={};override=dataset.curvature_overrides.get(source['sha256'])
        for pol,channel in source['channels'].items():
            try:
                step=_native_theta_step(channel['theta'])
                if override is not None:kappa=override
                elif shared==0:kappa=0.
                else:
                    if dataset.curvature_reference_step is None or step is None:raise ValueError('nonzero individual curvature requires a regular original angle grid. No interpolation across missing native rows is allowed.')
                    with np.errstate(over='ignore',invalid='ignore'):kappa=_checked_curvature(np.arctan(np.tan(shared)*dataset.curvature_reference_step/step))
                if kappa and step is None:raise ValueError('nonzero native override requires a regular original grid.')
                shear=0. if kappa==0 else float(step*np.tan(kappa))
                if not np.isfinite(shear):raise ValueError('angular shear arithmetic overflowed.')
                channels[pol]=dict(native_theta_step_deg=step,native_curvature=kappa,angular_shear_deg_per_column=shear,origin='native override' if override is not None else 'shared value converted from reference step')
            except ValueError as ex:
                r=next(r for r in report if r['path']==source['path']);r['status']='rejected';r['reasons'].append(pol+': '+str(ex))
        plan[source['sha256']]=channels
    if any(r['status']=='rejected' for r in report):raise AggregateValidationError(report)
    return dict(shared_curvature=shared,reference_theta_step_deg=dataset.curvature_reference_step,sources=plan)


def _individual_pool_math(rate,exposure,gain,groups,valid,blocks,monitor_poisson,reference_keys,reference_rates,reference_variances,normalize=True):
    """Independent native corrections, followed by support-aware pooling.

    Blocks contain original source input columns, including inputs whose own
    corrected target is excluded. Such inputs may feed another valid target.
    """
    f=np.asarray(rate,float);e=np.asarray(exposure,float);gain=np.asarray(gain,float);valid=np.asarray(valid,bool);n=len(f);nb=len(groups)
    if n*nb>16000000:raise ValueError('Individual pooling exceeds the safe dense binning allocation limit.')
    if any(v.shape!=(n,) for v in (e,gain,valid)) or np.any(~np.isfinite(e)) or np.any(e<=0) or np.any(~np.isfinite(gain)) or np.any(gain<=0):raise ValueError('Invalid native individual exposure/response arrays.')
    if np.any(~np.isfinite(f[valid])):raise ValueError('A usable corrected point is non-finite.')
    m=np.zeros((nb,n))
    for b,g in enumerate(groups):m[b,g]=valid[g]
    active=m.sum(axis=1)>0;safe_f=np.where(valid,f,0.)
    if normalize:
        denominator=m@(e*gain);h=np.where(active,denominator,1.);y=(m@(e*safe_f))/h;transform=m*e[None,:]/h[:,None]
    else:denominator=np.ones(nb);h=denominator;y=m@(safe_f/gain);transform=m/gain[None,:]
    covariance=np.zeros((nb,nb));monitor_jacobians=[]
    for indices,core in blocks:
        t=transform[:,indices];covariance+=t@core['detector_covariance']@t.T
        if monitor_poisson:
            mm=m[:,indices];ee=e[indices]
            # Do not mask input monitor columns by target validity. An excluded
            # boundary target's original input can support another valid row.
            ff=np.nan_to_num(f[indices],nan=0.)
            dnum=mm*ff[None,:]-(mm*ee[None,:])@core['monitor_jacobian']/ee[None,:]
            jac=dnum/h[:,None]-y[:,None]*mm*gain[indices][None,:]/h[:,None]
            covariance+=(jac*ee[None,:])@jac.T;monitor_jacobians.append((indices,jac))
    ref_jac={};keys=np.asarray(reference_keys,object);rr=np.asarray(reference_rates,float)
    for key in sorted(set(keys)-{''}):
        belongs=keys==key
        jac=-y*(m@(e*gain/rr*belongs))/h if normalize else -(m@(safe_f/gain/rr*belongs))
        ref_jac[key]=jac;covariance+=np.outer(jac,jac)*float(reference_variances[key])
    covariance=(covariance+covariance.T)/2;y[~active]=np.nan
    if np.any(~np.isfinite(covariance)) or np.any(~np.isfinite(y[active])) or np.any(~np.isfinite(transform)):raise ValueError('Non-finite individual pooling arithmetic.')
    return dict(y=y,covariance=covariance,active=active,reference_jacobian=ref_jac,monitor_jacobians=monitor_jacobians,denominator=denominator)


def _individual_resolution(q,sig,weights,groups,valid):
    means=np.full(len(groups),np.nan);widths=np.full(len(groups),np.nan);spans=np.zeros(len(groups));kernels=[]
    for b,g in enumerate(groups):
        g=g[valid[g]]
        if len(g):
            mean,width,span,ww=_aggregate_resolution(q,sig,weights,[g]);means[b]=mean[0];widths[b]=width[0];spans[b]=span[0];kernels.append((g,ww[0]))
        else:kernels.append((g,np.empty(0)))
    return means,widths,spans,kernels


def _aggregate_diagnostic_reduction(owner,source,settings,db_name):
    dataset=owner.dataset
    if dataset.curvature_mode!='individual':return _aggregate_individual_reduction(owner,source,settings,db_name)
    configs=getattr(owner,'_aggregate_replay_configs',{});owner._aggregate_replay_configs={source['path']:source['unpack_config']}
    temporary=None
    try:
        temporary=AggregateDataset([source['path']],owner,epsilon=dataset.epsilon,bin_width=dataset.bin_width,mode=dataset.mode,attestation=dataset.attestation,curvature_mode='individual',curvature_reference_step=dataset.curvature_reference_step,curvature_overrides={source['sha256']:dataset.curvature_overrides[source['sha256']]} if source['sha256'] in dataset.curvature_overrides else {})
        return _aggregate_calculate_individual(owner,temporary,settings,db_name)
    finally:
        if temporary is not None:temporary.close()
        owner._aggregate_replay_configs=configs


def _aggregate_calculate(owner,dataset,settings,db_name=''):
    if dataset.curvature_mode=='individual':return _aggregate_calculate_individual(owner,dataset,settings,db_name)
    return _aggregate_calculate_pooled(owner,dataset,settings,db_name)


def _aggregate_calculate_individual(owner,dataset,settings,db_name=''):
    dataset.assert_unchanged()
    if not dataset.attestation:raise ValueError('Confirm and describe the common sample state.')
    plan=_individual_curvature_plan(dataset,settings);plan_sha=_hashlib.sha256(_json.dumps(plan,sort_keys=True,allow_nan=False).encode()).hexdigest()
    roi=owner._signal_detector_roi();shape=dataset.sources[0]['shape'];_validate_roi(roi,shape)
    bg=owner._background_detector_roi(roi,shape,strict=True) if settings['background'] else None
    if bg is not None and _rectangles_overlap(roi,bg):raise ValueError('Signal and background rectangles share detector pixels.')
    area=0. if bg is None else (roi[1]-roi[0])*(roi[3]-roi[2])/((bg[1]-bg[0])*(bg[3]-bg[2]))
    results=[]
    for pol,c in dataset.channels.items():
        obs=c['observations'];n=len(obs);groups=c['groups'];nb=len(groups);stats=dataset.statistics(pol,roi,bg);p=stats['projection'];bp=stats['background_projection'];norm=settings['normalization'];normalize=norm!='none';mon_poisson=norm=='monitor'
        if sum(len(s['channels'][pol]['theta'])**2 for s in dataset.sources)>16000000:raise ValueError('Individual native covariance blocks exceed the safe 16-million-entry allocation limit. Use fewer sources.')
        e=stats['m1'] if mon_poisson and settings['monitor_channel']=='Monitor1' else stats['m2'] if mon_poisson else stats['time'] if norm=='time' else np.ones(n)
        if np.any(~np.isfinite(e)) or np.any(e<=0):raise ValueError('Every original input requires a positive recorded selected exposure, including interpolation inputs.')
        if mon_poisson and (np.any(e!=np.floor(e)) or np.any(e>=2**53)):raise ValueError('Selected monitors must be original integer counts below 2**53.')
        if mon_poisson and any(s['channels'][pol]['scalar_monitor'] and len(s['channels'][pol]['theta'])>1 for s in dataset.sources):raise ValueError('A reused scalar monitor cannot represent independent native exposures.')
        theta_raw=c['theta'].copy();theta=theta_raw-settings['offset'];q=4*np.pi/settings['wavelength']*np.sin(np.deg2rad(theta))
        if np.any(abs(theta)>=90):raise ValueError('Effective angles must be strictly inside +/-90 degrees.')
        s1=c['s1'];s2=c['s2'];sig=np.array([_resolution_sigma_q(th,settings['wavelength'],settings['relative_wavelength_fwhm'],a,b,settings['l1'],settings['l2'],settings['rounded_sared']) for th,a,b in zip(theta,s1,s2)])
        beam_geometry=_beam_geometry_for_aggregate(dataset,pol,settings)
        predicted=_footprint_predictions(theta,s1,s2,settings,beam_geometry)
        physical=(theta>0)&(predicted>0) if settings['footprint'] else np.ones(n,bool);footprint=np.where(physical,predicted,1.) if settings['footprint'] else np.ones(n)
        base,rr,refkeys,rv=_aggregate_reference_terms(n,settings,footprint,s1,s2,pol,owner._db_details,db_name,owner);gain=base*rr
        if settings['direct_beam'] and any(ref.get('path')==s['path'] or ref.get('source_sha256')==s['sha256'] for ref in owner._db_details.values() for s in dataset.sources):raise ValueError('A sample scan cannot also be its independent reference.')
        used=np.full(n,bg is not None)&(q>settings['background_skip']);f=np.full(n,np.nan);full=np.zeros(n,bool);calc=np.zeros(n,bool);image=np.full(p.shape,np.nan);pixel_valid=np.zeros(p.shape,bool);blocks=[]
        for si,source in enumerate(dataset.sources):
            indices=np.array(sorted([j for j,v in enumerate(obs) if v[3]==si],key=lambda j:obs[j][4]),int)
            entry=plan['sources'][source['sha256']][pol];kappa=entry['native_curvature']
            if len(indices)>4096:raise ValueError(source['name']+': native individual covariance exceeds 4096 rows. Split the acquisition or use raw pooling with zero curvature.')
            core=_aggregate_shear_core(p[indices],roi[2:4],None if bg is None else bg[2:4],e[indices],kappa,used[indices],theta_raw[indices],None if bp is None else bp[indices],area,angular_spec=entry.get('angular_curvature'))
            f[indices]=core['rate'];full[indices]=core['full_support'];calc[indices]=core['calculable'];image[indices]=core['count_image'];pixel_valid[indices]=core['validity'];blocks.append((indices,core))
        valid=full&calc&physical&np.isfinite(f)
        pooled=_individual_pool_math(f,e,gain,groups,valid,blocks,mon_poisson,refkeys,rr,rv,normalize)
        active=pooled['active'];y=pooled['y'];cov=pooled['covariance']
        weights=e*gain if normalize else stats['m1'] if np.all(np.isfinite(stats['m1'])&(stats['m1']>0)) else stats['time'] if np.all(np.isfinite(stats['time'])&(stats['time']>0)) else np.ones(n)
        qb,sigma_b,spread,kcomponents=_individual_resolution(q,sig,weights,groups,valid)
        native_sigma_theta=_coordinate_resolution(sig,theta,settings['wavelength'],'Degrees','sigma');thb,sigma_th,_,_=_individual_resolution(theta,native_sigma_theta,weights,groups,valid)
        # An empty bin has no intensity estimate. Keep its geometrical position
        # for diagnostic arrays, but no resolution kernel or exported row.
        for b in np.flatnonzero(~active):qb[b]=np.mean(q[groups[b]]);thb[b]=np.mean(theta[groups[b]]);sigma_b[b]=0.;sigma_th[b]=0.
        mask=_select_reduction_rows(nb,settings['left'],settings['right'],settings['skip_first'],active,active,False,y,settings['keep_negative'],settings['remove_zero'],active)
        active_groups=[g for g,w in kcomponents];members=[g.tolist() for g in groups];active_members=[g.tolist() for g in active_groups]
        kernels=[dict(q=q[g].tolist(),sigma_q=sig[g].tolist(),theta=theta[g].tolist(),sigma_theta=native_sigma_theta[g].tolist(),weight=w.tolist()) for g,w in kcomponents]
        def weighted(arr):return np.array([float(w@arr[g]) if len(g) else float(np.mean(arr[groups[b]])) for b,(g,w) in enumerate(kcomponents)])
        def summed(arr):return np.array([arr[g].sum() if len(g) and np.all(np.isfinite(arr[g])) else np.nan for g in active_groups])
        projection=np.array([p[g].sum(axis=0) if len(g) else np.full(shape[1],np.nan) for g in active_groups]);bg_projection=None if bp is None else np.array([bp[g].sum(axis=0) if len(g) else np.full(shape[1],np.nan) for g in active_groups])
        display=np.full((nb,shape[1]),np.nan);support=np.zeros(display.shape,bool)
        for b,g in enumerate(active_groups):
            if len(g):support[b]=np.all(pixel_valid[g],axis=0);display[b]=np.nansum(image[g],axis=0);display[b,~support[b]]=np.nan
        for arr in (projection,bg_projection):
            if arr is not None and np.any(arr[active]>=2**53):raise ValueError('Accumulated projected counts exceed exact float64 integer range.')
        identities=[dict(source_sha256=dataset.sources[v[3]]['sha256'],raw_frame=int(v[2]),channel=pol) for v in obs];mapping=dict(observations=identities,bins=members)
        membership_sha=_hashlib.sha256(_json.dumps(mapping,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        kernel_sha=_hashlib.sha256(_json.dumps([[[format(float(v),'.10g') for v in k[name]] for name in ('q','sigma_q','theta','sigma_theta','weight')] for k in kernels],separators=(',',':')).encode()).hexdigest()
        reasons=[[] if valid[j] else [s for s,bad in [('incomplete_required_roi',not full[j]),('uncalculable',not calc[j]),('nonphysical_footprint',not physical[j]),('nonfinite_corrected_rate',not np.isfinite(f[j]))] if bad] for j in range(n)]
        validity_record=dict(active_members=active_members,excluded_observations=np.flatnonzero(~valid).tolist(),exclusion_reasons=reasons,empty_after_correction=np.flatnonzero(~active).tolist())
        validity_sha=_hashlib.sha256(_json.dumps(validity_record,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        counts=np.array([len(g) for g in active_groups]);m1=summed(stats['m1']);m2=summed(stats['m2']);times=summed(stats['time'])
        core=dict(rate=y.copy(),covariance=cov,full_support=active,calculable=active,signal_support=np.where(active,roi[3]-roi[2],0),background_support=np.where(active,0 if bg is None else bg[3]-bg[2],0),background_used=np.array([np.any(used[g]) for g in active_groups]),count_image=display,validity=support,exposure=summed(e) if normalize else np.ones(nb),source_columns=np.arange(shape[1]),shifts=np.zeros(shape[1]),reference_x=(roi[2]+roi[3]-1)/2,background_scale=area)
        coordinate=qb if settings['coordinate']=='Qz' else thb if settings['coordinate']=='Degrees' else np.deg2rad(thb);resolution=sigma_b.copy() if settings['coordinate']=='Qz' else sigma_th.copy() if settings['coordinate']=='Degrees' else np.deg2rad(sigma_th)
        if settings['width_convention']=='FWHM':resolution*=_SQ8LN2
        aggregation=dict(descriptor=dataset.descriptor(),membership=mapping,membership_sha256=membership_sha,resolution_kernel=kernels,kernel_sha256=kernel_sha,validity=validity_record,validity_sha256=validity_sha,curvature_plan=plan,curvature_plan_sha256=plan_sha,
            observations_per_bin=counts.tolist(),original_observations_per_bin=[len(g) for g in groups],theta_span_deg=[float(np.ptp(theta_raw[g])) if len(g) else 0. for g in active_groups],q_span=spread.tolist(),near_coincident=[bool(len(g) and np.ptp(theta_raw[g])<=dataset.epsilon) for g in active_groups],
            normalization='Sum(valid E_i * corrected native rate_i) / sum(valid E_i * response_i)' if normalize else 'Sum of valid individually response-divided corrected counts',position_weight='selected exposure times response' if normalize else 'Monitor 1 if complete, otherwise time, otherwise equal',sigma_theta_deg=sigma_th.tolist(),
            curvature='Each original scan corrected independently before grouping. Shared value converted using signed native angle steps; native overrides are explicit.',resolution_scope='Instrumental equivalent sigma plus valid-target grouping spread. Empirical shear has no calibrated physical bending-resolution model.',coordinate_policy='Q and theta centroids and widths use their own coordinates, and only usable corrected targets.')
        metadata=dict(version=EH_VERSION,source_file=dataset.path,source_sha256=owner._file_hash_cached(dataset.path),application_sha256=owner._file_hash_cached(__file__),pol=pol,settings=dict(settings),roi=list(roi),background_roi=None if bg is None else list(bg[2:]),background_detector_roi=bg,background_area_scale=area,reference_detector_column=core['reference_x'],exported_original_indices=np.flatnonzero(mask).tolist(),partial_original_indices=[],required_unsupported_original_indices=np.flatnonzero(~active).tolist(),exported_raw_frame_indices=np.flatnonzero(mask).tolist(),reduction_engine=_aggregate_engine_for_channels([dict(settings=settings)],True),aggregation=aggregation,direct_beam_references={k:owner._db_details[k] for k in rv},resolution_width=settings['width_convention'],resolution_coordinate=settings['coordinate'],resolution_model='Equivalent RMS of valid native instrumental widths and actual exposure/response-weighted positions',covariance_model='Independent native detector interpolation covariance plus complete monitor-weight derivatives and shared independent reference covariance',footprint_model=_footprint_description(settings),footprint_assumptions=_footprint_parameters(settings),beam_geometry=beam_geometry,roi_origin='Common unchanged source rectangles',row_index_definition='virtual union bin; all observations and exclusions retained in membership',scan_grid_uniform=bool(nb<2 or np.allclose(np.diff(thb),np.diff(thb)[0],rtol=1e-6,atol=1e-10)))
        result=dict(pol=pol,n=nb,mask=mask,q=qb,theta=thb,theta_raw=thb+settings['offset'],tth=weighted(c['tth']),y=y,covariance=cov,sigma_q=sigma_b,coordinate=coordinate,resolution=resolution,core=core,projection=projection,background_projection=bg_projection,s1=np.array([s1[g[0]] for g in groups]),s2=np.array([s2[g[0]] for g in groups]),footprint=weighted(footprint),predicted_footprint=weighted(predicted),metadata=metadata,monitor1=m1,monitor2=m2,raw_frame_indices=np.arange(nb),aggregate_times=times,aggregate_native_q=q,aggregate_native_sigma_q=sig,aggregate_member_theta=theta_raw,aggregate_counts_per_bin=counts,aggregate_kernel=kernels,aggregate_source_projection=p,aggregate_source_background_projection=bp,aggregate_source_monitor1=stats['m1'],aggregate_source_monitor2=stats['m2'],aggregate_source_time=stats['time'],aggregate_source_valid=valid,aggregate_source_corrected_rate=f)
        factors={}
        for key,jac in pooled['reference_jacobian'].items():factors['reference:'+key]=jac*np.sqrt(rv[key])
        for indices,jac in pooled['monitor_jacobians']:
            for col,index in enumerate(indices):
                v=obs[int(index)];source=dataset.sources[v[3]];channel=source['channels'][pol];origin='nxs:'+settings['monitor_channel'] if source['family']=='Nomad NeXus' else channel['monitor_origin'];key='sample-monitor:'+source['sha256']+':'+origin+':'+str(v[2]);factors[key]=factors.get(key,np.zeros(nb))+jac[:,col]*np.sqrt(e[index])
        result['aggregate_shared_factors']=factors;results.append(result)
    dataset.assert_unchanged();return results


class _IlluminationChoice(QtWidgets.QComboBox):
    # The reductions pane scrolls vertically. A wheel movement over a closed
    # combo must scroll the pane without changing the scientific settings.
    def wheelEvent(self, event):
        if self.view().isVisible():
            super().wheelEvent(event)
        else:
            event.ignore()


class _ManualChoice(QtWidgets.QComboBox):
    """Scientific setting: only explicit selection, never a mouse-wheel change."""
    def wheelEvent(self,event):
        event.ignore()


class _PrecisionLineEdit(QtWidgets.QLineEdit):
    """A formatted view of a float; editing the text replaces the stored value."""
    def __init__(self,*args):
        super().__init__(*args)
        self._exact=None;self._precision_tip=''
        self.textChanged.connect(self._clear_exact)
        self.textEdited.connect(self._clear_exact)

    def _clear_exact(self,*args):
        self._exact=None;self._refresh_precision_tooltip()

    def setToolTip(self,text):
        self._precision_tip=text;self._refresh_precision_tooltip()

    def _refresh_precision_tooltip(self):
        tip=getattr(self,'_precision_tip','')
        if self._exact is not None:tip+=(('\n' if tip else '')+'Full stored value: '+repr(self._exact[1]))
        super().setToolTip(tip)

    def setText(self,text):
        self._clear_exact()
        super().setText(text)

    def setExactValue(self,value,decimals):
        value=float(value)
        if not np.isfinite(value):raise ValueError('Nonfinite display value.')
        with QtCore.QSignalBlocker(self):super().setText(format(value,f'.{decimals}f'))
        self._exact=(self.text(),value);self._refresh_precision_tooltip()

    def formatExactValue(self,decimals):
        if self.text().strip():
            try:self.setExactValue(self.exactValue(),decimals)
            except ValueError:pass # leave invalid input visible for the usual validation

    def exactValue(self):
        value=self._exact[1] if self._exact is not None and self._exact[0]==self.text() else float(self.text())
        if not np.isfinite(value):raise ValueError('Nonfinite input.')
        return value


def _advanced_curvature_panel(parent,form,rows,title='Advanced curvature settings'):
    button=QtWidgets.QToolButton(parent);button.setText(title);button.setCheckable(True)
    button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon);button.setArrowType(QtCore.Qt.RightArrow)
    panel=QtWidgets.QWidget(parent);inner=QtWidgets.QFormLayout(panel);inner.setContentsMargins(0,0,0,0)
    inner.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
    for label,widget in rows:inner.addRow(label,widget)
    form.addRow(button);form.addRow(panel);panel.hide()
    button.toggled.connect(panel.setVisible)
    button.toggled.connect(lambda opened:button.setArrowType(QtCore.Qt.DownArrow if opened else QtCore.Qt.RightArrow))
    return button,panel


class GUI(Ui_MainWindow):

    dir_current = ""
    if platform.system() == 'Windows': dir_current = os.getcwd().replace("\\", "/") + "/"
    else:
        for i in sys.argv[0].split("/")[:-4]: dir_current += i + "/"

    def __init__(self):

        super(GUI, self).__init__()
        self.setupUi(self)
        self._apply_layout_refactor()
        self.f_sampleGeometry_ui_update()

        # Some parameters
        self.roiLocked = []
        self.SFM_FILE, self.SFMFileAlreadyAnalized, self.SFMFile2dCalculatedParams = "", "", []  # current file in Single File Mode
        self.SFM_psdUU, self.SFM_psdDU, self.SFM_psdUD, self.SFM_psdDD = [], [], [], []             # 2d arrays of pol detector
        self.th_current = ""                                                                            # current th point
        self.dict_overillCoeff = {}                                                                     # write calculated overillumination coefficients into library
        self.DB_INFO, self.dbAlreadyAnalized = {}, []                                                 # Write DB info into library
        self.roi_draw, self.roi_draw_bkg, self.roi_draw_2Dmap = [], [], []                             # ROI frames
        self.roi_oldCoord_Y, self.roi_draw_int = [], []                                                # Recalc intens if Y roi is changed
        self.trigger_showDetInt = True                                                                # Trigger to switch the detector image view
        self.res_aif = []                                                                               # Alpha_i vs Alpha_f array
        self.sampleCurvature_last = []                                                               # Last sample curvature (lets avoid extra recalcs)
        self.SFM_curvature_info = {}                                                                 # Runtime diagnostics for SFM curvature correction
        self.SFM_curvature_valid_masks = {}                                                      # Per-polarisation support mask for curvature interpolation
        self.SFM_curvature_partial_rows = {}                                                     # Scan rows calculated from incomplete curvature-corrected ROI(s)
        self._last_sfm_roi_overlap_dialog = None                                             # Avoid duplicate overlap dialogs from linked UI signals
        self.SFM_monitors_Y_selection = []  # List of column indices chosen for Y
        self.SFM_export_pols = []  # Polarisation labels matching SFM_export_* buffers

        # Triggers
        self.action_version.triggered.connect(self.f_menu_info)

        # Triggers: Buttons
        self.pushButton_importScans.clicked.connect(self.f_button_importRemoveScans)
        self.pushButton_deleteScans.clicked.connect(self.f_button_importRemoveScans)
        self.pushButton_importDB.clicked.connect(self.f_button_importRemoveDB)
        self.pushButton_deleteDB.clicked.connect(self.f_button_importRemoveDB)
        self.toolButton_saveAt.clicked.connect(self.f_button_saveDir)
        self.pushButton_reduceAll.clicked.connect(self.f_button_reduceAll)
        self.pushButton_reduceSFM.clicked.connect(self.f_button_reduceSFM)
        self.pushButton_clear.clicked.connect(self.f_button_clear)
        self.pushButton_SFM_2Dmap_export.clicked.connect(self.f_SFM_2Dmap_export)
        self.pushButton_SFM_detectorImage_showIntegratedRoi.clicked.connect(self.f_SFM_detectorImage_draw)
        self.horizontalSlider_SFM_detectorImage_index.valueChanged.connect(self.f_SFM_detectorImage_sliderChanged)

        # Triggers: LineEdits
        arr_LE_roi = [self.lineEdit_SFM_detectorImage_roiX_left, self.lineEdit_SFM_detectorImage_roiX_right, self.lineEdit_SFM_detectorImage_roiY_bottom, self.lineEdit_SFM_detectorImage_roiY_top, self.lineEdit_SFM_detectorImage_roi_bkgX_right]
        arr_LE_instr = [self.lineEdit_instrument_wavelength, self.lineEdit_instrument_distanceSampleToDetector, self.lineEdit_instrument_sampleCurvature]
        arr_LE_otherParam = [self.lineEdit_sampleLen, self.lineEdit_reductions_attenuatorDB, self.lineEdit_reductions_scaleFactor, self.lineEdit_reductions_subtractBkg_Skip,  self.lineEdit_instrument_wavelengthResolution, self.lineEdit_instrument_distanceS1ToSample, self.lineEdit_instrument_distanceS2ToSample, self.lineEdit_instrument_offsetFull, self.lineEdit_SFM_reflectivityPreview_skipPoints_right, self.lineEdit_SFM_reflectivityPreview_skipPoints_left]

        [i.editingFinished.connect(self.f_SFM_roi_update) for i in arr_LE_roi]
        [i.editingFinished.connect(self.f_SFM_reflectivityPreview_load) for i in arr_LE_otherParam + arr_LE_instr]
        [i.editingFinished.connect(self.f_SFM_2Dmap_draw) for i in arr_LE_instr + arr_LE_roi]

        # Triggers: ComboBoxes
        arr_CoB_detectorImage = [self.comboBox_SFM_detectorImage_incidentAngle, self.comboBox_SFM_detectorImage_polarisation, self.comboBox_SFM_detectorImage_colorScheme]
        arr_CoB_reflectivityPreview = [self.comboBox_reductions_divideByMonitorOrTime, self.comboBox_export_angle, self.comboBox_SFM_DB, self.comboBox_SFM_scan, self.comboBox_SFM_reflectivityPreview_view_angle, self.comboBox_SFM_reflectivityPreview_view_reflectivity]
        arr_CoB_2dmap = [self.comboBox_SFM_2Dmap_QxzThreshold, self.comboBox_SFM_2Dmap_polarisation, self.comboBox_SFM_2Dmap_axes, self.comboBox_SFM_scan,
                        self.comboBox_SFM_2Dmap_lowerNumberOfPointsBy, self.comboBox_SFM_2Dmap_view_scale]

        self.comboBox_SFM_scan.currentIndexChanged.connect(self.f_SFM_detectorImage_load)
        self.comboBox_reductions_divideByMonitorOrTime.currentIndexChanged.connect(self.f_DB_analaze)
        self.tabWidget_SFM.currentChanged.connect(self.f__maybe_refresh_monitors_tab)
        self.pushButton_SFM_monitors_export.clicked.connect(self.f_SFM_monitors_export)
        self.comboBox_SFM_scan.currentIndexChanged.connect(self.f_SFM_monitors_refresh)
        # Monitors table: context menu + header select + plot
        self.tableWidget_SFM_monitors.customContextMenuRequested.connect(self.f_SFM_monitors_contextMenu)
        self.tableWidget_SFM_monitors.horizontalHeader().sectionClicked.connect(self.f_SFM_monitors_selectColumn)
        self.tableWidget_SFM_monitors.verticalHeader().sectionClicked.connect(self.f_SFM_monitors_selectRow)
        self.pushButton_SFM_monitors_plot.clicked.connect(self.f_SFM_monitors_plot_matplotlib)
        self.comboBox_SFM_monitors_xaxis.currentIndexChanged.connect(self.f_SFM_monitors_plot_matplotlib)
        self.checkBox_SFM_monitors_logY.stateChanged.connect(self.f_SFM_monitors_plot_matplotlib)
        self.pushButton_SFM_monitors_chooseY.clicked.connect(self.f_SFM_monitors_chooseY)
        self.comboBox_SFM_monitors_style.currentIndexChanged.connect(self.f_SFM_monitors_plot_matplotlib)
        for i in arr_CoB_detectorImage:
            i.currentIndexChanged.connect(self.f_SFM_detectorImage_draw)
        self.comboBox_SFM_detectorImage_incidentAngle.currentIndexChanged.connect(self.f_SFM_detectorImage_syncSliderFromCombo)
        for i in arr_CoB_reflectivityPreview:
            i.currentIndexChanged.connect(self.f_SFM_reflectivityPreview_load)
        self.comboBox_sampleShape.currentIndexChanged.connect(self.f_sampleGeometry_ui_update)
        self.comboBox_sampleShape.currentIndexChanged.connect(self.f_SFM_reflectivityPreview_load)
        for i in arr_CoB_2dmap:
            i.currentIndexChanged.connect(self.f_SFM_2Dmap_draw)

        self._setup_quantitative_update()
        self.f_SFM_monitors_refresh()

        # Triggers: CheckBoxes
        self.checkBox_reductions_divideByMonitorOrTime.stateChanged.connect(self.f_DB_analaze)
        self.checkBox_reductions_normalizeByDB.stateChanged.connect(self.f_DB_analaze)
        self.checkBox_SFM_2Dmap_flip.stateChanged.connect(self.f_SFM_2Dmap_draw)

        arr_ChB_reflectivityPreview = [self.checkBox_reductions_divideByMonitorOrTime, self.checkBox_reductions_normalizeByDB, self.checkBox_reductions_attenuatorDB, self.checkBox_reductions_overilluminationCorr, self.checkBox_reductions_subtractBkg, self.checkBox_SFM_reflectivityPreview_showOverillumination, self.checkBox_SFM_reflectivityPreview_showZeroLevel, self.checkBox_SFM_reflectivityPreview_includeErrorbars, self.checkBox_rearrangeDbAfter, self.checkBox_reductions_scaleFactor, self.checkBox_export_resolutionLikeSared, self.checkBox_export_addResolutionColumn]
        [i.stateChanged.connect(self.f_SFM_reflectivityPreview_load) for i in arr_ChB_reflectivityPreview]

        self.checkBox_rearrangeDbAfter.stateChanged.connect(self.f_DB_assign)
        self.checkBox_reductions_subtractBkg.stateChanged.connect(self.f_SFM_detectorImage_draw)

        # Triggers: Sliders
        self.horizontalSlider_SFM_2Dmap_rescaleImage_x.valueChanged.connect(self.f_SFM_2Dmap_draw)
        self.horizontalSlider_SFM_2Dmap_rescaleImage_y.valueChanged.connect(self.f_SFM_2Dmap_draw)

    def _set_layout_margins(self, layout, margins=(8, 8, 8, 8), spacing=8):
        layout.setContentsMargins(*margins)
        layout.setSpacing(spacing)

    def _wrap_controls_row(self, parent, widgets):
        row = QtWidgets.QWidget(parent)
        lay = QtWidgets.QHBoxLayout(row)
        self._set_layout_margins(lay, (0, 0, 0, 0), 8)
        for item in widgets:
            if item == 'stretch':
                lay.addStretch(1)
            elif isinstance(item, tuple) and len(item) == 2 and item[0] == 'spacing':
                lay.addSpacing(item[1])
            else:
                lay.addWidget(item, 0)
        return row

    def _refactor_simple_groups(self):
        if self.groupBox_sampleLen.layout() is None:
            form = QtWidgets.QFormLayout(self.groupBox_sampleLen)
            self._set_layout_margins(form, (10, 10, 10, 10), 8)
            self.label_sampleLen.setMinimumWidth(150)
            self.lineEdit_sampleLen.setMinimumWidth(90)
            self.lineEdit_sampleLen.setMaximumWidth(120)
            self.comboBox_sampleShape.setMinimumWidth(140)
            form.addRow(self.label_sampleLen, self.lineEdit_sampleLen)
            self.label_sampleShape.setText('Shape')
            self.comboBox_sampleShape.setAccessibleName('Sample shape')
            self.comboBox_sampleShape.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            shape_row = QtWidgets.QHBoxLayout()
            shape_row.addWidget(self.label_sampleShape)
            shape_row.addWidget(self.comboBox_sampleShape, 1)
            form.addRow(shape_row)
            form.addRow(self.label_sampleDy, self.lineEdit_sampleDy)
            self.lineEdit_sampleDy.setMinimumWidth(90)
            self.lineEdit_sampleDy.setMaximumWidth(120)

        if self.groupBox_saveAt.layout() is None:
            lay = QtWidgets.QHBoxLayout(self.groupBox_saveAt)
            self._set_layout_margins(lay, (10, 10, 10, 10), 8)
            lay.addWidget(self.lineEdit_saveAt, 1)
            lay.addWidget(self.toolButton_saveAt, 0)

        if self.groupBox_recheckFilesInSFM.layout() is None:
            lay = QtWidgets.QVBoxLayout(self.groupBox_recheckFilesInSFM)
            self._set_layout_margins(lay, (10, 10, 10, 10), 6)
            lay.addWidget(self.listWidget_recheckFilesInSFM, 1)

        if self.groupBox_SFM_scan.layout() is None:
            lay = QtWidgets.QHBoxLayout(self.groupBox_SFM_scan)
            self._set_layout_margins(lay, (10, 10, 10, 10), 8)
            self.comboBox_SFM_scan.setMinimumWidth(260)
            self.comboBox_SFM_DB.setMinimumWidth(85)
            lay.addWidget(self.label_SFM_scan, 0)
            lay.addWidget(self.comboBox_SFM_scan, 1)
            lay.addSpacing(8)
            lay.addWidget(self.label_SFM_DB, 0)
            lay.addWidget(self.comboBox_SFM_DB, 0)

    def _refactor_data_group(self):
        if self.groupBox_data.layout() is not None:
            return

        self.tableWidget_scans.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.tableWidget_DB.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.tableWidget_scans.setMinimumHeight(220)
        self.tableWidget_DB.setMinimumHeight(150)

        top_buttons = self._wrap_controls_row(self.groupBox_data, [self.pushButton_deleteScans, 'stretch', self.pushButton_importScans])
        db_buttons = self._wrap_controls_row(self.groupBox_data, [self.pushButton_deleteDB, 'stretch', self.pushButton_importDB])

        lay = QtWidgets.QVBoxLayout(self.groupBox_data)
        self._set_layout_margins(lay, (10, 10, 10, 10), 6)
        lay.addWidget(self.label_dataFiles, 0)
        lay.addWidget(self.tableWidget_scans, 5)
        lay.addWidget(top_buttons, 0)
        lay.addWidget(self.label_DB_files, 0)
        lay.addWidget(self.checkBox_rearrangeDbAfter, 0)
        lay.addWidget(self.tableWidget_DB, 3)
        lay.addWidget(db_buttons, 0)

    def _refactor_reductions_tabs(self):
        if self.tab_reductions.layout() is None:
            lay = QtWidgets.QVBoxLayout(self.tab_reductions)
            self._set_layout_margins(lay, (10, 10, 10, 10), 8)
            row_div = self._wrap_controls_row(self.tab_reductions, [self.checkBox_reductions_divideByMonitorOrTime, self.comboBox_reductions_divideByMonitorOrTime, 'stretch'])
            lay.addWidget(row_div, 0)
            lay.addWidget(self.checkBox_reductions_normalizeByDB, 0)
            lay.addWidget(self.checkBox_reductions_attenuatorDB, 0)
            lay.addWidget(self.lineEdit_reductions_attenuatorDB, 0)
            lay.addWidget(self.checkBox_reductions_scaleFactor, 0)
            lay.addWidget(self.lineEdit_reductions_scaleFactor, 0)
            lay.addWidget(self.checkBox_reductions_subtractBkg, 0)
            lay.addWidget(self.lineEdit_reductions_subtractBkg_Skip, 0)
            lay.addWidget(self.checkBox_reductions_overilluminationCorr, 0)
            lay.addStretch(1)

        if self.tab_instrumentSettings.layout() is None:
            form = QtWidgets.QFormLayout(self.tab_instrumentSettings)
            self._set_layout_margins(form, (10, 10, 10, 10), 8)
            form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
            form.addRow(self.label_instrument_wavelength, self.lineEdit_instrument_wavelength)
            form.addRow(self.label_instrument_wavelengthResolution, self.lineEdit_instrument_wavelengthResolution)
            form.addRow(self.label_instrument_distanceS1ToSample, self.lineEdit_instrument_distanceS1ToSample)
            form.addRow(self.label_instrument_distanceS2ToSample, self.lineEdit_instrument_distanceS2ToSample)
            form.addRow(self.label_instrument_distanceSampleToDetector, self.lineEdit_instrument_distanceSampleToDetector)
            form.addRow(self.label_instrument_sampleCurvature, self.lineEdit_instrument_sampleCurvature)
            form.addRow(self.label_instrument_offsetFull, self.lineEdit_instrument_offsetFull)

        if self.tab_exportOptions.layout() is None:
            lay = QtWidgets.QVBoxLayout(self.tab_exportOptions)
            self._set_layout_margins(lay, (10, 10, 10, 10), 8)
            lay.addWidget(self.checkBox_export_addResolutionColumn, 0)
            lay.addWidget(self.checkBox_export_resolutionLikeSared, 0)
            lay.addWidget(self.checkBox_export_removeZeros, 0)
            row = self._wrap_controls_row(self.tab_exportOptions, [self.label_export_angle, self.comboBox_export_angle, 'stretch'])
            lay.addWidget(row, 0)
            lay.addStretch(1)

    def _refactor_detector_tab(self):
        if self.tab_SFM_detectorImage.layout() is not None:
            return

        self.graphicsView_SFM_detectorImage.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.graphicsView_SFM_detectorImage_roi.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.MinimumExpanding)
        self.graphicsView_SFM_detectorImage_roi.setMinimumHeight(90)

        top_row = self._wrap_controls_row(
            self.tab_SFM_detectorImage,
            [
                self.label_SFM_detectorImage_polarisation,
                self.comboBox_SFM_detectorImage_polarisation,
                self.label_SFM_detectorImage_colorScheme,
                self.comboBox_SFM_detectorImage_colorScheme,
                'stretch',
                self.pushButton_SFM_detectorImage_showIntegratedRoi,
            ],
        )

        navigation_row = self._wrap_controls_row(
            self.tab_SFM_detectorImage,
            [
                self.label_SFM_detectorImage_cursor,
                self.horizontalSlider_SFM_detectorImage_index,
                self.label_SFM_detectorImage_incidentAngle,
                self.comboBox_SFM_detectorImage_incidentAngle,
                'stretch',
            ],
        )

        info_widget = QtWidgets.QWidget(self.tab_SFM_detectorImage)
        info_grid = QtWidgets.QGridLayout(info_widget)
        self._set_layout_margins(info_grid, (0, 0, 0, 0), 6)
        row = 0
        info_grid.addWidget(self.label_SFM_detectorImage_roi, row, 0)
        info_grid.addWidget(self.checkBox_SFM_detectorImage_lockRoi, row, 1)
        info_grid.addWidget(self.label_SFM_detectorImage_roiX_left, row, 2)
        info_grid.addWidget(self.lineEdit_SFM_detectorImage_roiX_left, row, 3)
        info_grid.addWidget(self.label_SFM_detectorImage_roiY_bottom, row, 4)
        info_grid.addWidget(self.lineEdit_SFM_detectorImage_roiY_bottom, row, 5)
        info_grid.addWidget(self.label_SFM_detectorImage_roi_bkg, row, 6)
        info_grid.addWidget(self.label_SFM_detectorImage_roi_bkgX_left, row, 7)
        info_grid.addWidget(self.lineEdit_SFM_detectorImage_roi_bkgX_left, row, 8)
        info_grid.addWidget(self.label_SFM_detectorImage_time, row, 9)
        info_grid.addWidget(self.lineEdit_SFM_detectorImage_time, row, 10)
        info_grid.addWidget(self.label_SFM_detectorImage_slits, row, 11)
        info_grid.addWidget(self.label_SFM_detectorImage_slits_s1hg, row, 12)
        info_grid.addWidget(self.lineEdit_SFM_detectorImage_slits_s1hg, row, 13)
        row = 1
        info_grid.addWidget(self.label_SFM_detectorImage_roiX_right, row, 2)
        info_grid.addWidget(self.lineEdit_SFM_detectorImage_roiX_right, row, 3)
        info_grid.addWidget(self.label_SFM_detectorImage_roiY_top, row, 4)
        info_grid.addWidget(self.lineEdit_SFM_detectorImage_roiY_top, row, 5)
        info_grid.addWidget(self.label_SFM_detectorImage_roi_bkgX_right, row, 7)
        info_grid.addWidget(self.lineEdit_SFM_detectorImage_roi_bkgX_right, row, 8)
        info_grid.addWidget(self.label_SFM_detectorImage_slits_s2hg, row, 12)
        info_grid.addWidget(self.lineEdit_SFM_detectorImage_slits_s2hg, row, 13)
        info_grid.setColumnStretch(14, 1)

        lay = QtWidgets.QVBoxLayout(self.tab_SFM_detectorImage)
        self._set_layout_margins(lay, (6, 6, 6, 6), 6)
        lay.addWidget(top_row, 0)
        lay.addWidget(navigation_row, 0)
        lay.addWidget(self.graphicsView_SFM_detectorImage, 1)
        lay.addWidget(self.graphicsView_SFM_detectorImage_roi, 0)
        lay.addWidget(info_widget, 0)

        self.graphicsView_SFM_detectorImage_roi.setVisible(False)

    def _refactor_reflectivity_tab(self):
        if self.tab_SFM_reflectivityPreview.layout() is not None:
            return

        top_row = self._wrap_controls_row(
            self.tab_SFM_reflectivityPreview,
            [
                self.checkBox_SFM_reflectivityPreview_showOverillumination,
                self.checkBox_SFM_reflectivityPreview_showZeroLevel,
                'stretch',
                self.label_SFM_reflectivityPreview_view_reflectivity,
                self.comboBox_SFM_reflectivityPreview_view_reflectivity,
                self.label_SFM_reflectivityPreview_view_angle,
                self.comboBox_SFM_reflectivityPreview_view_angle,
            ],
        )
        bottom_row = self._wrap_controls_row(
            self.tab_SFM_reflectivityPreview,
            [
                self.checkBox_SFM_reflectivityPreview_includeErrorbars,
                'stretch',
                self.label_SFM_reflectivityPreview_skipPoints_left,
                self.lineEdit_SFM_reflectivityPreview_skipPoints_left,
                self.label_SFM_reflectivityPreview_skipPoints_right,
                self.lineEdit_SFM_reflectivityPreview_skipPoints_right,
            ],
        )

        lay = QtWidgets.QVBoxLayout(self.tab_SFM_reflectivityPreview)
        self._set_layout_margins(lay, (6, 6, 6, 6), 6)
        lay.addWidget(top_row, 0)
        lay.addWidget(bottom_row, 0)
        lay.addWidget(self.graphicsView_SFM_reflectivityPreview, 1)

    def _refactor_monitors_tab(self):
        if self.tab_SFM_monitors.layout() is not None:
            return

        header = self._wrap_controls_row(self.tab_SFM_monitors, [self.label_SFM_monitors, 'stretch', self.pushButton_SFM_monitors_export])
        controls = self._wrap_controls_row(
            self.tab_SFM_monitors,
            [
                self.label_SFM_monitors_xaxis,
                self.comboBox_SFM_monitors_xaxis,
                self.checkBox_SFM_monitors_logY,
                self.pushButton_SFM_monitors_plot,
                self.pushButton_SFM_monitors_chooseY,
                'stretch',
                self.label_SFM_monitors_style,
                self.comboBox_SFM_monitors_style,
            ],
        )

        lay = QtWidgets.QVBoxLayout(self.tab_SFM_monitors)
        self._set_layout_margins(lay, (6, 6, 6, 6), 6)
        lay.addWidget(header, 0)
        lay.addWidget(self.tableWidget_SFM_monitors, 3)
        lay.addWidget(controls, 0)
        lay.addWidget(self.frame_SFM_monitors_sep, 0)
        lay.addWidget(self.toolbar_SFM_monitors, 0)
        lay.addWidget(self.canvas_SFM_monitors, 2)

    def _refactor_2d_tab(self):
        if self.tab_2Dmap.layout() is not None:
            return

        row1 = self._wrap_controls_row(
            self.tab_2Dmap,
            [
                self.checkBox_SFM_2Dmap_flip,
                self.label_SFM_2Dmap_QxzThreshold,
                self.comboBox_SFM_2Dmap_QxzThreshold,
                'stretch',
                self.label_SFM_2Dmap_view_scale,
                self.comboBox_SFM_2Dmap_view_scale,
                self.label_SFM_2Dmap_polarisation,
                self.comboBox_SFM_2Dmap_polarisation,
                self.label_SFM_2Dmap_axes,
                self.comboBox_SFM_2Dmap_axes,
            ],
        )
        row2 = self._wrap_controls_row(
            self.tab_2Dmap,
            [
                self.label_SFM_2Dmap_lowerNumberOfPointsBy,
                self.comboBox_SFM_2Dmap_lowerNumberOfPointsBy,
                'stretch',
                self.label_SFM_2Dmap_rescaleImage_x,
                self.horizontalSlider_SFM_2Dmap_rescaleImage_x,
                self.label_SFM_2Dmap_rescaleImage_y,
                self.horizontalSlider_SFM_2Dmap_rescaleImage_y,
                self.pushButton_SFM_2Dmap_export,
            ],
        )

        self._2d_display_container = QtWidgets.QWidget(self.tab_2Dmap)
        self._2d_display_stack = QtWidgets.QStackedLayout(self._2d_display_container)
        self._set_layout_margins(self._2d_display_stack, (0, 0, 0, 0), 0)
        self._2d_display_stack.addWidget(self.graphicsView_SFM_2Dmap)
        self._2d_display_stack.addWidget(self.graphicsView_SFM_2Dmap_Qxz_theta)

        lay = QtWidgets.QVBoxLayout(self.tab_2Dmap)
        self._set_layout_margins(lay, (6, 6, 6, 6), 6)
        lay.addWidget(row1, 0)
        lay.addWidget(row2, 0)
        lay.addWidget(self._2d_display_container, 1)

    def _apply_layout_refactor(self):
        self._refactor_simple_groups()
        self._refactor_data_group()
        self._refactor_reductions_tabs()
        self._refactor_detector_tab()
        self._refactor_reflectivity_tab()
        self._refactor_monitors_tab()
        self._refactor_2d_tab()

        if self.centralwidget.layout() is not None:
            return

        # Prefer 280 px, but allow the splitter/scroll area to work better on small screens.
        self.groupBox_data.setMinimumWidth(240)
        self.groupBox_data.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Expanding)
        self.tabWidget_reductions.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Expanding)
        self.groupBox_recheckFilesInSFM.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Expanding)
        self.tabWidget_SFM.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        main_layout = QtWidgets.QHBoxLayout(self.centralwidget)
        self._set_layout_margins(main_layout, (10, 8, 10, 8), 10)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self.centralwidget)
        # Allow users on small screens to temporarily collapse side panels.
        splitter.setChildrenCollapsible(True)
        main_layout.addWidget(splitter, 1)

        left_pane = QtWidgets.QWidget(splitter)
        middle_pane = QtWidgets.QWidget(splitter)
        right_pane = QtWidgets.QWidget(splitter)

        left_layout = QtWidgets.QVBoxLayout(left_pane)
        middle_layout = QtWidgets.QVBoxLayout(middle_pane)
        right_layout = QtWidgets.QVBoxLayout(right_pane)
        for lay in (left_layout, middle_layout, right_layout):
            self._set_layout_margins(lay, (0, 0, 0, 0), 8)

        left_layout.addWidget(self.label_h5Scans, 0)
        left_layout.addWidget(self.groupBox_data, 1)

        middle_layout.addWidget(self.label_sample, 0)
        middle_layout.addWidget(self.groupBox_sampleLen, 0)
        middle_layout.addWidget(self.label_reductions, 0)
        middle_layout.addWidget(self.tabWidget_reductions, 1)
        middle_layout.addWidget(self.label_saveAt, 0)
        middle_layout.addWidget(self.groupBox_saveAt, 0)

        middle_buttons = self._wrap_controls_row(middle_pane, [self.pushButton_clear, 'stretch', self.pushButton_reduceAll])
        middle_layout.addWidget(middle_buttons, 0)

        middle_layout.addWidget(self.label_recheckFilesInSFM, 0)
        middle_layout.addWidget(self.groupBox_recheckFilesInSFM, 1)

        right_header = self._wrap_controls_row(right_pane, [self.label_SFM, 'stretch', self.pushButton_reduceSFM])
        right_layout.addWidget(right_header, 0)
        right_layout.addWidget(self.groupBox_SFM_scan, 0)
        right_layout.addWidget(self.tabWidget_SFM, 1)

        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 2)
        splitter.setStretchFactor(2, 5)
        splitter.setSizes([290, 290, 600])

        self.setStyleSheet(self.styleSheet() + """
            QGroupBox {
                margin-top: 6px;
            }
            QTableWidget, QListWidget, QTabWidget::pane {
                border-radius: 4px;
            }
            QLineEdit {
                min-height: 22px;
            }
        """)

    def resizeEvent(self, event):
        super(GUI, self).resizeEvent(event)
        try:
            vp_w = max(180, self.tableWidget_scans.viewport().width())
            col0 = min(200, max(140, vp_w - 70))
            self.tableWidget_scans.setColumnWidth(0, col0)
            self.tableWidget_scans.setColumnWidth(1, max(45, vp_w - col0 - 4))
            self.tableWidget_scans.setColumnWidth(2, 0)
            self.tableWidget_DB.setColumnWidth(0, max(120, self.tableWidget_DB.viewport().width()))
            self.tableWidget_DB.setColumnWidth(1, 0)
        except Exception:
            pass

    def _parse_positive_factor(self, raw_text, default_value, field_label):
        txt = str(raw_text).strip() if raw_text is not None else ""
        try:
            value = float(default_value) if txt == "" else float(txt)
        except Exception:
            raise ValueError(f"Error: Recheck '{field_label}' field. Use a finite number > 0.")

        if (not np.isfinite(value)) or value <= 0:
            raise ValueError(f"Error: Recheck '{field_label}' field. Use a finite number > 0.")
        return value

    def _current_sfm_roi_overlap(self):
        if not self.checkBox_reductions_subtractBkg.isChecked():return None
        try:
            a=self._signal_detector_roi();b=self._background_detector_roi(a)
            return (max(a[2],b[2]),min(a[3],b[3])) if b is not None and _rectangles_overlap(a,b) else None
        except (ValueError,AttributeError):return None

    def _validate_sfm_nonoverlapping_rois(self,show_dialog=True,force_dialog=False):
        overlap=self._current_sfm_roi_overlap()
        if overlap is None:self._last_sfm_roi_overlap_dialog=None;return True
        message='Signal and background ROIs must not share detector pixels. Redefine one window.'
        self.statusbar.showMessage('Error: '+message)
        if show_dialog and (force_dialog or self._last_sfm_roi_overlap_dialog!=overlap):QtWidgets.QMessageBox.critical(self,'Overlapping ROIs',message,QtWidgets.QMessageBox.Ok)
        self._last_sfm_roi_overlap_dialog=overlap;return False

    def _show_curvature_unsupported_cells_warning(self, curvature_info):
        signature = (self.SFM_FILE, self.lineEdit_instrument_sampleCurvature.exactValue(),self.comboBox_curvature_convention.currentData(),self.lineEdit_curvature_reference.exactValue() if self.lineEdit_curvature_reference.text().strip() else None,self.lineEdit_curvature_gap.text(),
                     self.lineEdit_SFM_detectorImage_roiX_left.text(), self.lineEdit_SFM_detectorImage_roiX_right.text(),
                     self.lineEdit_SFM_detectorImage_roi_bkgX_right.text(), self.checkBox_reductions_subtractBkg.isChecked(),
                     self.lineEdit_reductions_subtractBkg_Skip.text())
        if signature == self._last_curvature_warning:
            return
        self._last_curvature_warning = signature
        text = ('Some required ROI cells have no interpolation support. They remain invalid.\n\n'
                'Primary exports exclude these points. To retain provisional supported-cell sums, enable '
                "'Include provisional points (incomplete ROI)'. No peak-width rescaling is applied.\n\n"
                'Recommended trimming counts are informational. Your skip fields were not changed.\n')
        for r in self._sfm_results:
            rows = np.flatnonzero(~r['core']['full_support']).tolist()
            rec = _unsupported_edge_trim_recommendation(rows, r['n'])
            text += f"\n{r['pol']}: start={rec['recommended_remove_start_points']}, end={rec['recommended_remove_end_points']}; rows={_compact_index_ranges(rows)}"
        QtWidgets.QMessageBox.warning(self, 'Curvature support', text, QtWidgets.QMessageBox.Ok)

    def _shape_requires_transverse_field(self, shape_mode):
        return shape_mode in ('Disk / Ellipse', 'Square rotated by 45° / Diamond')

    def _checked_dy(self, text):
        value = _positive_number(text, 'Transverse sample size')
        if value > 500:
            raise ValueError('Transverse sample size exceeds 500 mm.')
        return value

    def _initial_dy(self):
        text = self.lineEdit_sampleLen.text().strip()
        try:
            self._checked_dy(text)
        except ValueError:
            return ''
        return text

    def _reset_illumination(self):
        for box, key in ((self.comboBox_footprintCoverage, _FOOTPRINT_PATHS),
                         (self.comboBox_footprintNormalization, 'conditional')):
            with QtCore.QSignalBlocker(box):
                index = box.findData(key)
                if index < 0:
                    raise RuntimeError('Missing illumination default')
                box.setCurrentIndex(index)
        self._footprint_controls_changed(redraw=False)

    def _finish_dy(self):
        text = self.lineEdit_sampleDy.text().strip()
        required = (self._shape_requires_transverse_field(self.comboBox_sampleShape.currentText())
                    or self.comboBox_footprintNormalization.currentData() == 'full_beam')
        try:
            if required or text:
                self._checked_dy(text)
        except ValueError:
            self.lineEdit_sampleDy.setText(self._accepted_dy)
            self.statusbar.showMessage('Invalid D_y. Enter a size greater than 0 and at most 500 mm.', 8000)
            return
        self._accepted_dy = text
        self._footprint_controls_changed()

    def f_sampleGeometry_ui_update(self, *shape_event):
        shape = self.comboBox_sampleShape.currentText()
        shaped = self._shape_requires_transverse_field(shape)
        if shape_event and not getattr(self, '_summary_restore_depth', 0):
            self.lineEdit_sampleDy.setText(self._initial_dy() if shaped else '')
        self._accepted_dy = self.lineEdit_sampleDy.text()
        if shape == 'Disk / Ellipse':
            dx = 'Longitudinal axis D_x'
            tip = 'Full axis lengths. Equal axes give a disk. Edit D_y independently for an ellipse.'
        elif shape == 'Square rotated by 45° / Diamond':
            dx = 'Longitudinal diagonal D_x'
            tip = 'Full diagonals, not side lengths. Equal diagonals give a square at 45°. Edit D_y independently for a diamond.'
        else:
            dx = 'Sample length D_x'
            tip = 'Full transverse extent. Optional for conditional rectangle correction.'
        self.label_sampleLen.setText(dx+' (mm)')
        self.label_sampleDy.setText('Transverse dim D_y (mm)' if shaped else 'Transverse size D_y (mm)')
        self.lineEdit_sampleDy.setPlaceholderText('0 < D_y ≤ 500')
        self.lineEdit_sampleDy.setToolTip(tip+' Enter 0 < D_y ≤ 500 mm.')
        self.lineEdit_sampleLen.setToolTip(tip)
        finite = hasattr(self, 'comboBox_footprintCoverage') and self.comboBox_footprintCoverage.currentData() in (_FOOTPRINT_FINITE,_FOOTPRINT_AUTO,_FOOTPRINT_PATHS)
        self.label_sampleDy.setVisible(shaped or finite)
        self.lineEdit_sampleDy.setVisible(shaped or finite)
        for name in ('label_beamTransverseWidth', 'lineEdit_beamTransverseWidth', 'label_beamLongitudinalSupport', 'lineEdit_beamLongitudinalSupport', 'label_footprintNormalization', 'comboBox_footprintNormalization'):
            if hasattr(self, name):
                getattr(self, name).setVisible(finite)

    def _setup_finite_beam_controls(self):
        self.groupBox_transverseIllumination = QtWidgets.QGroupBox('Transverse illumination', self.tab_reductions)
        form = QtWidgets.QFormLayout(self.groupBox_transverseIllumination)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        reduction_layout = self.tab_reductions.layout()
        if isinstance(reduction_layout, QtWidgets.QFormLayout):
            reduction_layout.addRow(self.groupBox_transverseIllumination)
        else:
            reduction_layout.addWidget(self.groupBox_transverseIllumination)
        self.comboBox_footprintCoverage = _IlluminationChoice(self.groupBox_transverseIllumination)
        self.comboBox_footprintCoverage.setObjectName('footprint_coverage')
        self.comboBox_footprintCoverage.addItem('Full sample width', _FOOTPRINT_LEGACY)
        self.comboBox_footprintCoverage.addItem('Recorded finite beam (v170 replay)', _FOOTPRINT_FINITE)
        self.comboBox_footprintCoverage.addItem('Parallel apertures (v171)', _FOOTPRINT_AUTO)
        self.comboBox_footprintCoverage.addItem('Two-slit vertical profile', _FOOTPRINT_PATHS)
        # Keep stable recipe keys for programmatic replay only. Disabled rows
        # are also skipped by keyboard, mouse wheel and incremental search.
        for mode in (_FOOTPRINT_FINITE, _FOOTPRINT_AUTO):
            row = self.comboBox_footprintCoverage.findData(mode)
            self.comboBox_footprintCoverage.model().item(row).setEnabled(False)
            self.comboBox_footprintCoverage.view().setRowHidden(row, True)
        self.comboBox_footprintCoverage.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.comboBox_footprintCoverage.setMinimumContentsLength(18)
        self.comboBox_footprintCoverage.setMaximumWidth(280)
        self.comboBox_footprintCoverage.setToolTip('Recommended: two-slit vertical profile from recorded apertures. Full sample width assumes uniform illumination, so D_y cancels in the normalized average.')
        self.label_beamTransverseWidth = QtWidgets.QLabel('Beam size B_y at sample (mm)', self.groupBox_transverseIllumination)
        self.lineEdit_beamTransverseWidth = QtWidgets.QLineEdit(self.groupBox_transverseIllumination)
        self.lineEdit_beamTransverseWidth.setObjectName('beam_transverse_width_mm')
        self.lineEdit_beamTransverseWidth.setReadOnly(True)
        self.lineEdit_beamTransverseWidth.setPlaceholderText('read from raw file')
        self.lineEdit_beamTransverseWidth.setToolTip('Read-only full vertical support at the sample. The two-slit model propagates all allowed paths between recorded vertical apertures, using the existing slit-sample distances. Its plateau is generally narrower than its support. The parallel mode retains the earlier negligible-divergence approximation. Ranges retain variable-opening information.')
        self.label_beamLongitudinalSupport=QtWidgets.QLabel('Horizontal support width (mm)',self.groupBox_transverseIllumination)
        self.lineEdit_beamLongitudinalSupport=QtWidgets.QLineEdit(self.groupBox_transverseIllumination)
        self.lineEdit_beamLongitudinalSupport.setReadOnly(True)
        self.lineEdit_beamLongitudinalSupport.setPlaceholderText('read from raw file')
        self.lineEdit_beamLongitudinalSupport.setToolTip('Full horizontal support of the existing two-slit trapezoid at the sample. This is not its FWHM. Variable openings retain their own responses.')
        self.lineEdit_sampleDy.clear()
        self.lineEdit_sampleDy.setObjectName('sample_transverse_size_mm')
        self.lineEdit_sampleDy.setPlaceholderText('0 < D_y ≤ 500')
        self.label_sampleDy.setText('Sample transverse size D_y (mm)')
        self.lineEdit_sampleDy.setToolTip('User-entered physical sample extent perpendicular to the reflection plane. For a disk use its diameter, for an ellipse its transverse axis, and for a square at 45 degrees its diagonal. Required for nonrectangular shape correction or full-beam normalization. A conditional rectangle response does not need this size.')
        self.label_footprintNormalization = QtWidgets.QLabel('Footprint normalization', self.groupBox_transverseIllumination)
        self.comboBox_footprintNormalization = _IlluminationChoice(self.groupBox_transverseIllumination)
        self.comboBox_footprintNormalization.setObjectName('footprint_normalization')
        self.comboBox_footprintNormalization.addItem('Within transverse sample span', 'conditional')
        self.comboBox_footprintNormalization.addItem('Full incident beam', 'full_beam')
        self.comboBox_footprintNormalization.setToolTip('Conditional is the default for relative reduction. Full incident beam also includes transverse beam losses. Choose according to the actual flux reference. Direct-beam normalization does not change this choice automatically; match the reference acceptance and avoid counting transverse losses twice.')
        self.checkBox_SFM_reflectivityPreview_showOverillumination.setToolTip('Show the selected spatial capture response. Its flux reference is the footprint normalization convention, independently of direct-beam normalization. The beam profile and geometry are assumed exact for this reduction.')
        form.addRow(self.comboBox_footprintCoverage)
        form.addRow(self.label_beamTransverseWidth, self.lineEdit_beamTransverseWidth)
        form.addRow(self.label_beamLongitudinalSupport,self.lineEdit_beamLongitudinalSupport)
        form.addRow(self.label_footprintNormalization, self.comboBox_footprintNormalization)
        for widget in (self.label_beamTransverseWidth, self.label_beamLongitudinalSupport, self.label_sampleDy, self.label_footprintNormalization):
            widget.setWordWrap(True)
        for widget in (self.lineEdit_beamTransverseWidth, self.lineEdit_beamLongitudinalSupport, self.lineEdit_sampleDy):
            widget.setMaximumWidth(140)
        self.lineEdit_sampleDy.editingFinished.connect(self._finish_dy)
        self.comboBox_footprintCoverage.currentIndexChanged.connect(self._footprint_controls_changed)
        self.comboBox_footprintNormalization.currentIndexChanged.connect(self._footprint_controls_changed)
        self._reset_illumination()

    def _footprint_controls_changed(self, *args, redraw=True):
        self.f_sampleGeometry_ui_update()
        for area, content in getattr(self, '_reduction_scroll_pages', []):
            content.layout().invalidate()
            content.layout().activate()
            content.setMinimumSize(content.layout().minimumSize())
        if hasattr(self, '_fit_workspace_minimum'):
            self._fit_workspace_minimum()
        if redraw and not getattr(self, '_summary_restore_depth', 0):
            self.f_SFM_reflectivityPreview_load()

    def _read_footprint_settings(self):
        mode=self.comboBox_footprintCoverage.currentData() if hasattr(self,'comboBox_footprintCoverage') else _FOOTPRINT_PATHS
        settings = dict(footprint_coverage=mode,
                        footprint_normalization=self.comboBox_footprintNormalization.currentData() if mode!=_FOOTPRINT_LEGACY and hasattr(self,'comboBox_footprintNormalization') else 'conditional',
                        beam_transverse_width_mm=None, sample_transverse_size_mm=None)
        if mode==_FOOTPRINT_FINITE:
            settings['beam_transverse_width_mm'] = _positive_number(self.lineEdit_beamTransverseWidth.text(), 'Beam transverse size at sample')
        text = self.lineEdit_sampleDy.text().strip()
        shaped = self._shape_requires_transverse_field(self.comboBox_sampleShape.currentText())
        if mode == _FOOTPRINT_FINITE or (text and (shaped or mode != _FOOTPRINT_LEGACY)):
            settings['sample_transverse_size_mm'] = self._checked_dy(text)
        _footprint_parameters(dict(settings,shape=self.comboBox_sampleShape.currentText(),footprint=self.checkBox_reductions_overilluminationCorr.isChecked()))
        return settings

    def _show_recorded_beam_geometry(self,geometry):
        if not hasattr(self,'comboBox_footprintCoverage') or self.comboBox_footprintCoverage.currentData() not in (_FOOTPRINT_AUTO,_FOOTPRINT_PATHS):return
        def display(key):
            if not geometry or key not in geometry:return 'unavailable'
            a=np.asarray(geometry[key],float)
            return format(float(a[0]),'.8g') if np.all(a==a[0]) else format(float(a.min()),'.6g')+' to '+format(float(a.max()),'.6g')
        self.lineEdit_beamTransverseWidth.setText(display('transverse_width_mm'))
        self.lineEdit_beamLongitudinalSupport.setText(display('longitudinal_support_width_mm'))
        self._displayed_beam_geometry=geometry

    def _file_base_no_ext(self, path_or_name):
        return os.path.splitext(os.path.basename(str(path_or_name)))[0]

    def _format_number_compact(self, value, digits=8):
        """Compact numeric text for GUI fields/tables without changing calculations."""
        try:
            x = float(value)
            if not np.isfinite(x):
                return str(value)
            txt = f"{x:.{int(digits)}f}".rstrip("0").rstrip(".")
            return "0" if txt in ("", "-0") else txt
        except Exception:
            return str(value)

    def _slit_db_key(self, scan_name, s1hg, s2hg):
        """Stable key for matching DB scans by slit values, without float32 display noise."""
        return (
            str(scan_name) + ";" +
            self._format_number_compact(s1hg, digits=8) + ";" +
            self._format_number_compact(s2hg, digits=8)
        )

    def _warn_nomad_monitor_fallback(self, resolver):
        try:
            msg = resolver.nomad_monitor_message()
        except Exception:
            msg = ""
        if not msg:
            return
        try:
            self.statusbar.showMessage(msg)
        except Exception:
            pass
        try:
            shown = getattr(self, "_nomad_monitor_warning_shown", set())
            if msg not in shown:
                shown.add(msg)
                self._nomad_monitor_warning_shown = shown
                print(msg)
                QtWidgets.QMessageBox.information(self, "Nomad monitor data", msg)
        except Exception:
            pass


    def _configure_nomad_file(self,file_path,force=False):
        try:
            if not str(file_path).lower().endswith('.nxs'):
                return True
            with _open_scan(file_path,'r') as f:
                resolver=H5Resolver(f[list(f.keys())[0]])
                if not resolver.is_nomad_nxs():
                    return True
                if _nomad_state_assignment(resolver)['valid']:
                    return True
                info=resolver.nomad_unpack_summary()
                info['detected_reason']=info['state_detection_reason']+' Legacy pattern check: '+info['detected_reason']
            key=_nomad_file_key_from_path(file_path)
            if not force and _nomad_get_unpack_config_for_path(file_path) is not None:
                return True
            if force:
                _NOMAD_UNPACK_CONFIG_BY_FILE.pop(key,None)
            config=self._nomad_unpacking_dialog(file_path,info)
            if config is None:
                self.statusbar.showMessage('Nomad import cancelled: no fallback unpacking mode was selected.')
                return False
            _nomad_set_unpack_config_for_path(file_path,config)
            return True
        except Exception as ex:
            self.statusbar.showMessage('Error: Nomad import: '+str(ex))
            return False

    def _nomad_unpacking_dialog(self, file_path, info):
        """Small import dialog: auto-detected mode plus user-confirmed/dragged order."""
        detected = int(info.get("detected_components", 1) or 1)
        detected_mode = _nomad_mode_from_n_components(detected)
        raw_frames = int(info.get("raw_frames", 0) or 0)
        total_steps = int(info.get("total_steps", 0) or 0)
        labels = info.get("scanned_labels", []) or []

        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Nomad detector / spin-state unpacking")

        # Use a readable import dialog while keeping it usable on small screens.
        screen = QtWidgets.QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            dialog_w = max(560, min(720, int(available.width() * 0.72)))
            dialog_h = max(360, min(560, int(available.height() * 0.82)))
            min_w = max(500, min(600, int(available.width() * 0.62)))
            min_h = max(320, min(420, int(available.height() * 0.58)))
        else:
            dialog_w, dialog_h, min_w, min_h = 640, 500, 560, 360
        dialog.resize(dialog_w, dialog_h)
        dialog.setMinimumSize(QtCore.QSize(min_w, min_h))

        base_font = QtGui.QFont(dialog.font())
        current_pt = base_font.pointSize() if base_font.pointSize() > 0 else 10
        target_pt = 10 if platform.system() == 'Windows' else 11
        base_font.setPointSize(max(current_pt, target_pt))
        dialog.setFont(base_font)

        outer_layout = QtWidgets.QVBoxLayout(dialog)
        outer_layout.setContentsMargins(10, 10, 10, 10)
        outer_layout.setSpacing(8)

        scroll = QtWidgets.QScrollArea(dialog)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        body = QtWidgets.QWidget(scroll)
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)
        scroll.setWidget(body)
        outer_layout.addWidget(scroll, 1)

        header = QtWidgets.QLabel(
            "pySAred detected a Nomad .nxs file. Confirm how the detector frames and "
            "frame-indexed scanned variables should be unpacked."
        )
        header_font = QtGui.QFont(base_font)
        header_font.setPointSize(base_font.pointSize() + 1)
        header_font.setBold(True)
        header.setFont(header_font)
        header.setWordWrap(True)
        layout.addWidget(header)

        detail = QtWidgets.QLabel(
            f"File: {os.path.basename(str(file_path))}\n"
            f"Raw detector frames: {raw_frames}\n"
            f"Nomad total_steps: {total_steps if total_steps else 'not found'}\n"
            f"Suggested mode: {_NOMAD_MODE_LABELS.get(detected_mode, detected_mode)}\n"
            f"Reason: {info.get('detected_reason', '')}\n"
            f"Scanned variables: {', '.join(labels) if labels else 'not found'}"
        )
        detail.setWordWrap(True)
        detail.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        detail.setStyleSheet("QLabel { background: #f6f6f6; border: 1px solid #cccccc; padding: 6px; }")
        layout.addWidget(detail)

        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(QtCore.Qt.AlignLeft)
        form.setFormAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        mode_combo = QtWidgets.QComboBox(dialog)
        mode_combo.setFont(base_font)
        mode_combo.setMinimumHeight(28)
        mode_combo.addItem("No unpacking / NR - use frames exactly as stored", "none")
        mode_combo.addItem("2-state NSF - split as I+ and I- (pySAred labels uu, dd)", "nsf_2")
        mode_combo.addItem("4-state PNR - split into uu, ud, dd, du", "pnr_4")
        for row in range(mode_combo.count()):
            if mode_combo.itemData(row) == detected_mode:
                mode_combo.setCurrentIndex(row)
                break
        form.addRow("Mode:", mode_combo)
        layout.addLayout(form)

        order_label = QtWidgets.QLabel("Frame order within each angular point. Drag rows, or use Move up/down, to match the acquisition order:")
        order_label.setWordWrap(True)
        layout.addWidget(order_label)

        order_list = QtWidgets.QListWidget(dialog)
        order_list.setFont(base_font)
        order_list.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        order_list.setDefaultDropAction(QtCore.Qt.MoveAction)
        order_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        order_list.setUniformItemSizes(False)
        order_list.setMinimumHeight(86)
        order_list.setMaximumHeight(150)
        layout.addWidget(order_list)

        button_row = QtWidgets.QHBoxLayout()
        up_btn = QtWidgets.QPushButton("Move up", dialog)
        down_btn = QtWidgets.QPushButton("Move down", dialog)
        up_btn.setMinimumHeight(28)
        down_btn.setMinimumHeight(28)
        button_row.addWidget(up_btn)
        button_row.addWidget(down_btn)
        button_row.addStretch(1)
        layout.addLayout(button_row)

        warning_label = QtWidgets.QLabel("")
        warning_label.setWordWrap(True)
        warning_label.setStyleSheet("QLabel { color : #a00000; }")
        layout.addWidget(warning_label)

        def _current_mode():
            return str(mode_combo.currentData())

        def _current_order():
            return [order_list.item(i).text() for i in range(order_list.count())]

        def _set_order_for_mode(mode):
            order_list.clear()
            item_h = max(26, base_font.pointSize() + 14)
            for label in _nomad_default_order_for_mode(mode):
                item = QtWidgets.QListWidgetItem(label)
                item.setFont(base_font)
                item.setSizeHint(QtCore.QSize(100, item_h))
                order_list.addItem(item)
            enabled = len(_nomad_default_order_for_mode(mode)) > 1
            order_list.setEnabled(enabled)
            up_btn.setEnabled(enabled)
            down_btn.setEnabled(enabled)
            _update_warning()

        def _move_selected(delta):
            row = order_list.currentRow()
            if row < 0:
                return
            new_row = row + int(delta)
            if new_row < 0 or new_row >= order_list.count():
                return
            item = order_list.takeItem(row)
            order_list.insertItem(new_row, item)
            order_list.setCurrentRow(new_row)
            _update_warning()

        def _update_warning():
            order = _current_order()
            ncomp = max(1, len(order))
            msg = ""
            if raw_frames and ncomp > 1 and raw_frames % ncomp != 0:
                msg = (
                    f"Warning: {raw_frames} detector frames are not divisible by {ncomp} components. "
                    "The last angular point would be incomplete for at least one component."
                )
            elif _current_mode() == "nsf_2":
                msg = "NSF convention: pySAred label uu is I+ (= uu + ud), and dd is I- (= dd + du)."
            elif _current_mode() == "pnr_4":
                msg = "PNR convention: the labels above are used as pySAred channels and export tags."
            warning_label.setText(msg)

        mode_combo.currentIndexChanged.connect(lambda _idx: _set_order_for_mode(_current_mode()))
        up_btn.clicked.connect(lambda: _move_selected(-1))
        down_btn.clicked.connect(lambda: _move_selected(1))
        try:
            order_list.model().rowsMoved.connect(lambda *_args: _update_warning())
        except Exception:
            pass
        _set_order_for_mode(_current_mode())

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel, dialog)
        buttons.setFont(base_font)
        outer_layout.addWidget(buttons)

        def _accept():
            mode = _current_mode()
            order = _current_order()
            cfg = _nomad_normalize_unpack_config({
                "mode": mode,
                "order": order,
                "source": "user",
                "user_confirmed": True,
                "detected_components": detected,
                "detected_reason": info.get("detected_reason", ""),
            }, detected, info.get("detected_reason", ""))

            ncomp = int(cfg.get("n_components", 1) or 1)
            if raw_frames and ncomp > 1 and raw_frames % ncomp != 0:
                reply = QtWidgets.QMessageBox.question(
                    dialog,
                    "Incomplete component group",
                    f"{raw_frames} detector frames are not divisible by {ncomp} selected components. Continue anyway?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.No,
                )
                if reply != QtWidgets.QMessageBox.Yes:
                    return
            dialog._nomad_unpack_config = cfg
            dialog.accept()

        buttons.accepted.connect(_accept)
        buttons.rejected.connect(dialog.reject)

        if dialog.exec() == QtWidgets.QDialog.Accepted:
            return getattr(dialog, "_nomad_unpack_config", None)
        return None

    def _series_summary(self, name, values):
        try:
            arr = np.asarray(values, dtype=float).reshape(-1)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                return f"{name}: no finite values"
            if np.nanmax(arr) == np.nanmin(arr):
                return f"{name}: {self._format_number_compact(arr[0])} (constant, n={arr.size})"
            return (
                f"{name}: n={arr.size}, "
                f"min={self._format_number_compact(np.nanmin(arr))}, "
                f"max={self._format_number_compact(np.nanmax(arr))}, "
                f"first={self._format_number_compact(arr[0])}, "
                f"last={self._format_number_compact(arr[-1])}"
            )
        except Exception:
            return f"{name}: unavailable"

    def _format_skip_summary(self, skipped):
        skipped = list(skipped or [])
        if not skipped:
            return "none"
        counts = {}
        for _idx, reason in skipped:
            counts[reason] = counts.get(reason, 0) + 1
        parts = [f"{reason}: {count}" for reason, count in sorted(counts.items())]
        sample = ", ".join([f"{idx} ({reason})" for idx, reason in skipped[:40]])
        if len(skipped) > 40:
            sample += f", ... +{len(skipped) - 40} more"
        return "; ".join(parts) + f". Indices: {sample}"

    def _nomad_summary_lines(self, resolver):
        lines = []
        try:
            if not resolver.is_nomad_nxs():
                lines.append("Nomad unpacking: not applicable")
                return lines
            info = resolver.nomad_unpack_summary()
            lines.append("Nomad unpacking:")
            lines.append(f"  Mode: {info.get('mode_label', '')}")
            lines.append(f"  User confirmed: {info.get('user_confirmed', False)}")
            lines.append(f"  Component order: {', '.join(info.get('order', []))}")
            lines.append(f"  Raw detector frames: {info.get('raw_frames', 0)}")
            lines.append(f"  Nomad total_steps: {info.get('total_steps', 0) or 'not found'}")
            lines.append(f"  Detected components: {info.get('detected_components', '')}")
            lines.append(f"  Detection reason: {info.get('detected_reason', '')}")
            counts = info.get("points_per_component", {}) or {}
            lines.append("  Points per component: " + ", ".join([f"{k}={v}" for k, v in counts.items()]))
            lines.append(f"  Frame count divisible by selected components: {info.get('frames_divisible_by_components', True)}")
            labels = info.get("scanned_labels", []) or []
            lines.append("  Scanned variables unpacked with same mode: " + (", ".join(labels) if labels else "none found"))
            try:
                _mon, source, label = resolver.nomad_monitor_source(None)
                lines.append(f"  Monitor source: {label if label else source} ({source})")
            except Exception:
                pass
        except Exception as ex:
            lines.append(f"Nomad unpacking: summary unavailable ({ex})")
        return lines

    def _write_reduction_summary(self, summary_path, input_file, reduction_mode, output_files, pol_summaries,
                                 resolver=None, roi=None, bkg_roi=None, s1hg_list=None, s2hg_list=None):
        try:
            lines = []
            lines.append("pySAred Data reduction Summary")
            lines.append("Generated: " + datetime.now().isoformat(timespec="seconds"))
            lines.append("Input file: " + str(input_file))
            lines.append("Reduction mode: " + str(reduction_mode))
            lines.append("")

            if resolver is not None:
                lines.extend(self._nomad_summary_lines(resolver))
                lines.append("")

            lines.append("Output data files:")
            for path in output_files or []:
                lines.append("  " + str(path))
            if not output_files:
                lines.append("  none")
            lines.append("")

            lines.append("Instrument and export values:")
            lines.append(f"  Wavelength: {self.lineEdit_instrument_wavelength.text()}")
            lines.append(f"  Wavelength resolution: {self.lineEdit_instrument_wavelengthResolution.text()}")
            lines.append(f"  Distance S1-sample: {self.lineEdit_instrument_distanceS1ToSample.text()}")
            lines.append(f"  Distance S2-sample: {self.lineEdit_instrument_distanceS2ToSample.text()}")
            lines.append(f"  Distance sample-detector: {self.lineEdit_instrument_distanceSampleToDetector.text()}")
            lines.append(f"  Full angular offset: {self.lineEdit_instrument_offsetFull.text()}")
            lines.append(f"  Export angle: {self.comboBox_export_angle.currentText()}")
            lines.append(f"  Add resolution column: {bool(self.checkBox_export_addResolutionColumn.isChecked())}")
            lines.append(f"  Original Sared resolution mode: {bool(self.checkBox_export_resolutionLikeSared.isChecked())}")
            lines.append(f"  Remove zero intensities: {bool(self.checkBox_export_removeZeros.isChecked())}")
            lines.append("")

            lines.append("Corrections:")
            lines.append(f"  Divide by monitor/time: {bool(self.checkBox_reductions_divideByMonitorOrTime.isChecked())}")
            if self.checkBox_reductions_divideByMonitorOrTime.isChecked():
                lines.append(f"  Normalization channel: {self.comboBox_reductions_divideByMonitorOrTime.currentText()}")
            lines.append(f"  Background subtraction: {bool(self.checkBox_reductions_subtractBkg.isChecked())}")
            lines.append(f"  Background skip threshold: {self.lineEdit_reductions_subtractBkg_Skip.text() or '0'}")
            lines.append(f"  Overillumination correction: {bool(self.checkBox_reductions_overilluminationCorr.isChecked())}")
            lines.append(f"  Sample shape: {self.comboBox_sampleShape.currentText()}")
            lines.append(f"  Sample length: {self.lineEdit_sampleLen.text()}")
            try:
                lines.append(f"  Sample transverse size: {self.lineEdit_sampleDy.text()}")
            except Exception:
                pass
            lines.append(f"  Sample curvature: {self.lineEdit_instrument_sampleCurvature.text()}")
            if str(reduction_mode).lower().startswith("single file mode"):
                curvature_info = getattr(self, "SFM_curvature_info", {}) or {}
                try:
                    user_skip_left = self.lineEdit_SFM_reflectivityPreview_skipPoints_left.text()
                    user_skip_right = self.lineEdit_SFM_reflectivityPreview_skipPoints_right.text()
                except Exception:
                    user_skip_left, user_skip_right = "unavailable", "unavailable"
                lines.append(
                    "  User-selected SFM 'Points to skip' fields: "
                    f"left={user_skip_left}, right={user_skip_right}"
                )
                if curvature_info:
                    applied = bool(curvature_info.get("applied", False))
                    lines.append(f"  Curvature interpolation applied: {applied}")
                    if applied:
                        lines.append(f"  Curvature interpolation method: {curvature_info.get('method', 'column-wise 1D linear interpolation on float64')}")
                        lines.append(f"  Curvature geometry: {curvature_info.get('geometry', 'd(x)=(x-x_c)*tan(kappa)')}")
                        lines.append(f"  Curvature interpolation sign convention: {curvature_info.get('interpolation_sign', 'sample raw source at j-d(x)')}")
                        lines.append(
                            "  Curvature reference detector coordinate x_c: "
                            f"{self._format_number_compact(curvature_info.get('reference_x', 0.0), digits=12)}"
                        )
                        lines.append(f"  Curvature boundary policy: {curvature_info.get('boundary_policy', 'exclude unsupported cells from ROI sums and flag partial scan points')}")
                        lines.append("  Partial-support ROI sums: supported cells only; no fill and no width rescaling")
                        lines.append(f"  Curvature windows processed: {len(curvature_info.get('windows', []) or [])}")
                        lines.append(
                            "  Curvature displacement range (scan rows): "
                            f"min={self._format_number_compact(curvature_info.get('min_displacement_rows', 0.0), digits=12)}, "
                            f"max={self._format_number_compact(curvature_info.get('max_displacement_rows', 0.0), digits=12)}"
                        )
                        lines.append(
                            "  Maximum absolute curvature displacement (scan rows): "
                            f"{self._format_number_compact(curvature_info.get('max_abs_relative_displacement_rows', 0.0), digits=12)}"
                        )
                        lines.append(f"  Unsupported curvature-interpolation cells: {int(curvature_info.get('unsupported_cells', 0) or 0)}")
                        lines.append(
                            "  Recommended curvature-support trimming (optional, separate from user settings): "
                            f"start={int(curvature_info.get('recommended_remove_start_points', 0) or 0)}, "
                            f"end={int(curvature_info.get('recommended_remove_end_points', 0) or 0)}"
                        )
                        unsupported_rows = list(curvature_info.get("unsupported_rows", []) or [])
                        if unsupported_rows:
                            lines.append(
                                "  Scan rows containing unsupported curvature cells: "
                                + _compact_index_ranges(unsupported_rows)
                            )
                        signal_rows = list(curvature_info.get("signal_unsupported_rows", []) or [])
                        if signal_rows:
                            lines.append("  Signal ROI affected rows: " + _compact_index_ranges(signal_rows))
                        background_rows = list(curvature_info.get("background_unsupported_rows", []) or [])
                        if background_rows:
                            lines.append("  Background ROI affected rows: " + _compact_index_ranges(background_rows))
                        interior_rows = list(curvature_info.get("unsupported_interior_rows", []) or [])
                        if interior_rows:
                            lines.append(
                                "  Unsupported interior scan rows requiring manual review: "
                                + _compact_index_ranges(interior_rows)
                            )
                        windows = curvature_info.get("windows", []) or []
                        for window in windows:
                            unsupported_count = int(window.get("unsupported_cells", 0) or 0)
                            rows = list(window.get("unsupported_rows", []) or [])
                            row_text = _compact_index_ranges(rows) if rows else "none"
                            lines.append(
                                "    "
                                f"{window.get('pol', '?')} {window.get('role', '?')} "
                                f"x=[{window.get('x_left', '?')}, {window.get('x_right', '?')}): "
                                f"unsupported={unsupported_count}, rows={row_text}, "
                                f"d_min={self._format_number_compact(window.get('min_displacement_rows', 0.0), digits=12)}, "
                                f"d_max={self._format_number_compact(window.get('max_displacement_rows', 0.0), digits=12)}"
                            )
                    else:
                        try:
                            curvature_value = float(curvature_info.get("curvature_rad", 0.0))
                        except Exception:
                            curvature_value = 0.0
                        if curvature_info.get("error"):
                            lines.append(f"  Curvature interpolation error: {curvature_info.get('error')}")
                        elif curvature_value == 0.0:
                            lines.append("  Curvature interpolation: bypassed because curvature is exactly zero")
                        else:
                            lines.append("  Curvature interpolation: requested, but no valid ROI window was available")
            lines.append(f"  Direct-beam normalization: {bool(self.checkBox_reductions_normalizeByDB.isChecked())}")
            lines.append(f"  Direct-beam attenuator correction: {self.lineEdit_reductions_attenuatorDB.text() if self.checkBox_reductions_attenuatorDB.isChecked() else 'not applied'}")
            lines.append(f"  Scale factor: {self.lineEdit_reductions_scaleFactor.text() if self.checkBox_reductions_scaleFactor.isChecked() else 'not applied'}")
            lines.append("")

            lines.append("ROI settings:")
            if roi is not None:
                try:
                    y0, y1, x0, x1 = roi
                    lines.append(f"  Main ROI: y_top={y0}, y_bottom={y1}, x_left={x0}, x_right={x1}")
                except Exception:
                    lines.append(f"  Main ROI: {roi}")
            if bkg_roi is not None:
                lines.append(f"  Background ROI: {bkg_roi}")
            elif self.checkBox_reductions_subtractBkg.isChecked():
                lines.append("  Background ROI: generated from the main ROI during reduction")
            lines.append("")

            lines.append("Slit values:")
            lines.append("  " + self._series_summary("s1", s1hg_list))
            lines.append("  " + self._series_summary("s2", s2hg_list))
            lines.append("")

            lines.append("Skipped/exported points:")
            for item in pol_summaries or []:
                lines.append(f"  Component {item.get('pol', '')}:")
                lines.append(f"    Total candidate points: {item.get('total', '')}")
                lines.append(f"    Exported points: {item.get('written', '')}")
                lines.append(f"    Skipped points: {self._format_skip_summary(item.get('skipped', []))}")
                partial = list(item.get("curvature_partial", []) or [])
                if partial:
                    lines.append(f"    Calculated points with incomplete curvature-corrected ROI: {self._format_skip_summary(partial)}")
                else:
                    lines.append("    Calculated points with incomplete curvature-corrected ROI: none")
            if not pol_summaries:
                lines.append("  none")

            with open(summary_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            return True
        except Exception as ex:
            try:
                self.statusbar.showMessage(f"Warning: could not write data reduction summary: {ex}")
            except Exception:
                pass
            return False
    ##--> menu options
    def f_menu_info(self):
        msgBox = QtWidgets.QMessageBox()
        msgBox.setWindowIcon(QtGui.QIcon(self.iconpath))
        msgBox.setWindowTitle("About pySAred_EH")
        msgBox.setTextFormat(QtCore.Qt.PlainText)
        msgBox.setText("pySAred_EH " + EH_VERSION + chr(10) + _CREDIT)
        msgBox.setInformativeText(chr(10).join([
            'GPL v3 only. You may modify and redistribute under the licence.',
            'No warranty. See LICENSE, NOTICE.md and LICENSE-upstream-MIT.txt.',
            _RELEASES]))
        msgBox.exec()
    ##<--

    ##--> Main window buttons
    def f_button_importRemoveScans(self):
        sender = self.sender().objectName() if self.sender() is not None else ''
        blocker = QtCore.QSignalBlocker(self.comboBox_SFM_scan)
        errors = []
        if sender == 'pushButton_importScans':
            paths, selected_filter = QtWidgets.QFileDialog.getOpenFileNames(self, 'Import scans', self.dir_current, 'Data files (*.h5 *.nxs)')
            known = {self.tableWidget_scans.item(i,2).text() for i in range(self.tableWidget_scans.rowCount())}
            for path in paths:
                if path in known:
                    continue
                if not self._configure_nomad_file(path, force=True):
                    continue
                try:
                    with _open_scan(path, 'r') as f:
                        if not len(f.keys()):
                            raise ValueError('Empty HDF5 file.')
                        resolver = H5Resolver(f[list(f.keys())[0]])
                        pols = resolver.pol_list()
                        stack = resolver.detector_stack(pols[0] if len(pols)>1 else None)
                        if stack is None or len(stack.shape)!=3 or stack.shape[0]<=0:
                            raise ValueError('No supported detector stack was found.')
                    row = self.tableWidget_scans.rowCount(); self.tableWidget_scans.insertRow(row)
                    for col,value in enumerate([os.path.basename(path),'',path]):
                        self.tableWidget_scans.setItem(row,col,QtWidgets.QTableWidgetItem(value))
                    self.comboBox_SFM_scan.addItem(os.path.basename(path))
                    self.dir_current = os.path.dirname(os.path.abspath(path))
                    known.add(path)
                except Exception as ex:
                    errors.append(os.path.basename(path)+': '+str(ex))
        elif sender == 'pushButton_deleteScans':
            rows = sorted({item.row() for item in self.tableWidget_scans.selectedItems()},reverse=True)
            for row in rows:
                self.tableWidget_scans.removeRow(row)
            self.comboBox_SFM_scan.clear()
            for row in range(self.tableWidget_scans.rowCount()):
                self.comboBox_SFM_scan.addItem(self.tableWidget_scans.item(row,0).text())
        del blocker
        self.f_DB_analaze()
        if self.comboBox_SFM_scan.count():
            try:
                self.f_SFM_detectorImage_load()
                self.f_SFM_reflectivityPreview_load()
                self.f_SFM_2Dmap_draw()
                self.f_SFM_monitors_refresh()
            except Exception as ex:
                self._sfm_valid=False; self._sfm_results=[]
                self.statusbar.showMessage('Error: '+str(ex))
        else:
            self.SFM_FILE=''; self._sfm_results=[]; self._sfm_valid=False
            self.graphicsView_SFM_reflectivityPreview.clear(); self.graphicsView_SFM_2Dmap.clear()
        if errors:
            for message in errors:
                self.listWidget_recheckFilesInSFM.addItem(message)
            self.statusbar.showMessage('Error: some inputs were not imported. See recheck list.')

    def f_button_importRemoveDB(self):
        self._saved_reference_pool=None
        self._import_db_v130()

    def f_button_saveDir(self):
        saveAt = QtWidgets.QFileDialog().getExistingDirectory()
        if not saveAt: return
        self.lineEdit_saveAt.setText(str(saveAt) + ("" if str(saveAt)[-1] == "/" else "/"))

    def f_button_reduceAll(self):
        text=self.lineEdit_instrument_sampleCurvature.text().strip()
        try:value=self.lineEdit_instrument_sampleCurvature.exactValue() if text else 0.
        except ValueError:value=None
        if value is None or not np.isfinite(value) or value!=0:
            QtWidgets.QMessageBox.information(self,'Curvature in Reduce all',
                'Reduce all uses each file\'s recorded/default ROI and applies zero curvature.\n\n'
                f'The SFM curvature entry ({text or "0"}) will not be used. Use Reduce SFM for each file that needs curvature correction.',QtWidgets.QMessageBox.Ok)
        self._reduce_all_v130()

    def f_button_reduceSFM(self):
        self.f_SFM_reflectivityPreview_load()
        if not self._sfm_valid:
            return
        try:
            directory = self.lineEdit_saveAt.text().strip() or self.dir_current or os.getcwd()
            outputs = []
            if any(not np.any(r['mask']) for r in self._sfm_results):
                raise ValueError('At least one channel has no usable rows; review support and skip settings before exporting.')
            for r in self._sfm_results:
                base = self._file_base_no_ext(self.SFM_FILE)
                db_tag = '_DB'+self.SFM_DB_FILE if r['metadata']['settings']['direct_beam'] else ''
                name = f'{base}_{r["pol"]}{db_tag}_EH200_SFM.dat'
                outputs.append(self._export_result(os.path.join(directory, _leaf(name)), r))
            self._write_quantitative_summary(os.path.join(directory, base+'_EH200_SFM_summary.txt'), self._sfm_results, outputs)
            self.statusbar.showMessage(f'Exported {len(outputs)} channel(s), with covariance and one TXT summary.')
        except Exception as ex:
            self.statusbar.showMessage('Error: '+str(ex))

    def f_button_clear(self):
        self._clear_gui_v142()
    ##<--

    ##--> extra functions to shorten the code
    def _sample_shape_mode(self):
        try:
            return self.comboBox_sampleShape.currentText()
        except Exception:
            return "Segment / Rectangle / Square"

    def _shape_integration_difference_significant(self, coarse_value, fine_value):
        coarse_value = float(coarse_value)
        fine_value = float(fine_value)
        threshold = max(1e-7, 1e-4 * max(abs(fine_value), 1e-3))
        return abs(fine_value - coarse_value) > threshold

    def _get_shape_geometry(self, strict=False):
        shape_mode = self._sample_shape_mode()

        try:
            sample_len = float(self.lineEdit_sampleLen.text())
        except Exception:
            if strict:
                raise ValueError("Error: Recheck 'Sample length' field. Use a finite number > 0.")
            return None, shape_mode, None

        if (not np.isfinite(sample_len)) or sample_len <= 0:
            if strict:
                raise ValueError("Error: Recheck 'Sample length' field. Use a finite number > 0.")
            return None, shape_mode, None

        return sample_len, shape_mode, None

    def _overillumination_segment_coeff(self, sample_len, AO, OB, OC, FWHM_beam, s2hg, th):
        coeff = [0.0, 0.0]
        BC = OC - OB
        sampleLen_relative = float(sample_len) * np.sin(np.radians(np.fabs(th if not th == 0 else 0.00001)))

        if sampleLen_relative / 2 >= OC:
            coeff[0] = 1.0
        else:
            if sampleLen_relative / 2 <= OB:
                coeff[0] = AO * sampleLen_relative / 2
            else:
                coeff[0] = AO * (OB + BC / 2 - ((OC - sampleLen_relative / 2) ** 2) / (2 * BC))

        coeff[1] = s2hg if sampleLen_relative / 2 >= FWHM_beam else sampleLen_relative
        return coeff

    def _overillumination_segment_coeff0_array(self, sample_len_array, AO, OB, OC, th):
        BC = OC - OB
        th_eff = np.fabs(th if not th == 0 else 0.00001)
        sampleLen_relative = np.asarray(sample_len_array, dtype=float) * np.sin(np.radians(th_eff))
        a = sampleLen_relative / 2.0
        coeff0 = np.empty_like(a, dtype=float)

        mask_full = a >= OC
        mask_linear = (~mask_full) & (a <= OB)
        mask_quad = (~mask_full) & (~mask_linear)

        coeff0[mask_full] = 1.0
        coeff0[mask_linear] = AO * a[mask_linear]
        coeff0[mask_quad] = AO * (OB + BC / 2.0 - ((OC - a[mask_quad]) ** 2) / (2.0 * BC))
        return coeff0

    def _integrated_shape_coeff0(self, sample_len, sample_dy, AO, OB, OC, th, shape_mode, n_points):
        n_points = max(3, int(n_points))

        if shape_mode == "Disk / Ellipse":
            radius = sample_len / 2.0
            y = np.linspace(0.0, radius, n_points)
            local_lengths = 2.0 * np.sqrt(np.clip(radius * radius - y * y, 0.0, None))
            local_coeff = self._overillumination_segment_coeff0_array(local_lengths, AO, OB, OC, th)
            coeff0 = (2.0 / sample_len) * float(np.trapezoid(local_coeff, y))
        elif shape_mode == "Square rotated by 45° / Diamond":
            half_diag = sample_len / 2.0
            y = np.linspace(0.0, half_diag, n_points)
            local_lengths = 2.0 * np.clip(half_diag - y, 0.0, None)
            local_coeff = self._overillumination_segment_coeff0_array(local_lengths, AO, OB, OC, th)
            coeff0 = (2.0 / sample_len) * float(np.trapezoid(local_coeff, y))
        else:
            coeff0 = float(self._overillumination_segment_coeff(sample_len, AO, OB, OC, 0.0, 0.0, th)[0])

        return float(np.clip(coeff0, 0.0, 1.0))

    def _average_segment_coeff_for_shape(self, sample_len, sample_dy, AO, OB, OC, FWHM_beam, s2hg, th, shape_mode):
        base_coeff = self._overillumination_segment_coeff(sample_len, AO, OB, OC, FWHM_beam, s2hg, th)

        if shape_mode == "Segment / Rectangle / Square":
            return base_coeff

        coeff0_1500 = self._integrated_shape_coeff0(sample_len, sample_dy, AO, OB, OC, th, shape_mode, 1500)
        coeff0_2500 = self._integrated_shape_coeff0(sample_len, sample_dy, AO, OB, OC, th, shape_mode, 2500)

        if self._shape_integration_difference_significant(coeff0_1500, coeff0_2500):
            coeff0 = self._integrated_shape_coeff0(sample_len, sample_dy, AO, OB, OC, th, shape_mode, 4000)
        else:
            coeff0 = coeff0_1500

        return [coeff0, base_coeff[1]]

    def f_overilluminationCorrCoeff(self, s1hg, s2hg, th):
        length, shape, unused = self._get_shape_geometry(strict=True)
        settings = self._read_footprint_settings()
        settings.update(sample_length=length, shape=shape,
                        l1=float(self.lineEdit_instrument_distanceS1ToSample.text()),
                        l2=float(self.lineEdit_instrument_distanceS2ToSample.text()))
        if _auto_beam_requested(settings):
            geometry=getattr(self,'_displayed_beam_geometry',None)
            if geometry and geometry.get('available'):
                heights=np.asarray(geometry['transverse_width_mm'])
                if not np.all(heights==heights[0]):
                    raise ValueError('Variable vertical apertures require the acquired-observation reduction path.')
                geometry=dict(geometry,transverse_width_mm=[float(heights[0])])
                if _two_slit_vertical_requested(settings):
                    plateau=np.asarray(geometry['transverse_plateau_width_mm'])
                    if not np.all(plateau==plateau[0]):raise ValueError('Variable vertical profiles require the acquired-observation reduction path.')
                    geometry['transverse_plateau_width_mm']=[float(plateau[0])]
            settings['footprint']=True
            fraction=_footprint_predictions([th],[s1hg],[s2hg],settings,geometry)[0]
        else:
            fraction = _capture_from_settings(th, s1hg, s2hg, settings)
        x1, x2 = _slit_halfwidths_checked(s1hg, s2hg,
                    float(self.lineEdit_instrument_distanceS1ToSample.text()),
                    float(self.lineEdit_instrument_distanceS2ToSample.text()))
        spatial_fwhm = min(2*(length/2)*np.sin(np.deg2rad(th)), x1+x2)
        return fraction, spatial_fwhm

    def f_DB_analaze(self,*args):
        pool=getattr(self,'_saved_reference_pool',None)
        if pool:
            try:
                settings=self._read_reduction_settings(False)
                for ref in pool.values():
                    if ref['normalization']!=settings['normalization'] or (settings['normalization']=='monitor' and ref.get('monitor_channel','Monitor1')!=settings['monitor_channel']):
                        raise ValueError('The saved reference statistics use a different exposure channel. Import the original direct-beam files to change reference normalization.')
                self._db_details=_copy.deepcopy(pool);self.DB_INFO={key:f"{v['rate']};{np.sqrt(v['variance'])}" for key,v in pool.items()};self._db_error=''
                self.f_DB_assign();return
            except Exception as ex:
                self._db_details={};self.DB_INFO={};self._db_error=str(ex);self.statusbar.showMessage('Error: '+str(ex));return
        self._analyse_db_v130(*args)
        if not self._db_error:
            settings=self._read_reduction_settings(False)
            for ref in self._db_details.values():
                ref['monitor_channel']=settings['monitor_channel']
                if os.path.isfile(ref['path']):ref['source_sha256']=self._file_hash_cached(ref['path'])

    def f_DB_assign(self):
        names = sorted({ref['name'] for ref in getattr(self, '_db_details', {}).values()})
        for row in range(self.tableWidget_scans.rowCount()):
            scan = self._file_base_no_ext(self.tableWidget_scans.item(row,0).text())
            item = self.tableWidget_scans.item(row,1)
            if item is None:
                item = QtWidgets.QTableWidgetItem(); self.tableWidget_scans.setItem(row,1,item)
            chosen = ''
            if names:
                if scan.isdigit() and all(name.isdigit() for name in names):
                    numbered = sorted(names, key=int)
                    if self.checkBox_rearrangeDbAfter.isChecked():
                        chosen = next((name for name in numbered if int(name)>int(scan)), numbered[-1])
                    else:
                        chosen = next((name for name in reversed(numbered) if int(name)<int(scan)), numbered[0])
                else:
                    chosen = item.text() if item.text() in names else names[0]
            item.setText(chosen)

    ##<--

    ##--> SFM
    def f_SFM_detectorImage_load(self):
        if not getattr(self,'_ui_v141_ready',False):return self._load_detector_v140()
        if self.SFM_FILE and self._roi_file_key and self._roi_file_key==os.path.abspath(self.SFM_FILE):
            try:self._background_by_file[self._roi_file_key]=(self._background_detector_roi(),self.checkBox_background_follow_signal_y.isChecked(),self._background_manual)
            except ValueError:pass
        self._detector_loading=True
        try:
            self._load_detector_v140()
            if not self.SFM_FILE:return
            with _open_scan(self.SFM_FILE) as f:
                resolver=H5Resolver(f[list(f.keys())[0]]);stack=resolver.detector_stack();self._current_detector_shape=stack.shape[1:]
            self._roi_file_key=os.path.abspath(self.SFM_FILE)
            if self._summary_restore_depth:return
            saved=self._background_by_file.get(self._roi_file_key)
            if self.checkBox_SFM_detectorImage_lockRoi.isChecked() and self._locked_background:
                bg,follow=self._locked_background;self._background_manual=True
            elif saved:bg,follow,self._background_manual=saved
            else:bg=None;follow=True;self._background_manual=False
            with QtCore.QSignalBlocker(self.checkBox_background_follow_signal_y):self.checkBox_background_follow_signal_y.setChecked(follow)
            if bg is None:self._suggest_background_ui(redraw=False)
            else:self._set_background_rectangle(bg);self._background_height_changed(redraw=False)
            signal=self._signal_detector_roi();bg=self._background_detector_roi(signal)
            self._last_valid_roi_state=(list(signal),None if bg is None else list(bg),self.checkBox_background_follow_signal_y.isChecked())
        finally:self._detector_loading=False
        self._map_reset_requested=True;self.f_SFM_detectorImage_draw();self.f_SFM_reflectivityPreview_load();self.f_SFM_2Dmap_draw()

    def f_SFM_detectorImage_sliderChanged(self, value):
        try:
            if self.comboBox_SFM_detectorImage_incidentAngle.count() == 0:
                return
            value = max(0, min(int(value), self.comboBox_SFM_detectorImage_incidentAngle.count() - 1))
            if self.comboBox_SFM_detectorImage_incidentAngle.currentIndex() != value:
                self.comboBox_SFM_detectorImage_incidentAngle.setCurrentIndex(value)
        except Exception:
            pass

    def f_SFM_detectorImage_syncSliderFromCombo(self, index):
        try:
            if self.horizontalSlider_SFM_detectorImage_index.maximum() < 0:
                return
            self.horizontalSlider_SFM_detectorImage_index.blockSignals(True)
            self.horizontalSlider_SFM_detectorImage_index.setValue(max(0, int(index)))
        except Exception:
            pass
        finally:
            try:
                self.horizontalSlider_SFM_detectorImage_index.blockSignals(False)
            except Exception:
                pass

    def f_SFM_monitors_refresh(self):
        path=getattr(self,'SFM_FILE','')
        for i in range(self.tableWidget_scans.rowCount()):
            if self.tableWidget_scans.item(i,0).text()==self.comboBox_SFM_scan.currentText():
                path=self.tableWidget_scans.item(i,2).text();break
        if not path or not str(path).lower().endswith('.nxs'):
            return self._monitors_refresh_v120()
        try:
            with _open_scan(path,'r') as f:
                resolver=H5Resolver(f[list(f.keys())[0]])
                if not resolver.is_nomad_nxs():
                    return self._monitors_refresh_v120()
                indices=_nomad_acquisition_info(resolver)['acquired_indices']
                columns=_nomad_scanned_columns(resolver)
                th,_=_nomad_raw_variable_from_table(resolver,_NOMAD_TH_ALIASES)
                headers=['raw frame','th(deg)'];values=[indices,th[indices] if th is not None else np.full(len(indices),np.nan)]
                priorities=['Monitor1','Monitor2','Time']
                ordered=[]
                for name in priorities:
                    ordered.extend(c for c in columns if _nomad_norm_label(c['label'])==_nomad_norm_label(name))
                ordered.extend(c for c in columns if not any(c is x for x in ordered) and _nomad_norm_label(c['label']) not in [_nomad_norm_label(x) for x in _NOMAD_TH_ALIASES])
                for c in ordered:
                    v=np.asarray(c['values'])
                    if len(v)==1:v=np.full(_nomad_acquisition_info(resolver)['raw_frames'],v[0])
                    if len(v)!=_nomad_acquisition_info(resolver)['raw_frames']:continue
                    name=c['label'] or c['name']
                    if sum(x['label']==c['label'] for x in columns)>1:name+=' ['+(c['name'] or str(c['index']))+']'
                    headers.append(name);values.append(v[indices])
                table=self.tableWidget_SFM_monitors
                table.clear();table.setColumnCount(len(headers));table.setRowCount(len(indices));table.setHorizontalHeaderLabels(headers)
                for col,v in enumerate(values):
                    for row,value in enumerate(v):table.setItem(row,col,QtWidgets.QTableWidgetItem(self._format_number_compact(value)))
                table.resizeColumnsToContents();self.SFM_monitors_Y_selection=[]
                self.f_SFM_monitors_plot_matplotlib()
        except Exception as ex:
            self.statusbar.showMessage('Error: could not build recorded variable table: '+str(ex))
            
    def f__maybe_refresh_monitors_tab(self, idx: int):
        """Refresh Monitors/Time preview when the Monitors tab becomes active."""
        try:
            if self.tabWidget_SFM.widget(idx) is self.tab_SFM_monitors:
                self.f_SFM_monitors_refresh()
        except Exception:
            pass


    def f_SFM_monitors_export(self):
        """Export the currently previewed Monitors/Time table as a tab-separated .dat."""
        try:
            if self.tableWidget_SFM_monitors.columnCount() == 0 or self.tableWidget_SFM_monitors.rowCount() == 0:
                self.statusbar.showMessage("Nothing to export: Monitors/Time table is empty.")
                return

            # default save dir same as other exports
            dir_saveFile = self.lineEdit_saveAt.text() if self.lineEdit_saveAt.text() else self.dir_current
            base = self._file_base_no_ext(self.comboBox_SFM_scan.currentText())
            out_path = os.path.join(dir_saveFile, f"{base}_monitors_time.dat")

            with open(out_path, "w", encoding="utf-8") as f:
                # header
                headers = [self.tableWidget_SFM_monitors.horizontalHeaderItem(c).text()
                        for c in range(self.tableWidget_SFM_monitors.columnCount())]
                f.write("\t".join(headers) + "\n")
                # rows
                for r in range(self.tableWidget_SFM_monitors.rowCount()):
                    row_vals = []
                    for c in range(self.tableWidget_SFM_monitors.columnCount()):
                        item = self.tableWidget_SFM_monitors.item(r, c)
                        row_vals.append("" if item is None else item.text())
                    f.write("\t".join(row_vals) + "\n")

            self.statusbar.showMessage(f"Exported monitors/time to: {out_path}")

        except Exception as ex:
            self.statusbar.showMessage(f"Error: export failed ({ex})")

    def f_SFM_monitors_contextMenu(self, pos):
        """Context menu to copy the current selection in the Monitors/Time table."""
        try:
            menu = QtWidgets.QMenu(self.tableWidget_SFM_monitors)
            act_copy = menu.addAction("Copy selection")
            action = menu.exec(self.tableWidget_SFM_monitors.viewport().mapToGlobal(pos))
            if action == act_copy:
                self.f_SFM_monitors_copySelection()
        except Exception as ex:
            self.statusbar.showMessage(f"Copy failed: {ex}")

    def f_SFM_monitors_copySelection(self):
        """Copy selected cells as tab-separated text; supports rectangular and sparse selections."""
        try:
            sel = self.tableWidget_SFM_monitors.selectedIndexes()
            if not sel:
                return
            # Build a rectangular grid if possible; else fallback to sparse TSV
            rows = sorted(set(i.row() for i in sel))
            cols = sorted(set(i.column() for i in sel))
            # check rectangular
            rectangular = (len(sel) == len(rows) * len(cols))
            if rectangular:
                out_lines = []
                for r in rows:
                    vals = []
                    for c in cols:
                        it = self.tableWidget_SFM_monitors.item(r, c)
                        vals.append("" if it is None else it.text())
                    out_lines.append("\t".join(vals))
                text = "\n".join(out_lines)
            else:
                # sparse: sort by (row,col) and write one row per selected row
                per_row = {}
                for i in sel:
                    per_row.setdefault(i.row(), []).append(i)
                out_lines = []
                for r in sorted(per_row.keys()):
                    cols_in_row = sorted(per_row[r], key=lambda x: x.column())
                    vals = []
                    for i in cols_in_row:
                        it = self.tableWidget_SFM_monitors.item(i.row(), i.column())
                        vals.append("" if it is None else it.text())
                    out_lines.append("\t".join(vals))
                text = "\n".join(out_lines)
            QtWidgets.QApplication.clipboard().setText(text)
            self.statusbar.showMessage("Selection copied to clipboard.")
        except Exception as ex:
            self.statusbar.showMessage(f"Copy failed: {ex}")

    def f_SFM_monitors_chooseY(self):
        """
        Pop up a simple dialog with checkboxes for data columns (mon_* and time_*).
        Enforce homogeneous units: all monitor or all time.
        """
        try:
            Ncols = self.tableWidget_SFM_monitors.columnCount()
            if Ncols <= 2:
                self.statusbar.showMessage("No data columns to choose from.")
                return

            # Build list of candidate columns (>=2 are data columns)
            headers = []
            for c in range(Ncols):
                itm = self.tableWidget_SFM_monitors.horizontalHeaderItem(c)
                headers.append("" if itm is None else itm.text())

            # Allow monitors/time and slit columns as plottable Y
            data_cols = [(c, h) for c, h in enumerate(headers)
                        if (h.startswith("mon_")
                            or h.startswith("time_")
                            or h.startswith("s1hg") or h.startswith("s2hg")
                            or h.startswith("s3hg") or h.startswith("s4hg"))]
            if not data_cols:
                self.statusbar.showMessage("No data columns to choose from.")
                return

            # Small modal dialog
            dlg = QtWidgets.QDialog(self)
            dlg.setWindowTitle("Choose Y columns")
            dlg.setModal(True)
            layout = QtWidgets.QVBoxLayout(dlg)

            info = QtWidgets.QLabel("Select one or more columns (must share the same unit).")
            layout.addWidget(info)

            # A list with checkboxes
            lst = QtWidgets.QListWidget(dlg)
            lst.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
            for c, h in data_cols:
                it = QtWidgets.QListWidgetItem(h)
                it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
                it.setCheckState(QtCore.Qt.Checked if c in self.SFM_monitors_Y_selection else QtCore.Qt.Unchecked)
                it.setData(QtCore.Qt.UserRole, int(c))
                lst.addItem(it)
            layout.addWidget(lst)

            # OK/Cancel
            btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel, parent=dlg)
            layout.addWidget(btns)
            btns.accepted.connect(dlg.accept)
            btns.rejected.connect(dlg.reject)

            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return

            # Gather checked columns
            chosen = []
            for i in range(lst.count()):
                it = lst.item(i)
                if it.checkState() == QtCore.Qt.Checked:
                    chosen.append(it.data(QtCore.Qt.UserRole))

            if not chosen:
                self.SFM_monitors_Y_selection = []
                self.f_SFM_monitors_plot_matplotlib()
                return

            self.SFM_monitors_Y_selection = sorted(chosen)
            self.f_SFM_monitors_plot_matplotlib()

        except Exception as ex:
            self.statusbar.showMessage(f"Y selection failed: {ex}")

    def f_SFM_monitors_selectColumn(self, col: int):
        """Click on header to select an entire column (makes copy/plotting easy)."""
        try:
            self.tableWidget_SFM_monitors.clearSelection()
            self.tableWidget_SFM_monitors.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
            Nrows = self.tableWidget_SFM_monitors.rowCount()
            for r in range(Nrows):
                idx = self.tableWidget_SFM_monitors.model().index(r, col)
                self.tableWidget_SFM_monitors.selectionModel().select(
                    idx, QtCore.QItemSelectionModel.Select | QtCore.QItemSelectionModel.Rows | QtCore.QItemSelectionModel.Columns
                )
        except Exception:
            pass

    def f_SFM_monitors_selectRow(self, row: int):
        """Click on vertical header to select an entire row."""
        try:
            self.tableWidget_SFM_monitors.clearSelection()
            self.tableWidget_SFM_monitors.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
            Ncols = self.tableWidget_SFM_monitors.columnCount()
            for c in range(Ncols):
                idx = self.tableWidget_SFM_monitors.model().index(row, c)
                self.tableWidget_SFM_monitors.selectionModel().select(
                    idx, QtCore.QItemSelectionModel.Select | QtCore.QItemSelectionModel.Rows | QtCore.QItemSelectionModel.Columns
                )
        except Exception:
            pass

    def f_SFM_monitors_plot(self):
        """Plot selected table columns vs selected X (Index or th(deg))."""
        try:
            plt = self.graphicsView_SFM_monitors_plot.getPlotItem()
            plt.clear()

            # Determine X
            x_mode = self.comboBox_SFM_monitors_xaxis.currentText() if self.comboBox_SFM_monitors_xaxis.count() else "Index"

            Nrows = self.tableWidget_SFM_monitors.rowCount()
            Ncols = self.tableWidget_SFM_monitors.columnCount()
            if Nrows == 0 or Ncols == 0:
                return

            if x_mode == "th(deg)":
                # X is column 1 by construction ("th(deg)")
                x = []
                for r in range(Nrows):
                    it = self.tableWidget_SFM_monitors.item(r, 1)
                    try:
                        x.append(float(it.text()) if it is not None and it.text() != "" else np.nan)
                    except Exception:
                        x.append(np.nan)
                x = np.array(x, dtype=float)
                plt.setLabel('bottom', 'th (deg)')
            else:
                x = np.arange(Nrows, dtype=float)
                plt.setLabel('bottom', 'Index')

            # Prefer explicit Y selection (from the Y… dialog); else fall back:
            if getattr(self, "SFM_monitors_Y_selection", None):
                sel_cols = list(self.SFM_monitors_Y_selection)
            else:
                # Fallback: selection in table or first data column
                sel_cols = sorted(set(i.column() for i in self.tableWidget_SFM_monitors.selectedIndexes()))
                sel_cols = [c for c in sel_cols if c >= 2]
                if not sel_cols and Ncols > 2:
                    sel_cols = [2]

            # Plot each selected column
            for c in sel_cols:
                y = []
                for r in range(Nrows):
                    it = self.tableWidget_SFM_monitors.item(r, c)
                    try:
                        y.append(float(it.text()) if it is not None and it.text() != "" else np.nan)
                    except Exception:
                        y.append(np.nan)
                y = np.array(y, dtype=float)

                name = self.tableWidget_SFM_monitors.horizontalHeaderItem(c).text() if self.tableWidget_SFM_monitors.horizontalHeaderItem(c) else f"col {c}"
                curve = pg.PlotCurveItem(x=x, y=y, name=name, connect="finite")
                plt.addItem(curve)

            try:
                plt.setLogMode(x=False, y=bool(self.checkBox_SFM_monitors_logY.isChecked())) # Log Y if requested
            except Exception:
                pass

            plt.autoRange()
        except Exception as ex:
            self.statusbar.showMessage(f"Plot failed: {ex}")

    def f_SFM_monitors_plot_matplotlib(self):
        """Interactive Monitors/Time plot using Matplotlib + toolbar (a.u. on Y)."""
        try:
            fig = self.canvas_SFM_monitors.figure
            fig.clf()
            ax = fig.add_subplot(111)

            # Determine X
            x_mode = self.comboBox_SFM_monitors_xaxis.currentText() if self.comboBox_SFM_monitors_xaxis.count() else "Index"
            Nrows = self.tableWidget_SFM_monitors.rowCount()
            Ncols = self.tableWidget_SFM_monitors.columnCount()
            if Nrows == 0 or Ncols == 0:
                self.canvas_SFM_monitors.draw()
                return

            if x_mode == "th(deg)":
                x = []
                for r in range(Nrows):
                    it = self.tableWidget_SFM_monitors.item(r, 1)
                    try:
                        x.append(float(it.text()) if it is not None and it.text() != "" else np.nan)
                    except Exception:
                        x.append(np.nan)
                x = np.array(x, dtype=float)
                ax.set_xlabel('th (deg)')
            else:
                x = np.arange(Nrows, dtype=float)
                ax.set_xlabel('Index')

            # Which Y columns?
            if getattr(self, "SFM_monitors_Y_selection", None):
                sel_cols = list(self.SFM_monitors_Y_selection)
            else:
                sel_cols = sorted(set(i.column() for i in self.tableWidget_SFM_monitors.selectedIndexes()))
                sel_cols = [c for c in sel_cols if c >= 2]
                if not sel_cols and Ncols > 2:
                    sel_cols = [2]

            # Plot all chosen Y columns (Y in a.u.)
            for c in sel_cols:
                y = []
                for r in range(Nrows):
                    it = self.tableWidget_SFM_monitors.item(r, c)
                    try:
                        y.append(float(it.text()) if it is not None and it.text() != "" else np.nan)
                    except Exception:
                        y.append(np.nan)
                y = np.array(y, dtype=float)
                label = self.tableWidget_SFM_monitors.horizontalHeaderItem(c).text() if self.tableWidget_SFM_monitors.horizontalHeaderItem(c) else f"col {c}"
                style = self.comboBox_SFM_monitors_style.currentText() if hasattr(self, "comboBox_SFM_monitors_style") else "line+scatter"
                if style == "line+scatter":
                    ax.plot(x, y, linestyle='-', marker='', label=label)
                    ax.scatter(x, y, s=12)  # no label to avoid legend duplicates
                elif style == "scatter":
                    ax.scatter(x, y, s=12, label=label)
                else:  # "line"
                    ax.plot(x, y, linestyle='-', marker='', label=label)

            # Y axis in arbitrary units
            ax.set_ylabel('a.u.')
            if bool(self.checkBox_SFM_monitors_logY.isChecked()):
                ax.set_yscale('log')

            ax.grid(True, which='both', alpha=0.35)
            if sel_cols:
                ax.legend(loc='best', fontsize=8)

            fig.tight_layout()
            self.canvas_SFM_monitors.draw()
        except Exception as ex:
            try:
                self.statusbar.showMessage(f"Plot failed: {ex}")
            except Exception:
                pass

    def _draw_detector_pending(self):
        if self._detector_drag_timer.isActive():self._detector_drag_timer.stop()
        key=(self.SFM_FILE,self.comboBox_SFM_detectorImage_polarisation.currentText(),self.comboBox_SFM_detectorImage_incidentAngle.currentIndex())
        if self._detector_last_drawn_frame==key:return
        self._draw_detector_v141();self._sync_detector_profile_link();self._queue_detector_fit()

    def f_SFM_detectorImage_draw(self,*args):
        if getattr(self,'_ui_v142_ready',False) and self.horizontalSlider_SFM_detectorImage_index.isSliderDown() and self.sender() is self.comboBox_SFM_detectorImage_incidentAngle:
            if not self._detector_drag_timer.isActive():self._detector_drag_timer.start(25)
            return
        result=self._draw_detector_v141(*args)
        if getattr(self,'_ui_v142_ready',False):self._sync_detector_profile_link();self._queue_detector_fit()
        return result

    def f_SFM_reflectivityPreview_load(self,*args):
        result=self._preview_load_v142(*args)
        return result
        # --- end labels/margins ---

    def f_SFM_2Dmap_draw(self,*args):
        if not getattr(self,'_summary_restore_depth',0):self._update_map_axes_availability()
        return self._draw_map_v141(*args)

    def f_SFM_2Dmap_export(self):
        self.f_SFM_reflectivityPreview_load()
        if not self._sfm_valid:return
        try:
            result=self._map_result();data=self._full_map_data(result,self._read_reduction_settings(True));mode=data['mode'];counts=result['core']['count_image']
            directory=self.lineEdit_saveAt.text().strip() or self.dir_current or os.getcwd();os.makedirs(directory,exist_ok=True)
            path=os.path.join(directory,self._file_base_no_ext(self.SFM_FILE)+'_'+data['pol']+'_EH200_2D.dat')
            if mode in ('Pixel vs. Point','Pixel vs. Theta'):
                rows,cols=np.indices(counts.shape);good=np.isfinite(counts)
                if mode=='Pixel vs. Point':values=np.c_[rows[good],cols[good],counts[good]];header='channel_row detector_column counts; all supported native cells'
                else:values=np.c_[result['theta'][rows[good]],cols[good],counts[good],rows[good],result['raw_frame_indices'][rows[good]]];header='sample_theta_deg detector_column counts channel_row raw_frame; all supported native cells'
            else:values=np.c_[data['ai'],data['af'],data['qx'],data['qz'],data['values']];header='incident_angle_deg exit_angle_deg Qx_A^-1 Qz_A^-1 counts; all supported native cells; rightward pixels decrease detector angle in normal orientation'
            np.savetxt(path,values,header=header,fmt='%.12g');self._sfm_map_last=data;self.statusbar.showMessage('2D native-cell export written: '+path)
        except Exception as ex:self.statusbar.showMessage('Error: 2D export: '+str(ex))

    def f_SFM_roi_update(self,*args):
        if not getattr(self,'_ui_v141_ready',False) or self._roi_edit_busy or self._detector_loading or self._summary_restore_depth:return
        self._roi_edit_busy=True
        try:
            sender=self.sender();is_bg=sender in (self.lineEdit_SFM_detectorImage_roi_bkgX_left,self.lineEdit_SFM_detectorImage_roi_bkgX_right,self.lineEdit_SFM_detectorImage_roi_bkgY_top,self.lineEdit_SFM_detectorImage_roi_bkgY_bottom,self.checkBox_background_follow_signal_y)
            if is_bg:self._background_manual=True
            signal=self._signal_detector_roi();_validate_roi(signal,self._detector_shape())
            if not self._background_manual:self._suggest_background_ui(redraw=False)
            self._background_height_changed(redraw=False);bg=self._background_detector_roi(signal)
            if bg is not None and _rectangles_overlap(signal,bg):raise ValueError('Signal and background ROIs must not share detector pixels.')
            if is_bg and bg is None:raise ValueError('Background ROI must be nonempty and inside the detector.')
            self._last_valid_roi_state=(list(signal),None if bg is None else list(bg),self.checkBox_background_follow_signal_y.isChecked())
            self._locked_background=None if bg is None else (list(bg),self.checkBox_background_follow_signal_y.isChecked())
            self.roiLocked=[[str(v)+'. ' for v in signal],'' if bg is None else str(bg[3])]
            if self.SFM_FILE:self._background_by_file[os.path.abspath(self.SFM_FILE)]=(None if bg is None else list(bg),self.checkBox_background_follow_signal_y.isChecked(),self._background_manual)
            if bg is not None:self.label_background_status.setText('Background bounds are independent. Shared detector pixels are prohibited. Background subtraction is '+('enabled.' if self.checkBox_reductions_subtractBkg.isChecked() else 'not applied.'))
        except ValueError as ex:
            self.statusbar.showMessage('Error: '+str(ex))
            if self._last_valid_roi_state:
                signal,bg,follow=self._last_valid_roi_state
                for widget,value in zip((self.lineEdit_SFM_detectorImage_roiY_top,self.lineEdit_SFM_detectorImage_roiY_bottom,self.lineEdit_SFM_detectorImage_roiX_left,self.lineEdit_SFM_detectorImage_roiX_right),signal):widget.setText(str(value))
                with QtCore.QSignalBlocker(self.checkBox_background_follow_signal_y):self.checkBox_background_follow_signal_y.setChecked(follow)
                self._set_background_rectangle(bg);self._background_height_changed(redraw=False)
            QtWidgets.QMessageBox.warning(self,'ROI bounds',str(ex),QtWidgets.QMessageBox.Ok)
        finally:self._roi_edit_busy=False
        self.f_SFM_detectorImage_draw();self.f_SFM_reflectivityPreview_load();self.f_SFM_2Dmap_draw()


    def _setup_quantitative_update(self):
        self._ui_v150_ready=False;self._aggregation_windows=[]
        self._setup_v142_ui()
        if not getattr(self,'_is_aggregate_window',False):
            self.menu_combine=self.menubar.addMenu('Combine scans');self.action_combine=QtGui.QAction('Open aggregation window…',self);self.action_combine.triggered.connect(self.open_aggregation_window);self.menu_combine.addAction(self.action_combine)
            self.pushButton_openAggregate=QtWidgets.QPushButton('Combine raw scans…',self.groupBox_data)
            data_layout=self.groupBox_data.layout()
            if data_layout is not None:data_layout.addWidget(self.pushButton_openAggregate)
            self.pushButton_openAggregate.clicked.connect(self.open_aggregation_window)
        self._setup_finite_beam_controls()
        self._ui_v150_ready=True

    def _sync_normalization_controls(self, *args):
        direct = self.checkBox_reductions_normalizeByDB.isChecked()
        if direct:
            with QtCore.QSignalBlocker(self.checkBox_reductions_scaleFactor):
                self.checkBox_reductions_scaleFactor.setChecked(False)
        self.checkBox_reductions_scaleFactor.setEnabled(not direct)
        self.lineEdit_reductions_scaleFactor.setEnabled(not direct)
        self.checkBox_reductions_attenuatorDB.setEnabled(direct)
        self.lineEdit_reductions_attenuatorDB.setEnabled(direct)

    def _read_reduction_settings(self,single):
        replay=self._legacy_instrument_recipe_active()
        if not replay:
            for widget,value in ((self.lineEdit_instrument_s1Override,''),(self.lineEdit_instrument_s2Override,''),(self.lineEdit_instrument_detectorWidth,str(_DETECTOR_ACTIVE_WIDTH_MM)),(self.lineEdit_instrument_detectorOffset,'')):
                with QtCore.QSignalBlocker(widget):widget.setText(value)
        settings=self._read_settings_v141(single)
        if hasattr(self,'label_instrument_recorded_inputs'):
            exceptional=replay and (settings['s1_override'] is not None or settings['s2_override'] is not None or settings['detector_active_width_mm']!=_DETECTOR_ACTIVE_WIDTH_MM or settings['detector_2theta_offset_deg']!=2*settings['offset'])
            text=('Recorded summary instrument settings retained for replay. Forget loaded summary returns to recorded slits and the fixed detector profile.' if exceptional else 'Slit openings: recorded file values. Detector active width: '+str(_DETECTOR_ACTIVE_WIDTH_MM)+' mm (instrument constant). Detector offset follows twice the sample offset.')
            self.label_instrument_recorded_inputs.setText(text)
        return settings

    def _file_hash_cached(self, path):
        st = os.stat(path)
        key = (os.path.abspath(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if key not in self._hash_cache:
            self._hash_cache[key] = _file_sha256(path)
        return self._hash_cache[key]

    def _channel_series(self,resolver,pol,n,settings):
        resolver.monitor_channel=settings.get('monitor_channel','Monitor1')
        nomad=bool(getattr(resolver,'is_nomad_nxs',lambda:False)())
        if settings['normalization']=='monitor':
            if not nomad and resolver.monitor_channel!='Monitor1':
                raise ValueError('Monitor 2 requires a recorded NeXus Monitor2 channel. Select Monitor 1 / legacy for this HDF5 file.')
            if nomad:
                mon,source,label=_nomad_monitor_source(resolver,pol)
                if source!='monitor':
                    raise ValueError(f'{resolver.monitor_channel} is missing. Select an available recorded monitor or counting time.')
                if _np.any(~_np.isfinite(mon)) or _np.any(_np.asarray(mon)<=0):
                    raise ValueError(f'{resolver.monitor_channel} contains nonpositive or invalid counts in acquired frames. Select another valid exposure channel.')
        return self._channel_series_v120(resolver,pol,n,settings)

    def _compute_scan_reduction(self,path,settings,single=True,db_name=''):
        stat=os.stat(path);before=(stat.st_size,stat.st_mtime_ns)
        results=self._compute_v130(path,settings,single,db_name)
        stat=os.stat(path)
        if before!=(stat.st_size,stat.st_mtime_ns):raise ValueError('The raw file changed during calculation. Reopen a stable file before exporting a reproducible reduction.')
        context=self._loaded_recipe
        for result in results:
            result['metadata']['reduction_engine']=_summary_engine_for_channels([result['metadata']])
            self._show_recorded_beam_geometry(result['metadata'].get('beam_geometry'))
            if not context:continue
            recipe=context['recipe'];expected=next((c for c in recipe['channels'] if c['pol']==result['pol']),None)
            same=expected is not None and recipe['source']['sha256']==result['metadata']['source_sha256'] and _normal_settings(expected['settings'])==_normal_settings(settings) and expected['roi']==result['metadata']['roi'] and expected.get('background_roi')==result['metadata'].get('background_roi') and _recipe_background_rect(expected)==_recipe_background_rect(result['metadata'])
            verified=False
            if same:
                actual=_numeric_fingerprint(result)
                different=[key for key in ('data','covariance','channel_rows','raw_frames') if actual[key]!=expected['expected'][key]]
                if expected['expected'].get('angular_curvature')!=actual.get('angular_curvature'):different.append('angular_curvature')
                if _auto_beam_requested(settings) and actual.get('beam_geometry')!=expected['expected'].get('beam_geometry'):different.append('beam_geometry')
                if different:raise ValueError('Reproduction verification failed for '+result['pol']+': '+', '.join(different)+'. The reader or numerical environment may be incompatible. No reproduced export was written.')
                verified=True
            result['metadata']['reproduction']=dict(summary=os.path.basename(context['summary_path']),original_application=recipe.get('application_version'),
                 verified=verified,comparison='10 significant digits, complete selected covariance and exact channel/raw row identities',
                 status='Original reduction reproduced' if verified else 'Current settings or source differ; this is a new reduction',
                 reference_source='Recorded pooled reference statistics' if self._saved_reference_pool else 'Current raw reference files')
        return results

    def _plot_sfm_result(self, r):
        mask = r['mask'].copy()
        log = self.comboBox_SFM_reflectivityPreview_view_reflectivity.currentText() != 'Lin'
        if log:
            mask &= r['y'] > 0
        x = r['q'] if self.comboBox_SFM_reflectivityPreview_view_angle.currentText() == 'Qz' else r['theta']
        y = r['y'][mask]
        err = np.sqrt(np.maximum(0., np.diag(r['covariance'])[mask]))
        if log:
            upper = np.log10(y+err)-np.log10(y)
            # A confidence interval crossing zero has no finite logarithmic
            # lower end. Omit that arm instead of distorting the plot limits.
            lower = np.zeros_like(y)
            positive_lower = y > err
            lower[positive_lower] = np.log10(y[positive_lower])-np.log10(y[positive_lower]-err[positive_lower])
            yp = np.log10(y)
        else:
            upper, lower, yp = err, err, y
        colors = {'uu':(0,0,0), 'dd':(0,0,255), 'du':(0,160,0), 'ud':(255,0,0)}
        color = colors.get(r['pol'], (0,0,0))
        if len(y):
            if self.checkBox_SFM_reflectivityPreview_includeErrorbars.isChecked():
                self.graphicsView_SFM_reflectivityPreview.addItem(pg.ErrorBarItem(x=x[mask], y=yp, top=upper, bottom=lower, pen=pg.mkPen(color)))
            self.graphicsView_SFM_reflectivityPreview.addItem(pg.ScatterPlotItem(x=x[mask], y=yp, size=4, pen=pg.mkPen(color), brush=pg.mkBrush(color)))
            if self.checkBox_SFM_reflectivityPreview_showOverillumination.isChecked():
                fy = r['predicted_footprint'][mask]
                if log:
                    fy = np.log10(np.maximum(fy, np.finfo(float).tiny))
                self.graphicsView_SFM_reflectivityPreview.addItem(pg.PlotCurveItem(x=x[mask], y=fy, pen=pg.mkPen('r')))
            if self.checkBox_SFM_reflectivityPreview_showZeroLevel.isChecked():
                self.graphicsView_SFM_reflectivityPreview.addItem(pg.PlotCurveItem(x=_safe_xrange_from(x[mask]), y=[0,0] if log else [1,1], pen=pg.mkPen('b')))
        pi = self.graphicsView_SFM_reflectivityPreview.getPlotItem()
        pi.setLabel('bottom', 'Qz (Angstrom^-1)' if self.comboBox_SFM_reflectivityPreview_view_angle.currentText() == 'Qz' else 'theta (degrees)')
        pi.setLabel('left', 'log10 normalized signal' if log else 'Normalized signal')

    def _export_result(self, out_path, result):
        mask = result['mask']
        if not np.any(mask):
            raise ValueError('No usable rows remain under the selected support/skip/filter settings.')
        indices = np.flatnonzero(mask)
        cov = result['covariance'][np.ix_(mask,mask)]
        err = np.sqrt(np.maximum(np.diag(cov),0.))
        columns = [result['coordinate'][mask], result['y'][mask], err]
        if result['metadata']['settings']['resolution_column']:
            columns.append(result['resolution'][mask])
        data = np.column_stack(columns)
        if not np.all(np.isfinite(data)) or not np.all(np.isfinite(cov)):
            raise ValueError('Non-finite values prevent export.')
        directory = os.path.dirname(os.path.abspath(out_path))
        os.makedirs(directory, exist_ok=True)
        payloads = []
        backups, committed = {}, []
        success = False
        try:
            for suffix in ['', '.cov.npz']:
                fd, temp = _tempfile.mkstemp(prefix='.pysared_', suffix='.npz' if suffix else '.dat', dir=directory)
                os.close(fd); payloads.append((temp, out_path+suffix))
            np.savetxt(payloads[0][0], data, fmt='%.12g')
            with open(payloads[1][0], 'wb') as f:
                np.savez_compressed(f, covariance=cov, original_indices=indices,
                    full_original_indices=np.arange(result['n']), full_support=result['core']['full_support'],
                    raw_frame_indices=result['raw_frame_indices'][indices], full_raw_frame_indices=result['raw_frame_indices'],
                    monitor1=result['monitor1'], monitor2=result['monitor2'],
                    full_rate=result['y'], full_covariance=result['covariance'], q=result['q'],
                    theta=result['theta'], raw_theta=result['theta_raw'], exposure=result['core']['exposure'],
                    source_projection_counts=result['projection'], background_projection_counts=result['background_projection'] if result.get('background_projection') is not None else np.empty((0,0)), source_columns=result['core']['source_columns'],
                    column_shifts=result['core']['shifts'], signal_support=result['core']['signal_support'],
                    background_support=result['core']['background_support'], background_used=result['core']['background_used'],
                    footprint=result['footprint'], predicted_footprint=result['predicted_footprint'], sigma_q=result['sigma_q'], s1=result['s1'], s2=result['s2'], **_aggregate_export_arrays(result))
            meta = dict(result['metadata'])
            meta['data_file'] = os.path.basename(out_path)
            meta['data_sha256'] = _file_sha256(payloads[0][0])
            meta['covariance_file'] = os.path.basename(out_path)+'.cov.npz'
            meta['covariance_sha256'] = _file_sha256(payloads[1][0])
            meta['column_names'] = [result['metadata']['settings']['coordinate'], 'signal', 'sigma_signal']
            coordinate_unit = {'Qz':'angstrom^-1', 'Degrees':'degree', 'Radians':'radian'}[meta['settings']['coordinate']]
            signal_unit = 'dimensionless' if meta['settings']['direct_beam'] else {'monitor':'counts per monitor count', 'time':'counts per second', 'none':'counts'}[meta['settings']['normalization']]
            meta['column_units'] = [coordinate_unit, signal_unit, signal_unit]
            meta['covariance_unit'] = '('+signal_unit+')^2'
            meta['instrument_units'] = dict(wavelength='angstrom', distances_and_slits='mm', incident_and_detector_angles='degree', shear_parameter='radian')
            if data.shape[1] == 4:
                meta['column_names'].append(result['metadata']['settings']['width_convention']+'_same_coordinate')
                meta['column_units'].append(coordinate_unit)
            for temp, target in payloads:
                if os.path.exists(target):
                    fd, backup = _tempfile.mkstemp(prefix='.pysared_backup_', dir=directory)
                    os.close(fd);os.unlink(backup)
                    os.replace(target,backup);backups[target]=backup
            for temp, target in payloads:
                os.replace(temp, target);committed.append(target)
            result['export_metadata'] = meta
            success = True
            return out_path
        except Exception:
            for target in committed:
                if os.path.exists(target):os.unlink(target)
            for target, backup in backups.items():
                if os.path.exists(backup):os.replace(backup,target)
            raise
        finally:
            if success:
                for backup in backups.values():
                    if os.path.exists(backup):os.unlink(backup)
            for temp, target in payloads:
                if os.path.exists(temp):
                    os.unlink(temp)

    def _write_quantitative_summary(self,path,results,outputs):
        if not results:raise ValueError('Cannot write an empty reduction recipe.')
        channels=[]
        for result in results:
            meta=result['metadata']
            channels.append(dict(pol=result['pol'],export_metadata=result['export_metadata'],settings=_copy.deepcopy(meta['settings']),roi=list(meta['roi']),background_roi=meta.get('background_roi'),background_detector_roi=meta.get('background_detector_roi'),
                nomad=meta.get('nomad'),direct_beam_references=_copy.deepcopy(meta.get('direct_beam_references',{})),expected=_numeric_fingerprint(result),footprint_assumptions=_footprint_parameters(meta['settings']),beam_geometry=meta.get('beam_geometry'),angular_curvature=meta.get('angular_curvature')))
        recipe=dict(schema=_SUMMARY_SCHEMA,schema_version=1,engine=_summary_engine_for_channels(channels),application_version=EH_VERSION,
            application_sha256=self._file_hash_cached(__file__),created=datetime.now().astimezone().isoformat(timespec='seconds'),
            source=dict(name=os.path.basename(results[0]['metadata']['source_file']),sha256=results[0]['metadata']['source_sha256']),channels=channels,
            environment=_numerical_environment(),
            reference_policy='Pooled original counts/exposures and derived reference variance are sufficient to reproduce reference normalization without reopening reference files.',
            row_policy='Channel rows are indexed after exclusion of unrecorded placeholders; raw-frame identities and numerical results are verified.',
            display=dict(pixel_angle_sign=-1,background_detector_roi=self._background_detector_roi(strict=False),renderer=self.comboBox_2D_renderer.currentText(),axes=self.comboBox_SFM_2Dmap_axes.currentText(),scale=self.comboBox_SFM_2Dmap_view_scale.currentText(),
                         colormap=self.comboBox_2D_colormap.currentText(),vmin=self.lineEdit_2D_vmin.text(),vmax=self.lineEdit_2D_vmax.text(),max_angular_bin=self.lineEdit_2D_gap.text(),detector_column_bin=int(self.comboBox_SFM_2Dmap_lowerNumberOfPointsBy.currentText()),
                         polarization=self.comboBox_SFM_2Dmap_polarisation.currentText(),background_roi=[self.lineEdit_SFM_detectorImage_roi_bkgX_left.text(),self.lineEdit_SFM_detectorImage_roi_bkgX_right.text()],flip=self.checkBox_SFM_2Dmap_flip.isChecked(),background_follow_signal_height=self.checkBox_background_follow_signal_y.isChecked(),show_rois=self.checkBox_2D_rois.isChecked(),show_map_background_roi=self.checkBox_2D_background_roi.isChecked(),show_detector_background_roi=self.checkBox_detector_background_roi.isChecked()))
        recipe=_portable_recipe(recipe)
        recipe['attribution']=_CREDIT
        recipe['recipe_sha256']=_recipe_checksum(recipe);_validate_recipe(recipe)
        lines=['pySAred EH '+EH_VERSION+' reproducible reduction summary',_CREDIT,'Generated: '+recipe['created'],
            'Input: '+recipe['source']['name'],'Input SHA256: '+recipe['source']['sha256'],
            'Reduction engine: '+recipe['engine'],'Import this TXT file with Load reduction summary.',
            'The original raw file is required. Saved direct-beam pooled statistics are included when used.',
            'The numerical check covers exported values, the full selected covariance and original row identities.','']
        for result,output in zip(results,outputs):
            meta=result['metadata'];settings=meta['settings']
            lines += ['Component: '+result['pol'],'Output: '+os.path.basename(output),'Mode actually calculated: '+settings['mode'],
                'Signal ROI [top,bottom,left,right): '+str(meta['roi']),'Background ROI [left,right): '+str(meta.get('background_roi')),
                'Background detector ROI [top,bottom,left,right): '+str(meta.get('background_detector_roi')),
                'Curvature input (rad, or direct deg/pixel): '+str(settings.get('curvature_shear_deg_per_pixel') if settings.get('curvature_convention')=='angular' else settings['curvature']),
                'Angular correction: '+_json.dumps(meta.get('angular_curvature'),sort_keys=True),
                'Exposure: '+settings['normalization']+(' / '+settings['monitor_channel'] if settings['normalization']=='monitor' else ''),
                'Resolution width: '+settings['width_convention']+' in '+settings['coordinate'],
                'Exported channel rows: '+_compact_index_ranges(np.flatnonzero(result['mask']).tolist()),
                'Exported raw frames: '+_compact_index_ranges(result['raw_frame_indices'][result['mask']].tolist()),
                'Full support is required unless Include provisional points is enabled.',
                'Settings: '+_json.dumps(settings,sort_keys=True),'']
            lines += _footprint_summary_lines(settings,meta.get('beam_geometry'))+['']
        json_text=_json.dumps(recipe,indent=2,allow_nan=False)+'\n'
        human='\n'.join(lines)+_RECIPE_BEGIN+'\n'+json_text+_RECIPE_END+'\n'
        _save_summary_text(path, human)


    def _setup_quantitative_v120(self):
        self._projection_cache = {}
        self._hash_cache = {}
        self._reduction_busy = False
        self._sfm_results = []
        self._sfm_valid = False
        self._db_details = {}
        self._last_curvature_warning = None
        self.setWindowTitle('pySAred EH ' + EH_VERSION)
        self.action_version.setText('About pySAred_EH ' + EH_VERSION)
        self.label_instrument_wavelengthResolution.setText('Wavelength spread (FWHM dLambda/Lambda)')
        self.label_instrument_sampleCurvature.setText('Empirical shear in scan rows (SFM, rad)')
        self.checkBox_export_resolutionLikeSared.setText('Rounded Sared Gaussian approximation (0.68)')
        self.checkBox_export_resolutionLikeSared.setToolTip('0.68 approximates FWHM/sqrt(12). Both modes use the correct 4*pi/lambda derivative. Sample/detector acceptance is not included.')
        lay = self.tab_exportOptions.layout()
        self.comboBox_export_resolutionConvention = QtWidgets.QComboBox(self.tab_exportOptions)
        self.comboBox_export_resolutionConvention.addItems(['FWHM (refnx)', 'Standard deviation (sigma)'])
        self.comboBox_export_resolutionConvention.setToolTip('Width in the SAME coordinate as column 1. Covariance is saved separately. Metadata is in the TXT summary.')
        self.checkBox_export_skipFirst = QtWidgets.QCheckBox('Skip first measured point', self.tab_exportOptions)
        self.checkBox_export_skipFirst.setChecked(bool(self.export_skip_first_point))
        self.checkBox_export_keepNegative = QtWidgets.QCheckBox('Keep negative net signals', self.tab_exportOptions)
        self.checkBox_export_keepNegative.setChecked(True)
        self.checkBox_export_includePartial = QtWidgets.QCheckBox('Include provisional points (incomplete ROI)', self.tab_exportOptions)
        self.checkBox_export_includePartial.setChecked(False)
        for widget in [self.comboBox_export_resolutionConvention, self.checkBox_export_skipFirst,
                       self.checkBox_export_keepNegative, self.checkBox_export_includePartial]:
            widget.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
            lay.insertWidget(max(0, lay.count()-1), widget)
        for widget in [self.checkBox_export_skipFirst, self.checkBox_export_keepNegative,
                       self.checkBox_export_includePartial, self.checkBox_export_removeZeros]:
            widget.stateChanged.connect(self.f_SFM_reflectivityPreview_load)
        self.comboBox_export_resolutionConvention.currentIndexChanged.connect(self.f_SFM_reflectivityPreview_load)
        form = self.tab_instrumentSettings.layout()
        self.lineEdit_instrument_s1Override = QtWidgets.QLineEdit(self.tab_instrumentSettings)
        self.lineEdit_instrument_s2Override = QtWidgets.QLineEdit(self.tab_instrumentSettings)
        for name, widget in [('S1 opening override (mm)', self.lineEdit_instrument_s1Override),
                             ('S2 opening override (mm)', self.lineEdit_instrument_s2Override)]:
            widget.setPlaceholderText('blank = recorded opening')
            form.addRow(name, widget)
            widget.editingFinished.connect(self.f_SFM_reflectivityPreview_load)
        self.lineEdit_instrument_detectorWidth = QtWidgets.QLineEdit('300', self.tab_instrumentSettings)
        self.lineEdit_instrument_detectorOffset = QtWidgets.QLineEdit(self.tab_instrumentSettings)
        self.lineEdit_instrument_detectorOffset.setPlaceholderText('blank = twice incident offset')
        form.addRow('Detector active width (mm)', self.lineEdit_instrument_detectorWidth)
        form.addRow('Detector 2theta offset (degrees)', self.lineEdit_instrument_detectorOffset)
        for widget in [self.lineEdit_instrument_detectorWidth, self.lineEdit_instrument_detectorOffset]:
            widget.editingFinished.connect(self.f_SFM_2Dmap_draw)
        geometry_layout = self.groupBox_sampleLen.layout()
        geometry_layout.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        for label in self.groupBox_sampleLen.findChildren(QtWidgets.QLabel):
            label.setWordWrap(True)
        self.checkBox_reductions_normalizeByDB.stateChanged.connect(self._sync_normalization_controls)
        self.checkBox_reductions_scaleFactor.stateChanged.connect(self._sync_normalization_controls)
        self._sync_normalization_controls()
        self.f_sampleGeometry_ui_update()
        self._reduction_scroll_pages = []
        selected_tab = self.tabWidget_reductions.currentIndex()
        for index, content in enumerate([self.tab_reductions, self.tab_instrumentSettings, self.tab_exportOptions]):
            title = ['Reductions', 'Instrument', 'Export'][index]
            layout = content.layout()
            if isinstance(layout, QtWidgets.QFormLayout):
                layout.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
                for field in content.findChildren(QtWidgets.QLabel):
                    field.setWordWrap(True)
            layout.activate()
            content.setMinimumSize(layout.minimumSize())
            area = QtWidgets.QScrollArea(self.tabWidget_reductions)
            area.setWidgetResizable(True)
            area.setFrameShape(QtWidgets.QFrame.NoFrame)
            # Remove before reparenting. setWidget() itself detaches an existing
            # tab page and would otherwise make the following index stale.
            self.tabWidget_reductions.removeTab(self.tabWidget_reductions.indexOf(content))
            area.setWidget(content)
            self.tabWidget_reductions.insertTab(index, area, title)
            self._reduction_scroll_pages.append((area,content))
        self.tabWidget_reductions.setCurrentIndex(selected_tab)
        # The reductions pane already scrolls. Leave space for the sample
        # dimension and keep the combined-scan state field in the viewport.
        self.tabWidget_reductions.setMinimumHeight(185)
        self.tabWidget_reductions.parentWidget().setMinimumWidth(320)

    def _fit_workspace_minimum(self,*args):
        # QSplitter does not propagate height-for-width from wrapped form labels.
        # Give the logical workspace its actual minimum, then let the existing
        # outer scroll area handle screens smaller than that workspace.
        middle=self.tabWidget_reductions.parentWidget();layout=middle.layout()
        width=middle.minimumWidth();margins=layout.contentsMargins()
        height=margins.top()+margins.bottom()+max(0,layout.count()-1)*layout.spacing()
        for i in range(layout.count()):
            item=layout.itemAt(i)
            height+=max(item.minimumSize().height(),item.heightForWidth(width) if item.hasHeightForWidth() else 0)
        # Qt can defer measuring the sample form until after the first show.
        # Budget for all three rows even if a legacy summary hides D_y.
        form=self.groupBox_sampleLen.layout()
        metrics=self.label_sampleLen.fontMetrics()
        field=max(self.lineEdit_sampleLen.sizeHint().height(),self.comboBox_sampleShape.sizeHint().height(),self.lineEdit_sampleDy.sizeHint().height())
        row=max(field,2*metrics.lineSpacing())
        group=self.groupBox_sampleLen
        margin=group.contentsMargins()
        padding=form.contentsMargins()
        required=(margin.top()+margin.bottom()+padding.top()+padding.bottom()
                  + 3*row + 2*max(0,form.verticalSpacing()))
        sample_height=max(required,group.sizeHint().height(),group.heightForWidth(width))
        # The splitter may return a stale sample item height, so add only
        # the missing space and allow for a wrapped line on high DPI screens.
        item=layout.itemAt(layout.indexOf(group))
        measured=max(item.minimumSize().height(),item.heightForWidth(width) if item.hasHeightForWidth() else 0)
        middle.setMinimumHeight(height + max(0,sample_height-measured) + 2*metrics.lineSpacing())
        self.centralwidget.layout().setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)

    def _monitor_choice_changed(self,*args):
        self.f_SFM_reflectivityPreview_load()
        self.f_SFM_monitors_refresh()

    def _read_settings_v120(self, single=True):
        def number(widget, name, positive=False, nonnegative=False):
            value = float(widget.text())
            if not np.isfinite(value) or (positive and value <= 0) or (nonnegative and value < 0):
                raise ValueError(f'{name} has an invalid value.')
            return value
        def integer(widget, name):
            value = number(widget, name, nonnegative=True)
            if int(value) != value:
                raise ValueError(f'{name} must be a nonnegative integer count.')
            return int(value)
        db = self.checkBox_reductions_normalizeByDB.isChecked()
        wavelength = number(self.lineEdit_instrument_wavelength, 'Wavelength', positive=True)
        l1 = number(self.lineEdit_instrument_distanceS1ToSample, 'S1 distance', positive=True)
        l2 = number(self.lineEdit_instrument_distanceS2ToSample, 'S2 distance', nonnegative=True)
        if l1 <= l2:
            raise ValueError('Need S1-sample > S2-sample >= 0.')
        value = self.lineEdit_instrument_sampleCurvature.exactValue() if single else 0.
        convention=self.comboBox_curvature_convention.currentData() if single else 'radians'
        curvature=value if convention=='radians' else 0.
        if abs(curvature) >= np.pi/2 - 1e-8:
            raise ValueError('Curvature must lie strictly inside +/-pi/2.')
        footprint = self.checkBox_reductions_overilluminationCorr.isChecked()
        sample_text = self.lineEdit_sampleLen.text().strip()
        sample_length = float(sample_text) if sample_text else None
        if sample_length is not None:
            _positive_number(sample_length, 'Sample length')
        if footprint and sample_length is None:
            raise ValueError('A positive sample length is required for overillumination correction.')
        normalization = self.comboBox_reductions_divideByMonitorOrTime.currentText() if self.checkBox_reductions_divideByMonitorOrTime.isChecked() else 'none'
        s = dict(version=EH_VERSION, wavelength=wavelength,
                 relative_wavelength_fwhm=number(self.lineEdit_instrument_wavelengthResolution, 'Relative wavelength FWHM', nonnegative=True),
                 l1=l1, l2=l2, detector_distance=number(self.lineEdit_instrument_distanceSampleToDetector, 'Sample-detector distance', positive=True),
                 offset=number(self.lineEdit_instrument_offsetFull, 'Angular offset'), curvature=curvature,
                 footprint=footprint, sample_length=sample_length, shape=self.comboBox_sampleShape.currentText(),
                 normalization=normalization, background=self.checkBox_reductions_subtractBkg.isChecked(),
                 background_skip=float(self.lineEdit_reductions_subtractBkg_Skip.text() or 0),
                 scale=self._parse_positive_factor(self.lineEdit_reductions_scaleFactor.text(), 10., 'Scale factor') if self.checkBox_reductions_scaleFactor.isChecked() and not db else 1.,
                 direct_beam=db,
                 db_attenuator=self._parse_positive_factor(self.lineEdit_reductions_attenuatorDB.text(), 10., 'Direct beam attenuator') if db and self.checkBox_reductions_attenuatorDB.isChecked() else 1.,
                 coordinate=self.comboBox_export_angle.currentText(),
                 width_convention='FWHM' if self.comboBox_export_resolutionConvention.currentIndex() == 0 else 'sigma',
                 resolution_column=self.checkBox_export_addResolutionColumn.isChecked(),
                 rounded_sared=self.checkBox_export_resolutionLikeSared.isChecked(),
                 left=integer(self.lineEdit_SFM_reflectivityPreview_skipPoints_left, 'Left skip') if single else 0,
                 right=integer(self.lineEdit_SFM_reflectivityPreview_skipPoints_right, 'Right skip') if single else 0,
                 skip_first=self.checkBox_export_skipFirst.isChecked(),
                 keep_negative=self.checkBox_export_keepNegative.isChecked(),
                 include_partial=self.checkBox_export_includePartial.isChecked(),
                 remove_zero=self.checkBox_export_removeZeros.isChecked(),
                 mode='Single File Mode' if single else 'Multiple File Mode')
        if not np.isfinite(s['background_skip']):
            raise ValueError('Background threshold must be finite.')
        s['detector_active_width_mm'] = _positive_number(self.lineEdit_instrument_detectorWidth.text(), 'Detector active width')
        offset_text = self.lineEdit_instrument_detectorOffset.text().strip()
        s['detector_2theta_offset_deg'] = float(offset_text) if offset_text else 2*s['offset']
        if not np.isfinite(s['detector_2theta_offset_deg']):
            raise ValueError('Detector angle offset must be finite.')
        for key, widget in [('s1_override', self.lineEdit_instrument_s1Override), ('s2_override', self.lineEdit_instrument_s2Override)]:
            s[key] = _positive_number(widget.text(), key) if widget.text().strip() else None
        s.update(self._read_footprint_settings())
        if single:
            ref=self.lineEdit_curvature_reference.text().strip()
            gap=self.lineEdit_curvature_gap.text().strip()
            context=getattr(self,'_loaded_recipe',None)
            recorded=(context['recipe']['channels'][0]['settings'] if context else getattr(self,'_aggregate_recorded_settings',None))
            legacy=recorded is not None and 'curvature_algorithm' not in recorded and convention=='radians' and not ref and not gap and curvature==recorded['curvature']
            if not legacy and (value!=0 or convention=='angular' or ref or gap or (recorded and 'curvature_algorithm' in recorded) or (getattr(self,'_is_aggregate_window',False) and getattr(self,'comboBox_aggregate_curvature',None) is not None and self.comboBox_aggregate_curvature.currentIndex()==1)):
                s.update(curvature_algorithm=_ANGULAR_CURVATURE,curvature_convention=convention,
                    curvature_shear_deg_per_pixel=value if convention=='angular' else None,
                    curvature_reference_step_deg=self.lineEdit_curvature_reference.exactValue() if ref else None,
                    curvature_max_gap_deg=float(gap) if gap else None)
                _validate_curvature_settings(s)
        return s

    def _channel_series_v120(self, resolver, pol, n, settings):
        nomad = bool(getattr(resolver, 'is_nomad_nxs', lambda: False)())
        if nomad:
            theta, _ = _nomad_find_variable(resolver, _NOMAD_TH_ALIASES, pol)
            tth, _ = _nomad_find_variable(resolver, _NOMAD_TTH_ALIASES, pol)
            s1 = _nomad_slit_series(resolver, 'SUPERADAM/VirtualSlit/s1h_actual_width', pol)
            s2 = _nomad_slit_series(resolver, 'SUPERADAM/VirtualSlit/s2h_actual_width', pol)
            if tth is None and theta is not None:
                tth = 2*np.asarray(theta, float)
        else:
            theta, tth = resolver.th_list(), resolver.tth_list()
            s1, s2 = resolver.slit_lists()
        monitor, time_values = resolver.monitor_and_time(pol if len(resolver.pol_list()) > 1 else None)
        allow_trailing = nomad and not resolver.nomad_unpack_summary().get('frames_divisible_by_components', True)
        theta = _aligned_series(theta, n, f'{pol} incident angles', allow_trailing=allow_trailing)
        tth = _aligned_series(tth, n, f'{pol} detector angles', default=2*theta, allow_trailing=allow_trailing)
        s1 = _aligned_series(settings['s1_override'] if settings['s1_override'] is not None else s1, n, 'S1 openings', allow_trailing=allow_trailing)
        s2 = _aligned_series(settings['s2_override'] if settings['s2_override'] is not None else s2, n, 'S2 openings', allow_trailing=allow_trailing)
        if np.any(s1 <= 0) or np.any(s2 <= 0):
            raise ValueError('Slit openings must be positive. Use calibrated opening overrides if file metadata are missing or invalid.')
        norm = settings['normalization']
        if nomad and norm == 'monitor':
            recorded, monitor_source, monitor_label = _nomad_monitor_source(resolver, pol)
            if monitor_source != 'monitor':
                raise ValueError('No independent recorded monitor is available. Detector TotalSum/ROI or unity fallback cannot be used with the independent-monitor covariance model. Select recorded counting time or no normalization.')
        if nomad and norm == 'time':
            recorded_time, time_label = _nomad_find_variable(resolver, _NOMAD_TIME_ALIASES, pol)
            if recorded_time is None:
                recorded_time = first_non_none(_nomad_constant_series(resolver, 'duration', pol), _nomad_constant_series(resolver, 'preset', pol))
            if recorded_time is None:
                raise ValueError('Recorded counting time is missing. A unity fallback is not a calibrated exposure.')
        if norm == 'monitor':
            exposure = _aligned_series(monitor, n, f'{pol} monitor', allow_trailing=allow_trailing)
        elif norm == 'time':
            exposure = _aligned_series(time_values, n, f'{pol} counting time', allow_trailing=allow_trailing)
        else:
            exposure = np.ones(n)
        if np.any(exposure <= 0):
            raise ValueError(f'{pol} has nonpositive {norm} exposure.')
        return theta, tth, s1, s2, exposure

    def _compute_scan_v120(self, path, settings, single=True, db_name=''):
        if not self._configure_nomad_file(path):
            raise ValueError('Detector/spin unpacking was cancelled.')
        results = []
        shared_reference=settings.get('curvature_reference_step_deg')
        with _open_scan(path, 'r') as f:
            if f.attrs.get('pysared_derived_aggregate',False):raise ValueError('Use the aggregation window and its complete summary for derived combined data.')
            resolver = H5Resolver(f[list(f.keys())[0]])
            self._warn_nomad_monitor_fallback(resolver)
            for pol in resolver.pol_list():
                stack = resolver.detector_stack(pol if len(resolver.pol_list()) > 1 else None)
                if stack is None or not stack.shape[0]:
                    continue
                n, h, width = stack.shape
                if n>4096 or n*width>16777216:
                    raise ValueError('Scan exceeds the dense covariance or projection limit.')
                if single:
                    roi = tuple(int(w.text()) for w in [self.lineEdit_SFM_detectorImage_roiY_top,
                          self.lineEdit_SFM_detectorImage_roiY_bottom, self.lineEdit_SFM_detectorImage_roiX_left,
                          self.lineEdit_SFM_detectorImage_roiX_right])
                else:
                    roi = resolver.roi((h, width))
                yt, yb, sl, sr = _validate_roi(roi, (h, width))
                background = None;bg_rect=None;bg_projection=None;bg_area_scale=None
                if settings['background']:
                    bg_rect=self._background_detector_roi(roi,(h,width),single=single,strict=True)
                    by0,by1,bl,br=bg_rect;background=(bl,br)
                    if _rectangles_overlap(roi,bg_rect):raise ValueError('Signal/background ROIs overlap in detector pixels.')
                    bg_area_scale=((yb-yt)*(sr-sl))/((by1-by0)*(br-bl))
                st = os.stat(path)
                cache_key = (os.path.abspath(path), st.st_size, st.st_mtime_ns, pol, yt, yb, n, width)
                if cache_key not in self._projection_cache:
                    projection = np.empty((n, width), float)
                    for i in range(n):
                        projection[i] = np.asarray(stack[i, yt:yb, :], dtype=float).sum(axis=0)
                    if len(self._projection_cache) >= 8:
                        self._projection_cache.clear()
                    self._projection_cache[cache_key] = projection
                projection = self._projection_cache[cache_key]
                if bg_rect is not None and tuple(bg_rect[:2])!=(yt,yb):
                    bg_projection=self._project_vertical_window(stack,path,pol,*bg_rect[:2])
                theta_raw, tth, s1, s2, exposure = self._channel_series(resolver, pol, n, settings)
                if settings.get('curvature_algorithm')==_ANGULAR_CURVATURE and shared_reference is None:
                    shared_reference=_reference_angle_step(theta_raw)
                spec_settings=dict(settings,curvature_reference_step_deg=shared_reference) if settings.get('curvature_algorithm')==_ANGULAR_CURVATURE else settings
                theta = theta_raw-settings['offset']
                if np.any(np.abs(theta) >= 90):
                    raise ValueError('Effective incidence angles must lie strictly inside +/-90 degrees.')
                q = 4*np.pi/settings['wavelength']*np.sin(np.deg2rad(theta))
                bg_used = np.full(n, bool(settings['background'])) & (q > settings['background_skip'])
                core = _reduce_count_profiles(projection, (sl, sr), background, exposure,
                    settings['normalization'] == 'monitor', settings['curvature'], bg_used, theta_raw,
                    background_projection=bg_projection, background_area_scale=bg_area_scale,allow_column_overlap=bg_projection is not None,
                    angular_spec=_angular_curvature_spec(spec_settings,theta_raw,_nomad_curvature_breaks(resolver,pol)))
                footprint = np.ones(n)
                beam_geometry=_beam_geometry_from_resolver(resolver,pol,n,settings,s1,s2)
                predicted_footprint=_footprint_predictions(theta,s1,s2,settings,beam_geometry)
                physical = np.ones(n, bool)
                if settings['footprint']:
                    footprint = predicted_footprint
                    physical = (theta > 0) & (footprint > 0)
                divisor = settings['scale']*np.where(physical, footprint, 1.)
                db_rate = db_variance = db_groups = None
                db_keys = []
                if settings['direct_beam']:
                    if not db_name:
                        raise ValueError('Select a direct-beam reference before exporting.')
                    db_keys = []
                    for a, b in zip(s1, s2):
                        base_key = self._slit_db_key(db_name, a, b)
                        specific = base_key+'|pol='+pol
                        db_keys.append(specific if specific in self._db_details else base_key)
                    if any(k not in self._db_details for k in db_keys):
                        raise ValueError('The selected direct beam has no matching calibrated slit openings for every point.')
                    references = [self._db_details[k] for k in db_keys]
                    if any(os.path.abspath(ref['path']) == os.path.abspath(path) for ref in references):
                        raise ValueError('An independent direct-beam file is required for this covariance model.')
                    db_rate = np.array([ref['rate'] for ref in references])*settings['db_attenuator']
                    db_variance = np.array([ref['variance'] for ref in references])*settings['db_attenuator']**2
                    db_groups = np.array(db_keys)
                y, cov = _normalize_reduction(core['rate'], core['covariance'], divisor, db_rate, db_variance, db_groups)
                mask = _select_reduction_rows(n, settings['left'], settings['right'], settings['skip_first'],
                    core['full_support'], core['calculable'], settings['include_partial'], y,
                    settings['keep_negative'], settings['remove_zero'], physical)
                sigma_q = np.array([_resolution_sigma_q(th, settings['wavelength'], settings['relative_wavelength_fwhm'],
                                    a, b, settings['l1'], settings['l2'], settings['rounded_sared']) for th, a, b in zip(theta, s1, s2)])
                coordinate = q if settings['coordinate'] == 'Qz' else theta if settings['coordinate'] == 'Degrees' else np.deg2rad(theta)
                resolution = _coordinate_resolution(sigma_q, theta, settings['wavelength'], settings['coordinate'], settings['width_convention'])
                if np.any(~np.isfinite(cov[np.ix_(mask, mask)])):
                    raise ValueError('Non-finite covariance prevents export.')
                metadata = dict(version=EH_VERSION, source_file=os.path.abspath(path), source_sha256=self._file_hash_cached(path),
                    application_sha256=self._file_hash_cached(__file__), pol=pol, settings=dict(settings),
                    roi=list(roi), background_roi=None if background is None else list(background),
                    background_detector_roi=None if bg_rect is None else list(bg_rect),
                    background_area_scale=core['background_scale'], reference_detector_column=core['reference_x'], angular_curvature=core['angular_curvature'],
                    exported_original_indices=np.flatnonzero(mask).tolist(), partial_original_indices=np.flatnonzero(~core['full_support']).tolist(),
                    required_unsupported_original_indices=np.flatnonzero(~core['calculable']).tolist(),
                    calculated_partial_policy='supported cells only, without peak-width rescaling',
                    footprint_model=_footprint_description(settings),footprint_assumptions=_footprint_parameters(settings),beam_geometry=beam_geometry,
                    resolution_model='Untruncated uniform two-slit Gaussian-equivalent RMS + relative wavelength FWHM; sample/detector acceptance not modelled',
                    resolution_coordinate=settings['coordinate'], resolution_width=settings['width_convention'],
                    covariance_model='Original detector Poisson counts; linear interpolation; first-order shared monitor and independent shared direct-beam propagation',
                    zero_count_variance_policy='Poisson plug-in variance: a wholly empty count observation has zero estimated variance; raw-count likelihood is preferred at very low counts',
                    direct_beam_keys=list(dict.fromkeys(db_keys)),
                    direct_beam_references={k:self._db_details[k] for k in dict.fromkeys(db_keys)},
                    scan_grid_uniform=bool(n < 2 or np.allclose(np.diff(theta_raw), np.diff(theta_raw)[0], rtol=1e-6, atol=1e-10)))
                if getattr(resolver, 'is_nomad_nxs', lambda:False)():
                    metadata['nomad'] = resolver.nomad_unpack_summary()
                results.append(dict(pol=pol, n=n, mask=mask, q=q, theta=theta, theta_raw=theta_raw, tth=tth,
                    y=y, covariance=cov, sigma_q=sigma_q, coordinate=coordinate, resolution=resolution,
                    core=core, projection=projection, background_projection=bg_projection, s1=s1, s2=s2, footprint=footprint,
                    predicted_footprint=predicted_footprint, metadata=metadata))
        if not results:
            raise ValueError('No detector data were found in this file.')
        return results

    def _monitors_refresh_v120(self):
        """Rebuild the Monitors/Time table for the currently selected SFM file.
        Uses the same resolver + selection logic as the 'Divide by' normalization."""
        try:
            self.tableWidget_SFM_monitors.clear()
            self.tableWidget_SFM_monitors.setRowCount(0); self.tableWidget_SFM_monitors.setColumnCount(0)
            if self.comboBox_SFM_scan.currentText() == "": return

            # resolve path of selected SFM file
            for i in range(0, self.tableWidget_scans.rowCount()):
                if self.tableWidget_scans.item(i, 0).text() == self.comboBox_SFM_scan.currentText():
                    self.SFM_FILE = self.tableWidget_scans.item(i, 2).text()
                    break

            if not self._configure_nomad_file(self.SFM_FILE):
                return

            with _open_scan(self.SFM_FILE, 'r') as FILE:
                SCAN = FILE[list(FILE.keys())[0]]
                R = H5Resolver(SCAN)
                self._warn_nomad_monitor_fallback(R)
                th_list = R.th_list() or []
                pols = R.pol_list()

                # Build columns: idx, th(deg), then for each pol: mon_<pol>, time_<pol>, and finally slits at the end
                s1_list, s2_list = R.slit_lists()
                # Label slits based on instrument identity
                if R.instrument_name() == "MiniADAM":
                    s1_hdr, s2_hdr = "s3hg(mm)", "s4hg(mm)"
                else:
                    s1_hdr, s2_hdr = "s1hg(mm)", "s2hg(mm)"

                headers = ["idx", "th(deg)"]
                if len(pols) > 1:
                    for p in pols:
                        headers += [f"mon_{p}", f"time_{p}"]
                else:
                    headers += ["mon_uu", "time_uu"]  # NR path

                # append slits at the very end
                headers += [s1_hdr, s2_hdr]

                self.tableWidget_SFM_monitors.setColumnCount(len(headers))
                for c, h in enumerate(headers):
                    self.tableWidget_SFM_monitors.setHorizontalHeaderItem(c, QtWidgets.QTableWidgetItem(h))

                # Obtain per-pol monitors/time exactly like the Divide-by code
                # (same fallback: mon_p[p] or mon0; time uses the 'None' request)
                mon0, sec0 = R.monitor_and_time(None)
                mon_p = {}
                time_any = sec0  # used for time columns when pol-specific time is missing

                for p in pols:
                    m, s = R.monitor_and_time(p if len(pols) > 1 else None)
                    if m is None: m = mon0
                    mon_p[p] = m
                    if time_any is None: time_any = s

                if time_any is None:
                    # final fallback like in reductions: ones with length of th_list
                    time_any = np.ones_like(np.array(th_list, dtype=float))

                # Fill rows
                N = len(th_list)
                self.tableWidget_SFM_monitors.setRowCount(N)
                for i in range(N):
                    # idx, th
                    self.tableWidget_SFM_monitors.setItem(i, 0, QtWidgets.QTableWidgetItem(str(i)))
                    th_val = round(float(th_list[i]), 6) if len(th_list) > i else ""
                    self.tableWidget_SFM_monitors.setItem(i, 1, QtWidgets.QTableWidgetItem(str(th_val)))

                    # monitors/time start right after idx,th
                    col = 2
                    if len(pols) > 1:
                        for p in pols:
                            mon_arr = mon_p.get(p)
                            mon_val = "" if mon_arr is None or len(mon_arr) <= i else str(mon_arr[i])
                            t_val = "" if time_any is None or len(time_any) <= i else str(time_any[i])
                            self.tableWidget_SFM_monitors.setItem(i, col, QtWidgets.QTableWidgetItem(mon_val)); col += 1
                            self.tableWidget_SFM_monitors.setItem(i, col, QtWidgets.QTableWidgetItem(t_val)); col += 1
                    else:
                        mon_arr = mon_p.get("uu") if "uu" in mon_p else mon_p.get(pols[0])
                        mon_val = "" if mon_arr is None or len(mon_arr) <= i else str(mon_arr[i])
                        t_val = "" if time_any is None or len(time_any) <= i else str(time_any[i])
                        self.tableWidget_SFM_monitors.setItem(i, col, QtWidgets.QTableWidgetItem(mon_val)); col += 1
                        self.tableWidget_SFM_monitors.setItem(i, col, QtWidgets.QTableWidgetItem(t_val)); col += 1

                    # Write slits at the very end
                    s1_val = "" if s1_list is None or len(s1_list) <= i else self._format_number_compact(s1_list[i])
                    s2_val = "" if s2_list is None or len(s2_list) <= i else self._format_number_compact(s2_list[i])
                    last_col = self.tableWidget_SFM_monitors.columnCount() - 2
                    self.tableWidget_SFM_monitors.setItem(i, last_col,   QtWidgets.QTableWidgetItem(s1_val))
                    self.tableWidget_SFM_monitors.setItem(i, last_col+1, QtWidgets.QTableWidgetItem(s2_val))

                self.tableWidget_SFM_monitors.resizeColumnsToContents()
                try:
                    self.f_SFM_monitors_plot_matplotlib()
                except Exception:
                    pass

                # Drop any stale Y choices (columns may have changed with another file)
                self.SFM_monitors_Y_selection = []

        except Exception as ex:
            # non-fatal; just show message
            try:
                self.statusbar.showMessage(f"Error: could not build Monitors/Time preview ({ex})")
            except Exception:
                pass


    def _setup_v130(self):
        self._setup_quantitative_v120()
        combo=self.comboBox_export_resolutionConvention
        with QtCore.QSignalBlocker(combo):
            combo.clear()
            combo.addItem('Standard deviation (sigma, default)','sigma')
            combo.addItem('FWHM (optional)','FWHM')
            combo.setCurrentIndex(0)
        combo.setToolTip('Default: sigma. Optional Gaussian-equivalent FWHM = sqrt(8*ln(2))*sigma = 2.35482*sigma. Only column 4 changes. Choose the convention expected by the fitting program.')
        self.comboBox_reductions_monitorChannel=QtWidgets.QComboBox(self.tab_reductions)
        self.comboBox_reductions_monitorChannel.addItem('Monitor 1 / legacy','Monitor1')
        self.comboBox_reductions_monitorChannel.addItem('Monitor 2 (NeXus)','Monitor2')
        self.comboBox_reductions_monitorChannel.setToolTip('The selected recorded monitor is used for both scan and direct-beam normalization. Missing or nonpositive measurements cause an error; no monitor substitution is made.')
        label=QtWidgets.QLabel('Monitor channel',self.tab_reductions)
        layout=self.tab_reductions.layout()
        layout.insertWidget(1,label)
        layout.insertWidget(2,self.comboBox_reductions_monitorChannel)
        self.comboBox_reductions_monitorChannel.currentIndexChanged.connect(self._monitor_choice_changed)
        for area,content in self._reduction_scroll_pages:
            content.layout().invalidate();content.layout().activate()
            content.setMinimumSize(content.layout().minimumSize())
        self.comboBox_sampleShape.currentIndexChanged.connect(self._fit_workspace_minimum)
        self._fit_workspace_minimum()

    def _mesh_auto_colours(self):
        self.lineEdit_2D_vmin.clear();self.lineEdit_2D_vmax.clear();self.f_SFM_2Dmap_draw()

    def _map_result(self):
        if not self.comboBox_SFM_scan.currentText():return None
        settings=self._read_reduction_settings(True);results=getattr(self,'_sfm_results',[]);roi=self._signal_detector_roi()
        selected=next((self.tableWidget_scans.item(i,2).text() for i in range(self.tableWidget_scans.rowCount()) if self.tableWidget_scans.item(i,0).text()==self.comboBox_SFM_scan.currentText()),self.SFM_FILE)
        bg=self._background_detector_roi(roi,strict=settings['background'])
        need=not results or os.path.abspath(results[0]['metadata']['source_file'])!=os.path.abspath(selected) or _normal_settings(results[0]['metadata']['settings'])!=_normal_settings(settings) or results[0]['metadata']['roi']!=roi or (settings['background'] and _recipe_background_rect(results[0]['metadata'])!=bg)
        if need:self.f_SFM_reflectivityPreview_load();results=self._sfm_results
        if not self._sfm_valid or not results:
            if not _curvature_active(settings) or getattr(self,'_is_aggregate_window',False):return None
            reason=self.statusbar.currentMessage()
            fallback={k:v for k,v in settings.items() if not k.startswith('curvature_')};fallback['curvature']=0.
            try:results=self._compute_scan_reduction(selected,fallback,True,self.SFM_DB_FILE)
            except Exception:return None
            for result in results:result['map_uncorrected_fallback']=True
            self.statusbar.showMessage('Uncorrected map only; corrected export blocked. '+reason)
        pol=self.comboBox_SFM_2Dmap_polarisation.currentText();return next((r for r in results if r['pol']==pol),results[0])

    def _full_map_data(self,result,settings):
        counts=result['core']['count_image'];n,width=counts.shape;cfg=dict(settings,_detector_columns=width)
        ai,af=_map_coordinates(result['theta'],result['tth'],np.arange(width),cfg,result['core']['reference_x'],self.checkBox_SFM_2Dmap_flip.isChecked(),'Alpha_i vs. Alpha_f')
        qx,qz=_map_coordinates(result['theta'],result['tth'],np.arange(width),cfg,result['core']['reference_x'],self.checkBox_SFM_2Dmap_flip.isChecked(),'Qx vs. Qz');good=np.isfinite(counts);mode=self.comboBox_SFM_2Dmap_axes.currentText()
        return dict(mode=mode,pol=result['pol'],values=counts.copy() if mode in ('Pixel vs. Point','Pixel vs. Theta') else counts[good],ai=ai[good],af=af[good],qx=qx[good],qz=qz[good],theta=result['theta'],raw_frames=result['raw_frame_indices'])

    def _map_roi_windows(self,result):
        signal=result['metadata']['roi'];bg=_recipe_background_rect(result['metadata'])
        if bg is None:bg=self._background_detector_roi(signal,strict=False)
        windows=[('Signal ROI',signal[2:],'#00bfff','-')] if self.checkBox_2D_rois.isChecked() else []
        if bg is not None and self.checkBox_2D_background_roi.isChecked():
            name='Background ROI'+('' if result['metadata']['settings']['background'] else ' (not applied)')
            if bg[:2]!=signal[:2]:name+=f' [detector rows {bg[0]}:{bg[1]}]'
            windows.append((name,bg[2:],'#ef75ae','--'))
        return windows

    def _roi_curves(self,result,settings,mode,bounds,geometry=None):
        if mode=='Pixel vs. Point':return [(np.array([bounds[0],bounds[1],bounds[1],bounds[0],bounds[0]],float),np.array([0,0,result['n'],result['n'],0],float))]
        if mode=='Pixel vs. Theta':
            if geometry is None:a,b,rows=_mesh_row_edges(result['theta'],result['tth'])
            else:a,b,rows=geometry['theta_edges'],geometry['tth_edges'],geometry['rows']
            x=np.broadcast_to(np.array(bounds)[None,:],(len(a),2));y=np.broadcast_to(a[:,None],x.shape)
        else:
            cfg=dict(settings,_detector_columns=result['projection'].shape[1])
            if geometry is None:
                try:a,b,rows=_mesh_row_edges(result['theta'],result['tth'])
                except ValueError:
                    x,y=_map_coordinates(result['theta'],result['tth'],np.array(bounds)-.5,cfg,result['core']['reference_x'],self.checkBox_SFM_2Dmap_flip.isChecked(),mode)
                    return [(x[i],y[i]) for i in range(len(x))]
            else:a,b,rows=geometry['theta_edges'],geometry['tth_edges'],geometry['rows']
            x,y=_map_coordinates(a,b,np.array(bounds)-.5,cfg,result['core']['reference_x'],self.checkBox_SFM_2Dmap_flip.isChecked(),mode)
        curves=[];start=None
        for i,row in enumerate(np.r_[rows,-1]):
            if row>=0 and start is None:start=i
            if row<0 and start is not None:
                indices=np.arange(start,i+1);curves.append((np.r_[x[indices,0],x[indices[::-1],1],x[start,0]],np.r_[y[indices,0],y[indices[::-1],1],y[start,0]]));start=None
        return curves

    def _draw_legacy_rois(self,result,settings):
        if not (self.checkBox_2D_rois.isChecked() or self.checkBox_2D_background_roi.isChecked()):return
        mode=self.comboBox_SFM_2Dmap_axes.currentText();target=self.graphicsView_SFM_2Dmap_Qxz_theta.getViewBox() if mode in ('Qx vs. Qz','Pixel vs. Theta') else self.graphicsView_SFM_2Dmap.getView()
        for name,bounds,color,style in self._map_roi_windows(result):
            for x,y in self._roi_curves(result,settings,mode,bounds,getattr(self,'_legacy_theta_geometry',None) if mode=='Pixel vs. Theta' else None):
                if mode=='Pixel vs. Point':x=x*max(1,self.horizontalSlider_SFM_2Dmap_rescaleImage_x.value());y=y*max(1,self.horizontalSlider_SFM_2Dmap_rescaleImage_y.value())
                item=pg.PlotCurveItem(x,y,pen=pg.mkPen(color,width=1.5,style=QtCore.Qt.DashLine if style=='--' else QtCore.Qt.SolidLine),connect='finite')
                target.addItem(item,ignoreBounds=True);self._map_roi_items.append((name,item));self._map_roi_targets.append((target,item))

    def _draw_map_v130(self, *args):
        self.graphicsView_SFM_2Dmap.clear()
        self.graphicsView_SFM_2Dmap_Qxz_theta.clear()
        if not getattr(self, '_sfm_results', None):
            return
        mode = self.comboBox_SFM_2Dmap_axes.currentText()
        pol = self.comboBox_SFM_2Dmap_polarisation.currentText() or self._sfm_results[0]['pol']
        result = next((r for r in self._sfm_results if r['pol'] == pol), self._sfm_results[0])
        counts = result['core']['count_image']
        self.SFM_intDetectorImage = counts
        image = np.log10(np.maximum(counts, .1)) if self.comboBox_SFM_2Dmap_view_scale.currentText() == 'Log' else counts.copy()
        self.SFM_intDetectorImage_log = np.log10(np.maximum(counts, .1))
        self._sfm_map_last = None
        self._2d_display_stack.setCurrentWidget(self.graphicsView_SFM_2Dmap_Qxz_theta if mode == 'Qx vs. Qz' else self.graphicsView_SFM_2Dmap)
        for widget in [self.label_SFM_2Dmap_rescaleImage_x, self.label_SFM_2Dmap_rescaleImage_y,
                       self.horizontalSlider_SFM_2Dmap_rescaleImage_x, self.horizontalSlider_SFM_2Dmap_rescaleImage_y]:
            widget.setVisible(mode == 'Pixel vs. Point')
        if mode == 'Pixel vs. Point':
            finite = image[np.isfinite(image)]
            low = -1. if self.comboBox_SFM_2Dmap_view_scale.currentText() == 'Log' else 0.
            high = max(low+1e-6, float(np.max(finite))) if finite.size else low+1.
            self.graphicsView_SFM_2Dmap.setImage(image, axes={'x':1, 'y':0}, levels=(low,high),
                scale=(max(1,self.horizontalSlider_SFM_2Dmap_rescaleImage_x.value()), max(1,self.horizontalSlider_SFM_2Dmap_rescaleImage_y.value())))
            sl, sr = result['metadata']['roi'][2:]
            sx = max(1,self.horizontalSlider_SFM_2Dmap_rescaleImage_x.value())
            sy = max(1,self.horizontalSlider_SFM_2Dmap_rescaleImage_y.value())
            self.roi_draw_2Dmap = pg.PlotCurveItem([sl*sx,sr*sx,sr*sx,sl*sx,sl*sx],[0,0,result['n']*sy,result['n']*sy,0],pen=pg.mkPen('w'))
            self.graphicsView_SFM_2Dmap.addItem(self.roi_draw_2Dmap)
            self._sfm_map_last = dict(mode=mode, values=counts.copy(), pol=pol)
            self.graphicsView_SFM_2Dmap.getView().setLabel('bottom','Detector column (scaled display)')
            self.graphicsView_SFM_2Dmap.getView().setLabel('left','Original scan index (scaled display)')
            return
        try:
            settings = self._read_reduction_settings(True)
            step = max(1, int(self.comboBox_SFM_2Dmap_lowerNumberOfPointsBy.currentText()))
            xs = np.arange(0, counts.shape[1], step)
            detector_width = _positive_number(self.lineEdit_instrument_detectorWidth.text(), 'Detector active width')
            centre = result['core']['reference_x']
            delta = np.rad2deg(np.arctan((xs-centre)*(detector_width/counts.shape[1])/settings['detector_distance']))
            if self.checkBox_SFM_2Dmap_flip.isChecked():
                delta = -delta
            detector_offset_text = self.lineEdit_instrument_detectorOffset.text().strip()
            detector_offset = float(detector_offset_text) if detector_offset_text else 2*settings['offset']
            if not np.isfinite(detector_offset):
                raise ValueError('Detector angle offset must be finite.')
            ai = np.broadcast_to(result['theta'][:,None], (result['n'], len(xs)))
            af = (result['tth']-detector_offset-result['theta'])[:,None]+delta[None,:]
            vals = counts[:,xs]
            finite = np.isfinite(vals)
            k = 2*np.pi/settings['wavelength']
            qx = k*(np.cos(np.deg2rad(af))-np.cos(np.deg2rad(ai)))
            qz = k*(np.sin(np.deg2rad(af))+np.sin(np.deg2rad(ai)))
            self._sfm_map_last = dict(mode=mode, pol=pol, ai=ai[finite], af=af[finite],
                                     qx=qx[finite], qz=qz[finite], values=vals[finite])
            self.SFM_intDetectorImage_aif = [ai[finite].tolist(), af[finite].tolist()]
            if mode == 'Qx vs. Qz':
                threshold = float(self.comboBox_SFM_2Dmap_QxzThreshold.currentText())
                bright = vals[finite] >= threshold
                brushes = [pg.mkBrush(0,180,0) if b else pg.mkBrush(0,80,255) for b in bright]
                self.graphicsView_SFM_2Dmap_Qxz_theta.addItem(pg.ScatterPlotItem(x=qx[finite], y=qz[finite], size=2, brush=brushes, pen=None))
                pi = self.graphicsView_SFM_2Dmap_Qxz_theta.getPlotItem()
                pi.setLabel('bottom','Qx (Angstrom^-1)'); pi.setLabel('left','Qz (Angstrom^-1)')
                return
            if np.count_nonzero(finite) < 3 or np.ptp(ai) == 0 or np.ptp(af) == 0:
                raise ValueError('Not enough distinct supported coordinates for the angle map.')
            xi = np.linspace(float(ai.min()), float(ai.max()), max(2,result['n']))
            yi = np.linspace(float(af.min()), float(af.max()), min(800,max(2,len(xs))))
            gx,gy = np.meshgrid(xi,yi,indexing='ij')
            surface = griddata((ai[finite],af[finite]), vals[finite], (gx,gy), method='linear', fill_value=np.nan)
            support = griddata((ai.ravel(),af.ravel()), finite.ravel().astype(float), (gx,gy), method='nearest')
            surface[support < .5] = np.nan
            self.res_aif = surface
            self.res_aif_log = np.log10(np.maximum(surface,.1))
            shown = self.res_aif_log if self.comboBox_SFM_2Dmap_view_scale.currentText() == 'Log' else surface
            fv = shown[np.isfinite(shown)]; lo = -1. if self.comboBox_SFM_2Dmap_view_scale.currentText() == 'Log' else 0.
            hi = max(lo+1e-6,float(fv.max())) if fv.size else lo+1.
            self.graphicsView_SFM_2Dmap.setImage(shown,axes={'x':0,'y':1},levels=(lo,hi))
            self.graphicsView_SFM_2Dmap.getImageItem().setRect(QtCore.QRectF(xi[0],yi[0],xi[-1]-xi[0],yi[-1]-yi[0]))
            self.graphicsView_SFM_2Dmap.getView().setLabel('bottom','Incident angle (degrees)')
            self.graphicsView_SFM_2Dmap.getView().setLabel('left','Exit angle (degrees)')
        except Exception as ex:
            self.statusbar.showMessage('Error: 2D map: '+str(ex))

    def _draw_mesh_map(self,result,settings):
        mode=self.comboBox_SFM_2Dmap_axes.currentText()
        step=max(1,int(self.comboBox_SFM_2Dmap_lowerNumberOfPointsBy.currentText()))
        cap=float(self.lineEdit_2D_gap.text()) if self.lineEdit_2D_gap.text().strip() else None
        geometry=_mesh_geometry(result,settings,mode,step,self.checkBox_SFM_2Dmap_flip.isChecked(),cap)
        values=geometry['values'];log=self.comboBox_SFM_2Dmap_view_scale.currentText()=='Log'
        visible=geometry['support']&(values>0 if log else True)
        finite=values[visible]
        if not finite.size:raise ValueError('No supported positive cells for log colours. Use linear colours to inspect zero counts.' if log else 'No supported mesh cells remain for these coordinates.')
        def limit(edit,default):
            value=float(edit.text()) if edit.text().strip() else float(default)
            if not np.isfinite(value) or (log and value<=0):raise ValueError('Colour limits must be finite and positive for log colours.')
            return value
        lo=limit(self.lineEdit_2D_vmin,finite.min());hi=limit(self.lineEdit_2D_vmax,finite.max())
        if hi==lo and not self.lineEdit_2D_vmax.text().strip():hi=lo*(1+1e-6) if log else lo+max(1,abs(lo)*1e-6)
        if hi<=lo:raise ValueError('The upper colour limit must exceed the lower colour limit.')
        signature=(result['metadata']['source_sha256'],result['pol'],mode,step,cap,self.checkBox_SFM_2Dmap_flip.isChecked(),settings['wavelength'],settings['offset'],settings['detector_distance'],settings['detector_active_width_mm'],settings['detector_2theta_offset_deg'])
        old=self._mesh_state;limits=(old['axes'].get_xlim(),old['axes'].get_ylim()) if old and old['signature']==signature else None
        fig=self._mesh_canvas.figure;fig.clear();ax=fig.add_subplot(111)
        norm=_LogNorm(lo,hi) if log else _Normalize(lo,hi)
        artist=ax.pcolormesh(geometry['x'],geometry['y'],np.ma.array(values,mask=~visible),shading='flat',cmap=self.comboBox_2D_colormap.currentText(),norm=norm,rasterized=True)
        cbar=fig.colorbar(artist,ax=ax,label='Mean counts per detector column' if step>1 else 'Counts')
        self._mesh_color_drag=None
        color_handles=(cbar.ax.axhline(lo,color='white',linewidth=3,clip_on=False,zorder=10),cbar.ax.axhline(hi,color='white',linewidth=3,clip_on=False,zorder=10))
        for handle in color_handles:handle.set_path_effects([_path_effects.Stroke(linewidth=5,foreground='black'),_path_effects.Normal()])
        cbar.ax.set_navigate(False)
        if mode=='Pixel vs. Point':ax.set_xlabel('Detector column');ax.set_ylabel('Scan row')
        elif mode=='Pixel vs. Theta':ax.set_xlabel('Detector column');ax.set_ylabel('Sample theta (degrees, after offset)')
        elif mode=='Alpha_i vs. Alpha_f':ax.set_xlabel('Incident angle (degrees)');ax.set_ylabel('Exit angle (degrees)')
        else:ax.set_xlabel('Qx (Angstrom$^{-1}$)');ax.set_ylabel('Qz (Angstrom$^{-1}$)')
        if self.checkBox_2D_rois.isChecked() or self.checkBox_2D_background_roi.isChecked():
            handles=[]
            for name,bounds,color,style in self._map_roi_windows(result):
                for x,y in self._roi_curves(result,settings,mode,bounds,geometry):
                    lines=ax.plot(x,y,color=color,linestyle=style,linewidth=1.2)
                    for line in lines:line.set_path_effects([_path_effects.Stroke(linewidth=2.3,foreground='black'),_path_effects.Normal()])
                handles.append(_Line2D([],[],color=color,linestyle=style,label=name))
            ax.legend(handles=handles,loc='best',fontsize=8)
        full_limits=(ax.get_xlim(),ax.get_ylim())
        if limits:ax.set_xlim(limits[0]);ax.set_ylim(limits[1])
        if result.get('map_uncorrected_fallback'):ax.set_title('UNCORRECTED — requested correction unavailable')
        fig.tight_layout();self._2d_display_stack.setCurrentWidget(self._mesh_frame)
        # Use actual quad containment, not nearest-value guesses across gaps.
        indices=np.flatnonzero(geometry['support'].reshape(-1));xx=geometry['quad_x'].reshape(-1,4);yy=geometry['quad_y'].reshape(-1,4)
        scale=np.array([max(float(np.ptp(geometry['x'])),1e-30),max(float(np.ptp(geometry['y'])),1e-30)])
        centers=np.c_[xx[indices].mean(axis=1),yy[indices].mean(axis=1)]/scale
        self._mesh_state=dict(geometry=geometry,result=result,signature=signature,axes=ax,artist=artist,colorbar=cbar,color_handles=color_handles,indices=indices,scale=scale,tree=_cKDTree(centers),log=log,
                              full_limits=full_limits,bounds=(xx[indices].min(axis=1),xx[indices].max(axis=1),yy[indices].min(axis=1),yy[indices].max(axis=1)))
        self._mesh_toolbar.update();self._mesh_toolbar.push_current()
        if 'pan' in str(self._mesh_toolbar.mode).lower():ax.set_navigate_mode('PAN')
        ax.callbacks.connect('xlim_changed',self._mesh_sync_scrollbars);ax.callbacks.connect('ylim_changed',self._mesh_sync_scrollbars)
        self._mesh_sync_scrollbars()
        self._mesh_readout.setText('Counts are summed over the signal detector rows. Background outlines show its column range. Display bins are not instrumental resolution.')
        self._mesh_canvas.draw_idle()
        for widget in (self.horizontalSlider_SFM_2Dmap_rescaleImage_x,self.horizontalSlider_SFM_2Dmap_rescaleImage_y,self.label_SFM_2Dmap_rescaleImage_x,self.label_SFM_2Dmap_rescaleImage_y):widget.setVisible(False)

    def _mesh_value_at(self,x,y):
        state=self._mesh_state
        if not state or not len(state['indices']):return None
        _,nearest=state['tree'].query(np.array([x,y])/state['scale'],k=min(16,len(state['indices'])))
        g=state['geometry'];nc=g['values'].shape[1]
        checked=set()
        def locate(candidates):
            for k in candidates:
                k=int(k)
                if k in checked:continue
                checked.add(k)
                flat=int(state['indices'][k]);i,j=divmod(flat,nc)
                polygon=np.c_[g['quad_x'][i,j],g['quad_y'][i,j]]
                if _MplPath(polygon).contains_point((x,y),radius=1e-14):
                    row=int(g['rows'][i]);return dict(row=row,raw_frame=int(state['result']['raw_frame_indices'][row]),left=int(g['column_bounds'][j]),right=int(g['column_bounds'][j+1]),value=float(g['values'][i,j]),pol=state['result']['pol'])
            return None
        value=locate(np.atleast_1d(nearest))
        if value is not None:return value
        # Unequal angular spacings can put a large containing cell farther
        # from the cursor than many small cells. Check bounding boxes too.
        xmin,xmax,ymin,ymax=state['bounds']
        candidates=np.flatnonzero((xmin<=x)&(x<=xmax)&(ymin<=y)&(y<=ymax))
        value=locate(candidates)
        if value is not None:return value
        return None

    def _mesh_cursor_event(self,event):
        if not self._mesh_state or event.inaxes is not self._mesh_state['axes'] or event.xdata is None:return
        value=self._mesh_value_at(event.xdata,event.ydata)
        if value is None:self._mesh_readout.setText('No displayed measurement at this position.');return
        hidden='; zero hidden on log colours' if self._mesh_state['log'] and value['value']<=0 else ''
        self._mesh_readout.setText(f"{value['pol']}: scan row {value['row']}, raw frame {value['raw_frame']}, columns [{value['left']},{value['right']}), counts {value['value']:.8g}{hidden}")

    def _compute_v130(self,path,settings,single=True,db_name=''):
        results=self._compute_scan_v120(path,settings,single,db_name)
        with _open_scan(path,'r') as f:
            resolver=H5Resolver(f[list(f.keys())[0]])
            nomad=bool(getattr(resolver,'is_nomad_nxs',lambda:False)())
            for r in results:
                pol=r['pol'];n=r['n']
                r['raw_frame_indices']=_nomad_frame_indices(resolver,pol) if nomad else np.arange(n)
                r['metadata']['exported_raw_frame_indices']=r['raw_frame_indices'][r['mask']].tolist()
                r['metadata']['row_index_definition']='original_indices are zero-based channel rows after removal of unrecorded placeholders; raw_frame_indices map to the original detector dataset'
                if nomad:
                    stored_roi=all(isinstance(_nomad_dataset(resolver,'SUPERADAM/Detector1/'+k),h5py.Dataset) for k in ('roi_x0','roi_x1','roi_y0','roi_y1'))
                    r['metadata']['roi_origin']='SFM selected window' if single else 'recorded detector ROI' if stored_roi else 'synthesized default window; review in SFM'
                    r['metadata']['slit_sources']={f'S{i}':dict(kind='user_override',unit='mm') if settings[f's{i}_override'] is not None else _nomad_slit_source(resolver,i,pol)[1] for i in (1,2)}
                    r['metadata']['monitor_channel']=settings.get('monitor_channel','Monitor1')
                    r['metadata']['variable_slits']=bool(np.ptp(r['s1'])>1e-8 or np.ptp(r['s2'])>1e-8)
                    r['metadata']['variable_slit_flux_policy']='Per-frame widths enter footprint, resolution and direct-beam matching. No ad hoc division by slit width or slit-area product is applied. Use an appropriate recorded monitor or matching independent direct beams.'
                for which in (1,2):
                    values=_nomad_monitor_source(resolver,pol,f'Monitor{which}')[0] if nomad else None
                    r[f'monitor{which}']=np.asarray(values,float) if values is not None else np.full(n,np.nan)
        return results

    def _analyse_db_v130(self, *args):
        self.DB_INFO, self._db_details, self._db_error = {}, {}, ''
        try:
            settings = self._read_reduction_settings(False)
            mode = settings['normalization']
            aggregates, names_seen = {}, {}
            for row in range(self.tableWidget_DB.rowCount()):
                path = self.tableWidget_DB.item(row, 1).text()
                name = self._file_base_no_ext(self.tableWidget_DB.item(row, 0).text())
                if name in names_seen and names_seen[name] != os.path.abspath(path):
                    raise ValueError('Direct beam files have ambiguous scan IDs; use unique file stems.')
                names_seen[name] = os.path.abspath(path)
                if not self._configure_nomad_file(path):
                    raise ValueError('Direct beam unpacking was cancelled.')
                with _open_scan(path, 'r') as f:
                    resolver = H5Resolver(f[list(f.keys())[0]])
                    pols = resolver.pol_list()
                    for pol in pols:
                        stack = resolver.detector_stack(pol if len(pols)>1 else None)
                        if stack is None or not stack.shape[0]:
                            raise ValueError('Direct beam detector data are missing.')
                        n, h, w = stack.shape
                        roi = _validate_roi(resolver.roi((h,w)), (h,w), 'Direct beam ROI')
                        theta, tth, s1, s2, exposure = self._channel_series(resolver, pol, n, settings)
                        counts = np.array([np.asarray(stack[j, roi[0]:roi[1], roi[2]:roi[3]], float).sum() for j in range(n)])
                        if np.any(~np.isfinite(counts)) or np.any(counts < 0):
                            raise ValueError('Direct beam counts are invalid.')
                        for j in range(n):
                            base_key = self._slit_db_key(name, s1[j], s2[j])
                            key = base_key+('|pol='+pol if len(pols)>1 else '')
                            if key not in aggregates:
                                aggregates[key] = dict(counts=0., exposure=0., path=os.path.abspath(path), points=0, roi=list(roi), pol=pol, channel_specific=len(pols)>1, name=name)
                            a = aggregates[key]
                            a['counts'] += float(counts[j]); a['exposure'] += float(exposure[j]); a['points'] += 1
            for key, a in aggregates.items():
                rate = a['counts']/a['exposure']
                variance = a['counts']/a['exposure']**2
                if mode == 'monitor':
                    variance += rate**2/a['exposure']
                a.update(rate=rate, variance=variance, normalization=mode)
                self._db_details[key] = a
                self.DB_INFO[key] = f'{rate};{np.sqrt(variance)}'
            if self.tableWidget_DB.rowCount():
                self.f_DB_assign()
        except Exception as ex:
            self.DB_INFO, self._db_details = {}, {}
            self._db_error = str(ex)
            self.statusbar.showMessage('Error: '+str(ex))

    def _import_db_v130(self):
        sender=self.sender().objectName() if self.sender() is not None else ''
        with QtCore.QSignalBlocker(self.comboBox_SFM_DB):
            if sender=='pushButton_importDB':
                files,_=QtWidgets.QFileDialog.getOpenFileNames(self,'Import direct beams',self.dir_current,'Data files (*.h5 *.nxs)')
                paths={self.tableWidget_DB.item(i,1).text() for i in range(self.tableWidget_DB.rowCount())}
                for path in files:
                    if self._configure_nomad_file(path,force=True):
                        paths.add(path);self.dir_current=os.path.dirname(os.path.abspath(path))
                self.tableWidget_DB.setRowCount(0)
                for path in sorted(paths):
                    i=self.tableWidget_DB.rowCount();self.tableWidget_DB.insertRow(i)
                    self.tableWidget_DB.setItem(i,0,QtWidgets.QTableWidgetItem(os.path.basename(path)))
                    self.tableWidget_DB.setItem(i,1,QtWidgets.QTableWidgetItem(path))
            elif sender=='pushButton_deleteDB':
                for row in sorted({i.row() for i in self.tableWidget_DB.selectedItems()},reverse=True):self.tableWidget_DB.removeRow(row)
            self.comboBox_SFM_DB.clear()
            for i in range(self.tableWidget_DB.rowCount()):self.comboBox_SFM_DB.addItem(self._file_base_no_ext(self.tableWidget_DB.item(i,0).text()))
        self.f_DB_analaze()
        self.f_SFM_reflectivityPreview_load()

    def _clear_v130(self):
        self.tableWidget_scans.setRowCount(0)
        self.tableWidget_DB.setRowCount(0)
        blockers = [QtCore.QSignalBlocker(w) for w in [self.comboBox_SFM_scan,self.comboBox_SFM_DB]]
        self.comboBox_SFM_scan.clear();self.comboBox_SFM_DB.clear()
        self.SFM_FILE='';self.SFMFileAlreadyAnalized='';self.SFMFile2dCalculatedParams=[]
        self._sfm_results=[];self._sfm_valid=False;self._projection_cache.clear();self._hash_cache.clear()
        self._db_details={};self.DB_INFO={};self.res_aif=[]
        self.SFM_psdUU=self.SFM_psdUD=self.SFM_psdDU=self.SFM_psdDD=[]
        self.graphicsView_SFM_reflectivityPreview.clear();self.graphicsView_SFM_2Dmap.clear();self.graphicsView_SFM_2Dmap_Qxz_theta.clear()
        self.listWidget_recheckFilesInSFM.clear();self.statusbar.clearMessage()

    def _reduce_all_v130(self):
        try:
            settings = self._read_reduction_settings(False)
            if settings['direct_beam']:
                self.f_DB_analaze()
                if self._db_error:
                    raise ValueError(self._db_error)
            directory = self.lineEdit_saveAt.text().strip() or self.dir_current or os.getcwd()
            self.listWidget_recheckFilesInSFM.clear()
            written, failed = [], []
            for row in range(self.tableWidget_scans.rowCount()):
                path = self.tableWidget_scans.item(row, 2).text()
                db_name = self.tableWidget_scans.item(row, 1).text() if settings['direct_beam'] else ''
                try:
                    results = self._compute_scan_reduction(path, settings, False, db_name)
                    outputs = []
                    if any(not np.any(r['mask']) for r in results):
                        raise ValueError('At least one channel has no usable rows.')
                    for r in results:
                        tag = 'psd_'+r['pol'] if len(results)>1 else 'psd'
                        outputs.append(self._export_result(os.path.join(directory, _leaf(self._file_base_no_ext(path)+'_'+tag+('_DB'+db_name if settings['direct_beam'] else '')+'_EH200.dat')), r))
                    self._write_quantitative_summary(os.path.join(directory, self._file_base_no_ext(path)+'_EH200_summary.txt'), results, outputs)
                    written.extend(outputs)
                except Exception as ex:
                    failed.append((path, str(ex)))
                    self.listWidget_recheckFilesInSFM.addItem(os.path.basename(path)+': '+str(ex))
            self.statusbar.showMessage(f'Exported {len(written)} channel file(s). Failed inputs: {len(failed)}. See recheck list.' if not failed else f'Error: {len(failed)} input(s) failed; {len(written)} channel file(s) exported. See recheck list.')
        except Exception as ex:
            self.statusbar.showMessage('Error: '+str(ex))

    def _recipe_widget_map(self):
        line_names=dict(wavelength='lineEdit_instrument_wavelength',relative_wavelength_fwhm='lineEdit_instrument_wavelengthResolution',l1='lineEdit_instrument_distanceS1ToSample',l2='lineEdit_instrument_distanceS2ToSample',detector_distance='lineEdit_instrument_distanceSampleToDetector',offset='lineEdit_instrument_offsetFull',curvature='lineEdit_instrument_sampleCurvature',sample_length='lineEdit_sampleLen',background_skip='lineEdit_reductions_subtractBkg_Skip',scale='lineEdit_reductions_scaleFactor',db_attenuator='lineEdit_reductions_attenuatorDB',detector_active_width_mm='lineEdit_instrument_detectorWidth',detector_2theta_offset_deg='lineEdit_instrument_detectorOffset',s1_override='lineEdit_instrument_s1Override',s2_override='lineEdit_instrument_s2Override',left='lineEdit_SFM_reflectivityPreview_skipPoints_left',right='lineEdit_SFM_reflectivityPreview_skipPoints_right')
        check_names=dict(footprint='checkBox_reductions_overilluminationCorr',background='checkBox_reductions_subtractBkg',direct_beam='checkBox_reductions_normalizeByDB',resolution_column='checkBox_export_addResolutionColumn',rounded_sared='checkBox_export_resolutionLikeSared',skip_first='checkBox_export_skipFirst',keep_negative='checkBox_export_keepNegative',include_partial='checkBox_export_includePartial',remove_zero='checkBox_export_removeZeros')
        return line_names,check_names

    def _apply_recipe_widgets(self,channel):
        self._apply_recipe_widgets_v140(channel)
        bg=_recipe_background_rect(channel)
        if bg is not None:
            follow=bg[:2]==channel['roi'][:2]
            with QtCore.QSignalBlocker(self.checkBox_background_follow_signal_y):self.checkBox_background_follow_signal_y.setChecked(follow)
            self._set_background_rectangle(bg);self._background_manual=True;self._background_height_changed(redraw=False)

    def _snapshot_recipe_ui(self):
        snapshot=self._snapshot_ui_v140();snapshot['curvature_roundtrip']=getattr(self,'_curvature_roundtrip',None);snapshot['v141_roi_state']=(self._background_manual,_copy.deepcopy(self._background_by_file),_copy.deepcopy(self._locked_background),self._roi_file_key,_copy.deepcopy(self._last_valid_roi_state))
        return snapshot

    def _restore_recipe_ui(self,snapshot):
        self._curvature_roundtrip=snapshot.get('curvature_roundtrip')
        self._restore_ui_v140(snapshot)
        self._update_curvature_labels()
        if 'v141_roi_state' in snapshot:self._background_manual,self._background_by_file,self._locked_background,self._roi_file_key,self._last_valid_roi_state=snapshot['v141_roi_state']
        self._background_height_changed(redraw=False)

    def load_reduction_summary(self,data_file,summary_file):
        if _read_aggregate_recipe(summary_file) is not None:
            window=self if getattr(self,'_is_aggregate_window',False) else self.open_aggregation_window()
            return window.load_aggregate_summary(summary_file,paths=data_file if isinstance(data_file,(list,tuple)) else [data_file])
        return self._load_summary_v142(data_file,summary_file)

    def f_load_reduction_summary(self):
        summary,_=QtWidgets.QFileDialog.getOpenFileName(self,'Load reduction summary',self.dir_current,'Reduction summaries (*.txt *.json)')
        if not summary:return
        try:
            aggregate=_read_aggregate_recipe(summary)
            if aggregate is not None:
                window=self if getattr(self,'_is_aggregate_window',False) else self.open_aggregation_window()
                window.load_aggregate_summary(summary);return
            recipe=_read_reduction_recipe(summary);candidate=self.SFM_FILE if self.SFM_FILE and os.path.isfile(self.SFM_FILE) else ''
            if getattr(self,'_is_aggregate_window',False):raise ValueError('Load a single-file summary in the main window. This window accepts complete aggregation summaries.')
            if not candidate or _file_sha256(candidate)!=recipe['source']['sha256']:
                candidate,_=QtWidgets.QFileDialog.getOpenFileName(self,'Select the original raw data file',os.path.dirname(summary),'Data files (*.h5 *.nxs)')
            if candidate:self.load_reduction_summary(candidate,summary)
        except Exception as ex:self.statusbar.showMessage('Error: summary import: '+str(ex))

    def _forget_loaded_summary(self):
        self._loaded_recipe=None;self._saved_reference_pool=None;self.pushButton_forgetSummary.setVisible(False)
        if self._shape_requires_transverse_field(self.comboBox_sampleShape.currentText()) and not self.lineEdit_sampleDy.text().strip():
            self.lineEdit_sampleDy.setText(self._initial_dy())
        self._reset_illumination()
        self.f_DB_analaze();self.f_SFM_reflectivityPreview_load()


    def _setup_v140(self):
        self._setup_v130()
        self._map_busy=False;self._mesh_state=None;self._loaded_recipe=None;self._saved_reference_pool=None
        self.comboBox_2D_renderer=QtWidgets.QComboBox(self.tab_2Dmap)
        self.comboBox_2D_renderer.addItems(['Existing view','Mesh (pcolormesh)'])
        self.comboBox_2D_colormap=QtWidgets.QComboBox(self.tab_2Dmap)
        self.comboBox_2D_colormap.addItems(['viridis','cividis','magma','inferno','plasma','gray']);self.comboBox_2D_colormap.setCurrentText('inferno')
        self.lineEdit_2D_vmin=QtWidgets.QLineEdit(self.tab_2Dmap);self.lineEdit_2D_vmin.setPlaceholderText('auto')
        self.lineEdit_2D_vmax=QtWidgets.QLineEdit(self.tab_2Dmap);self.lineEdit_2D_vmax.setPlaceholderText('auto')
        self.lineEdit_2D_gap=QtWidgets.QLineEdit(self.tab_2Dmap);self.lineEdit_2D_gap.setPlaceholderText('midpoint bins')
        self.lineEdit_2D_gap.setToolTip('Optional maximum angular display-bin width in degrees. Wider separations leave blank gaps. This is a display convention, not instrumental resolution.')
        for edit in (self.lineEdit_2D_vmin,self.lineEdit_2D_vmax,self.lineEdit_2D_gap):edit.setMaximumWidth(110)
        self.checkBox_2D_rois=QtWidgets.QCheckBox('Show ROIs',self.tab_2Dmap);self.checkBox_2D_rois.setChecked(True)
        self.checkBox_2D_rois.setText('Signal ROI');self.checkBox_2D_rois.setToolTip('Show the signal outline.')
        self.checkBox_2D_background_roi=QtWidgets.QCheckBox('Background ROI',self.tab_2Dmap)
        self.checkBox_2D_background_roi.setToolTip('Show background outline only; does not control background subtraction.')
        self.pushButton_2D_auto=QtWidgets.QPushButton('Auto colours',self.tab_2Dmap)
        row=self._wrap_controls_row(self.tab_2Dmap,[QtWidgets.QLabel('Display'),self.comboBox_2D_renderer,QtWidgets.QLabel('Colour map'),self.comboBox_2D_colormap,'stretch',self.checkBox_2D_rois,self.checkBox_2D_background_roi])
        row2=self._wrap_controls_row(self.tab_2Dmap,[QtWidgets.QLabel('Colour limits'),self.lineEdit_2D_vmin,self.lineEdit_2D_vmax,self.pushButton_2D_auto,QtWidgets.QLabel('Max. angle bin (deg)'),self.lineEdit_2D_gap,'stretch'])
        self.tab_2Dmap.layout().insertWidget(2,row);self.tab_2Dmap.layout().insertWidget(3,row2)
        self._mesh_frame=QtWidgets.QWidget(self._2d_display_container)
        layout=QtWidgets.QVBoxLayout(self._mesh_frame);layout.setContentsMargins(0,0,0,0)
        self._mesh_canvas=FigureCanvas(_plt.Figure(figsize=(6,4),dpi=100));self._mesh_canvas.setMinimumHeight(160)
        self._mesh_toolbar=NavigationToolbar(self._mesh_canvas,self._mesh_frame)
        self._mesh_readout=QtWidgets.QLabel('Move the cursor over a displayed cell.',self._mesh_frame);self._mesh_readout.setWordWrap(True)
        layout.addWidget(self._mesh_toolbar);layout.addWidget(self._mesh_canvas,1);layout.addWidget(self._mesh_readout)
        self._2d_display_stack.addWidget(self._mesh_frame)
        self._mesh_canvas.mpl_connect('motion_notify_event',self._mesh_cursor_event)
        for combo in (self.comboBox_2D_renderer,self.comboBox_2D_colormap):combo.currentIndexChanged.connect(self.f_SFM_2Dmap_draw)
        for edit in (self.lineEdit_2D_vmin,self.lineEdit_2D_vmax,self.lineEdit_2D_gap):edit.editingFinished.connect(self.f_SFM_2Dmap_draw)
        self.checkBox_2D_rois.toggled.connect(self.f_SFM_2Dmap_draw);self.checkBox_2D_background_roi.toggled.connect(self.f_SFM_2Dmap_draw)
        self.pushButton_2D_auto.clicked.connect(self._mesh_auto_colours)
        self.pushButton_importSummary=QtWidgets.QPushButton('Load reduction summary',self.tab_exportOptions)
        self.pushButton_forgetSummary=QtWidgets.QPushButton('Forget loaded summary',self.tab_exportOptions);self.pushButton_forgetSummary.setVisible(False)
        self.pushButton_importSummary.clicked.connect(self.f_load_reduction_summary)
        self.pushButton_forgetSummary.clicked.connect(self._forget_loaded_summary)
        for button in (self.pushButton_importSummary,self.pushButton_forgetSummary):self.tab_exportOptions.layout().insertWidget(self.tab_exportOptions.layout().count()-1,button)
        for area,content in self._reduction_scroll_pages:
            content.layout().invalidate();content.layout().activate();content.setMinimumSize(content.layout().minimumSize())
        self._fit_workspace_minimum()

    def _signal_detector_roi(self):
        return [int(w.text()) for w in (self.lineEdit_SFM_detectorImage_roiY_top,self.lineEdit_SFM_detectorImage_roiY_bottom,self.lineEdit_SFM_detectorImage_roiX_left,self.lineEdit_SFM_detectorImage_roiX_right)]

    def _detector_shape(self):
        return getattr(self,'_current_detector_shape',(1024,1024))

    def _background_detector_roi(self,signal=None,shape=None,single=True,strict=False):
        signal=self._signal_detector_roi() if signal is None else list(signal);shape=self._detector_shape() if shape is None else shape
        if not single:
            out=_suggest_background_rectangle(signal,shape)
            if out is None:raise ValueError('No default background ROI with a 30-pixel gap fits this detector. Define this file in SFM.')
            return out
        try:
            if self.checkBox_background_follow_signal_y.isChecked():y0,y1=signal[:2]
            else:y0,y1=int(self.lineEdit_SFM_detectorImage_roi_bkgY_top.text()),int(self.lineEdit_SFM_detectorImage_roi_bkgY_bottom.text())
            out=[y0,y1,int(self.lineEdit_SFM_detectorImage_roi_bkgX_left.text()),int(self.lineEdit_SFM_detectorImage_roi_bkgX_right.text())]
            _validate_roi(out,shape,'Background ROI')
            return out
        except (ValueError,TypeError):
            if strict:raise ValueError('Set valid background top, bottom, left and right bounds inside the detector.')
            return None

    def _set_background_rectangle(self,rectangle):
        edits=(self.lineEdit_SFM_detectorImage_roi_bkgY_top,self.lineEdit_SFM_detectorImage_roi_bkgY_bottom,self.lineEdit_SFM_detectorImage_roi_bkgX_left,self.lineEdit_SFM_detectorImage_roi_bkgX_right)
        for w,value in zip(edits,rectangle if rectangle is not None else ('','','','')):
            with QtCore.QSignalBlocker(w):w.setText(str(value))

    def _background_height_changed(self,*args,redraw=True):
        if not getattr(self,'_ui_v141_ready',False):return
        follow=self.checkBox_background_follow_signal_y.isChecked()
        for w in (self.lineEdit_SFM_detectorImage_roi_bkgY_top,self.lineEdit_SFM_detectorImage_roi_bkgY_bottom):w.setEnabled(not follow)
        if follow:
            for w,value in zip((self.lineEdit_SFM_detectorImage_roi_bkgY_top,self.lineEdit_SFM_detectorImage_roi_bkgY_bottom),(self.lineEdit_SFM_detectorImage_roiY_top.text(),self.lineEdit_SFM_detectorImage_roiY_bottom.text())):w.setText(value)
        if redraw and not self._summary_restore_depth and not self._detector_loading:self.f_SFM_roi_update()

    def _suggest_background_ui(self,*args,redraw=True):
        try:rectangle=_suggest_background_rectangle(self._signal_detector_roi(),self._detector_shape())
        except ValueError:rectangle=None
        self._background_manual=False
        with QtCore.QSignalBlocker(self.checkBox_background_follow_signal_y):self.checkBox_background_follow_signal_y.setChecked(True)
        self._set_background_rectangle(rectangle);self._background_height_changed(redraw=False)
        self.label_background_status.setText('Suggested background: same size as signal, 30-pixel gap. All horizontal bounds remain editable.' if rectangle else 'No 30-pixel-gap suggestion fits. Define a smaller or differently placed background ROI manually.')
        if redraw:self.f_SFM_detectorImage_draw();self.f_SFM_reflectivityPreview_load();self.f_SFM_2Dmap_draw()

    def _project_vertical_window(self,stack,path,pol,top,bottom):
        st=os.stat(path);n,h,width=stack.shape;key=(os.path.abspath(path),st.st_size,st.st_mtime_ns,pol,int(top),int(bottom),n,width)
        if key not in self._projection_cache:
            p=np.empty((n,width),float)
            for i in range(n):p[i]=np.asarray(stack[i,top:bottom,:],float).sum(axis=0)
            if len(self._projection_cache)>=8:self._projection_cache.clear()
            self._projection_cache[key]=p
        return self._projection_cache[key]

    def _load_detector_v140(self):
        if self.comboBox_SFM_scan.currentText() == "": return

        self.comboBox_SFM_detectorImage_incidentAngle.clear()
        self.comboBox_SFM_detectorImage_polarisation.clear()
        self.comboBox_SFM_2Dmap_polarisation.clear()
        try:
            self.horizontalSlider_SFM_detectorImage_index.blockSignals(True)
            self.horizontalSlider_SFM_detectorImage_index.setMinimum(0)
            self.horizontalSlider_SFM_detectorImage_index.setMaximum(0)
            self.horizontalSlider_SFM_detectorImage_index.setValue(0)
        finally:
            self.horizontalSlider_SFM_detectorImage_index.blockSignals(False)

        # Resolve full path for selected SFM file
        for i in range(0, self.tableWidget_scans.rowCount()):
            if self.tableWidget_scans.item(i, 0).text() == self.comboBox_SFM_scan.currentText():
                self.SFM_FILE = self.tableWidget_scans.item(i, 2).text()
                break

        if not self._configure_nomad_file(self.SFM_FILE):
            return

        with _open_scan(self.SFM_FILE, 'r') as FILE:
            SCAN = FILE[list(FILE.keys())[0]]
            R = H5Resolver(SCAN)
            self._warn_nomad_monitor_fallback(R)

            # instrument-sensitive slit labels in UI
            if R.instrument_name() == "MiniADAM":
                self.label_SFM_detectorImage_slits_s1hg.setText("s3hg")
                self.label_SFM_detectorImage_slits_s2hg.setText("s4hg")
            else:
                self.label_SFM_detectorImage_slits_s1hg.setText("s1hg")
                self.label_SFM_detectorImage_slits_s2hg.setText("s2hg")

            # get an image stack for shape and ROI
            stack = R.detector_stack(pol=None)
            H, W = (stack.shape[1], stack.shape[2]) if stack is not None else (1024, 1024)

            if not self.roiLocked == [] and self.checkBox_SFM_detectorImage_lockRoi.isChecked():
                original_roi_coord = np.array(self.roiLocked[0], dtype=object)
                original_roi_coord = [int(str(x).split(".")[0]) for x in original_roi_coord]
            else:
                original_roi_coord = R.roi((H, W))

            roi_width = int(original_roi_coord[3]) - int(original_roi_coord[2])

            # ROI fields
            self.lineEdit_SFM_detectorImage_roiX_left.setText(str(original_roi_coord[2]))
            self.lineEdit_SFM_detectorImage_roiX_right.setText(str(original_roi_coord[3]))
            self.lineEdit_SFM_detectorImage_roiY_bottom.setText(str(original_roi_coord[1]))
            self.lineEdit_SFM_detectorImage_roiY_top.setText(str(original_roi_coord[0]))

            # BKG ROI (left of the main ROI by one ROI width)
            if not self.roiLocked == [] and self.checkBox_SFM_detectorImage_lockRoi.isChecked():
                self.lineEdit_SFM_detectorImage_roi_bkgX_right.setText(str(self.roiLocked[1]))
            else:
                self.lineEdit_SFM_detectorImage_roi_bkgX_right.setText(str(int(self.lineEdit_SFM_detectorImage_roiX_left.text()) - roi_width))
            self.lineEdit_SFM_detectorImage_roi_bkgX_left.setText(str(int(self.lineEdit_SFM_detectorImage_roi_bkgX_right.text()) - roi_width))

            # Incident angles list (th)
            th = R.th_list() or []
            for v in th:
                self.comboBox_SFM_detectorImage_incidentAngle.addItem(str(round(float(v), 3)))
            try:
                self.horizontalSlider_SFM_detectorImage_index.blockSignals(True)
                if len(th) > 0:
                    self.horizontalSlider_SFM_detectorImage_index.setMinimum(0)
                    self.horizontalSlider_SFM_detectorImage_index.setMaximum(len(th) - 1)
                    self.horizontalSlider_SFM_detectorImage_index.setEnabled(True)
                    self.horizontalSlider_SFM_detectorImage_index.setValue(min(self.comboBox_SFM_detectorImage_incidentAngle.currentIndex(), len(th) - 1))
                else:
                    self.horizontalSlider_SFM_detectorImage_index.setMinimum(0)
                    self.horizontalSlider_SFM_detectorImage_index.setMaximum(0)
                    self.horizontalSlider_SFM_detectorImage_index.setValue(0)
                    self.horizontalSlider_SFM_detectorImage_index.setEnabled(False)
            finally:
                self.horizontalSlider_SFM_detectorImage_index.blockSignals(False)

            # Polarisation list
            for p in R.pol_list():
                for cb in (self.comboBox_SFM_detectorImage_polarisation, self.comboBox_SFM_2Dmap_polarisation):
                    cb.addItem(p)

            self.comboBox_SFM_detectorImage_polarisation.setCurrentIndex(0)
            self.comboBox_SFM_2Dmap_polarisation.setCurrentIndex(0)

    def _clear_image_overlays(self,view):
        target=view.getView();box=target.getViewBox() if hasattr(target,'getViewBox') else target
        for item in list(box.addedItems):
            if isinstance(item,(pg.PlotCurveItem,pg.PlotDataItem,pg.ScatterPlotItem,pg.InfiniteLine)):
                view.removeItem(item)

    def _reset_detector_view(self):
        self._detector_fit_pending=True
        self._queue_detector_fit()

    def _clear_map_scene(self):
        for target,item in getattr(self,'_map_roi_targets',[]):
            try:target.removeItem(item)
            except (RuntimeError,ValueError):pass
        self._map_roi_items=[];self._map_roi_targets=[]
        self._clear_image_overlays(self.graphicsView_SFM_2Dmap)
        self.graphicsView_SFM_2Dmap.clear();self.graphicsView_SFM_2Dmap_Qxz_theta.clear()
        if hasattr(self,'_legacy_theta_mesh'):self._legacy_theta_mesh=None

    def _draw_existing_map(self,result,settings):
        mode=self.comboBox_SFM_2Dmap_axes.currentText();counts=result['core']['count_image'];log=self.comboBox_SFM_2Dmap_view_scale.currentText()=='Log'
        self.SFM_intDetectorImage=counts;self.SFM_intDetectorImage_log=np.log10(np.maximum(counts,.1))
        if mode=='Pixel vs. Theta':raise ValueError('Pixel vs. Theta is available only with Mesh (pcolormesh).')
        if mode=='Qx vs. Qz':
            n,width=counts.shape;step=max(1,int(self.comboBox_SFM_2Dmap_lowerNumberOfPointsBy.currentText()));xs=np.arange(0,width,step);cfg=dict(settings,_detector_columns=width)
            qx,qz=_map_coordinates(result['theta'],result['tth'],xs,cfg,result['core']['reference_x'],self.checkBox_SFM_2Dmap_flip.isChecked(),mode);vals=counts[:,xs];good=np.isfinite(vals)
            bright=vals[good]>=float(self.comboBox_SFM_2Dmap_QxzThreshold.currentText());brushes=[pg.mkBrush(0,180,0) if b else pg.mkBrush(0,80,255) for b in bright]
            self.graphicsView_SFM_2Dmap_Qxz_theta.addItem(pg.ScatterPlotItem(x=qx[good],y=qz[good],size=2,brush=brushes,pen=None));self._2d_display_stack.setCurrentWidget(self.graphicsView_SFM_2Dmap_Qxz_theta)
            self.graphicsView_SFM_2Dmap_Qxz_theta.setLabel('bottom','Qx (Angstrom^-1)');self.graphicsView_SFM_2Dmap_Qxz_theta.setLabel('left','Qz (Angstrom^-1)')
            self.graphicsView_SFM_2Dmap_Qxz_theta.getViewBox().setAspectLocked(False);self.graphicsView_SFM_2Dmap_Qxz_theta.getViewBox().invertY(False)
            return
        view=self.graphicsView_SFM_2Dmap;self._2d_display_stack.setCurrentWidget(view)
        if mode=='Pixel vs. Point':
            shown=self.SFM_intDetectorImage_log if log else counts.copy();sx=max(1,self.horizontalSlider_SFM_2Dmap_rescaleImage_x.value());sy=max(1,self.horizontalSlider_SFM_2Dmap_rescaleImage_y.value())
            rect=QtCore.QRectF(0,0,counts.shape[1]*sx,result['n']*sy)
            view.getView().setLabel('bottom','Detector column (scaled display)');view.getView().setLabel('left','Scan row (scaled display)');view.getView().setAspectLocked(True)
        else:
            step=max(1,int(self.comboBox_SFM_2Dmap_lowerNumberOfPointsBy.currentText()));xs=np.arange(0,counts.shape[1],step);cfg=dict(settings,_detector_columns=counts.shape[1])
            ai,af=_map_coordinates(result['theta'],result['tth'],xs,cfg,result['core']['reference_x'],self.checkBox_SFM_2Dmap_flip.isChecked(),mode);vals=counts[:,xs];good=np.isfinite(vals)
            if np.count_nonzero(good)<3 or np.ptp(ai)==0 or np.ptp(af)==0:raise ValueError('Not enough distinct supported coordinates for the angle map.')
            xi=np.linspace(float(ai.min()),float(ai.max()),max(2,result['n']));yi=np.linspace(float(af.min()),float(af.max()),min(800,max(2,len(xs))));gx,gy=np.meshgrid(xi,yi,indexing='ij')
            surface=griddata((ai[good],af[good]),vals[good],(gx,gy),method='linear',fill_value=np.nan);support=griddata((ai.ravel(),af.ravel()),good.ravel().astype(float),(gx,gy),method='nearest');surface[support<.5]=np.nan
            self.res_aif=surface;self.res_aif_log=np.log10(np.maximum(surface,.1));shown=self.res_aif_log if log else surface
            # Image axes are x=incident angle, y=exit angle; transpose for a
            # row-major raster with the same physical rectangle every draw.
            shown=shown.T;rect=QtCore.QRectF(xi[0],yi[0],xi[-1]-xi[0],yi[-1]-yi[0]);view.getView().setAspectLocked(False)
            view.getView().setLabel('bottom','Incident angle (degrees)');view.getView().setLabel('left','Exit angle (degrees)')
        finite=shown[np.isfinite(shown)];lo=-1. if log else 0.;hi=max(lo+1e-6,float(finite.max())) if finite.size else lo+1
        view.setImage(shown,axes={'x':1,'y':0},levels=(lo,hi),autoRange=False,autoLevels=False);view.getImageItem().resetTransform();view.getImageItem().setRect(rect)

    def _active_map_box(self):
        if self._2d_display_stack.currentWidget() is self.graphicsView_SFM_2Dmap_Qxz_theta:return self.graphicsView_SFM_2Dmap_Qxz_theta.getViewBox()
        view=self.graphicsView_SFM_2Dmap.getView();return view.getViewBox() if hasattr(view,'getViewBox') else view

    def _fit_current_map(self):
        if self.comboBox_2D_renderer.currentIndex()==1:
            if self._mesh_state:
                ax=self._mesh_state['axes'];x,y=self._mesh_state['full_limits'];ax.set_xlim(x);ax.set_ylim(y);self._mesh_sync_scrollbars();self._mesh_canvas.draw_idle()
        else:
            box=self._active_map_box();box.setMouseMode(pg.ViewBox.PanMode);box.enableAutoRange(x=False,y=False);box.autoRange(padding=.02)

    def _reset_map_view(self):
        if self._sfm_map_last is None:self._map_reset_requested=True;self.f_SFM_2Dmap_draw()
        else:self._fit_current_map()

    def _toggle_map_pan(self,checked):
        if self.comboBox_2D_renderer.currentIndex()==1:
            active='pan' in str(self._mesh_toolbar.mode).lower()
            if bool(checked)!=active:self._mesh_toolbar.pan()
        else:self._active_map_box().setMouseMode(pg.ViewBox.PanMode)

    def _mesh_scroll_event(self,event):
        state=self._mesh_state
        if not state or event.inaxes is not state['axes'] or event.xdata is None or event.ydata is None:return
        ax=state['axes'];step=float(getattr(event,'step',1 if getattr(event,'button','up')=='up' else -1));key=str(getattr(event,'key','') or '').lower()
        xlim=ax.get_xlim();ylim=ax.get_ylim()
        if 'shift' in key:
            move=-.12*step*(xlim[1]-xlim[0]);ax.set_xlim(xlim[0]+move,xlim[1]+move)
        elif 'control' in key or 'ctrl' in key:
            move=.12*step*(ylim[1]-ylim[0]);ax.set_ylim(ylim[0]+move,ylim[1]+move)
        else:
            factor=.8**np.clip(step,-15,15);x=event.xdata;y=event.ydata
            ax.set_xlim(x+(xlim[0]-x)*factor,x+(xlim[1]-x)*factor);ax.set_ylim(y+(ylim[0]-y)*factor,y+(ylim[1]-y)*factor)
        self._mesh_sync_scrollbars();self._mesh_canvas.draw_idle()

    def _mesh_color_press(self,event):
        state=self._mesh_state
        if not state or event.button!=1 or event.inaxes is not state['colorbar'].ax:return
        bbox=state['colorbar'].ax.bbox
        endpoint=0 if event.y<(bbox.y0+bbox.y1)/2 else 1
        self._mesh_color_drag=(state,endpoint,float(event.y),float(bbox.height),tuple(state['artist'].get_clim()))

    def _mesh_color_motion(self,event):
        drag=getattr(self,'_mesh_color_drag',None)
        if not drag or event.y is None:return
        state,endpoint,y0,height,original=drag
        if state is not self._mesh_state:return
        if state['log']:lo,hi=np.log(original)
        else:lo,hi=original
        span=hi-lo;delta=(float(event.y)-y0)/max(height,1.)*span
        if endpoint==0:lo=min(lo+delta,hi-span*1e-6)
        else:hi=max(hi+delta,lo+span*1e-6)
        if state['log']:
            with np.errstate(over='ignore',under='ignore'):lo,hi=np.exp([lo,hi])
        if not np.isfinite([lo,hi]).all() or hi<=lo or (state['log'] and lo<=0):return
        state['artist'].set_clim(float(lo),float(hi))
        for handle,v in zip(state['color_handles'],(lo,hi)):handle.set_ydata([v,v])
        for edit,v in zip((self.lineEdit_2D_vmin,self.lineEdit_2D_vmax),(lo,hi)):
            with QtCore.QSignalBlocker(edit):edit.setText(format(float(v),'.12g'))
        self._mesh_canvas.draw_idle()

    def _mesh_color_release(self,event):
        self._mesh_color_drag=None

    def _mesh_press_event(self,event):
        state=self._mesh_state
        if not state or event.inaxes is not state['axes']:return
        key=str(getattr(event,'key','') or '').lower()
        if event.button==2 or (event.button==1 and key in (' ','space')):
            ax=state['axes'];self._mesh_drag=(float(event.x),float(event.y),ax.get_xlim(),ax.get_ylim())

    def _mesh_release_event(self,event):
        self._mesh_drag=None
        if self._mesh_state:self._mesh_sync_scrollbars()

    def _mesh_drag_event(self,event):
        if self._mesh_drag is None or not self._mesh_state or event.x is None or event.y is None:return
        x,y,xlim,ylim=self._mesh_drag;ax=self._mesh_state['axes']
        dx=(event.x-x)/max(1,ax.bbox.width)*(xlim[1]-xlim[0]);dy=(event.y-y)/max(1,ax.bbox.height)*(ylim[1]-ylim[0])
        ax.set_xlim(xlim[0]-dx,xlim[1]-dx);ax.set_ylim(ylim[0]-dy,ylim[1]-dy);self._mesh_canvas.draw_idle()

    def _mesh_sync_scrollbars(self,*args):
        if not self._mesh_state or getattr(self,'_mesh_scrollbar_busy',False):return
        self._mesh_scrollbar_busy=True
        try:
            ax=self._mesh_state['axes']
            for axis,bar,current,full in [('x',self._mesh_scroll_h,ax.get_xlim(),self._mesh_state['full_limits'][0]),('y',self._mesh_scroll_v,ax.get_ylim(),self._mesh_state['full_limits'][1])]:
                low,high=sorted(full);span=abs(current[1]-current[0]);total=high-low
                with QtCore.QSignalBlocker(bar):
                    if total<=0 or span>=total*(1-1e-10):bar.setRange(0,0);bar.setEnabled(False);bar.setPageStep(10000);bar.setValue(0)
                    else:
                        fraction=(sum(current)/2-low-span/2)/(total-span)
                        if axis=='y':fraction=1-fraction
                        bar.setRange(0,10000);bar.setEnabled(True);bar.setPageStep(max(1,int(round(10000*span/(total-span)))));bar.setValue(int(round(np.clip(fraction,0,1)*10000)))
        finally:self._mesh_scrollbar_busy=False

    def _mesh_scrollbar_changed(self,axis,value):
        if not self._mesh_state or getattr(self,'_mesh_scrollbar_busy',False):return
        ax=self._mesh_state['axes'];current=ax.get_xlim() if axis=='x' else ax.get_ylim();full=self._mesh_state['full_limits'][0 if axis=='x' else 1]
        low,high=sorted(full);span=abs(current[1]-current[0]);fraction=value/10000
        if axis=='y':fraction=1-fraction
        start=low+fraction*max(0,high-low-span);limits=(start,start+span) if current[1]>current[0] else (start+span,start)
        if axis=='x':ax.set_xlim(limits)
        else:ax.set_ylim(limits)
        self._mesh_canvas.draw_idle()

    def _apply_recipe_widgets_v140(self,channel):
        settings=channel['settings'];lines,checks=self._recipe_widget_map()
        self.comboBox_curvature_convention.setCurrentIndex(self.comboBox_curvature_convention.findData(settings.get('curvature_convention','radians')))
        for widget,key in ((self.lineEdit_curvature_reference,'curvature_reference_step_deg'),(self.lineEdit_curvature_gap,'curvature_max_gap_deg')):
            widget.setText('' if settings.get(key) is None else str(settings[key]))
        for key,name in lines.items():getattr(self,name).setText('' if settings.get(key) is None else str(settings[key]))
        self._curvature_roundtrip=None
        if settings.get('curvature_reference_step_deg') is not None:self.lineEdit_curvature_reference.setExactValue(settings['curvature_reference_step_deg'],3)
        self.lineEdit_instrument_sampleCurvature.setExactValue(settings['curvature_shear_deg_per_pixel'] if settings.get('curvature_convention')=='angular' else settings['curvature'],6)
        self._update_curvature_labels()
        for key,name in checks.items():getattr(self,name).setChecked(settings[key])
        self.checkBox_reductions_divideByMonitorOrTime.setChecked(settings['normalization']!='none')
        self.comboBox_reductions_divideByMonitorOrTime.setCurrentText(settings['normalization'] if settings['normalization']!='none' else 'monitor')
        self.comboBox_reductions_monitorChannel.setCurrentIndex(self.comboBox_reductions_monitorChannel.findData(settings['monitor_channel']))
        self.comboBox_sampleShape.setCurrentText(settings['shape']);self.comboBox_export_angle.setCurrentText(settings['coordinate'])
        mode = settings.get('footprint_coverage', _FOOTPRINT_LEGACY)
        self.comboBox_footprintCoverage.setCurrentIndex(self.comboBox_footprintCoverage.findData(mode))
        normalization = settings.get('footprint_normalization', 'conditional')
        self.comboBox_footprintNormalization.setCurrentIndex(self.comboBox_footprintNormalization.findData(normalization))
        for key, widget in (('beam_transverse_width_mm', self.lineEdit_beamTransverseWidth), ('sample_transverse_size_mm', self.lineEdit_sampleDy)):
            widget.setText('' if settings.get(key) is None else str(settings[key]))
        self.f_sampleGeometry_ui_update()
        self.comboBox_export_resolutionConvention.setCurrentIndex(self.comboBox_export_resolutionConvention.findData(settings['width_convention']))
        self.checkBox_reductions_scaleFactor.setChecked(settings['scale']!=1 and not settings['direct_beam'])
        self.checkBox_reductions_attenuatorDB.setChecked(settings['db_attenuator']!=1 and settings['direct_beam'])
        for widget,value in zip((self.lineEdit_SFM_detectorImage_roiY_top,self.lineEdit_SFM_detectorImage_roiY_bottom,self.lineEdit_SFM_detectorImage_roiX_left,self.lineEdit_SFM_detectorImage_roiX_right),channel['roi']):widget.setText(str(value))
        bg=channel.get('background_roi')
        if bg is None:
            width=channel['roi'][3]-channel['roi'][2];bg=[max(0,channel['roi'][2]-2*width),max(0,channel['roi'][2]-width)]
        self.lineEdit_SFM_detectorImage_roi_bkgX_left.setText(str(bg[0]));self.lineEdit_SFM_detectorImage_roi_bkgX_right.setText(str(bg[1]))

    def _snapshot_ui_v140(self):
        controls=[]
        for widget in self.findChildren(QtWidgets.QLineEdit)+self.findChildren(QtWidgets.QCheckBox)+self.findChildren(QtWidgets.QComboBox):
            if isinstance(widget,_PrecisionLineEdit):value=('exactline',widget.text(),widget._exact)
            elif isinstance(widget,QtWidgets.QLineEdit):value=('line',widget.text())
            elif isinstance(widget,QtWidgets.QCheckBox):value=('check',widget.isChecked())
            else:value=('combo',[widget.itemText(i) for i in range(widget.count())],widget.currentIndex())
            controls.append((widget,value))
        tables=[]
        for table in (self.tableWidget_scans,self.tableWidget_DB):tables.append((table,[[table.item(r,c).text() if table.item(r,c) else '' for c in range(table.columnCount())] for r in range(table.rowCount())]))
        return dict(controls=controls,tables=tables,recipe=self._loaded_recipe,pool=self._saved_reference_pool,file=self.SFM_FILE,unpacking=_copy.deepcopy(_NOMAD_UNPACK_CONFIG_BY_FILE))

    def _restore_ui_v140(self,snapshot):
        blockers=[QtCore.QSignalBlocker(widget) for widget,value in snapshot['controls']]
        for table,rows in snapshot['tables']:
            table.setRowCount(len(rows))
            for i,row in enumerate(rows):
                for j,value in enumerate(row):table.setItem(i,j,QtWidgets.QTableWidgetItem(value))
        for widget,value in snapshot['controls']:
            if value[0]=='exactline':widget.setText(value[1]);widget._exact=value[2];widget._refresh_precision_tooltip()
            elif value[0]=='line':widget.setText(value[1])
            elif value[0]=='check':widget.setChecked(value[1])
            else:
                # Only scan/reference/polarization lists are dynamic. Keep item data
                # on fixed convention/monitor comboboxes intact.
                if [widget.itemText(i) for i in range(widget.count())]!=value[1]:widget.clear();widget.addItems(value[1])
                widget.setCurrentIndex(value[2])
        self._loaded_recipe=snapshot['recipe'];self._saved_reference_pool=snapshot['pool'];self.SFM_FILE=snapshot['file']
        _NOMAD_UNPACK_CONFIG_BY_FILE.clear();_NOMAD_UNPACK_CONFIG_BY_FILE.update(snapshot['unpacking'])
        del blockers
        self._sync_normalization_controls();self.f_sampleGeometry_ui_update();self._fit_workspace_minimum()
        self.f_SFM_reflectivityPreview_load();self.f_SFM_detectorImage_draw();self.f_SFM_2Dmap_draw()

    def _load_summary_v140(self,data_file,summary_file):
        recipe=_read_reduction_recipe(summary_file)
        data_file=os.path.abspath(data_file)
        if _file_sha256(data_file)!=recipe['source']['sha256']:raise ValueError('The selected raw file does not match the SHA256 in this summary. No settings were changed.')
        snapshot=self._snapshot_recipe_ui()
        try:
            controls=[w for w,value in snapshot['controls']];blockers=[QtCore.QSignalBlocker(w) for w in controls]
            first=recipe['channels'][0]
            for channel in recipe['channels']:
                info=channel.get('nomad')
                if info and info.get('source')!='flipper_states':_nomad_set_unpack_config_for_path(data_file,info)
            self._loaded_recipe=dict(recipe=recipe,summary_path=os.path.abspath(summary_file))
            pool={}
            for channel in recipe['channels']:
                for key,ref in channel.get('direct_beam_references',{}).items():
                    value=_copy.deepcopy(ref);value.setdefault('monitor_channel',channel['settings']['monitor_channel']);pool[key]=value
            self._saved_reference_pool=pool or None
            basename=os.path.basename(data_file)
            rows=[[self.tableWidget_scans.item(i,j).text() if self.tableWidget_scans.item(i,j) else '' for j in range(3)] for i in range(self.tableWidget_scans.rowCount()) if self.tableWidget_scans.item(i,0).text()!=basename]
            names=sorted({ref['name'] for ref in pool.values()});db_name=names[0] if names else ''
            rows.append([basename,db_name,data_file]);self.tableWidget_scans.setRowCount(len(rows));self.comboBox_SFM_scan.clear()
            for i,row in enumerate(rows):
                for j,value in enumerate(row):self.tableWidget_scans.setItem(i,j,QtWidgets.QTableWidgetItem(value))
                self.comboBox_SFM_scan.addItem(row[0])
            self.comboBox_SFM_scan.setCurrentIndex(len(rows)-1);self.SFM_FILE=data_file
            self.comboBox_SFM_DB.clear();self.comboBox_SFM_DB.addItems(names)
            self.f_SFM_detectorImage_load();self._apply_recipe_widgets(first)
            view=dict(recipe.get('display',{}))
            if view.get('axes')=='Pixel vs. Theta' and view.get('renderer')=='Existing view':view['renderer']='Mesh (pcolormesh)'
            for key,widget in [('renderer',self.comboBox_2D_renderer),('axes',self.comboBox_SFM_2Dmap_axes),('scale',self.comboBox_SFM_2Dmap_view_scale),('colormap',self.comboBox_2D_colormap)]:
                if isinstance(view.get(key),str) and widget.findText(view[key])>=0:widget.setCurrentText(view[key])
            for key,widget in [('vmin',self.lineEdit_2D_vmin),('vmax',self.lineEdit_2D_vmax),('max_angular_bin',self.lineEdit_2D_gap)]:
                if isinstance(view.get(key),str):widget.setText(view[key])
            if isinstance(view.get('detector_column_bin'),int):self.comboBox_SFM_2Dmap_lowerNumberOfPointsBy.setCurrentText(str(view['detector_column_bin']))
            if isinstance(view.get('polarization'),str):self.comboBox_SFM_2Dmap_polarisation.setCurrentText(view['polarization'])
            if not first['settings']['background'] and isinstance(view.get('background_roi'),list) and len(view['background_roi'])==2:
                for widget,value in zip((self.lineEdit_SFM_detectorImage_roi_bkgX_left,self.lineEdit_SFM_detectorImage_roi_bkgX_right),view['background_roi']):
                    if isinstance(value,str):widget.setText(value)
            if isinstance(view.get('flip'),bool):self.checkBox_SFM_2Dmap_flip.setChecked(view['flip'])
            if isinstance(view.get('show_rois'),bool):self.checkBox_2D_rois.setChecked(view['show_rois'])
            self.checkBox_2D_background_roi.setChecked(bool(view.get('show_map_background_roi',False)));self.checkBox_detector_background_roi.setChecked(bool(view.get('show_detector_background_roi',False)))
            self.lineEdit_saveAt.setText(os.path.join(os.path.dirname(os.path.abspath(summary_file)),'reproduced'))
            del blockers
            self._sync_normalization_controls();self.f_sampleGeometry_ui_update();self._fit_workspace_minimum()
            self.f_SFM_reflectivityPreview_load()
            if not self._sfm_valid:raise ValueError(self.statusbar.currentMessage())
            provided={c['pol'] for c in recipe['channels']}
            verified={r['pol'] for r in self._sfm_results if r['metadata'].get('reproduction',{}).get('verified')}
            if not provided.issubset(verified):raise ValueError('The recorded channels were not reproduced with the recorded settings.')
            self.pushButton_forgetSummary.setVisible(True)
            self.f_SFM_detectorImage_draw();self.f_SFM_monitors_refresh();self.f_SFM_2Dmap_draw()
            self.statusbar.showMessage('Reduction reproduced and verified: '+', '.join(sorted(verified))+'. Reduce SFM writes to the reproduced subfolder.')
            return self._sfm_results
        except Exception:
            if 'blockers' in locals():del blockers
            self._restore_recipe_ui(snapshot)
            raise

    def _clear_v140(self):
        self._loaded_recipe=None;self._saved_reference_pool=None;self._mesh_state=None
        if hasattr(self,'pushButton_forgetSummary'):self.pushButton_forgetSummary.setVisible(False)
        self._clear_v130()
        self._reset_illumination()
        if hasattr(self,'_mesh_canvas'):self._mesh_canvas.figure.clear();self._mesh_canvas.draw_idle()


    def _setup_v141_ui(self):
        self._ui_v141_ready=False;self._summary_restore_depth=0;self._detector_loading=False;self._roi_edit_busy=False
        self._background_manual=False;self._background_by_file={};self._locked_background=None;self._roi_file_key='';self._last_valid_roi_state=None
        self._map_view_signature=None;self._map_reset_requested=True;self._map_roi_items=[];self._map_roi_targets=[];self._mesh_drag=None
        self._setup_v140()
        self.lineEdit_SFM_detectorImage_roi_bkgX_left.setEnabled(True)
        self.lineEdit_SFM_detectorImage_roi_bkgX_left.editingFinished.connect(self.f_SFM_roi_update)
        self.lineEdit_SFM_detectorImage_roi_bkgY_top=QtWidgets.QLineEdit(self.tab_SFM_detectorImage)
        self.lineEdit_SFM_detectorImage_roi_bkgY_bottom=QtWidgets.QLineEdit(self.tab_SFM_detectorImage)
        for edit in (self.lineEdit_SFM_detectorImage_roi_bkgY_top,self.lineEdit_SFM_detectorImage_roi_bkgY_bottom):
            edit.setMaximumWidth(72);edit.editingFinished.connect(self.f_SFM_roi_update)
        self.checkBox_background_follow_signal_y=QtWidgets.QCheckBox('Same detector rows as signal',self.tab_SFM_detectorImage);self.checkBox_background_follow_signal_y.setChecked(True)
        self.checkBox_background_follow_signal_y.toggled.connect(self._background_height_changed)
        self.pushButton_suggestBackground=QtWidgets.QPushButton('Suggest background (30 px gap)',self.tab_SFM_detectorImage);self.pushButton_suggestBackground.clicked.connect(self._suggest_background_ui)
        self.checkBox_detector_rois=QtWidgets.QCheckBox('Signal ROI',self.tab_SFM_detectorImage);self.checkBox_detector_rois.setChecked(True);self.checkBox_detector_rois.toggled.connect(self.f_SFM_detectorImage_draw)
        self.checkBox_detector_background_roi=QtWidgets.QCheckBox('Background ROI',self.tab_SFM_detectorImage);self.checkBox_detector_background_roi.toggled.connect(self.f_SFM_detectorImage_draw)
        self.checkBox_detector_background_roi.setToolTip('Visualization only; background subtraction has its own control.')
        self.pushButton_detector_reset=QtWidgets.QPushButton('Reset view',self.tab_SFM_detectorImage);self.pushButton_detector_reset.clicked.connect(self._reset_detector_view)
        row=self._wrap_controls_row(self.tab_SFM_detectorImage,[QtWidgets.QLabel('Background rows: top'),self.lineEdit_SFM_detectorImage_roi_bkgY_top,QtWidgets.QLabel('bottom'),self.lineEdit_SFM_detectorImage_roi_bkgY_bottom,self.checkBox_background_follow_signal_y,'stretch'])
        row2=self._wrap_controls_row(self.tab_SFM_detectorImage,[self.pushButton_suggestBackground,self.checkBox_detector_rois,self.checkBox_detector_background_roi,'stretch',self.pushButton_detector_reset])
        self.tab_SFM_detectorImage.layout().addWidget(row);self.tab_SFM_detectorImage.layout().addWidget(row2)
        self.label_background_status=QtWidgets.QLabel('Background bounds are editable. Right and bottom bounds are excluded.',self.tab_SFM_detectorImage);self.label_background_status.setWordWrap(True);self.tab_SFM_detectorImage.layout().addWidget(self.label_background_status)
        self.comboBox_SFM_2Dmap_axes.addItem('Pixel vs. Theta')
        self.comboBox_SFM_2Dmap_axes.setToolTip('Pixel vs. Theta: horizontal detector columns, vertical sample angle after the angular offset. Values are the counts summed over the signal detector rows.')
        self.checkBox_SFM_2Dmap_flip.setText('Reverse detector angle direction')
        self.checkBox_SFM_2Dmap_flip.setToolTip('Normal view: the direct beam moves right as the detector arm follows increasing 2theta. Rightward pixels decrease the outgoing angle. This control reverses that coordinate mapping only; it does not change counts or empirical shear.')
        self.pushButton_2D_reset=QtWidgets.QPushButton('Reset view',self.tab_2Dmap);self.pushButton_2D_reset.clicked.connect(self._reset_map_view)
        self.pushButton_2D_pan=QtWidgets.QPushButton('Pan',self.tab_2Dmap);self.pushButton_2D_pan.setCheckable(True);self.pushButton_2D_pan.clicked.connect(self._toggle_map_pan)
        self.label_map_navigation=QtWidgets.QLabel('Wheel: zoom. Drag to pan in Existing view. Mesh: Pan or middle-drag. Shift/Ctrl + wheel: horizontal/vertical move.',self.tab_2Dmap);self.label_map_navigation.setWordWrap(True)
        nav=self._wrap_controls_row(self.tab_2Dmap,[self.pushButton_2D_pan,self.pushButton_2D_reset,'stretch'])
        self.tab_2Dmap.layout().insertWidget(4,nav);self.tab_2Dmap.layout().insertWidget(5,self.label_map_navigation)
        self._mesh_canvas.mpl_connect('scroll_event',self._mesh_scroll_event)
        self._mesh_canvas.mpl_connect('button_press_event',self._mesh_press_event)
        self._mesh_canvas.mpl_connect('button_release_event',self._mesh_release_event)
        self._mesh_canvas.mpl_connect('motion_notify_event',self._mesh_drag_event)
        self._mesh_canvas.mpl_connect('button_press_event',self._mesh_color_press)
        self._mesh_canvas.mpl_connect('motion_notify_event',self._mesh_color_motion)
        self._mesh_canvas.mpl_connect('button_release_event',self._mesh_color_release)
        self._mesh_scroll_h=QtWidgets.QScrollBar(QtCore.Qt.Horizontal,self._mesh_frame);self._mesh_scroll_v=QtWidgets.QScrollBar(QtCore.Qt.Vertical,self._mesh_frame)
        host=QtWidgets.QWidget(self._mesh_frame);grid=QtWidgets.QGridLayout(host);grid.setContentsMargins(0,0,0,0)
        self._mesh_frame.layout().removeWidget(self._mesh_canvas);grid.addWidget(self._mesh_canvas,0,0);grid.addWidget(self._mesh_scroll_v,0,1);grid.addWidget(self._mesh_scroll_h,1,0)
        self._mesh_frame.layout().insertWidget(1,host,1)
        self._mesh_scroll_h.valueChanged.connect(lambda value:self._mesh_scrollbar_changed('x',value));self._mesh_scroll_v.valueChanged.connect(lambda value:self._mesh_scrollbar_changed('y',value))
        self._ui_v141_ready=True;self._background_height_changed(redraw=False)
        for area,content in self._reduction_scroll_pages:content.layout().invalidate();content.layout().activate();content.setMinimumSize(content.layout().minimumSize())
        self._fit_workspace_minimum()

    def _legacy_instrument_recipe_active(self):
        context=getattr(self,'_loaded_recipe',None)
        if not context:return False
        path=self.SFM_FILE
        selected=self.comboBox_SFM_scan.currentText()
        for row in range(self.tableWidget_scans.rowCount()):
            item=self.tableWidget_scans.item(row,0)
            if item is not None and item.text()==selected:
                path=self.tableWidget_scans.item(row,2).text();break
        try:return bool(path and self._file_hash_cached(path)==context['recipe']['source']['sha256'])
        except (OSError,ValueError):return False

    def _read_settings_v141(self,single=True):
        settings=self._read_settings_v120(single)
        settings['width_convention']=self.comboBox_export_resolutionConvention.currentData()
        settings['monitor_channel']=self.comboBox_reductions_monitorChannel.currentData()
        return settings

    def _update_map_axes_availability(self,*args):
        if not getattr(self,'_ui_v142_ready',False):return
        combo=self.comboBox_SFM_2Dmap_axes;index=combo.findText('Pixel vs. Theta');mesh=self.comboBox_2D_renderer.currentIndex()==1
        if index>=0:
            item=combo.model().item(index)
            if item is not None:
                item.setEnabled(mesh);item.setToolTip('Available only with Mesh (pcolormesh).')
            if not mesh and combo.currentIndex()==index:
                with QtCore.QSignalBlocker(combo):combo.setCurrentText('Pixel vs. Point')

    def _draw_map_v141(self,*args):
        if not getattr(self,'_ui_v141_ready',False) or self._map_busy or self._summary_restore_depth or self._detector_loading:return
        self._map_busy=True
        try:
            result=self._map_result();mode=self.comboBox_SFM_2Dmap_axes.currentText();mesh=self.comboBox_2D_renderer.currentIndex()==1
            special=mesh or mode=='Pixel vs. Theta'
            self.label_SFM_2Dmap_lowerNumberOfPointsBy.setText('Detector columns per display bin' if special else 'Lower the number of points by factor')
            for widget in (self.comboBox_2D_colormap,self.lineEdit_2D_vmin,self.lineEdit_2D_vmax,self.pushButton_2D_auto):widget.setEnabled(special)
            self.lineEdit_2D_gap.setEnabled(special and mode!='Pixel vs. Point');self.comboBox_SFM_2Dmap_QxzThreshold.setEnabled(not mesh and mode=='Qx vs. Qz')
            self.pushButton_2D_pan.setEnabled(mesh)
            for widget in (self.horizontalSlider_SFM_2Dmap_rescaleImage_x,self.horizontalSlider_SFM_2Dmap_rescaleImage_y,self.label_SFM_2Dmap_rescaleImage_x,self.label_SFM_2Dmap_rescaleImage_y):widget.setVisible(not mesh and mode=='Pixel vs. Point')
            if result is None:
                self._clear_map_scene();self._mesh_state=None;self._sfm_map_last=None;self._mesh_canvas.figure.clear();self._mesh_canvas.draw_idle();return
            settings=self._read_reduction_settings(True)
            signature=(result['metadata']['source_sha256'],result['pol'],mode,mesh,tuple(result['theta']),tuple(result['tth']),result['core']['reference_x'],settings['detector_distance'],settings['detector_active_width_mm'],settings['detector_2theta_offset_deg'],settings['wavelength'],self.checkBox_SFM_2Dmap_flip.isChecked(),self.horizontalSlider_SFM_2Dmap_rescaleImage_x.value(),self.horizontalSlider_SFM_2Dmap_rescaleImage_y.value())
            fresh=self._map_reset_requested or self._map_view_signature!=signature
            self._clear_map_scene()
            if mesh:
                if fresh:self._mesh_state=None
                nonmonotone=len(result['theta'])>1 and not (np.all(np.diff(result['theta'])>0) or np.all(np.diff(result['theta'])<0))
                if mode!='Pixel vs. Point' and nonmonotone:
                    with QtCore.QSignalBlocker(self.comboBox_SFM_2Dmap_axes):self.comboBox_SFM_2Dmap_axes.setCurrentText('Pixel vs. Point')
                    mode='Pixel vs. Point';self.statusbar.showMessage('Repeated/reversed angles: showing the scan-row mesh; corrected numerical outputs retain the original angles.')
                self._draw_mesh_map(result,settings)
            else:
                self._mesh_state=None;self._draw_existing_map(result,settings);self._draw_legacy_rois(result,settings)
            if result.get('map_uncorrected_fallback') and not mesh:
                target=self.graphicsView_SFM_2Dmap_Qxz_theta if mode=='Qx vs. Qz' else self.graphicsView_SFM_2Dmap.getView()
                target.setTitle('UNCORRECTED — requested correction unavailable')
            elif not mesh:
                target=self.graphicsView_SFM_2Dmap_Qxz_theta if mode=='Qx vs. Qz' else self.graphicsView_SFM_2Dmap.getView()
                target.setTitle('')
            self._sfm_map_last=self._full_map_data(result,settings);self._map_view_signature=signature
            if fresh:self._fit_current_map()
            self._map_reset_requested=False
        except Exception as ex:
            self._clear_map_scene();self._mesh_state=None;self._sfm_map_last=None
            if self.comboBox_2D_renderer.currentIndex()==1:self._2d_display_stack.setCurrentWidget(self._mesh_frame);self._mesh_canvas.figure.clear();self._mesh_canvas.draw_idle();self._mesh_readout.setText(str(ex))
            self.statusbar.showMessage('Error: 2D map: '+str(ex))
        finally:self._map_busy=False

    def _queue_detector_fit(self):
        if getattr(self,'_ui_v142_ready',False) and self._detector_fit_pending and not self._detector_fit_timer.isActive():self._detector_fit_timer.start(0)

    def _sync_detector_profile_link(self,*args):
        if not getattr(self,'_ui_v142_ready',False) or getattr(self,'_detector_profile_sync_busy',False):return
        image=self.graphicsView_SFM_detectorImage.getView().getViewBox();profile=self.graphicsView_SFM_detectorImage_roi.getViewBox()
        self._detector_profile_sync_busy=True
        try:
            image.setXLink(None);profile.setXLink(None)
            if self.graphicsView_SFM_detectorImage_roi.isVisible():
                profile.enableAutoRange(x=False,y=True)
                # ViewBox axis links propagate ranges in both directions.
                # Copy the aligned range explicitly, without a stored link.
                profile.linkedViewChanged(image,pg.ViewBox.XAxis)
        finally:self._detector_profile_sync_busy=False

    def _fit_detector_image_view(self):
        view=self.graphicsView_SFM_detectorImage;item=view.getImageItem()
        if item.image is None:return
        if not view.isVisible() or view.width()<3 or view.height()<3:return
        self._detector_fit_pending=False
        box=view.getView().getViewBox();box.setXLink(None);box.setAspectLocked(True)
        # Fit only the detector image after the visible layout has settled.
        # A hidden profile and any ROI outlines must not determine its range.
        box.autoRange(items=[item],padding=.02)
        self._sync_detector_profile_link()

    def _draw_detector_v141(self,*args):
        if not getattr(self,'_ui_v141_ready',False) or self._summary_restore_depth or self._detector_loading:return
        if not self.SFM_FILE or not self.comboBox_SFM_detectorImage_polarisation.currentText():return
        try:
            with _open_scan(self.SFM_FILE) as f:
                resolver=H5Resolver(f[list(f.keys())[0]]);pol=self.comboBox_SFM_detectorImage_polarisation.currentText();resolver.monitor_channel=self.comboBox_reductions_monitorChannel.currentData()
                stack=resolver.detector_stack(pol if len(resolver.pol_list())>1 else None)
                idx=max(0,self.comboBox_SFM_detectorImage_incidentAngle.currentIndex());idx=min(idx,len(stack)-1)
                image=np.asarray(stack[idx],float);self._current_detector_shape=image.shape
                signal=self._signal_detector_roi();_validate_roi(signal,image.shape);bg=self._background_detector_roi(signal,image.shape)
                theta,_,s1,s2,_=self._channel_series(resolver,pol,len(stack),dict(self._read_reduction_settings(True),normalization='none'))
                angle_key=(os.path.abspath(self.SFM_FILE),pol,tuple(theta))
                if self._detector_last_angle_key!=angle_key or self.comboBox_SFM_detectorImage_incidentAngle.count()!=len(theta):
                    with QtCore.QSignalBlocker(self.comboBox_SFM_detectorImage_incidentAngle):
                        self.comboBox_SFM_detectorImage_incidentAngle.clear();self.comboBox_SFM_detectorImage_incidentAngle.addItems([format(float(t),'.10g') for t in theta]);self.comboBox_SFM_detectorImage_incidentAngle.setCurrentIndex(idx)
                    self._detector_last_angle_key=angle_key
                with QtCore.QSignalBlocker(self.horizontalSlider_SFM_detectorImage_index):self.horizontalSlider_SFM_detectorImage_index.setRange(0,max(0,len(theta)-1));self.horizontalSlider_SFM_detectorImage_index.setValue(idx)
                self.th_current=self.comboBox_SFM_detectorImage_incidentAngle.currentText()
                mon,times=resolver.monitor_and_time(pol if len(resolver.pol_list())>1 else None)
                self.lineEdit_SFM_detectorImage_slits_s1hg.setText(self._format_number_compact(s1[idx]));self.lineEdit_SFM_detectorImage_slits_s2hg.setText(self._format_number_compact(s2[idx]))
                if times is not None:self.lineEdit_SFM_detectorImage_time.setText(str(np.asarray(times)[idx]))
            self._clear_image_overlays(self.graphicsView_SFM_detectorImage)
            signature=(os.path.abspath(self.SFM_FILE),pol,image.shape)
            fresh=getattr(self,'_detector_view_signature',None)!=signature
            self.graphicsView_SFM_detectorImage.setImage(image,axes={'x':1,'y':0},levels=(0,.1),autoRange=False,autoLevels=False)
            self.graphicsView_SFM_detectorImage.getImageItem().setRect(QtCore.QRectF(0,0,image.shape[1],image.shape[0]))
            colors=np.array([[0,0,0,255],[255,255,255,255],[255,255,255,255]],np.ubyte) if self.comboBox_SFM_detectorImage_colorScheme.currentText()=='White / Black' else np.array([[0,0,255,255],[255,0,0,255],[0,255,0,255]],np.ubyte)
            self.graphicsView_SFM_detectorImage.setColorMap(pg.ColorMap(np.array([0.,.1,1.]),colors))
            if self.checkBox_detector_rois.isChecked() or self.checkBox_detector_background_roi.isChecked():
                for name,rect,color,dashed in [('Signal ROI',signal,'#00bfff',False),('Background ROI',bg,'#ef75ae',True)]:
                    if rect is None or (dashed and not self.checkBox_detector_background_roi.isChecked()) or (not dashed and not self.checkBox_detector_rois.isChecked()):continue
                    t,b,l,r=rect;item=pg.PlotCurveItem([l,r,r,l,l],[t,t,b,b,t],pen=pg.mkPen(color,width=1.5,style=QtCore.Qt.DashLine if dashed else QtCore.Qt.SolidLine))
                    self.graphicsView_SFM_detectorImage.addItem(item)
                    if dashed:self.roi_draw_bkg=item
                    else:self.roi_draw=item
            profile=image[signal[0]:signal[1]].sum(axis=0);self.graphicsView_SFM_detectorImage_roi.clear();self.graphicsView_SFM_detectorImage_roi.plot(np.arange(len(profile)),profile,pen=pg.mkPen('k',width=1.5))
            for col in (signal[2:] if self.checkBox_detector_rois.isChecked() else []):self.graphicsView_SFM_detectorImage_roi.addItem(pg.InfiniteLine(pos=col,angle=90,pen=pg.mkPen('#00bfff')))
            if bg is not None and self.checkBox_detector_background_roi.isChecked():
                for col in bg[2:]:self.graphicsView_SFM_detectorImage_roi.addItem(pg.InfiniteLine(pos=col,angle=90,pen=pg.mkPen('#ef75ae',style=QtCore.Qt.DashLine)))
            if fresh:self._reset_detector_view()
            self._detector_view_signature=signature;self._detector_last_drawn_frame=(self.SFM_FILE,pol,idx)
            sender=self.sender()
            if sender is not None and sender.objectName()=='pushButton_SFM_detectorImage_showIntegratedRoi':
                self.graphicsView_SFM_detectorImage_roi.setVisible(bool(self.trigger_showDetInt));self.trigger_showDetInt=not self.trigger_showDetInt
        except Exception as ex:self.statusbar.showMessage('Error: detector image: '+str(ex))

    def _load_summary_v141(self,data_file,summary_file):
        snapshot=self._snapshot_recipe_ui();success=False
        self._summary_restore_depth+=1
        try:
            results=self._load_summary_v140(data_file,summary_file)
            recipe=self._loaded_recipe['recipe'];view=recipe.get('display',{})
            recorded_bg=_recipe_background_rect(recipe['channels'][0])
            if recorded_bg is None:
                candidate=view.get('background_detector_roi')
                if isinstance(candidate,list) and len(candidate)==4:
                    _validate_roi(candidate,self._detector_shape(),'Displayed background ROI')
                    if _rectangles_overlap(self._signal_detector_roi(),candidate):raise ValueError('Displayed signal/background ROIs overlap in summary.')
                    self._set_background_rectangle(candidate);recorded_bg=candidate
            if recorded_bg is not None:
                follow=bool(view.get('background_follow_signal_height',recorded_bg[:2]==self._signal_detector_roi()[:2]))
                if follow and recorded_bg[:2]!=self._signal_detector_roi()[:2]:raise ValueError('Summary links background rows that differ from signal rows.')
                with QtCore.QSignalBlocker(self.checkBox_background_follow_signal_y):self.checkBox_background_follow_signal_y.setChecked(follow)
            # Old summaries record numerical reduction settings, but their
            # display used the earlier pixel-angle sign. Use the corrected
            # normal direction unless an explicit new sign is recorded.
            if view.get('pixel_angle_sign')==1:
                with QtCore.QSignalBlocker(self.checkBox_SFM_2Dmap_flip):self.checkBox_SFM_2Dmap_flip.setChecked(not bool(view.get('flip',False)))
            self._background_manual=True;self._background_height_changed(redraw=False)
            bg=self._background_detector_roi();self._last_valid_roi_state=(self._signal_detector_roi(),bg,self.checkBox_background_follow_signal_y.isChecked())
            if self.SFM_FILE:self._background_by_file[os.path.abspath(self.SFM_FILE)]=(bg,self.checkBox_background_follow_signal_y.isChecked(),True)
            success=True
            return results
        except Exception:
            self._restore_recipe_ui(snapshot)
            raise
        finally:
            self._summary_restore_depth-=1
            if self._summary_restore_depth==0:
                self._detector_view_signature=None;self._map_view_signature=None;self._map_reset_requested=True;self._mesh_state=None;self._clear_map_scene()
                self.f_SFM_detectorImage_draw();self.f_SFM_2Dmap_draw()
                if success and 'pixel_angle_sign' not in view:self.statusbar.showMessage('Reduction reproduced and verified. Angle/Q maps use the corrected detector direction; this older summary did not record it.')


    def _setup_v142_ui(self):
        self._ui_v142_ready=False;self._detector_fit_pending=False
        self._setup_v141_ui()
        self.comboBox_curvature_convention=_ManualChoice(self.tab_instrumentSettings)
        self.comboBox_curvature_convention.addItem('Curvature (rad; existing convention)','radians')
        self.comboBox_curvature_convention.addItem('Angular shear (degrees/pixel)','angular')
        self.lineEdit_curvature_reference=_PrecisionLineEdit();self.lineEdit_curvature_reference.setPlaceholderText('Auto (median increment)');self.lineEdit_curvature_reference.setToolTip('First usable channel: signed median nonzero increment; exactly regular scans use their native step. Optional signed override. No resampling of the angle grid.')
        self.lineEdit_curvature_gap=QtWidgets.QLineEdit();self.lineEdit_curvature_gap.setPlaceholderText('Optional; degrees');self.lineEdit_curvature_gap.setToolTip('Do not interpolate across larger adjacent angular intervals. Blank permits recorded intervals; repeats, reversals and known missing frames still split runs.')
        form=self.tab_instrumentSettings.layout()
        form.addRow('Curvature convention',self.comboBox_curvature_convention)
        self.button_curvature_advanced,self.panel_curvature_advanced=_advanced_curvature_panel(self.tab_instrumentSettings,form,[(
            'Reference step (signed deg)',self.lineEdit_curvature_reference),('Maximum interpolation gap (deg)',self.lineEdit_curvature_gap)])
        self._curvature_previous_convention='radians';self._curvature_roundtrip=None
        self.lineEdit_instrument_sampleCurvature.setToolTip('A converted value is displayed to six decimals. Calculations and summaries retain the full float; editing replaces it.')
        for edit in (self.lineEdit_curvature_reference,self.lineEdit_curvature_gap):edit.textChanged.connect(self._update_curvature_advanced_indicator)
        self.comboBox_curvature_convention.currentIndexChanged.connect(self._curvature_convention_changed)
        self.lineEdit_curvature_reference.editingFinished.connect(lambda:self.lineEdit_curvature_reference.formatExactValue(3))
        for edit in (self.lineEdit_curvature_reference,self.lineEdit_curvature_gap):edit.editingFinished.connect(self._curvature_controls_changed)
        self._update_curvature_labels()
        # Keep hidden storage for authenticated older recipes. Ordinary
        # reductions always read recorded slit arrays and the fixed profile.
        form=self.tab_instrumentSettings.layout()
        for widget in (self.lineEdit_instrument_s1Override,self.lineEdit_instrument_s2Override,self.lineEdit_instrument_detectorWidth,self.lineEdit_instrument_detectorOffset):
            label=form.labelForField(widget)
            if label is not None:label.hide()
            widget.setReadOnly(True);widget.hide()
        self.label_instrument_recorded_inputs=QtWidgets.QLabel('Slit openings: recorded file values. Detector active width: '+str(_DETECTOR_ACTIVE_WIDTH_MM)+' mm (instrument constant).',self.tab_instrumentSettings)
        self.label_instrument_recorded_inputs.setWordWrap(True);form.addRow(self.label_instrument_recorded_inputs)
        image_box=self.graphicsView_SFM_detectorImage.getView().getViewBox()
        image_box.setXLink(None)
        self.graphicsView_SFM_detectorImage_roi.getViewBox().setXLink(None)
        image_box.sigXRangeChanged.connect(self._sync_detector_profile_link)
        image_box.sigResized.connect(self._sync_detector_profile_link)
        self._detector_fit_timer=QtCore.QTimer(self);self._detector_fit_timer.setSingleShot(True);self._detector_fit_timer.timeout.connect(self._fit_detector_image_view)
        self._detector_fit_filter=_DetectorImageFitFilter(self)
        self.graphicsView_SFM_detectorImage.installEventFilter(self._detector_fit_filter)
        self.tab_SFM_detectorImage.installEventFilter(self._detector_fit_filter)
        self.comboBox_2D_renderer.currentIndexChanged.connect(self._update_map_axes_availability)
        self._detector_drag_timer=QtCore.QTimer(self);self._detector_drag_timer.setSingleShot(True);self._detector_drag_timer.timeout.connect(self._draw_detector_pending)
        self._detector_last_angle_key=None;self._detector_last_drawn_frame=None
        self.horizontalSlider_SFM_detectorImage_index.sliderReleased.connect(self._draw_detector_pending)
        self._ui_v142_ready=True;self._update_map_axes_availability()
        self._fit_workspace_minimum()

    def _update_curvature_labels(self):
        angular=self.comboBox_curvature_convention.currentData()=='angular'
        self.label_instrument_sampleCurvature.setText('Angular shear (deg/pixel)' if angular else 'Empirical curvature (rad)')
        # The reference does not affect direct shear, but may be edited for conversion.
        self.lineEdit_curvature_reference.setEnabled(True)
        self._curvature_previous_convention=self.comboBox_curvature_convention.currentData()
        self._update_curvature_advanced_indicator()

    def _update_curvature_advanced_indicator(self,*args):
        custom=bool(self.lineEdit_curvature_reference.text().strip() or self.lineEdit_curvature_gap.text().strip())
        self.button_curvature_advanced.setText('Advanced curvature settings'+(' (custom values active)' if custom else ''))

    def _curvature_conversion_reference(self):
        edit=self.lineEdit_curvature_reference
        if edit.text().strip():return edit.exactValue()
        dataset=getattr(self,'dataset',None)
        if dataset is not None:
            if dataset.curvature_mode=='individual':
                if dataset.curvature_reference_step is not None:return dataset.curvature_reference_step
                return next((step for source in dataset.sources for c in source['channels'].values() if (step:=_reference_angle_step(c['theta'])) is not None),None)
            # Pool mode applies shear on the native groups, not exported wider bins.
            for pol,c in dataset.channels.items():
                theta=c['theta'];groups=_aggregate_groups(theta,_AGGREGATE_GRID_TOL)
                original=dataset.sources[0]['channels'][pol]['theta']
                if len(original)>1 and original[1]<original[0]:groups=groups[::-1]
                step=_reference_angle_step(theta[np.array([g[0] for g in groups],dtype=int)])
                if step is not None:return step
            return None
        return next((step for r in self._sfm_results if (step:=_reference_angle_step(r['theta_raw'])) is not None),None)

    def _curvature_convention_changed(self,*args):
        mode=self.comboBox_curvature_convention.currentData()
        previous=self._curvature_previous_convention
        if mode!=previous and not self._summary_restore_depth:
            try:
                edit=self.lineEdit_instrument_sampleCurvature;value=edit.exactValue()
                ref=self._curvature_conversion_reference()
                if previous=='radians':_checked_curvature(value)
                if value and (ref is None or not np.isfinite(ref) or ref==0):raise ValueError('No reference step available.')
                pair=self._curvature_roundtrip
                if pair is not None and pair[0]==ref and value==pair[1][previous]:
                    equivalent=pair[1][mode]
                else:
                    equivalent=float(0. if value==0 else ref*np.tan(value) if mode=='angular' else np.arctan(value/ref))
                    pair=(ref,{previous:value,mode:equivalent})
                if mode=='radians':_checked_curvature(equivalent)
                edit.setExactValue(equivalent,6)
                self._curvature_roundtrip=pair
            except (ValueError,TypeError):
                with QtCore.QSignalBlocker(self.comboBox_curvature_convention):self.comboBox_curvature_convention.setCurrentIndex(self.comboBox_curvature_convention.findData(previous))
                self.statusbar.showMessage('Cannot convert curvature. Check the value and reference step in Advanced curvature settings; set zero if no reference is available.')
                return
        self._update_curvature_labels()
        self._curvature_controls_changed()

    def _curvature_controls_changed(self,*args):
        self._update_curvature_advanced_indicator()
        if not self._summary_restore_depth:
            self.f_SFM_reflectivityPreview_load();self.f_SFM_2Dmap_draw()

    def _preview_load_v142(self, *args):
        if getattr(self, '_reduction_busy', False):
            return
        self._reduction_busy = True
        self._sfm_valid = False
        self._sfm_results = []
        self.SFM_export_Qz, self.SFM_export_I, self.SFM_export_dI, self.SFM_export_resolution = [], [], [], []
        self.SFM_export_pols, self.SFM_export_indices, self.SFM_preview_skipped = [], [], []
        self.graphicsView_SFM_reflectivityPreview.getPlotItem().clear()
        try:
            if not self.comboBox_SFM_scan.currentText():
                return
            self.statusbar.clearMessage()
            if not self._validate_sfm_nonoverlapping_rois(show_dialog=False):
                return
            settings = self._read_reduction_settings(True)
            for i in range(self.tableWidget_scans.rowCount()):
                if self.tableWidget_scans.item(i, 0).text() == self.comboBox_SFM_scan.currentText():
                    self.SFM_FILE = self.tableWidget_scans.item(i, 2).text()
                    break
            if settings['direct_beam']:
                self.f_DB_analaze()
                if getattr(self, '_db_error', ''):
                    raise ValueError(self._db_error)
            self.SFM_DB_FILE = self.comboBox_SFM_DB.currentText()
            results = self._compute_scan_reduction(self.SFM_FILE, settings, True, self.SFM_DB_FILE)
            self._sfm_results = results
            self.SFM_curvature_valid_masks = {}
            self.SFM_curvature_partial_rows = {}
            for pol in ['uu', 'du', 'ud', 'dd']:
                setattr(self, 'SFM_psd'+pol.upper(), [])
            all_unsupported = set()
            for r in results:
                pol, mask, core = r['pol'], r['mask'], r['core']
                setattr(self, 'SFM_psd'+pol.upper(), core['count_image'])
                self.SFM_curvature_valid_masks[pol] = core['validity']
                rows = np.flatnonzero(~core['full_support']).tolist()
                all_unsupported.update(rows)
                self.SFM_curvature_partial_rows[pol] = [(i, 'incomplete required ROI support') for i in rows]
                self.SFM_export_pols.append(pol)
                self.SFM_export_Qz.append(r['q'][mask].tolist())
                self.SFM_export_I.append(r['y'][mask].tolist())
                self.SFM_export_dI.append(np.sqrt(np.maximum(0., np.diag(r['covariance'])[mask])).tolist())
                self.SFM_export_resolution.append(r['resolution'][mask].tolist())
                self.SFM_export_indices.append(np.flatnonzero(mask).tolist())
                self.SFM_preview_skipped.append([(i, 'row selection / support / physical-angle policy') for i in np.flatnonzero(~mask)])
                self._plot_sfm_result(r)
            self.th_list = results[0]['theta_raw'].tolist()
            self.tth_list = results[0]['tth'].tolist()
            self.s1hg_list, self.s2hg_list = results[0]['s1'], results[0]['s2']
            self.SFMFileAlreadyAnalized = self.SFM_FILE
            info = _unsupported_edge_trim_recommendation(sorted(all_unsupported), max(r['n'] for r in results))
            info.update(applied=_curvature_active(settings), curvature_rad=settings['curvature'], angular_curvature=results[0]['core'].get('angular_curvature'),
                        method='column-wise float64 interpolation, original-exposure rate and full covariance',
                        geometry='theta source = theta target - shear*(x-x_c)' if results[0]['core'].get('angular_curvature') is not None else 'd(x)=(x-x_c)*tan(kappa); corrected(j,x)=raw(j-d(x),x)',
                        reference_x=results[0]['core']['reference_x'],
                        boundary_policy='NaN/support masks; primary export excludes incomplete required ROIs unless explicitly enabled',
                        unsupported_cells=sum(int(np.sum(~r['core']['validity'])) for r in results),
                        unsupported_rows=sorted(all_unsupported), windows=[])
            self.SFM_curvature_info = info
            self._sfm_valid = True
            ref=self._curvature_conversion_reference()
            self.lineEdit_curvature_reference.setPlaceholderText('Auto (median increment)' if ref is None else f'Auto: {ref:.3f} deg')
            self.lineEdit_curvature_reference.setToolTip('Signed reference step: '+('unavailable' if ref is None else repr(float(ref))+' deg (full precision)')+'. Optional override; angles are not rounded or resampled.')
            if all_unsupported:
                self._show_curvature_unsupported_cells_warning(info)
        except Exception as ex:
            self._sfm_results = []
            self.statusbar.showMessage('Error: '+str(ex))
        finally:
            self._reduction_busy = False

    def _clear_gui_v142(self):
        self._clear_map_scene();self._background_by_file.clear();self._background_manual=False;self._locked_background=None;self._last_valid_roi_state=None;self._roi_file_key='';self._detector_view_signature=None;self._map_view_signature=None;self._map_reset_requested=True;self._mesh_state=None;self._mesh_drag=None
        self._clear_v140()
        self._clear_image_overlays(self.graphicsView_SFM_detectorImage);self._mesh_canvas.figure.clear();self._mesh_canvas.draw_idle()

    def open_aggregation_window(self,*args):
        window=AggregationWindow();window.setAttribute(QtCore.Qt.WA_DeleteOnClose,True)
        # A fresh aggregation gets the current calibrated/reduction inputs.
        # The first raw file supplies the initial detector rectangle.
        try:
            settings=self._read_reduction_settings(True)
            window._apply_recipe_widgets({'settings':settings,'roi':window._signal_detector_roi(),'background_roi':None})
        except (ValueError,TypeError,AttributeError) as ex:
            window.statusbar.showMessage('Opened with default settings. Current main-window inputs could not be copied: '+str(ex))
        self._aggregation_windows.append(window);window.show();return window

    def _load_summary_v142(self,data_file,summary_file):
        results=self._load_summary_v141(data_file,summary_file)
        self._update_map_axes_availability()
        view=self._loaded_recipe['recipe'].get('display',{})
        if view.get('axes')=='Pixel vs. Theta' and view.get('renderer')=='Existing view':
            self.statusbar.showMessage('Reduction reproduced and verified. Pixel vs. Theta was moved to Mesh (pcolormesh), its supported renderer.')
        return results

class AggregationWindow(GUI):
    def __init__(self):
        self._is_aggregate_window=True;self.dataset=None;self._aggregate_pending=True;self._aggregate_recipe=None;self._aggregate_recorded_settings=None;self._aggregate_busy=False
        super().__init__();self.setWindowTitle('pySAred EH '+EH_VERSION+' — Combine raw scans')
        self.tab_aggregate_inputs=QtWidgets.QWidget();layout=QtWidgets.QVBoxLayout(self.tab_aggregate_inputs)
        self.label_aggregate_status=QtWidgets.QLabel('Select original raw files. Validation checks recorded configuration. Confirm the common physical sample state separately.');self.label_aggregate_status.setWordWrap(True);layout.addWidget(self.label_aggregate_status)
        buttons=QtWidgets.QHBoxLayout();self.button_add_sources=QtWidgets.QPushButton('Add files…');self.button_remove_sources=QtWidgets.QPushButton('Remove selected');self.button_conditions=QtWidgets.QPushButton('Conditions…');self.button_build_aggregate=QtWidgets.QPushButton('Validate and build')
        for button in (self.button_add_sources,self.button_remove_sources,self.button_conditions,self.button_build_aggregate):buttons.addWidget(button)
        layout.addLayout(buttons)
        self.table_aggregate_sources=QtWidgets.QTableWidget(0,4);self.table_aggregate_sources.setHorizontalHeaderLabels(['Use','Raw file','Status','Details']);self.table_aggregate_sources.horizontalHeader().setSectionResizeMode(1,QtWidgets.QHeaderView.ResizeToContents);self.table_aggregate_sources.horizontalHeader().setSectionResizeMode(3,QtWidgets.QHeaderView.Stretch);self.table_aggregate_sources.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows);self.table_aggregate_sources.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers);layout.addWidget(self.table_aggregate_sources,1)
        self.button_compare_sources=QtWidgets.QPushButton('Inspect individual and combined reductions…');self.button_compare_sources.clicked.connect(self._compare_aggregate_sources);layout.addWidget(self.button_compare_sources)
        form=QtWidgets.QFormLayout();form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows);self.lineEdit_aggregate_name=QtWidgets.QLineEdit('combined_scans');self.comboBox_aggregate_mode=QtWidgets.QComboBox();self.comboBox_aggregate_mode.addItems(['Infer channel set','NR','NSF','PNR'])
        self.lineEdit_aggregate_epsilon=QtWidgets.QLineEdit('0.00000001');self.checkBox_aggregate_rebin=QtWidgets.QCheckBox('Optional wider angle bins');self.lineEdit_aggregate_bin=QtWidgets.QLineEdit('0.01');self.lineEdit_aggregate_bin.setEnabled(False)
        self.label_aggregate_qepsilon=QtWidgets.QLabel();self.label_aggregate_qepsilon.setWordWrap(True)
        form.addRow('Output name',self.lineEdit_aggregate_name);form.addRow('Acquisition mode (confirm apparatus)',self.comboBox_aggregate_mode);form.addRow('Near-coincident epsilon, theta (deg)',self.lineEdit_aggregate_epsilon);form.addRow(self.label_aggregate_qepsilon)
        binrow=QtWidgets.QHBoxLayout();binrow.addWidget(self.checkBox_aggregate_rebin);binrow.addWidget(self.lineEdit_aggregate_bin);form.addRow('Bin width in recorded theta (deg)',binrow);layout.addLayout(form)
        self.checkBox_aggregate_state=QtWidgets.QCheckBox('Confirm same sample/state and actual apparatus configuration');self.checkBox_aggregate_state.setToolTip('Recorded flipper states alone do not establish whether the polarizing apparatus was used.');layout.addWidget(self.checkBox_aggregate_state)
        self.lineEdit_aggregate_state=QtWidgets.QLineEdit();self.lineEdit_aggregate_state.setPlaceholderText('Describe common state, for example sample ID, temperature, field, humidity and history');layout.addWidget(self.lineEdit_aggregate_state)
        note=QtWidgets.QLabel('Keep original measurements and document exclusions. Combining data must not conceal changes in the sample or systematic disagreement. No automatic intensity rescaling, outlier removal or pixel registration is performed.');note.setWordWrap(True);layout.addWidget(note)
        # Keep the conditions and declaration reachable on smaller screens.
        self._aggregate_inputs_content=self.tab_aggregate_inputs
        self.tab_aggregate_inputs=QtWidgets.QScrollArea();self.tab_aggregate_inputs.setWidgetResizable(True);self.tab_aggregate_inputs.setMinimumSize(0,0);self.tab_aggregate_inputs.setWidget(self._aggregate_inputs_content)
        self.tabWidget_SFM.insertTab(0,self.tab_aggregate_inputs,'Files and conditions');self.tabWidget_SFM.setCurrentWidget(self.tab_aggregate_inputs)
        self.button_add_sources.clicked.connect(self._select_aggregate_files);self.button_remove_sources.clicked.connect(self._remove_aggregate_files);self.button_conditions.clicked.connect(self._show_aggregate_conditions);self.button_build_aggregate.clicked.connect(self.build_aggregation)
        self.table_aggregate_sources.itemChanged.connect(self._invalidate_aggregation)
        self.checkBox_aggregate_rebin.toggled.connect(self.lineEdit_aggregate_bin.setEnabled)
        for widget in (self.lineEdit_aggregate_epsilon,self.lineEdit_aggregate_bin,self.lineEdit_aggregate_state):widget.textChanged.connect(self._invalidate_aggregation)
        self.checkBox_aggregate_rebin.toggled.connect(self._invalidate_aggregation);self.comboBox_aggregate_mode.currentIndexChanged.connect(self._invalidate_aggregation);self.checkBox_aggregate_state.toggled.connect(self._invalidate_aggregation)
        self.lineEdit_aggregate_epsilon.textChanged.connect(self._update_q_epsilon);self.lineEdit_instrument_wavelength.textChanged.connect(self._update_q_epsilon)
        self.pushButton_reduceAll.setVisible(False);self.pushButton_deleteScans.setEnabled(False);self.tableWidget_scans.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.pushButton_importScans.clicked.disconnect();self.pushButton_importScans.setText('Add source files…');self.pushButton_importScans.clicked.connect(self._select_aggregate_files)
        self._aggregate_reduce_label=self.label_h5Scans.text();self.label_h5Scans.setText('Combined virtual data');self.pushButton_reduceSFM.setText('Reduce combined')
        self._update_q_epsilon();self._set_aggregation_enabled(False)
        self.comboBox_aggregate_curvature=QtWidgets.QComboBox();self.comboBox_aggregate_curvature.addItems(['Pool raw counts, then correct (matching grids)','Correct each scan, then combine valid points'])
        self.lineEdit_aggregate_reference_step=_PrecisionLineEdit();self.lineEdit_aggregate_reference_step.setPlaceholderText('auto: first usable native scan')
        form.addRow('Curvature treatment',self.comboBox_aggregate_curvature)
        self.button_aggregate_curvature_advanced,self.panel_aggregate_curvature_advanced=_advanced_curvature_panel(self._aggregate_inputs_content,form,[('Reference theta step (signed deg)',self.lineEdit_aggregate_reference_step)],'Advanced reference step')
        self.label_aggregate_curvature=QtWidgets.QLabel('The shared value is the Curvature entry in Instrument. In individual mode it refers to the reference angle step. Blank file overrides use its angular shear. Nonblank overrides are native values for that file. Only fully supported corrected points are combined. Detector image remains raw. The 2D map and monitor table describe the usable combined targets.');self.label_aggregate_curvature.setWordWrap(True);form.addRow(self.label_aggregate_curvature)
        self.table_aggregate_sources.setColumnCount(6);self.table_aggregate_sources.setHorizontalHeaderLabels(['Use','Raw file','Status','Details','Native override','Applied native value'])
        self.table_aggregate_sources.setColumnWidth(0,40)
        for col in (2,4,5):self.table_aggregate_sources.horizontalHeader().setSectionResizeMode(col,QtWidgets.QHeaderView.ResizeToContents)
        self.table_aggregate_sources.horizontalHeaderItem(4).setToolTip('Optional native curvature override. Blank uses the shared value converted for this scan.')
        self.table_aggregate_sources.setEditTriggers(QtWidgets.QAbstractItemView.DoubleClicked|QtWidgets.QAbstractItemView.EditKeyPressed)
        self.comboBox_aggregate_curvature.currentIndexChanged.connect(self._curvature_mode_changed);self.lineEdit_aggregate_reference_step.textChanged.connect(self._invalidate_aggregation);self.lineEdit_aggregate_reference_step.editingFinished.connect(lambda:self.lineEdit_aggregate_reference_step.formatExactValue(3))
        self._curvature_mode_changed()

    def _curvature_mode_changed(self,*args):
        individual=self.comboBox_aggregate_curvature.currentIndex()==1
        self.lineEdit_aggregate_reference_step.setEnabled(individual)
        self.button_aggregate_curvature_advanced.setEnabled(individual)
        for col in (4,5):self.table_aggregate_sources.setColumnHidden(col,not individual)
        self.checkBox_export_includePartial.setEnabled(not individual)
        self.checkBox_export_includePartial.setToolTip('Individual mode always excludes incomplete source targets. The provisional setting is used only in the original single-file/raw-pooling modes.')
        if not self._summary_restore_depth:self._invalidate_aggregation()

    def _curvature_options(self,paths):
        if self.comboBox_aggregate_curvature.currentIndex()==0:return {}
        overrides={}
        for row in range(self.table_aggregate_sources.rowCount()):
            path=self.table_aggregate_sources.item(row,1).data(QtCore.Qt.UserRole);item=self.table_aggregate_sources.item(row,4)
            if path in paths and item is not None and item.text().strip():overrides[path]=_checked_curvature(item.text())
        text=self.lineEdit_aggregate_reference_step.text().strip()
        return dict(curvature_mode='individual',curvature_reference_step=None if not text else self.lineEdit_aggregate_reference_step.exactValue(),curvature_overrides=overrides)

    def _show_curvature_plan(self,plan):
        if self.dataset is None or self.dataset.curvature_mode!='individual':return
        bypath={s['path']:s for s in self.dataset.sources}
        with QtCore.QSignalBlocker(self.table_aggregate_sources):
            for row in range(self.table_aggregate_sources.rowCount()):
                source=bypath.get(self.table_aggregate_sources.item(row,1).data(QtCore.Qt.UserRole))
                if source is not None:
                    details=plan['sources'][source['sha256']];values=[v['native_curvature'] for v in details.values()];text=format(values[0],'.9g') if all(np.isclose(v,values[0],rtol=0,atol=1e-12) for v in values) else 'By channel (hover)';self.table_aggregate_sources.item(row,5).setText(text);self.table_aggregate_sources.item(row,5).setToolTip(_json.dumps(details,indent=2))
        ref=plan['reference_theta_step_deg'];self.lineEdit_aggregate_reference_step.setToolTip('Resolved reference step: '+str(ref)+' deg. Shared values are converted with tan(k_native)=tan(k_shared)*reference_step/native_step. Native overrides bypass this conversion.')
        if ref is not None and not self.lineEdit_aggregate_reference_step.text().strip():
            self.lineEdit_aggregate_reference_step.setExactValue(ref,3)

    def _set_aggregation_enabled(self,enabled):
        for index in range(1,self.tabWidget_SFM.count()):self.tabWidget_SFM.setTabEnabled(index,bool(enabled))
        self.pushButton_reduceSFM.setEnabled(bool(enabled))
        if hasattr(self,'button_compare_sources'):self.button_compare_sources.setEnabled(bool(enabled))

    def _update_q_epsilon(self,*args):
        if not hasattr(self,'label_aggregate_qepsilon'):return
        try:
            epsilon=float(self.lineEdit_aggregate_epsilon.text());wavelength=float(self.lineEdit_instrument_wavelength.text())
            if wavelength<=0 or not 0<=epsilon<=_AGGREGATE_MAX_EPSILON_DEG:raise ValueError()
            self.label_aggregate_qepsilon.setText('Hard limit: 0.0006 deg. At this wavelength the selected epsilon is about '+format(4*np.pi/wavelength*np.deg2rad(epsilon),'.6g')+' Å⁻¹ near zero angle. Exact Q conversion uses each native angle.')
        except ValueError:self.label_aggregate_qepsilon.setText('Enter finite epsilon from 0 to 0.0006 degrees and a positive wavelength.')

    def _invalidate_aggregation(self,*args):
        if self._aggregate_busy:return
        if self.table_aggregate_sources.columnCount()>=6:
            with QtCore.QSignalBlocker(self.table_aggregate_sources):
                for row in range(self.table_aggregate_sources.rowCount()):
                    item=self.table_aggregate_sources.item(row,5)
                    if item is not None:item.setText('')
        self._aggregate_pending=True;self._sfm_valid=False;self._sfm_results=[];self._set_aggregation_enabled(False)
        self.label_aggregate_status.setText('Selection or combination settings changed. Validate and build before reducing.');self._aggregate_recipe=None;self._aggregate_recorded_settings=None

    def _select_aggregate_files(self):
        files,_=QtWidgets.QFileDialog.getOpenFileNames(self,'Select original raw scans',self.dir_current,'Raw files (*.h5 *.nxs)')
        self.add_aggregate_files(files)

    def add_aggregate_files(self,files):
        known={self.table_aggregate_sources.item(i,1).data(QtCore.Qt.UserRole) for i in range(self.table_aggregate_sources.rowCount())}
        with QtCore.QSignalBlocker(self.table_aggregate_sources):
            for path in files:
                path=os.path.abspath(path)
                if path in known:continue
                row=self.table_aggregate_sources.rowCount();self.table_aggregate_sources.insertRow(row)
                check=QtWidgets.QTableWidgetItem();check.setFlags(QtCore.Qt.ItemIsUserCheckable|QtCore.Qt.ItemIsEnabled|QtCore.Qt.ItemIsSelectable);check.setCheckState(QtCore.Qt.Checked)
                name=QtWidgets.QTableWidgetItem(os.path.basename(path));name.setData(QtCore.Qt.UserRole,path);name.setToolTip(path)
                items=(check,name,QtWidgets.QTableWidgetItem('Not checked'),QtWidgets.QTableWidgetItem(''),QtWidgets.QTableWidgetItem(''),QtWidgets.QTableWidgetItem(''))
                for col,item in enumerate(items):
                    if col!=4:item.setFlags(item.flags()&~QtCore.Qt.ItemIsEditable)
                    self.table_aggregate_sources.setItem(row,col,item)
                known.add(path)
        if files:self._invalidate_aggregation()

    def _remove_aggregate_files(self):
        for row in sorted({v.row() for v in self.table_aggregate_sources.selectedIndexes()},reverse=True):self.table_aggregate_sources.removeRow(row)
        self._invalidate_aggregation()

    def _show_aggregate_conditions(self):
        text=('Automatic checks\n'
              'Compatible raw-file family, instrument, channel set, detector dimensions and required schema.\n'
              'Recorded static optics and wavelength must agree where available. Collimation and theta/2theta tracking must agree within each combined group. Different slit openings are not averaged.\n'
              'Every selected exposure must be recorded and positive. Acquired zero-count frames remain data. Duplicate contents/acquisition identities and changed source files are rejected.\n'
              'Raw-pooling curvature requires matching regular native grids. Individual mode corrects each native scan separately in measured angular coordinates, converts radian values using signed reference increments, and accepts explicit native file overrides. Incomplete corrected targets are excluded from both signal and denominator. Original interpolation inputs and their covariance remain intact. No extrapolation across native gaps is performed.\n\n'
              'User confirmation\n'
              'Same physical sample and unchanged state, including temperature, field, humidity, orientation, illumination and history. Actual NR/NSF/PNR apparatus configuration must be confirmed when not reliably recorded. Review unrecorded or varying environment values and the overlap agreement.\n'
              'Document exclusions. Do not combine to conceal physical changes or systematic differences. No automatic scale matching or outlier rejection is used.\n\n'
              'The union of all occupied bins is retained. Every acquired source/channel/raw-frame contributes once. Later reduction support and export filters are recorded separately. Near-coincident means within epsilon, not zero instrumental resolution.')
        dialog=QtWidgets.QDialog(self);dialog.setWindowTitle('Conditions for combining raw scans');layout=QtWidgets.QVBoxLayout(dialog);edit=QtWidgets.QPlainTextEdit();edit.setReadOnly(True);edit.setPlainText(text);layout.addWidget(edit);close=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close);close.rejected.connect(dialog.reject);layout.addWidget(close);dialog.resize(720,580);dialog.exec()

    def _aggregate_validation_progress(self,path):
        self.label_aggregate_status.setText('Checking '+os.path.basename(path)+'…');QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)

    def _update_validation_table(self,report):
        bypath={r['path']:r for r in report}
        with QtCore.QSignalBlocker(self.table_aggregate_sources):
            for row in range(self.table_aggregate_sources.rowCount()):
                path=self.table_aggregate_sources.item(row,1).data(QtCore.Qt.UserRole);r=bypath.get(path)
                if r is None:status='Not selected';details='Excluded by user'
                else:status=r['status'].capitalize();details='; '.join(r['reasons']+r.get('notes',[]))
                self.table_aggregate_sources.item(row,2).setText(status);self.table_aggregate_sources.item(row,3).setText(details)
                self.table_aggregate_sources.item(row,3).setToolTip(details)

    def build_aggregation(self,*args):
        try:return self._build_aggregation_checked()
        except Exception as ex:
            if isinstance(ex,AggregateValidationError):self._update_validation_table(ex.report)
            self.label_aggregate_status.setText('Not built: '+str(ex));self.statusbar.showMessage('Error: '+str(ex));return None

    def _build_aggregation_checked(self):
        if self._aggregate_busy:return None
        paths=[];selection=[]
        for row in range(self.table_aggregate_sources.rowCount()):
            path=self.table_aggregate_sources.item(row,1).data(QtCore.Qt.UserRole);selected=self.table_aggregate_sources.item(row,0).checkState()==QtCore.Qt.Checked
            selection.append(dict(path=path,selected=selected,status=self.table_aggregate_sources.item(row,2).text(),reason=self.table_aggregate_sources.item(row,3).text()))
            if selected:paths.append(path)
        if not paths:raise ValueError('Select at least one original raw file.')
        if not self.checkBox_aggregate_state.isChecked() or not self.lineEdit_aggregate_state.text().strip():raise ValueError('Confirm and describe the common sample state and apparatus configuration.')
        epsilon=float(self.lineEdit_aggregate_epsilon.text());width=float(self.lineEdit_aggregate_bin.text()) if self.checkBox_aggregate_rebin.isChecked() else None
        mode=None if self.comboBox_aggregate_mode.currentIndex()==0 else self.comboBox_aggregate_mode.currentText()
        self._aggregate_busy=True;self.button_build_aggregate.setEnabled(False)
        try:
            dataset=AggregateDataset(paths,self,epsilon,width,mode,self.lineEdit_aggregate_state.text().strip(),selection,**self._curvature_options(paths))
            try:
                if dataset.curvature_mode=='individual':_individual_curvature_plan(dataset,self._read_reduction_settings(True))
            except Exception:dataset.close();raise
            old=self.dataset;self._aggregate_recipe=None;self._aggregate_recorded_settings=None
            self._attach_aggregate_dataset(dataset);self._update_validation_table(dataset.report)
            if old is not None:old.close()
        finally:self._aggregate_busy=False;self.button_build_aggregate.setEnabled(True)
        counts=', '.join(p+': '+str(len(c['observations']))+' observations → '+str(len(c['groups']))+' bins' for p,c in dataset.channels.items())
        warning=' Individual native correction with full-support selection.' if dataset.curvature_mode=='individual' else ' Curvature: common regular native grid available.' if dataset.curvature_eligible else ' Curvature must be zero for this combination.'
        self.label_aggregate_status.setText('Built '+str(len(dataset.sources))+' sources. '+counts+'.'+warning+' Environment/history and apparatus configuration are user-confirmed.')
        self.f_SFM_reflectivityPreview_load();self.f_SFM_detectorImage_draw();self.f_SFM_2Dmap_draw();self.f_SFM_monitors_refresh();return dataset

    def _attach_aggregate_dataset(self,dataset,roi=None):
        self.dataset=dataset;self._aggregate_pending=False;self._sfm_valid=False;self._sfm_results=[]
        self._projection_cache.clear()
        controls=self.findChildren(QtWidgets.QLineEdit)+self.findChildren(QtWidgets.QCheckBox)+self.findChildren(QtWidgets.QComboBox);blockers=[QtCore.QSignalBlocker(w) for w in controls]
        self.SFM_FILE=dataset.path;self.tableWidget_scans.setRowCount(1)
        for col,value in enumerate(['combined_preview.h5','',dataset.path,'']):self.tableWidget_scans.setItem(0,col,QtWidgets.QTableWidgetItem(value))
        self.comboBox_SFM_scan.clear();self.comboBox_SFM_scan.addItem('combined_preview.h5')
        for combo in (self.comboBox_SFM_detectorImage_polarisation,self.comboBox_SFM_2Dmap_polarisation):combo.clear();combo.addItems(list(dataset.channels))
        roi=dataset.sources[0]['roi'] if roi is None else roi
        for widget,value in zip((self.lineEdit_SFM_detectorImage_roiY_top,self.lineEdit_SFM_detectorImage_roiY_bottom,self.lineEdit_SFM_detectorImage_roiX_left,self.lineEdit_SFM_detectorImage_roiX_right),roi):widget.setText(str(value))
        self._current_detector_shape=dataset.sources[0]['shape'];self._background_manual=False;self._suggest_background_ui(redraw=False);self._roi_file_key=dataset.path
        self.comboBox_SFM_detectorImage_incidentAngle.clear();self.comboBox_SFM_detectorImage_incidentAngle.addItem('0');self._detector_view_signature=None;self._map_view_signature=None;self._map_reset_requested=True
        del blockers;self._set_aggregation_enabled(True)
        if not self._aggregate_busy and not self._summary_restore_depth:self.f_SFM_reflectivityPreview_load();self.f_SFM_detectorImage_draw();self.f_SFM_2Dmap_draw();self.f_SFM_monitors_refresh()

    def _read_reduction_settings(self,single):
        # The common instrument profile is fixed, except recorded values kept
        # specifically for replay of an aggregation summary.
        recorded=self._aggregate_recorded_settings
        values=((self.lineEdit_instrument_s1Override,''),(self.lineEdit_instrument_s2Override,''),(self.lineEdit_instrument_detectorWidth,str(_DETECTOR_ACTIVE_WIDTH_MM if recorded is None else recorded['detector_active_width_mm'])),(self.lineEdit_instrument_detectorOffset,'' if recorded is None else str(recorded['detector_2theta_offset_deg'])))
        for widget,value in values:
            with QtCore.QSignalBlocker(widget):widget.setText(value)
        return GUI._read_settings_v141(self,single)

    def _compute_scan_reduction(self,path,settings,single=True,db_name=''):
        if self.dataset is None or self._aggregate_pending:raise ValueError('Validate and build the current source selection first.')
        if os.path.abspath(path)!=os.path.abspath(self.dataset.path):raise ValueError('This window reduces its combined virtual dataset only.')
        report=_copy.deepcopy(self.dataset.report);bad=[]
        if settings['normalization']!='none':
            key='time' if settings['normalization']=='time' else 'm1' if settings['monitor_channel']=='Monitor1' else 'm2'
            for source in self.dataset.sources:
                if any(np.any(~np.isfinite(c[key])) or np.any(c[key]<=0) for c in source['channels'].values()):
                    reason='Selected '+('counting time' if key=='time' else settings['monitor_channel'])+' is missing/nonpositive in acquired frames.';bad.append(source['name'])
                    r=next(r for r in report if r['path']==source['path']);r['status']='rejected';r['reasons'].append(reason)
        self._update_validation_table(report)
        if bad:raise ValueError('Selected exposure unavailable in '+', '.join(bad)+'. Choose a valid recorded exposure; no frame was discarded.')
        results=_aggregate_calculate(self,self.dataset,settings,db_name)
        if results:self._show_recorded_beam_geometry(results[0]['metadata'].get('beam_geometry'))
        if self.dataset.curvature_mode=='individual':self._show_curvature_plan(results[0]['metadata']['aggregation']['curvature_plan'])
        if self._aggregate_recipe is not None:
            for r in results:
                expected=next((c for c in self._aggregate_recipe['channels'] if c['pol']==r['pol']),None);verified=False
                same=expected is not None and _normal_settings(expected['settings'])==_normal_settings(settings) and expected['roi']==r['metadata']['roi'] and _recipe_background_rect(expected)==_recipe_background_rect(r['metadata'])
                if same:
                    a=r['metadata']['aggregation']
                    if _numeric_fingerprint(r)!=expected['expected'] or a['membership_sha256']!=expected['membership_sha256'] or a['kernel_sha256']!=expected['kernel_sha256']:raise ValueError('Combined reduction verification failed for '+r['pol']+'. No reproduced output was written.')
                    if self._aggregate_recipe.get('schema_version')==2:
                        for key in ('validity_sha256','curvature_plan_sha256'):
                            if a[key] == expected[key]:
                                continue
                            if key == 'curvature_plan_sha256' and _equivalent_curvature_plan(a['curvature_plan'], expected['individual_curvature_plan']):
                                continue
                            raise ValueError('Individual correction support/plan verification failed for '+r['pol'])
                    verified=True
                r['metadata']['reproduction']=dict(verified=verified,status='Combined reduction reproduced' if verified else 'Current settings differ; new reduction',original_application=self._aggregate_recipe['application_version'])
            if all(r['metadata']['reproduction']['verified'] for r in results) and _aggregate_joint_statistics(results)['fingerprint']!=self._aggregate_recipe['joint_statistical_fingerprint']:raise ValueError('Combined joint-channel statistical verification failed.')
        return results

    def f_DB_analaze(self,*args):
        try:
            settings=self._read_reduction_settings(False);pool=getattr(self,'_saved_reference_pool',None)
            if pool:
                if any(not ref.get('aggregation_reference_model_verified',False) for ref in pool.values()):raise ValueError('Saved aggregation references lack verified monitor independence.')
            else:
                seen=set()
                for row in range(self.tableWidget_DB.rowCount()):
                    path=self.tableWidget_DB.item(row,1).text();sha=self._file_hash_cached(path)
                    if sha in seen:raise ValueError('Duplicate direct-beam contents would count the same reference observation twice.')
                    seen.add(sha)
                    with _open_scan(path) as file:
                        resolver=H5Resolver(file[list(file.keys())[0]]);pols=resolver.pol_list()
                        if settings['normalization']=='monitor' and not resolver.is_nomad_nxs():
                            origins=[]
                            for pol in pols:
                                origin,scalar=_aggregate_monitor_origin(resolver,pol if len(pols)>1 else None)
                                if scalar and len(resolver.detector_stack(pol if len(pols)>1 else None))>1:raise ValueError('A direct-beam monitor scalar cannot represent independent per-frame exposures.')
                                origins.append(origin)
                            if len(set(origins))!=len(origins):raise ValueError('This polarized direct-beam reference reuses one monitor counter across channels. Use independently recorded per-channel monitors or an unpolarized shared reference.')
            GUI.f_DB_analaze(self,*args)
            if not self._db_error:
                for ref in self._db_details.values():ref['aggregation_reference_model_verified']=True
        except Exception as ex:
            self._db_details={};self.DB_INFO={};self._db_error=str(ex);self.statusbar.showMessage('Error: '+str(ex))

    def _channel_series(self,resolver,pol,n,settings):
        if self.dataset is None or os.path.abspath(getattr(resolver,'FILE_PATH',''))!=os.path.abspath(self.dataset.path):return super()._channel_series(resolver,pol,n,settings)
        r=next((r for r in self._sfm_results if r['pol']==pol),None)
        if r is not None:return r['theta_raw'],r['tth'],r['s1'],r['s2'],r['core']['exposure']
        c=self.dataset.channels[pol];g=c['groups'];return np.array([c['theta'][v].mean() for v in g]),np.array([c['tth'][v].mean() for v in g]),np.array([c['s1'][v[0]] for v in g]),np.array([c['s2'][v[0]] for v in g]),np.ones(len(g))

    def f_SFM_detectorImage_draw(self,*args):
        if self.dataset is None or self._aggregate_pending:return
        result=super().f_SFM_detectorImage_draw(*args)
        r=next((r for r in self._sfm_results if r['pol']==self.comboBox_SFM_detectorImage_polarisation.currentText()),None)
        if r is not None:
            j=max(0,self.comboBox_SFM_detectorImage_incidentAngle.currentIndex())
            if j<len(r['aggregate_times']):self.lineEdit_SFM_detectorImage_time.setText(str(r['aggregate_times'][j]))
        return result

    def f_SFM_detectorImage_load(self):
        if self.dataset is None or self._aggregate_pending:return
        self.f_SFM_reflectivityPreview_load();self.f_SFM_detectorImage_draw();self.f_SFM_2Dmap_draw();self.f_SFM_monitors_refresh()

    def _compare_aggregate_sources(self):
        self.f_SFM_reflectivityPreview_load()
        if not self._sfm_valid:return
        try:
            settings=self._read_reduction_settings(True);individual=[]
            for source in self.dataset.sources:
                result=_aggregate_diagnostic_reduction(self,source,settings,self.SFM_DB_FILE)
                individual.append((source['name'],result))
            dialog=QtWidgets.QDialog(self);dialog.setWindowTitle('Individual and combined reductions');layout=QtWidgets.QVBoxLayout(dialog)
            note=QtWidgets.QLabel('Same reduction settings and ROIs, with no automatic rescaling or outlier removal. Different counting exposures require normalization before comparing signal levels.');note.setWordWrap(True);layout.addWidget(note)
            polbox=QtWidgets.QComboBox();polbox.addItems(list(self.dataset.channels));layout.addWidget(polbox)
            canvas=FigureCanvas(_plt.Figure());toolbar=NavigationToolbar(canvas,dialog);layout.addWidget(toolbar);layout.addWidget(canvas,1)
            def draw():
                fig=canvas.figure;fig.clear();ax=fig.add_subplot(111);pol=polbox.currentText()
                for name,results in individual:
                    r=next((r for r in results if r['pol']==pol),None)
                    if r is None:continue
                    keep=r['mask']&(r['y']>0);errors=np.sqrt(np.maximum(0,np.diag(r['covariance'])[keep]));lower=np.where(r['y'][keep]>errors,errors,0.)
                    ax.errorbar(r['q'][keep],r['y'][keep],yerr=np.array([lower,errors]),fmt='.',markersize=3,linewidth=.6,label=name)
                r=next(r for r in self._sfm_results if r['pol']==pol);keep=r['mask']&(r['y']>0)
                ax.plot(r['q'][keep],r['y'][keep],'k-',linewidth=1,label='Combined');ax.set_yscale('log');ax.set_xlabel(r'$Q_z$ ($\mathrm{\AA}^{-1}$)');ax.set_ylabel('Reduced signal');ax.legend(fontsize=8);fig.tight_layout();canvas.draw_idle()
            polbox.currentIndexChanged.connect(draw);dialog.resize(950,650);draw();dialog.exec()
        except Exception as ex:self.statusbar.showMessage('Error: individual comparison: '+str(ex))

    def f_SFM_monitors_refresh(self,*args):
        if self.dataset is None or self._aggregate_pending:return
        if not self._sfm_valid:self.f_SFM_reflectivityPreview_load()
        if not self._sfm_valid:return
        table=self.tableWidget_SFM_monitors;headers=['Virtual bin'];arrays=[]
        for r in self._sfm_results:
            pol=r['pol'];headers += [pol+' theta (deg)',pol+' Monitor1',pol+' Monitor2',pol+' time (s)',pol+' S1 (mm)',pol+' S2 (mm)',pol+' observations']
            arrays += [r['theta_raw'],r['monitor1'],r['monitor2'],r['aggregate_times'],r['s1'],r['s2'],r['aggregate_counts_per_bin']]
        rows=max(r['n'] for r in self._sfm_results);table.setRowCount(rows);table.setColumnCount(len(headers));table.setHorizontalHeaderLabels(headers)
        for i in range(rows):
            table.setItem(i,0,QtWidgets.QTableWidgetItem(str(i)))
            for col,array in enumerate(arrays,1):table.setItem(i,col,QtWidgets.QTableWidgetItem('' if i>=len(array) or not np.isfinite(array[i]) else self._format_number_compact(array[i],digits=10)))
        self.f_SFM_monitors_plot_matplotlib()

    def f_button_reduceSFM(self):
        self.f_SFM_reflectivityPreview_load()
        if not self._sfm_valid:return
        try:
            import re
            name=re.sub(r'[^A-Za-z0-9_.-]+','_',self.lineEdit_aggregate_name.text().strip()).strip('._') or 'combined_scans'
            directory=self.lineEdit_saveAt.text().strip() or self.dir_current or os.getcwd();outputs=[]
            self._aggregate_joint_filename=name+'_EH200_joint_statistics.npz' if len(self._sfm_results)>1 else None
            for r in self._sfm_results:
                r['metadata']['joint_statistics_file']=self._aggregate_joint_filename
                outputs.append(self._export_result(os.path.join(directory,name+'_'+r['pol']+'_EH200_combined.dat'),r))
            if self._aggregate_joint_filename:_write_aggregate_joint(os.path.join(directory,self._aggregate_joint_filename),self._sfm_results)
            _write_aggregate_summary(self,os.path.join(directory,name+'_EH200_aggregate_summary.txt'),self._sfm_results,outputs)
            self.statusbar.showMessage('Exported combined reduction with covariance, native membership, resolution mixture and replay summary.')
        except Exception as ex:self.statusbar.showMessage('Error: '+str(ex))

    def _forget_loaded_summary(self):
        self._aggregate_recipe=None;self._aggregate_recorded_settings=None
        return super()._forget_loaded_summary()

    def f_button_clear(self):
        if self.dataset is not None:self.dataset.close()
        self.dataset=None;self._aggregate_pending=True;self._aggregate_recipe=None;self._aggregate_recorded_settings=None
        super().f_button_clear()
        if hasattr(self,'table_aggregate_sources'):self.table_aggregate_sources.setRowCount(0);self._set_aggregation_enabled(False);self.tabWidget_SFM.setCurrentWidget(self.tab_aggregate_inputs)

    def closeEvent(self,event):
        if self._aggregate_busy:event.ignore();return
        if self.dataset is not None:self.dataset.close();self.dataset=None
        super().closeEvent(event)

    def load_aggregate_summary(self,summary_file,paths=None):
        recipe=_read_aggregate_recipe(summary_file)
        if recipe is None:raise ValueError('Select a complete aggregation summary.')
        descriptor=recipe['aggregation'];sources=descriptor['selected_sources'];candidates=[]
        if paths is None:
            for source in sources:
                # Never follow an absolute path supplied by a saved recipe.
                try:
                    path = _local_file(os.path.dirname(os.path.abspath(summary_file)), source['name'])
                except ValueError:
                    continue
                if path.lower().endswith(('.h5', '.nxs')) and os.path.isfile(path):
                    candidates.append(path)
        else:candidates=list(paths)
        byhash={self._file_hash_cached(os.path.abspath(p)):os.path.abspath(p) for p in candidates if os.path.isfile(p)}
        if any(s['sha256'] not in byhash for s in sources) and paths is None:
            selected,_=QtWidgets.QFileDialog.getOpenFileNames(self,'Select the original raw files required by this summary',os.path.dirname(summary_file),'Raw files (*.h5 *.nxs)')
            if not selected:return []
            byhash.update({self._file_hash_cached(p):os.path.abspath(p) for p in selected})
        if any(s['sha256'] not in byhash for s in sources):raise ValueError('Every original source file must match its recorded SHA256. No source was substituted.')
        selected=[byhash[s['sha256']] for s in sources];snapshot=self._snapshot_recipe_ui();old=self.dataset;old_recipe=self._aggregate_recipe;old_recorded=self._aggregate_recorded_settings;old_pending=self._aggregate_pending;new=None
        self._aggregate_busy=True;self._summary_restore_depth+=1
        try:
            first=recipe['channels'][0];controls=[w for w,value in snapshot['controls']];blockers=[QtCore.QSignalBlocker(w) for w in controls]
            self._aggregate_recorded_settings=first['settings'];self._apply_recipe_widgets(first)
            self._aggregate_replay_configs={path:source.get('unpack_config') for source,path in zip(sources,selected)}
            new=AggregateDataset(selected,self,descriptor['epsilon_theta_deg'],descriptor.get('bin_width_theta_deg'),descriptor['mode'],descriptor['attestation'],descriptor.get('selection_report'),curvature_mode=descriptor.get('curvature_mode','pool'),curvature_reference_step=descriptor.get('curvature_reference_step_deg'),curvature_overrides=descriptor.get('curvature_overrides'))
            if new.curvature_mode=='individual':new.curvature_reference_source=_copy.deepcopy(descriptor.get('curvature_reference_source'))
            self._attach_aggregate_dataset(new,first['roi']);self._apply_recipe_widgets(first)
            self._aggregate_recipe=recipe;self._saved_reference_pool={}
            for channel in recipe['channels']:self._saved_reference_pool.update(_copy.deepcopy(channel.get('direct_beam_references',{})))
            if not self._saved_reference_pool:self._saved_reference_pool=None
            names=sorted({ref['name'] for ref in (self._saved_reference_pool or {}).values()});self.comboBox_SFM_DB.clear();self.comboBox_SFM_DB.addItems(names)
            if names:self.tableWidget_scans.item(0,1).setText(names[0])
            self._loaded_recipe=None;view=recipe.get('display',{})
            for key,widget in [('renderer',self.comboBox_2D_renderer),('axes',self.comboBox_SFM_2Dmap_axes),('scale',self.comboBox_SFM_2Dmap_view_scale),('colormap',self.comboBox_2D_colormap)]:
                if isinstance(view.get(key),str) and widget.findText(view[key])>=0:widget.setCurrentText(view[key])
            for key,widget in [('vmin',self.lineEdit_2D_vmin),('vmax',self.lineEdit_2D_vmax),('max_angular_bin',self.lineEdit_2D_gap)]:
                if isinstance(view.get(key),str):widget.setText(view[key])
            if isinstance(view.get('detector_column_bin'),int):self.comboBox_SFM_2Dmap_lowerNumberOfPointsBy.setCurrentText(str(view['detector_column_bin']))
            if isinstance(view.get('polarization'),str):self.comboBox_SFM_2Dmap_polarisation.setCurrentText(view['polarization'])
            self.checkBox_2D_rois.setChecked(bool(view.get('show_rois',True)));self.checkBox_2D_background_roi.setChecked(bool(view.get('show_map_background_roi',False)));self.checkBox_detector_background_roi.setChecked(bool(view.get('show_detector_background_roi',False)));self.checkBox_SFM_2Dmap_flip.setChecked(bool(view.get('flip',False)))
            if view.get('background_detector_roi') is not None:
                rectangle=view['background_detector_roi'];_validate_roi(rectangle,new.sources[0]['shape'],'Displayed background ROI')
                if _rectangles_overlap(first['roi'],rectangle):raise ValueError('Displayed signal/background ROIs overlap in aggregation summary.')
                if view.get('background_follow_signal_height',True) and rectangle[:2]!=first['roi'][:2]:raise ValueError('Summary links background rows that differ from signal rows.')
                self._set_background_rectangle(view['background_detector_roi']);self.checkBox_background_follow_signal_y.setChecked(bool(view.get('background_follow_signal_height',True)));self._background_manual=True
            self.lineEdit_aggregate_name.setText(recipe.get('name','combined_scans'));self.lineEdit_aggregate_epsilon.setText(str(new.epsilon));self.checkBox_aggregate_rebin.setChecked(new.bin_width is not None)
            self.comboBox_aggregate_curvature.setCurrentIndex(1 if new.curvature_mode=='individual' else 0);self.lineEdit_aggregate_reference_step.setText('') if new.curvature_reference_step is None else self.lineEdit_aggregate_reference_step.setExactValue(new.curvature_reference_step,3)
            if new.bin_width is not None:self.lineEdit_aggregate_bin.setText(str(new.bin_width))
            self.comboBox_aggregate_mode.setCurrentText(new.mode);self.checkBox_aggregate_state.setChecked(True);self.lineEdit_aggregate_state.setText(new.attestation)
            self.lineEdit_saveAt.setText(os.path.join(os.path.dirname(os.path.abspath(summary_file)),'reproduced'))
            self._aggregate_pending=False;del blockers
            self.f_SFM_reflectivityPreview_load()
            if not self._sfm_valid or not all(r['metadata'].get('reproduction',{}).get('verified') for r in self._sfm_results):raise ValueError('Combined numerical reproduction failed: '+self.statusbar.currentMessage())
            self.table_aggregate_sources.setRowCount(0);self.add_aggregate_files(selected);self._update_validation_table(new.report);self._set_aggregation_enabled(True);self.pushButton_forgetSummary.setVisible(True)
            with QtCore.QSignalBlocker(self.table_aggregate_sources):
                bypath={s['path']:s for s in new.sources}
                for row in range(self.table_aggregate_sources.rowCount()):
                    source=bypath[self.table_aggregate_sources.item(row,1).data(QtCore.Qt.UserRole)];value=new.curvature_overrides.get(source['sha256']);self.table_aggregate_sources.item(row,4).setText('' if value is None else str(value))
            self._curvature_mode_changed()
            if new.curvature_mode=='individual':self._show_curvature_plan(self._sfm_results[0]['metadata']['aggregation']['curvature_plan'])
            if old is not None:old.close()
            self.label_aggregate_status.setText('Combined reduction reproduced and verified from '+str(len(new.sources))+' original sources.');self.statusbar.showMessage('Combined reduction reproduced and verified, including membership, resolution mixture and full selected covariance.')
            return self._sfm_results
        except Exception:
            if 'blockers' in locals():del blockers
            if new is not None:new.close()
            self.dataset=old;self._aggregate_recipe=old_recipe;self._aggregate_recorded_settings=old_recorded;self._aggregate_pending=old_pending
            self._restore_recipe_ui(snapshot);raise
        finally:
            self._aggregate_replay_configs={}
            self._curvature_mode_changed()
            self._aggregate_busy=False;self._summary_restore_depth-=1
            if self.dataset is not None and not self._aggregate_pending:
                self._background_height_changed(redraw=False);self.f_SFM_detectorImage_draw();self.f_SFM_2Dmap_draw();self.f_SFM_monitors_refresh()


    ##<--

if __name__ == "__main__":
    QtWidgets.QApplication.setStyle("Fusion")
    app = QtWidgets.QApplication(sys.argv)
    prog = GUI()
    prog.show()
    sys.exit(app.exec())
