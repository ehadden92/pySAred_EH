# Empirical angular shear: reduction and display

## Inputs

In Instrument, **Curvature (rad; existing convention)** is the default.
Enter any finite signed value strictly inside ±π/2. For a selected scan, the
reference increment is resolved automatically from the first usable native
polarization channel: the native step for a regular grid, otherwise the
median of the magnitudes of nonzero recorded increments with the sign of the
first nonzero increment. The increment is a numerical scale, not a physical
calibration, and is shared by the channels of that scan. It can be overridden
with a finite nonzero signed value in degrees.

Alternatively choose **Angular shear (degrees/pixel)** and enter the signed
angular displacement per detector column directly. It does not depend on
acquisition step. Choose the convention deliberately using the selector (mouse-wheel changes are disabled).
Changing conventions converts the current value when a reference is available; if no conversion reference exists, set zero or
supply an explicit reference first. Converted values are displayed to six decimal places,
but their full floating-point values are used in calculations and summaries. Repeated
switching at a fixed reference preserves the original exact value. Hover over the
rounded field to inspect its full stored value. A tiny nonzero value may display as
0.000000; it remains nonzero until deliberately edited. Typing a new value replaces
the stored number. The effective reference and shear are
recorded in the reduction summary, rather than annotated below the normal controls.
Open **Advanced curvature settings** to override the signed reference or set a gap limit.
The panel is collapsed initially; its button indicates when custom values are active.
The displayed reference uses three decimal places (degrees); the exact stored reference
and the measured angles are not rounded. This is a presentation choice, not a claim
about motor resolution. For repeated scans with different nominal increments,
use direct angular shear, or fix the same signed reference increment.

Define (x_c=(x_L+x_R-1)/2) for the half-open signal ROI, and let (x) be an
absolute detector-column index. For historical curvature input κ and reference
step δθ, shear (s=δθ\tan κ), in degrees/pixel. In both conventions, the source
coordinate for target θ_j is

    u_j(x) = θ_j - s (x - x_c).

This is a linear empirical angular shear, not a fitted sample curvature radius
or a calibrated correction to instrumental resolution. The reference column
does not move and measured angles are not rounded, reordered or replaced. On
a uniform scan θ_j=θ_0+jδθ, the expression reduces to j−(x−x_c)tan κ.
An algebraically equivalent index formula is used on machine-precision regular
segments, preserving the original numerical convention.

## Interpolation and support

Each detector column is interpolated independently in the original angular
coordinates, using adjacent measured points in one strictly monotonic
acquisition-order segment. Each linear interpolation row has at most two
nonnegative weights summing to one. No interpolation between polarization
channels or detector columns is performed. Both ascending and descending
segments are supported. Repeated angles and changes in scan direction split
segments conservatively; repeated observations are not silently averaged.
Known excluded NOMAD acquisition placeholders split affected intervals.
In Advanced curvature settings, a user-specified **Maximum interpolation gap (deg)** optionally splits any
recorded interval larger than the chosen span. Blank does not infer a missing
observation from a coarse but recorded angular interval. The user must review
scan history, discontinuities in instrument/sample state, and intended gaps;
interpolation is a local linear approximation, not recovery of missing data.

Unsupported cells are NaN, not zero or uncorrected replacements. A one-row
segment supports no nonzero displacement. Zero shear is the identity even
when angles repeat. Primary reduction excludes rows without complete signal
and, where used, background ROI support. The existing explicit provisional
export option retains supported-cell contributions without width rescaling.
No usable rows means no corrected export. Where the requested correction
cannot be calculated, an uncorrected map may be shown, explicitly labelled,
without allowing corrected reflectivity export. For repeated/reversed grids,
physical-coordinate pcolormesh cannot uniquely represent overlapping cells;
the interface switches to the scan-row mesh and retains all original angles
in the reduction.

## Exposure and covariance

Let original counts be C_ix and selected positive exposure E_i. Let A_x be
the sparse interpolation matrix for column x and let w_jx describe the
signal/background coefficient, including the target-row background threshold
and detector-area scaling. The corrected rate is

    R_j = sum_x sum_i w_jx A_x[j,i] C_ix / E_i.

For independent original detector Poisson counts the detector contribution is
the sum over columns of (W_x A_x\operatorname{diag}(C_{ix}/E_i^2)
A_x^T W_x^T). The existing first-order shared monitor derivative is propagated
with the same interpolation weights; shared direct-beam uncertainty and
downstream normalization remain unchanged. No variance is estimated from
interpolated counts. Support restrictions and all original source identities
remain explicit. This assumes original independent detector counts; no
additional instrumental-resolution terms are inferred from the shear.

The 2D intensity map retains the existing display convention: counts are
interpolated within the required detector-column ROI windows, other columns
are raw context. The integrated detector image itself remains raw. The map
is not the monitor-normalized reflectivity or a resolution model.

## Combining scans and reproducibility

For different native angular grids, use **Correct each scan, then combine
valid points** in the aggregation window. The common radian input refers to
the aggregate signed reference step (or the explicit Instrument reference
override); direct angular shear fixes a common physical displacement.
Per-file radian overrides are interpreted with that file's own native
reference increment. Each scan is corrected before grouping, and incomplete
native targets are excluded from both the combined numerator and denominator.
Raw pooling before correction still requires matching regular native grids
and compatible recorded geometry; it is not a way to interpolate across
different acquisitions. No change to the requirement to confirm compatible
sample state, instrument setup and overlap.

New summaries record the algorithm identifier, input convention, input
value, resolved signed reference, angular shear, optional gap limit and
native segment/support information. The actual numerical reduction, selected
covariance and row identities are verified during replay. Earlier summaries
without an angular algorithm identifier continue to use their historical
index correction with the original uniformity check during faithful replay;
changing the curvature setting or forgetting the loaded summary starts a
new reduction. Earlier results are not retroactively altered. Batch
**Reduce all** continues to apply zero curvature and warns when a nonzero
single-scan setting would be ignored.

## Display controls

Signal ROI visibility is on by default. Background ROI visibility is off
by default and is independently selectable in the detector image and either
2D map renderer. These options do not control background subtraction or
alter numerical reductions. The incident-angle slider selects native
detector frames and coalesces rapid drag events; no detector frame is
interpolated for navigation. Mesh (pcolormesh) defaults to Inferno. Drag on
the lower or upper part of its colour bar to adjust the corresponding
limit; log colour limits are adjusted in logarithmic coordinates. Numerical
limits remain editable and **Auto colours** resets both. The colour scale
and ROI visibility affect display only.
