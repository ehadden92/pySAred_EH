# Curvature correction — pySAred_EH 2.0.0

Curvature correction is an empirical angular shear of detector columns. It is not a fitted sample curvature radius or an instrumental-resolution correction.

## Setting curvature

In **Instrument**, select one of two equivalent input conventions:

| Input | Meaning |
|---|---|
| **Curvature (rad; existing convention)** — default | Signed historical parameter κ, converted to an angular shear using s = δθ tan κ. Enter a finite value within ±π/2, away from the singular endpoints (the code excludes the last 10⁻⁸ rad). |
| **Angular shear (degrees/pixel)** | Direct signed shear s. Enter any finite value; usable data depend on interpolation support. |

Here δθ is the signed reference increment in degrees. Its default is the native angular step for a regular grid, otherwise the median magnitude of nonzero recorded increments with the sign of the first nonzero increment. A scan normally shares one reference across its channels. The reference is a numerical conversion scale, not a motor calibration.

The selector is changed deliberately, not by scrolling. Converted values display six decimals but retain full floating-point precision. Hover to inspect the stored value. A small nonzero value can display as zero; deliberate editing changes the stored value.

Under **Advanced curvature settings** (collapsed initially):

- **Reference step (signed deg):** optional finite nonzero override. It changes the shear for a fixed historical κ, but not a specified direct shear. Positive and negative values correspond to opposite reference increment directions. Three decimals are displayed; the actual reference and measured angles are not rounded. If a nonzero reference is unavailable, supply one or use direct shear. Conversion between nonzero conventions requires a reference.
- **Maximum interpolation gap (deg):** optional positive limit. Recorded gaps larger than this separate interpolation segments. Blank applies no additional gap limit.

## What is corrected

For detector column x and target measured angle θ, the source angle is θ − s(x − x_c), where x_c is the centre of the signal ROI's column indices. Both conventions use the same local linear interpolation of native angles; the original scan angles are retained. The regular-grid case is equivalent to the historical index shear.

Interpolation stays inside strictly monotonic acquisition-order segments, ascending or descending. Repeated angles, direction changes, known excluded NOMAD acquisition frames, and any chosen gap limit separate segments. There is no extrapolation, interpolation across channels, or creation of a finer uniform grid.

Unsupported cells are NaN. Primary exports exclude points without complete signal and required background ROI support. **Include provisional points (incomplete ROI)** permits supported-cell sums in single-file/raw-pooling modes, without filling missing cells or rescaling the ROI width. Individual-scan combination always excludes incomplete targets. Large shifts can leave no usable points. Zero shear is the identity.

The reflectivity calculation interpolates exposure-normalized original counts and propagates detector counting variance and, where selected, shared monitor uncertainty; the covariance retains correlations between corrected points. Subsequent normalization, including shared direct-beam uncertainty, is retained. The 2D intensity map interpolates counts inside required ROI column windows, not reflectivity; the integrated detector image remains raw.

## Combining, replay and display

- For different native angular grids choose **Correct each scan, then combine valid points**. A common direct shear fixes the same angular displacement; a common historical value uses the aggregate reference (or explicit override). A per-file historical override uses that channel's native reference. Raw pooling before nonzero correction requires matching regular native grids and compatible geometry. Confirm sample state and overlap.
- New angular-correction summaries retain the input, reference, shear, gap and support information. Faithful replay of older summaries retains the historical index algorithm and restrictions. Changing the setting or forgetting the loaded summary starts a new reduction. **Reduce all** applies zero curvature and warns about ignored nonzero single-scan settings.
- Background ROI outlines are optional in detector images and 2D maps; visibility does not control subtraction. The angle cursor selects native frames. The mesh defaults to Inferno; drag either end of the colour bar or edit the limits, and use **Auto colours** to reset. For overlapping/reversed angle grids the mesh uses scan rows. An uncorrected fallback map may be explicitly labelled when correction fails; it is not a corrected export.

Review the measured scan history, ROI support and previews before export. The appropriate shear magnitude and gap policy depend on the measurement, not on the interpolation algorithm alone.
