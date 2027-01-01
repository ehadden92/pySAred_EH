# Changelog

## pySAred_EH v2.0.0

- Corrected distribution: empirical curvature uses measured angles on uniform and nonuniform native grids. The existing radian convention remains the default; optional degrees/pixel input uses the same interpolation.
- Added optional background ROI overlays, a longer responsive angle cursor, Inferno mesh default, adjustable colour limits, deliberate convention selection and full-precision values behind rounded displays.
- The versioned source tree includes all manifest-listed synthetic test and build files. Revised repository-level guides accompany the unchanged validated assets.
- Desktop interface migrated to PySide6. Windows x64 is available as a portable executable.
- Sample dimensions and illumination controls are grouped by task. Check defaults when starting a new reduction.
- Combined reductions support per-scan settings. Exports include replay information and covariance data. Earlier summaries remain readable where compatible.
- Use the [2.0.0 installation guide](INSTALL.md) and version-specific build files.

## pySAred_EH v1.1.0

Main changes compared to pySAred_EH v1.0.1:

- Added support for SuperADAM Nomad NeXus `.nxs` files.
- Preserved the legacy `.h5` workflow.
- Added dynamic Nomad scanned-variable unpacking using the labels stored in the file.
- Added configurable NR / NSF / PNR detector-frame unpacking for Nomad files.
- Applied the selected Nomad unpacking consistently to detector data and frame-indexed scanned variables.
- Added `Monitor1` support for Nomad monitor normalization, with fallback warning behavior.
- Improved Nomad ROI and slit handling.
- Added a separate data-reduction summary file during export.
- Improved the Nomad unpacking dialog readability and small-screen usability.
- Updated repository documentation to distinguish `v1.0.1` legacy/pre-Nomad usage from `v1.1.0` Nomad-compatible usage.

## pySAred_EH v1.0.1

Main changes compared to the original pySAred version by Dr. Alexey Klechikov are documented in:

`docs/pySAred_EH_v1.0.1_update_summary.txt`
