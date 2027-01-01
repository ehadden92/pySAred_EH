# EH 2.0.0 · release candidate

- Simplified curvature controls: deliberate convention selection, six-decimal conversion display with exact stored values, three-decimal reference display, collapsed advanced reference/gap settings, and unchanged angular interpolation.

- Unpublished correction candidate: empirical shear uses measured angular coordinates. Retain the radian convention by default, add direct degrees/pixel input, explicit gap handling, covariance and summary verification. Add an independent background-outline option, longer responsive angle slider, Inferno mesh default and draggable colour limits.

- 29 December 2026. Rebuild QtGui with the two upstream CVE-2026-124632 fixes. The numerical source is unchanged.

- 29 December 2026. Pin the Windows OpenSSL pair and exclude optional ImageMath modules on both platforms. Include the Linux build procedure. The reduction source is unchanged.

- Migrate the desktop interface to PySide6. Use independent transverse dimensions for ellipses and diamonds.
- Default to the two-slit vertical profile within the sample span. Preserve earlier summaries. Use EH200 in new export names.
- Add source preflight, controlled HDF5 loading, and a movable Windows x64 executable with a system runtime prerequisite.

# EH 1.7.4, 25 December 2026

- Clarified Uppsala University’s independent rights and the scope of attribution. Added a portable Windows candidate workflow with hash-pinned dependencies, relocation, synthetic replay and export checks.
- Added GPL version 3 terms for the combined code, preserved the upstream MIT grant and documented credits and changes.
- Updated the About dialog, release address and reduction summary attribution.
- Limited automatic file discovery to local names. Retained raw-file selection and checksum matching for relocated scans.
- Restricted external HDF5 storage, oversized inputs and legacy archive contents. Removed local directory names from structured source fields.
- Added security tests, a Python dependency inventory and release checks. No change to numerical reduction algorithms.

# EH 1.7.3, 25 December 2026

- Save a single TXT summary with per-channel export metadata and embedded replay settings in single, batch and combined workflows.
- Retain earlier recipe readers and numerical companions.
- Use PyQtGraph alone for the reflectivity preview. Ignore obsolete preview preferences on import.

# Earlier EH versions

- Added recorded aperture settings, editable sample dimensions and versioned summary replay.
- Added per-scan curvature controls, scan combination, uncertainty exports and synthetic examples.
- See AUTHORS.md for the version history.
