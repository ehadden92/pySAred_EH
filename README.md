# pySAred_EH 2.0.0

Desktop software for reducing SuperADAM and MiniADAM neutron reflectometry scans. It reads supported HDF5 (`.h5`) and NOMAD NeXus (`.nxs`) files locally.

[Download v2.0.0](https://github.com/ehadden92/pySAred_EH/releases/tag/v2.0.0) · [Install and run](INSTALL.md) · [Source](v2.0.0/) · [Security](SECURITY.md)

## Reduce a scan

1. Open a scan. Check the detector image, channel order, monitor and slit settings against the acquisition log. For older files, confirm any inferred spin assignment.
2. Select the signal and background regions. Verify the sample shape and dimensions in millimetres. For an ellipse, enter both full axes. For a diamond, enter both full diagonals. Enter the actual transverse dimension D_y, greater than zero and at most 500 mm.
3. Review the correction switches and normalization. New reductions default to **Two-slit vertical profile** and **Within transverse sample span**. Check that the recorded openings are available. Choose **Full sample width** only if appropriate for the measurement.
4. Inspect the curve before export. Keep the table, covariance file and summary together. Keep the original scans for replay. Check the resolution convention in the output before fitting.

For a previous reduction, use **Export → Load reduction summary**. Confirm that verification succeeds before using the exported data. Save new results separately.

A separate scientific publication describing the underlying methodology and its validation is in preparation.

## Versions and credit

Use the [versioned build instructions](v2.0.0/REBUILD.md) for 2.0.0. Root-level Python scripts, `requirements.txt` and `SHA256SUMS.txt` belong to earlier releases. See the [change history](CHANGELOG.md).

Dr. Alexey Klechikov authored pySAred v1.5.3. Dr. Elhoucine Hadden developed the pySAred_EH extensions. Cite the version used via [CITATION.cff](CITATION.cff).

Version 2.0.0 uses [GPLv3 only](v2.0.0/LICENSE) with [attribution and origin terms](v2.0.0/NOTICE.md). Retain the [upstream MIT notice](v2.0.0/LICENSE-upstream-MIT.txt) and [third-party notices](v2.0.0/THIRD_PARTY_NOTICES.txt). [Earlier releases](https://github.com/ehadden92/pySAred_EH/releases) retain their original terms.
