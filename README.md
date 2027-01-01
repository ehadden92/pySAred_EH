# pySAred_EH 2.0.0

Desktop software for reducing SuperADAM and MiniADAM neutron reflectometry scans from supported HDF5 (.h5) and NOMAD NeXus (.nxs) files.

[Download corrected v2.0.0](https://github.com/ehadden92/pySAred_EH/releases/tag/v2.0.0) · [Installation and first use](INSTALL.md) · [Curvature correction](CURVATURE.md) · [Source and tests](v2.0.0/) · [Security](SECURITY.md)

**Correction notice:** The initial v2.0.0 distribution could reject nonzero curvature on nonuniform angular grids. Use the corrected distribution and its release checksums; review affected earlier reductions.

## Reduction workflow

- Check detector frames, channel order, exposure and recorded apertures against the acquisition log. For older NeXus scans without flipping states, confirm the proposed spin assignment.
- Select non-overlapping signal and background detector regions. Enter the actual sample dimensions in mm (full ellipse axes or diamond diagonals, not half-lengths). Review angular offsets, curvature and correction switches.
- New reductions default to **Two-slit vertical profile** and **Within transverse sample span**. This assumes centred illumination and a geometrical two-slit profile; full incident-beam normalization also includes transverse losses. Use a different illumination model only when its assumptions are appropriate. Check the footprint switch and direct-beam or scale normalization separately.
- The resolution column defaults to standard deviation (σ); FWHM is optional. This is a Gaussian-equivalent incident-beam estimate, not the complete sample/detector acceptance or curvature-interpolation resolution.
- Combine only scans with compatible instrument and sample state and angular overlap. For nonzero curvature on differing native grids, correct each scan separately before pooling.

## Export and replay

Keep the original scans, reduction summary, exported table and covariance archive together, preserving row order. Combined multi-channel reductions may also include joint statistics. For a previous reduction, use **Export → Load reduction summary** and confirm successful verification. Clear or forget the summary before a new reduction. A summary cannot replace the original scans.

The [installation guide](INSTALL.md) includes a synthetic first reduction. The [curvature guide](CURVATURE.md) explains the conventions and support restrictions. Source and tests in the versioned directory remain the exact verified distribution; the repository-level guides accompany that distribution. A scientific publication describing the underlying methods and validation is in preparation.

## Version and credit

Use the [versioned build instructions](v2.0.0/REBUILD.md). Root-level Python scripts, requirements.txt and SHA256SUMS.txt belong to earlier releases. See the [change history](CHANGELOG.md).

Dr. Alexey Klechikov authored pySAred v1.5.3. Dr. Elhoucine Hadden developed the pySAred_EH extensions. Cite the version used via [CITATION.cff](CITATION.cff).

Version 2.0.0 uses [GPLv3 only](v2.0.0/LICENSE) with [attribution and origin terms](v2.0.0/NOTICE.md). Preserve the [upstream MIT notice](v2.0.0/LICENSE-upstream-MIT.txt) and [third-party notices](v2.0.0/THIRD_PARTY_NOTICES.txt). Earlier releases retain their original terms.
