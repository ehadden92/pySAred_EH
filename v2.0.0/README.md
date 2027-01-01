# pySAred_EH 2.0.0

Desktop reduction of SuperADAM and MiniADAM neutron reflectometry scans. This candidate reads supported HDF5 and NOMAD NeXus files locally. It requires no instrument connection.

[Installation and first reduction](INSTALL.md) · [Security](SECURITY.md) · [Rebuild](REBUILD.md) · [Changes](CHANGELOG.md) · [Curvature correction and display](CURVATURE.md)

## Reduction controls

- Inspect the detector image, channel order, monitors and recorded apertures before defining signal and background regions. For older NeXus files without flipping states, verify the proposed channel assignment against the acquisition log.
- Enter full dimensions in mm. For an ellipse, D_x and D_y are the longitudinal and transverse axes. For a diamond they are the full diagonals. The initial equal values describe a disk or a square rotated by 45°. Enter the actual D_y independently, above zero and at most 500 mm.
- New reductions use **Two-slit vertical profile** and **Within transverse sample span**. The latter normalizes over the transverse extent of the sample. Full incident beam uses the whole profile and requires D_y. If vertical aperture records are missing, use **Full sample width** only when uniform illumination is justified. Check the footprint correction switch separately.
- Review angular offsets, curvature, excluded rows and normalization before export. Curvature (rad) remains the default; direct angular shear (degrees/pixel) is optional. Both use measured-angle interpolation on regular and nonuniform native grids. Converted values are displayed to six decimals and retain full numerical precision; the optional reference and gap controls are collapsed under Advanced curvature settings. See [curvature correction](CURVATURE.md). The resolution convention defaults to standard deviation. Check the selected convention and column labels before fitting. Combine only compatible scans with angular overlap.

## Output and replay

New filenames contain EH200. Keep each data table with its covariance archive and the reduction summary. Combined multi-channel reductions can also produce a joint statistics archive. Preserve row order when using covariance. A summary records settings and input checksums. It cannot replace the original scans.

Load earlier summaries through **Export → Load reduction summary**. Archived illumination modes are available for replay. Clear or forget the summary to restore the current illumination defaults. A change to settings creates a new reduction. Keep older results in separate folders.

## Credits and terms

Dr. Alexey Klechikov developed pySAred v1.5.3. Dr. Elhoucine Hadden developed the pySAred_EH extensions. See [authors](AUTHORS.md) and [citation metadata](CITATION.cff).

The combined program uses [GPLv3 only](LICENSE) with the [attribution and origin provisions](NOTICE.md). Preserve the [upstream MIT notice](LICENSE-upstream-MIT.txt). See [rights and permissions](RIGHTS_AND_PERMISSIONS.md) and [third-party notices](THIRD_PARTY_NOTICES.txt). Distributed without warranty.
