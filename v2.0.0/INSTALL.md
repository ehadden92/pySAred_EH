# Install and test pySAred_EH 2.0.0

Use an approved copy of the package. Verify the SHA-256 digest of the downloaded archive against a separate trusted build record before extracting it. An included checksum alone cannot authenticate a download.

## Windows x64

1. In PowerShell, run `Get-FileHash .\package.zip -Algorithm SHA256` using the downloaded filename. Compare the full digest. Extract the ZIP to a directory you control.
2. Launch `pySAred_EH_2.0.0_Windows_x64.exe`. No Python installation is required. You can move the EXE alone to another trusted folder. Keep the notices and matching source with any redistributed package.
3. If a runtime DLL is missing, install or repair the [Microsoft Visual C++ v14 x64 runtime](https://aka.ms/vc14/vc_redist.x64.exe) through Microsoft or your administrator. Do not copy individual DLLs from other machines. This build is unsigned. If Windows blocks it, follow local security policy and request review.

## Linux and managed desktops

**Managed installation.** For the Ubuntu x86-64 reference build, use the accompanying Linux tools described below. Use the verified setup below. The standard h5py wheel used in early tests contained HDF5 2.0.0, which predates [upstream fixes](https://forum.hdfgroup.org/t/release-of-hdf5-2-3-1-newsletter-212/13955).

Use the source ZIP. First prepare the patched QtGui as described in [REBUILD.md](REBUILD.md) and adjust PYSARED_QT_DIR below to its location. A site administrator should prepare a separate environment for each image. These commands target x86-64 Linux, Python 3.13 and a working graphical session. Use an approved package index. Qt requires system graphics libraries even for the offscreen check. On Ubuntu 24.04, the administrator can install the X11 and graphics prerequisites using the command below. Other distributions use different package names.

```sh
sudo apt-get install libegl1 libgl1 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libxcb-xinerama0 libxcb-image0 libxcb-render-util0 libxcb-randr0 libxcb-xkb1 libxcb-xfixes0 libxcb-shm0 libxcb-sync1 libxcb-util1 libxkbcommon0 libdbus-1-3 libfontconfig1
```

For the HDF5 2.3.1 configuration, install the compiler and Python 3.13 development headers, CMake, Ninja, pkg-config and zlib development files. The tested Ubuntu 24.04 image used CPython 3.13.17. Use the linux folder inside the extracted source directory and run the following from the source directory in an approved graphical session. Use a new private prefix without spaces. The build downloads sources and packages. Review and mirror them before use on a restricted network.

```sh
export PYSARED_QT_DIR="$HOME/pysared-qt-build/out"
prefix="$HOME/pysared-2.0.0-env"
bash linux/linux-hdf.sh "$prefix"
"$prefix/env/bin/python" -I linux/preflight.py "$prefix/preflight.json"
"$prefix/env/bin/python" -I pySAred_EH.py
```

The installer verifies the source archives and locked Python wheels. It builds h5py against HDF5 2.3.1. Pillow is installed as a local build without the optional ImageMath modules affected by [GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9). Do not replace it with a stock wheel. The preflight rejects unexpected installations. The absolute installation prefix must stay fixed.

Use trusted fonts. See [SECURITY.md](SECURITY.md) for the Qt fix. Test with synthetic data first.

The self-test replays a synthetic scan offscreen and checks the exported table, covariance and row indices. If Qt reports a missing platform plugin, ask the administrator to check the display session and Qt system libraries. The preflight does not certify the display or site storage. macOS and ARM are unvalidated.

## First reduction

1. Copy the source example folder `examples/two_slit_vertical` to an empty writable directory. Launch the application and check version 2.0.0.
2. In **Export**, select **Load reduction summary**, choose `synthetic_two_slit_summary.txt`, then select `synthetic_two_slit.h5`. Wait for verification. If it fails, check the original file and summary pair before changing settings.
3. Select **Reduce SFM** and inspect the new files under `reproduced`. Compare the numerical table with `synthetic_two_slit.dat`. Expect 61 data rows.
4. Clear the session before loading your own scan. Use a fresh output directory to avoid overwriting earlier reductions. Keep input scans read-only where possible.

For updates, retain the previous package and results until replay succeeds. Remove only the application folder or the dedicated virtual environment when uninstalling. Follow local rules for experiment files.

## Library credits

This software is based in part on the work of the FreeType Team. This software is based in part on the work of the Independent JPEG Group. See THIRD_PARTY_NOTICES.txt for full credits.


## Curvature correction and display

See [CURVATURE.md](CURVATURE.md) for the input conventions, support policy, replay and interactive colour controls. The default curvature convention is unchanged; switch it deliberately using the selector. Converted curvature values display six decimals without rounding the stored value. The optional reference (three display decimals) and interpolation gap are under Advanced curvature settings. Background ROI visibility is independent of background subtraction.
