# pySAred_EH 2.0.0 — Installation and first use

## 1. Windows: use the portable executable (recommended)

The corrected Windows x64 release is ready to run. **No Python, Anaconda or installation wizard is required.**

1. Download `pySAred_EH-2.0.0-Windows-x64.zip` and `v2.0.0-SHA256SUMS.txt` from the corrected release. Check the ZIP's SHA-256 against the independently trusted release checksum. In PowerShell, if the file is in Downloads:

   ```powershell
   Get-FileHash -LiteralPath "$HOME\Downloads\pySAred_EH-2.0.0-Windows-x64.zip" -Algorithm SHA256
   ```

2. Right-click the ZIP in File Explorer, select **Extract All**, and open the extracted folder.
3. Double-click `pySAred_EH_2.0.0_Windows_x64.exe`. The first launch can take a little time. The corrected EXE's SHA-256 is `7572b81656ec061c87f197bf598fbf45412d901516db6eaee39e8acd359542e9`. This distinguishes it from the initial v2.0.0 executable.
4. Go to **First reduction** (section 7). The EXE can be moved to another trusted folder, but retain the matching notices and source package.

If Windows reports a missing runtime DLL, install or repair the official [Microsoft Visual C++ v14 x64 Redistributable](https://aka.ms/vc14/vc_redist.x64.exe), or ask your administrator. The EXE is unsigned; if blocked, request review under local security policy. Do not disable security controls.

## 2. Running from Python source: read once

The following procedures use the **application source ZIP**, not GitHub's automatically generated repository ZIP and not the Windows EXE package:

`pySAred_EH-2.0.0-source.zip`

Download it to your normal **Downloads** folder without renaming it. The corrected ZIP's SHA-256 is `0aea18fc7b73a1584bcf5a7e980fa795ac12826bb90736137d24afab70d647f5`. Obtain this checksum from a separate trusted build record; a matching hash checks integrity, not authorship. The extracted directory is `pySAred_EH-2.0.0`.

Choose one setup below. Source commands assume the standard Downloads location; if you stored the ZIP elsewhere, move it there first. The commands create an isolated Python environment and do not install packages into the system Python or Anaconda base environment. Internet access to approved package sources is required for setup, not normal reduction. Copy only the text inside a command box; do not type prompt symbols. Wait until each command box finishes. If an error appears, stop and resolve it before continuing.

| Platform / route | Status |
|---|---|
| Windows x64 portable EXE | Validated corrected distribution; recommended for routine Windows use. |
| Ubuntu 24.04 x86-64 managed source | Reference build procedure, with locked dependencies and native-library checks; requires administrator support. |
| macOS 14+ Intel / Apple Silicon; Windows / Linux standard Python or Anaconda | Source evaluation procedures below; not independently validated on every platform or equivalent to the controlled release build. |

**Security:** A successful Python import or GUI launch is not a security certification. The controlled builds use patched QtGui 6.12.1, HDF5 2.3.1 and omit Pillow ImageMath. Standard package installations below may use different or affected native libraries. In particular, stock Qt 6.12.1 lacks the two vendor font-rendering fixes, and standard h5py wheels may contain older HDF5. Use the evaluation routes with the bundled synthetic files only until the environment has been reviewed and approved for your experimental data. Follow SECURITY.md; use trusted fonts and files and a supported OS. The PyPI packages are not the release's locked native binaries.

## 3. macOS — Terminal (Apple Silicon and Intel)

**Requirements:** macOS 14 (Sonoma) or newer for the current Qt wheels, native non-free-threaded Python 3.13, and a working desktop session. On an Apple Silicon Mac use native ARM64 Python/Terminal, not Rosetta unless an administrator explicitly requires it. On Intel use native x86-64 Python. No Homebrew, Xcode or compilation is needed for this wheel-based evaluation route.

### 3.1 Install Python — once only

Open [python.org downloads for macOS](https://www.python.org/downloads/macos/), choose the latest Python 3.13 maintenance release's **macOS 64-bit universal2 installer**, open the downloaded .pkg and follow the installer. In Finder, open **Applications → Python 3.13 → Install Certificates.command** and wait for completion. This enables Python's certificate validation for downloads. Do not turn off TLS verification.

Open **Terminal** with Command + Space, type Terminal, then press Return. Paste:

```bash
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 --version
uname -m
```

Expected: Python 3.13.x and either `arm64` (Apple Silicon) or `x86_64` (Intel).

### 3.2 Verify, extract and install — once only

Keep the original ZIP in Downloads. If Safari automatically opened it, disable “Open safe files after downloading” in Safari settings and download the ZIP again if needed. If a folder with the same extracted name already exists, first move that folder elsewhere so the verified archive is not mixed with older files. Then paste this entire block into Terminal:

```bash
cd "$HOME/Downloads" &&
printf '%s  %s\n' '0aea18fc7b73a1584bcf5a7e980fa795ac12826bb90736137d24afab70d647f5' 'pySAred_EH-2.0.0-source.zip' | shasum -a 256 -c &&
test ! -e pySAred_EH-2.0.0 &&
unzip -q pySAred_EH-2.0.0-source.zip &&
cd pySAred_EH-2.0.0 &&
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 -m venv .venv &&
.venv/bin/python -m pip install --upgrade pip &&
.venv/bin/python -m pip install --only-binary=:all: numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8 pyqtgraph==0.14.0 "h5py>=3.16" "PySide6-Essentials>=6.12.1" Pillow &&
.venv/bin/python -m pip check &&
.venv/bin/python -I site_check.py
```

Wait for the environment check to print a JSON report. It checks Qt, an in-memory compressed HDF5 dataset, a numerical solve, and reports the actual dependency versions. A missing wheel means the platform or interpreter is unsupported by that package; do not force an incompatible package or compile it blindly. The numerical package versions are drawn from the reference Linux build; the other resolved dependencies and native libraries can differ.

### 3.3 Open pySAred — each time

Open Terminal and paste these two lines. No activation or installation is required again.

```bash
cd "$HOME/Downloads/pySAred_EH-2.0.0" &&
.venv/bin/python -I pySAred_EH.py
```

Leave Terminal open while using the application. Close pySAred normally to return to the prompt.

If macOS asks Terminal for access to Downloads, grant access only if appropriate under your local policy. For older macOS, do not force installation of an incompatible Qt wheel; consult your administrator. If you already use Anaconda/Miniforge, section 6 is an alternative; do not combine environments.

## 4. Linux — Python source

### 4.1 Standard Python evaluation

On a supported Linux desktop with a native Python 3.13 interpreter and its venv support already installed, open Terminal. Ubuntu 24.04 users may need their administrator to supply Python 3.13 (the system Python is not necessarily 3.13). If creating a venv reports that ensurepip is unavailable, the administrator must install the matching Python 3.13 venv package (normally `python3.13-venv` if provided by the configured repositories), or supply a complete approved Python 3.13 installation. Do not install packages into the system Python as a workaround. Remove the failed, dedicated .venv before retrying. On Linux use the same Downloads convention; alter only that folder if your system localizes its name. Move an existing extraction out of the way first.

```bash
cd "$HOME/Downloads" &&
printf '%s  %s\n' '0aea18fc7b73a1584bcf5a7e980fa795ac12826bb90736137d24afab70d647f5' 'pySAred_EH-2.0.0-source.zip' | sha256sum -c - &&
test ! -e pySAred_EH-2.0.0 &&
unzip -q pySAred_EH-2.0.0-source.zip &&
cd pySAred_EH-2.0.0 &&
python3.13 -m venv .venv &&
.venv/bin/python -m pip install --upgrade pip &&
.venv/bin/python -m pip install --only-binary=:all: numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8 pyqtgraph==0.14.0 "h5py>=3.16" "PySide6-Essentials>=6.12.1" Pillow &&
.venv/bin/python -m pip check &&
.venv/bin/python -I site_check.py
```

Launch later:

```bash
cd "$HOME/Downloads/pySAred_EH-2.0.0" &&
.venv/bin/python -I pySAred_EH.py
```

If Qt reports a missing xcb plugin/library on Ubuntu 24.04, an administrator can install the graphical prerequisites:

```bash
sudo apt-get update &&
sudo apt-get install libegl1 libgl1 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-sync1 libxcb-xfixes0 libxcb-xkb1 libxcb-xinerama0 libdbus-1-3 libfontconfig1
```

Other distributions use different package names. Use a graphical session (X11 or Wayland with the appropriate Qt platform plugin).

### 4.2 Managed reference installation — Ubuntu 24.04 x86-64

For a controlled installation, use the bundled `linux/linux-hdf.sh`, `linux/preflight.py`, locked dependency files and `qtfix/`. Read `REBUILD.md` before compiling. This is a separate procedure, not required for the synthetic-only evaluation above. It needs administrator-provided CPython 3.13 with headers/venv (reference 3.13.17), graphical libraries, development tools and the verified patched QtGui. Prepare a fresh source extraction in Downloads (skip this block only if you already have the verified, unchanged extraction):

```bash
cd "$HOME/Downloads" &&
printf '%s  %s\n' '0aea18fc7b73a1584bcf5a7e980fa795ac12826bb90736137d24afab70d647f5' 'pySAred_EH-2.0.0-source.zip' | sha256sum -c - &&
test ! -e pySAred_EH-2.0.0 &&
unzip -q pySAred_EH-2.0.0-source.zip
```

In addition to the graphical prerequisites above, the administrator installs:

```bash
sudo apt-get install build-essential cmake ninja-build git binutils pkg-config zlib1g-dev libgl-dev libegl-dev libfontconfig1-dev libxkbcommon-dev libxkbcommon-x11-dev libxcb-cursor-dev libxcb-icccm4-dev libxcb-image0-dev libxcb-keysyms1-dev libxcb-randr0-dev libxcb-render-util0-dev libxcb-shape0-dev libxcb-sync-dev libxcb-xfixes0-dev libxcb-xkb-dev libxcb-xinerama0-dev libvulkan-dev libatspi2.0-dev libxcb-util-dev libwayland-dev wayland-protocols libwayland-bin libx11-xcb-dev libxrender-dev libxext-dev libxcb-glx0-dev
```

If the verified patched QtGui is not already provided in `$HOME/pysared-qt-build/out`, the administrator can attempt a reproducible build:

```bash
(
  set -e
  cd "$HOME/Downloads/pySAred_EH-2.0.0"
  sha256sum --quiet -c MANIFEST_SHA256.txt
  source_dir="$PWD"
  mkdir "$HOME/pysared-qt-build"
  cd "$HOME/pysared-qt-build"
  cp "$source_dir/qtfix/fix.zip" .
  python3.13 "$source_dir/qtfix/build.py"
)
```

Review the build log and compare the resulting library hash with `qtfix/qt-hashes.json`. Independent native builds can yield different hashes; a mismatch is a stop condition for the supplied locked installer, not a reason to bypass verification. See REBUILD.md for independently reviewed builds. The Qt and HDF5 compilations can take substantial time and disk space.

With the approved Qt library in place, run (new installation prefix required; use an ordinary graphical desktop with X11 or XWayland):

```bash
(
  set -e
  cd "$HOME/Downloads/pySAred_EH-2.0.0"
  export PYSARED_QT_DIR="$HOME/pysared-qt-build/out"
  prefix="$HOME/pysared-2.0.0-env"
  bash linux/linux-hdf.sh "$prefix"
  QT_QPA_PLATFORM=xcb "$prefix/env/bin/python" -I linux/preflight.py "$prefix/preflight.json"
)
```

The explicit `QT_QPA_PLATFORM=xcb` is important: the generic source preflight otherwise defaults to offscreen mode, which the managed graphical check rejects. A site using a different verified display plugin must select it explicitly. The installer checks the manifest, pinned wheels, HDF5 2.3.1, patched QtGui and restricted Pillow; the preflight also checks synthetic replay and installed native files. Keep the installation prefix fixed and avoid spaces in its path.

Launch after the graphical preflight succeeds:

```bash
cd "$HOME/Downloads/pySAred_EH-2.0.0" &&
QT_QPA_PLATFORM=xcb "$HOME/pysared-2.0.0-env/env/bin/python" -I pySAred_EH.py
```

## 5. Windows — Python source instead of the EXE

Install standard **64-bit Python 3.13** from [python.org](https://www.python.org/downloads/windows/) with its launcher. In the Start menu search for **PowerShell**. The following uses only the source ZIP in Downloads. Move an older extraction elsewhere first. Paste the entire block:

```powershell
& {
    $ErrorActionPreference = 'Stop'
    Set-Location "$HOME\Downloads"
    $zip = 'pySAred_EH-2.0.0-source.zip'
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne '0aea18fc7b73a1584bcf5a7e980fa795ac12826bb90736137d24afab70d647f5') { throw 'Incorrect source ZIP' }
    if (Test-Path 'pySAred_EH-2.0.0') { throw 'Move the older extracted folder first' }
    Expand-Archive -LiteralPath $zip -DestinationPath .
    Set-Location 'pySAred_EH-2.0.0'
    py -3.13 -m venv .venv
    if ($LASTEXITCODE) { throw 'Python 3.13 is required' }
    & .\.venv\Scripts\python.exe -m pip install --upgrade pip
    if ($LASTEXITCODE) { throw 'pip setup failed' }
    & .\.venv\Scripts\python.exe -m pip install --only-binary=:all: numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8 pyqtgraph==0.14.0 "h5py>=3.16" "PySide6-Essentials>=6.12.1" Pillow
    if ($LASTEXITCODE) { throw 'Package installation failed' }
    & .\.venv\Scripts\python.exe -m pip check
    if ($LASTEXITCODE) { throw 'Dependency check failed' }
    & .\.venv\Scripts\python.exe -I site_check.py
    if ($LASTEXITCODE) { throw 'Source check failed' }
}
```

Launch later in PowerShell:

```powershell
Set-Location "$HOME\Downloads\pySAred_EH-2.0.0" -ErrorAction Stop
& .\.venv\Scripts\python.exe -I pySAred_EH.py
```

No PowerShell execution-policy changes or activation scripts are needed. For the controlled Windows source/build environment, developers should follow `REBUILD.md` and `build.ps1` with the approved toolchain and patched QtGui prerequisite. The portable EXE already supplies the validated Windows runtime.

## 6. Anaconda / Miniconda / Miniforge — alternative source setup

Use your institution's approved Conda distribution and channels. Create a new named environment solely for pySAred; do not install these packages into base. The following uses Conda for Python and pip, then pip wheels for the application dependencies to avoid mixing competing Qt installations. If `pysared-200` already exists, do not overwrite it; choose a fresh name consistently or reuse an earlier verified setup.

First verify the ZIP and extract it into Downloads. The next verification commands work without creating a venv. If you already extracted the verified ZIP, skip the extraction and ensure you use that matching folder. If you have an older extraction, move it elsewhere.

### Windows — Anaconda Prompt (not PowerShell)

Open **Anaconda Prompt** from the Start menu. If not already extracted, paste these two lines one at a time, checking the SHA-256 against section 2 before extracting with File Explorer (**Extract All**):

```bat
cd /d "%USERPROFILE%\Downloads"
certutil -hashfile pySAred_EH-2.0.0-source.zip SHA256
```

When File Explorer asks for the extraction destination, choose your **Downloads** folder itself (not a new folder named after the ZIP). This puts the ZIP's internal root folder directly inside Downloads. Then paste one line at a time; stop on errors:

```bat
cd /d "%USERPROFILE%\Downloads\pySAred_EH-2.0.0"
conda create -n pysared-200 python=3.13 pip -y
conda activate pysared-200
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8 pyqtgraph==0.14.0 "h5py>=3.16" "PySide6-Essentials>=6.12.1" Pillow
python -m pip check
python -I site_check.py
```

Launch each time from Anaconda Prompt:

```bat
cd /d "%USERPROFILE%\Downloads\pySAred_EH-2.0.0"
conda activate pysared-200
python -I pySAred_EH.py
```

### macOS/Linux — Terminal with Conda initialized

On macOS open Terminal; choose a native Conda distribution for your processor. If `conda --version` fails, open a fresh terminal after completing the distribution's official shell setup (do not mix it with the python.org venv). If not already extracted, paste this block (on Linux too, where `shasum` is installed; otherwise use the extraction block in section 4.2):

```bash
cd "$HOME/Downloads" &&
printf '%s  %s\n' '0aea18fc7b73a1584bcf5a7e980fa795ac12826bb90736137d24afab70d647f5' 'pySAred_EH-2.0.0-source.zip' | shasum -a 256 -c &&
test ! -e pySAred_EH-2.0.0 &&
unzip -q pySAred_EH-2.0.0-source.zip
```

Then paste one line at a time:

```bash
cd "$HOME/Downloads/pySAred_EH-2.0.0"
conda create -n pysared-200 python=3.13 pip -y
conda activate pysared-200
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8 pyqtgraph==0.14.0 "h5py>=3.16" "PySide6-Essentials>=6.12.1" Pillow
python -m pip check
python -I site_check.py
```

Launch each time:

```bash
cd "$HOME/Downloads/pySAred_EH-2.0.0"
conda activate pysared-200
python -I pySAred_EH.py
```

When finished, close the application and enter `conda deactivate`. Anaconda Prompt commands use Windows Command Prompt syntax, while macOS/Linux use shell syntax; do not interchange their paths.

## 7. First reduction — all platforms

**Check the example before opening experimental data.** The source ZIP (also included inside the portable Windows ZIP) contains the synthetic example folder `examples/two_slit_vertical`. EXE users should extract the embedded source ZIP to access these examples; Python itself is not needed. Copy that complete folder to a new writable directory.

1. Launch the application and check version 2.0.0.
2. Select **Export → Load reduction summary**. Choose `synthetic_two_slit_summary.txt`, then `synthetic_two_slit.h5`. Wait for verification.
3. Select **Reduce SFM**. Inspect the new files in `reproduced`. Compare the numerical table with `synthetic_two_slit.dat` (61 data rows); keep the covariance and summary. If reproduction fails, check the source version, original synthetic pair and dependencies before changing settings.
4. Clear or forget the loaded summary before starting a new reduction. Select your authorized HDF5/NeXus scan, verify instrument/channel assignment and monitors, choose non-overlapping signal/background ROIs, review angular offsets and input curvature, sample shape/dimensions, footprint coverage, normalization and direct beam, then inspect the reflectivity preview before export.
5. The default resolution is σ; choose FWHM only if required. New reductions default to the two-slit vertical profile within the sample's transverse span. Check whether it is appropriate for your data. Curvature defaults to the existing radian convention; direct degrees/pixel is also available. Curvature interpolation never extrapolates; unsupported cells are excluded according to the support policy in CURVATURE.md. Display overlays and colour limits do not change the reduction.
6. Use a separate output folder, retain original raw files, exported tables, covariance and summary. Do not overwrite accepted earlier scientific reductions.

**Useful checks:** For a source evaluation, `site_check.py` is a basic environment check, not an end-to-end numerical or security check; the example replay checks the reduction. If reporting trouble, include OS/version, CPU architecture, Python version, preflight report and error text. Remove private paths and experiment identifiers.

For Windows and managed Linux reference builds, refer to SECURITY.md and REBUILD.md for native component controls; for other source environments confirm the installed HDF5 and Qt versions, patch status, trusted font handling, and Pillow mitigation with your administrator before approving research use. A newer dependency is not automatically equivalent to the validated reference.

## 8. Updates, removal and further help

Do not update the active evaluation environment in place just before critical work. Use a separate environment for a changed release and repeat the synthetic replay. For a venv, remove only that dedicated `.venv` after closing pySAred; keep your data and results. For Conda, deactivate it and, if no longer needed, run `conda env remove -n pysared-200`. Do not remove shared software or system runtimes.

Documentation accompanying the source: README.md, CURVATURE.md, INSTALL.md, REBUILD.md, SECURITY.md, and the licence/attribution notices. For Python installation see [Python's macOS guide](https://docs.python.org/3.13/using/mac.html) and [Conda environment guide](https://docs.conda.io/projects/conda/en/stable/user-guide/getting-started.html). The Qt wheel platform details are available on [PyPI](https://pypi.org/project/PySide6-Essentials/6.12.1/). Native security references: [Qt advisory](https://www.qt.io/blog/security-advisory-cve-2026-124632-qt), [HDF5 2.3.1 release](https://forum.hdfgroup.org/t/release-of-hdf5-2-3-1-newsletter-212/13955), [Pillow advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).

This separate guide accompanies the exact validated corrected source and executable; it does not change those assets. Source procedures outside the controlled reference builds remain platform-dependent.
