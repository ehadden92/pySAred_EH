# Rebuilding the Windows x64 candidate

Use a fresh extraction of the matching source on a Windows x64 development machine. Install Git, PowerShell 7, Python 3.13.17 x64 with the Python launcher, Visual Studio 2022 C++ tools and the system Microsoft VC++ v14 runtime. Check the source ZIP against the trusted archive digest. Review build.ps1 and packaging_windows before running scripts.

## Patched QtGui prerequisite

Use the verified QtGui matching your platform. Set PYSARED_QT_DIR to its absolute directory. The installation checks the pinned hash and confirms that the replacement loads from the dedicated Python environment.

To reproduce the library, use a short, empty private directory outside any Git checkout. Copy qtfix/fix.zip there. Supply the verified Qt 6.12.1 single source archive as qt.tar.xz or let the builder download it. In this directory use Python 3.13 to run the absolute path to qtfix/build.py with Git, tar, CMake and Ninja available. Use the x64 Visual Studio 2022 native tools prompt on Windows. On Ubuntu 24.04 install the build prerequisites below in addition to the application dependencies.

```sh
sudo apt-get install build-essential cmake ninja-build git libgl-dev libegl-dev libfontconfig1-dev libxkbcommon-dev libxkbcommon-x11-dev libxcb-cursor-dev libxcb-icccm4-dev libxcb-image0-dev libxcb-keysyms1-dev libxcb-randr0-dev libxcb-render-util0-dev libxcb-shape0-dev libxcb-sync-dev libxcb-xfixes0-dev libxcb-xkb-dev libxcb-xinerama0-dev libvulkan-dev libatspi2.0-dev libxcb-util-dev libwayland-dev wayland-protocols libwayland-bin libx11-xcb-dev libxrender-dev libxext-dev libxcb-glx0-dev zlib1g-dev
```

The Windows build fetches Vulkan headers at the exact Khronos revision in qtfix/build.py. These headers are build inputs. The builder verifies the source archive, Qt patch ZIP and both diffs. It applies the two changes to qfontengine_ft.cpp. Changes to Qt's separate test tree are excluded. Compare out/patched.txt to the recorded renderer hash in qtfix/qt-hashes.json. Review the build log and output. Independent builds can differ. For an independently reviewed build, record the new library hash in your editable qtfix/qt-hashes.json, regenerate the manifest and retest. Use the absolute out directory for PYSARED_QT_DIR. On Windows set it in PowerShell with `$env:PYSARED_QT_DIR = 'D:\q\out'`. For Linux use the export in INSTALL.md.

## Windows application

Run `./build.ps1` from the extracted directory in PowerShell. Network access is required for build dependencies. The scripts use hashed wheels, build NumPy against OpenBLAS with the system runtime, check out a specific h5py revision and build against HDF5 2.3.1. The build runs the included test suite before packaging. All required tests and fixtures are in this source kit. The build moves the EXE into a fresh directory, runs its self-test and writes the candidate folder. No signing key is needed. Independent builds can have different hashes.

## Relinking and debugging

Qt, PySide6 and Shiboken use LGPLv3. Modification and reverse engineering for debugging such changes are permitted. Use the accompanying application source, build scripts and the corresponding library sources. The archive index in source-archives.json records upstream locations and digests. The helper packaging_windows/qt_sources.py verifies the Qt and PySide source downloads.

To substitute compatible libraries, build matching replacement wheels, update their exact versions and SHA-256 values in packaging_windows/requirements-win.lock, and provide them via an approved package source. Update notices for changed components. Regenerate MANIFEST_SHA256.txt with `python refresh_manifest.py` after reviewing changes in a clean source tree. Run the build again and test the replacement. Distribute notices and corresponding source alongside any binary in accordance with the applicable licences.

The Windows spec takes the CPython OpenSSL 3.5.10 pair from the pinned python/cpython-bin-deps revision in build.ps1. The packaging check verifies both hashes and the runtime version. The host Python may use a different OpenSSL. Use a serviced build environment. For Linux, follow INSTALL.md and keep the installer files together.

Keep the application kit with the corresponding upstream source set. Run `python collect.py pySAred_EH-2.0.0-source.zip source-set` beside the archive to reproduce that set. All inputs are checked against source-archives.json. The distributor must provide continued access to the matching sources and any downstream changes.
