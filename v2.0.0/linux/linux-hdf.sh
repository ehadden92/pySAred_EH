#!/usr/bin/env bash
# Run from a verified 2.0.0 source directory on Ubuntu x86-64.
# Use an empty, private, permanent prefix outside the source tree.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
prefix=$(realpath -m "${1:?Specify a new installation prefix}")
[[ "$prefix" == /* && "$prefix" != *" "* && "$prefix" != "$PWD" && "$prefix" != "$PWD/"* && ! -e "$prefix" ]] || exit 2
sha256sum --quiet -c MANIFEST_SHA256.txt
mkdir "$prefix"
python3.13 -m venv "$prefix/env"
py="$prefix/env/bin/python"
"$py" -I - "$prefix" <<'PY'
import json,sys,hashlib,urllib.request
from pathlib import Path
src=json.load(open("source-archives.json"))
for component in ("HDF5","h5py"):
    item=src[component]
    with urllib.request.urlopen(item['url'],timeout=120) as h:data=h.read()
    if hashlib.sha256(data).hexdigest()!=item['sha256']:raise SystemExit("Incorrect source hash")
    (Path(sys.argv[1])/(component+'.tar.gz')).write_bytes(data)
PY
cd "$prefix"
grep '^pillow==' "$here/linux-cp313.lock" > pillow-input.lock
grep -v '^pillow==' "$here/linux-cp313.lock" > remaining.lock
"$py" -I -m pip download --only-binary=:all: --no-deps --require-hashes -r pillow-input.lock -d original
"$py" -I "$here/minimal_pillow.py"
"$py" -I -m pip install --no-index --no-deps ./pillow-*.whl
"$py" -I -m pip install --only-binary=:all: --require-hashes -r remaining.lock
"$py" -I -c "from importlib.util import find_spec; assert not find_spec('PIL.ImageMath') and not find_spec('PIL._imagingmath')" 
"$py" -I "$here/../qtfix/install.py"
mkdir hdf-src
tar -xzf HDF5.tar.gz -C hdf-src
mapfile -t roots < <(find hdf-src -type f -path '*/src/H5.c')
[[ ${#roots[@]} -eq 1 ]] || { echo "Unexpected HDF5 source layout"; ls hdf-src; exit 1; }
src=$(dirname "$(dirname "${roots[0]}")")
cmake -S "$src" -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_INSTALL_PREFIX="$prefix/hdf" -DCMAKE_INSTALL_LIBDIR=lib \
 -DCMAKE_INSTALL_RPATH="$prefix/hdf/lib" -DBUILD_SHARED_LIBS=ON \
 -DBUILD_TESTING=OFF -DHDF5_BUILD_TOOLS=OFF -DHDF5_BUILD_EXAMPLES=OFF \
 -DHDF5_BUILD_HL_LIB=ON -DHDF5_ENABLE_Z_LIB_SUPPORT=ON -DHDF5_ENABLE_ZLIB_SUPPORT=ON \
 -DHDF5_ENABLE_SZIP_SUPPORT=OFF -DHDF5_BUILD_CPP_LIB=OFF -DHDF5_BUILD_FORTRAN=OFF
cmake --build build --parallel 3
cmake --install build
"$py" -m pip install --only-binary=:all: --require-hashes -r "$here/build.lock"
export HDF5_DIR="$prefix/hdf" HDF5_VERSION=2.3.1
export LDFLAGS="-Wl,-rpath,$prefix/hdf/lib"
"$py" -m pip install --no-build-isolation --no-deps --no-cache-dir ./h5py.tar.gz
"$py" -I - <<'PY'
import h5py,os
assert h5py.version.hdf5_version=='2.3.1'
assert os.environ['HDF5_DIR']+'/lib/libhdf5' in open('/proc/self/maps').read()
assert h5py.h5z.filter_avail(h5py.h5z.FILTER_DEFLATE)
print('Verified HDF5 2.3.1 and gzip')
PY
"$py" -m pip check
