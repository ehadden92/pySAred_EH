# Build an editable private evaluation copy on a Windows x64 development machine.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if ((Test-Path .venv) -or (Test-Path h5src)) {throw 'Use a clean extracted source directory.'}
py -3.13 -m venv .venv
if ($LASTEXITCODE) {throw 'Python 3.13 is required'}
$py = '.\.venv\Scripts\python.exe'
foreach ($lock in 'pip.lock','requirements-win.lock') {
    if ($lock -eq 'requirements-win.lock') {
        ./packaging_windows/validate_runtime.ps1
        ./packaging_windows/numpy.ps1
        if ($LASTEXITCODE) {throw 'NumPy build failed'}
    }
    & $py -m pip install --no-deps --only-binary=:all: --require-hashes -r "packaging_windows/$lock"
    if ($LASTEXITCODE) {throw "Install failed: $lock"}
}
& $py -I qtfix/install.py
if ($LASTEXITCODE) {throw 'Patched QtGui required. See REBUILD.md'}
git clone --no-checkout https://github.com/h5py/h5py.git h5src
if ($LASTEXITCODE) {throw 'No h5py source'}
git -C h5src checkout --detach b2f0347c4200333acd89b43733f1caa0c115162f
if ($LASTEXITCODE) {throw 'Wrong h5py source'}
& ./packaging_windows/hdf.ps1
if ($LASTEXITCODE) {throw 'HDF5 validation failed'}
$env:QT_STYLE_OVERRIDE='Fusion'
& $py -I site_check.py
if ($LASTEXITCODE) {throw 'Source environment check failed'}
$null = New-Item -ItemType Directory -Path verified-ssl
$base = 'https://raw.githubusercontent.com/python/cpython-bin-deps/ef8a8d56d8eb5285bef39a1c6c9887f48b9b9d58/amd64'
$hashes = Get-Content -Raw packaging_windows/openssl.json | ConvertFrom-Json -AsHashtable
foreach ($dll in $hashes.Keys) {
    Invoke-WebRequest "$base/$dll" -OutFile "verified-ssl/$dll"
    if ((Get-FileHash "verified-ssl/$dll").Hash -ne $hashes[$dll]) {throw 'OpenSSL digest mismatch'}
}
& $py packaging_windows/build.py
if ($LASTEXITCODE) {throw 'Windows validation failed'}
