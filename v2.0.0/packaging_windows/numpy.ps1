$ErrorActionPreference='Stop'
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install --only-binary=:all: --require-hashes -r "$PSScriptRoot/numpy.lock"
if ($LASTEXITCODE) {throw 'Build tools unavailable'}
$env:PATH = "$(Resolve-Path .venv\Scripts);$env:PATH"
$env:PKG_CONFIG_PATH = "$pwd\blas"
New-Item -ItemType Directory -Path blas | Out-Null
& $py -c "import scipy_openblas64 as b;print(b.get_pkg_config())" | Set-Content -Encoding ascii blas\scipy-openblas.pc
$env:PKG_CONFIG=(Get-Command pkgconf.exe).Source
& $env:PKG_CONFIG --libs scipy-openblas
Invoke-WebRequest 'https://files.pythonhosted.org/packages/76/65/21b3bc86aac7b8f2862db1e808f1ea22b028e30a225a34a5ede9bf8678f2/numpy-2.3.5.tar.gz' -OutFile numpy-2.3.5.tar.gz
if ((Get-FileHash numpy-2.3.5.tar.gz).Hash -ne '784db1dcdab56bf0517743e746dfb0f885fc68d948aba86eeec2cba234bdf1c0') {throw 'NumPy source mismatch'}
& $py -m pip wheel --no-build-isolation --no-deps --no-cache-dir -w wheels -Csetup-args=--vsenv -Csetup-args=-Dallow-noblas=false -Csetup-args=-Duse-ilp64=true -Ccompile-args=-j3 ./numpy-2.3.5.tar.gz
if ($LASTEXITCODE) {throw 'NumPy build failed'}
$whl=(Get-ChildItem wheels/*.whl).FullName
& $py -m pip install --no-deps $whl
if ($LASTEXITCODE) {throw 'NumPy install failed'}
Copy-Item .venv\Lib\site-packages\scipy_openblas64\lib\*.dll .venv\Lib\site-packages\numpy\_core
& $py -c "import numpy as np;print(np.__version__,np.linalg.norm([3.,4.]));np.show_config()"
if ($LASTEXITCODE) {throw 'NumPy import failed'}
Get-FileHash $whl | Format-List

# pkgconf is a compiler helper only. Keep its exact version for the advisory review.
& $py -c "from importlib.metadata import version; import json,pathlib; pathlib.Path('compile-only.json').write_text(json.dumps([dict(name='pkgconf',version=version('pkgconf'))]))"
if ($LASTEXITCODE) {throw 'Compiler inventory failed'}
& $py -m pip uninstall -y pkgconf
if ($LASTEXITCODE) {throw 'Compiler cleanup failed'}
Remove-Item Env:PKG_CONFIG, Env:PKG_CONFIG_PATH -ErrorAction SilentlyContinue
& $py -m pip check
if ($LASTEXITCODE) {throw 'Inconsistent NumPy environment'}
