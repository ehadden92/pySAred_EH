$ErrorActionPreference = 'Stop'
$name = "hdf5-2.3.1-win-vs2026_cl.zip"
Invoke-WebRequest "https://github.com/HDFGroup/hdf5/releases/download/2.3.1/$name" -OutFile hdf.zip
if ((Get-FileHash hdf.zip).Hash -ne 'ae3d55db749b99b152bebd1e5cbe4c6f390b53b229ccf8faa82c91bb44396d1a') { throw 'HDF5 hash mismatch' }
Expand-Archive hdf.zip hdf
Expand-Archive hdf/hdf5/HDF5-2.3.1-win64.zip hdf/nested
$env:HDF5_DIR = (Get-ChildItem hdf -Recurse -Filter hdf5.h | Select-Object -First 1).Directory.Parent.FullName
if (!$env:HDF5_DIR) { throw 'Missing HDF5 headers' }
$env:HDF5_VERSION = '2.3.1'
$env:PATH = "$env:HDF5_DIR\bin;$env:PATH"
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --force-reinstall --no-deps --no-build-isolation ./h5src
if ($LASTEXITCODE) {throw 'h5py build failed'}
foreach ($lib in 'hdf5.dll','hdf5_hl.dll') {
    Copy-Item "$env:HDF5_DIR\bin\$lib" .venv\Lib\site-packages\h5py
}
& $py -c "import h5py;print(h5py.version.info);assert h5py.version.hdf5_version=='2.3.1'"
