$ErrorActionPreference='Stop'
$root = "$env:SystemRoot\System32"
foreach ($dll in 'msvcp140.dll','vcruntime140.dll','vcruntime140_1.dll','ucrtbase.dll') {
    $lib = Get-Item -LiteralPath (Join-Path $root $dll)
    Write-Output "Host runtime $dll $($lib.VersionInfo.FileVersion)"
}
