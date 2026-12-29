# Install and check pySAred_EH 2.0.0

Download the named assets from the [v2.0.0 release](https://github.com/ehadden92/pySAred_EH/releases/tag/v2.0.0). The checksums in the release asset `v2.0.0-SHA256SUMS.txt` cover the three named ZIPs. GitHub also generates repository snapshots with different hashes.

## Windows x64

Download `pySAred_EH-2.0.0-Windows-x64.zip`. In PowerShell, from the download directory, run

```powershell
Get-FileHash .\pySAred_EH-2.0.0-Windows-x64.zip -Algorithm SHA256
```

Compare the entire digest with the trusted release record before extraction. Stop on a mismatch. The EXE is **unsigned**. A matching checksum alone does not establish publisher identity. If Windows blocks it, follow local security policy. Do not disable protection.

Extract to a directory you control. Launch `pySAred_EH_2.0.0_Windows_x64.exe` as a standard user. You can move the EXE alone. Python is bundled. If a runtime is missing, use the [Microsoft VC++ x64 runtime](https://aka.ms/vc14/vc_redist.x64.exe) or ask your administrator. Retain the complete distribution for redistribution.

## Ubuntu x86-64

Use `pySAred_EH-2.0.0-source.zip`. Check its digest with `sha256sum`, then extract it. Follow the [QtGui build procedure](v2.0.0/REBUILD.md) and [Linux setup and graphical preflight](v2.0.0/INSTALL.md#linux-and-managed-desktops) in order. A locally compiled library may have a different hash. Review the build before updating a local manifest. Do not substitute stock Qt 6.12.1. The reference system used Ubuntu 24.04, Python 3.13 and X11. Other platforms are unverified.

## First run

Extract the source ZIP included in the Windows package or use the Linux source directory. Copy `examples/two_slit_vertical` to an empty writable location. In **Export → Load reduction summary**, select `synthetic_two_slit_summary.txt`, then `synthetic_two_slit.h5`. After verification, choose **Reduce SFM**. Check that the table in `reproduced` contains 61 data rows. Clear the session before opening your data.

Keep original scans read-only and use separate output folders. To uninstall, remove your executable or dedicated environment. Preserve your data and shared system runtimes.
