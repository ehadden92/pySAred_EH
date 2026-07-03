# Install and run pySAred_EH

This document explains how to install and run the available pySAred_EH versions.

The repository currently provides:

- `pySAred_EH v1.0.1`, the first public pySAred_EH extension compared to the original pySAred code.
- `pySAred_EH v1.1.0`, the newer version adding SuperADAM Nomad NeXus `.nxs` support while preserving the legacy `.h5` workflow.

Official repository:

`https://github.com/ehadden92/pySAred_EH`

Official releases page:

`https://github.com/ehadden92/pySAred_EH/releases`

## 1. Which version should I use?

| Version | Recommended use | Data formats |
|---|---|---|
| `v1.1.0` | Current SuperADAM users, especially data acquired with the Nomad interface | Nomad `.nxs`, legacy `.h5` |
| `v1.0.1` | Reproducing or comparing reductions performed with the earlier public pre-Nomad release | legacy `.h5` |

For new SuperADAM Nomad data, use `v1.1.0`.

For older pre-Nomad reductions, both `v1.1.0` and `v1.0.1` include multiple updates/fixes compared to the legacy code from the original pySAred author. The latest release is recommended unless you specifically need to reproduce a reduction performed with an earlier release.

## 2. Available options

Users can run pySAred_EH in two ways:

1. Download and run the Windows executable package from the GitHub Releases page.
2. Run the Python source code using a Python environment.

At the moment, no macOS application package is provided. macOS and Linux users should run the GUI from the provided Python source code.

## 3. Windows executable packages

### pySAred_EH v1.1.0

Recommended Windows release asset:

`pySAred_EH_v1.1.0_Windows_x64.zip`

This ZIP package contains the Windows executable and all files required by the PyInstaller build. Extract the full ZIP folder before running the program.

Do not move the `.exe` file outside the extracted folder, because it needs the included support files.

After extraction, run:

`pySAred_EH_v110.exe`

### pySAred_EH v1.0.1

Legacy Windows executable:

`pySAred_EH_v1.0.1.exe`

This executable is kept for users who need the previous public pre-Nomad release.

## 4. Browser / Windows SmartScreen warning

The Windows executable packages are not code-signed. Some browsers, Microsoft Defender SmartScreen, or Windows security settings may therefore show warnings such as:

> Make sure you trust this file before you open it.  
> Microsoft Defender SmartScreen couldn't verify if this file is safe because it isn't commonly downloaded.  
> Publisher: Unknown

This warning does not necessarily mean that the file is malware. It usually means that the file is new, not widely downloaded yet, and not signed by a verified publisher.

Users should:

1. download files only from the official GitHub Releases page,
2. verify the SHA256 checksum,
3. run the file only if they trust the source and the checksum matches.

## 5. Verify the downloaded files

### Recommended verification for v1.1.0

For `v1.1.0`, verify the downloaded ZIP file:

`pySAred_EH_v1.1.0_Windows_x64.zip`

Expected SHA256:

`4AFD609959D9DAA0699FE037C89440A61C9B9B2CF8A5FE330BCC6ACF40E5DE45`

To verify the ZIP on Windows, open Command Prompt or PowerShell in the download folder and run:

```powershell
certutil -hashfile pySAred_EH_v1.1.0_Windows_x64.zip SHA256
```

The result should match the SHA256 checksum published in the official release.

If the hash does not match, do not run the program. Delete the file and download it again from the official GitHub Releases page.

### Verification for v1.0.1

For `v1.0.1`, verify the legacy executable:

`pySAred_EH_v1.0.1.exe`

Expected SHA256:

`15c2a0d13c555bb713cf875e563ebfd036f0b08e92d0bde2cc4b915440ed917e`

To verify it on Windows, open Command Prompt or PowerShell in the download folder and run:

```powershell
certutil -hashfile pySAred_EH_v1.0.1.exe SHA256
```

The result should match the SHA256 hash above.

## 6. First launch on Windows

### v1.1.0

1. Download `pySAred_EH_v1.1.0_Windows_x64.zip` from the official GitHub Release.
2. Verify the SHA256 checksum.
3. Extract the complete ZIP folder.
4. Open the extracted folder.
5. Double-click:

`pySAred_EH_v110.exe`

If Windows SmartScreen appears, users who trust the source and have verified the checksum may need to click:

`More info` -> `Run anyway`

or equivalent wording.

### v1.0.1

1. Download `pySAred_EH_v1.0.1.exe` from the official GitHub Release.
2. Verify the SHA256 checksum.
3. Double-click:

`pySAred_EH_v1.0.1.exe`

If Windows SmartScreen appears, users who trust the source and have verified the checksum may need to click:

`More info` -> `Run anyway`

or equivalent wording.

## 7. Build notes for the Windows executable packages

The Windows executable packages are built on Windows from a conda environment and packaged with PyInstaller.

For the `v1.1.0` Windows package, the recommended release asset is a PyInstaller one-directory build distributed as a ZIP file. This is preferred over a single-file executable because it is easier to inspect, easier to debug, and usually more robust for a PyQt / NumPy / SciPy / h5py / Matplotlib application.

Recommended build-trust practices include:

- building from a clean or dedicated conda environment,
- packaging with PyInstaller using `--noupx`,
- keeping the ZIP structure intact,
- publishing `SHA256SUMS.txt`,
- publishing build-environment information,
- scanning the built package with Microsoft Defender before release.

## 8. Running pySAred from Python source code

Users who do not want to use the Windows executable package, or users on macOS/Linux, can run pySAred_EH from the provided Python source code.

Source-code files:

- `pySAred_EH_v110.py` for `v1.1.0`
- `pySAred_EH_v1.0.1.py` for `v1.0.1`

The required Python packages are listed in:

`requirements.txt`

Direct link:

`https://github.com/ehadden92/pySAred_EH/blob/main/requirements.txt`

Recommended source-code methods:

- Windows: Anaconda PowerShell Prompt is recommended for most users.
- macOS: use the validated short Terminal procedure in Section 11.
- Linux: conda is recommended for most users.

## 9. Running from source code on Windows using Anaconda PowerShell Prompt

### Step 1 - Install Anaconda or Miniconda

If Anaconda or Miniconda is not already installed, install one of them first.

After installation, open:

`Anaconda PowerShell Prompt`

This is different from normal PowerShell because it already knows where `conda` is installed.

### Step 2 - Download the source code

Go to the GitHub Releases page:

`https://github.com/ehadden92/pySAred_EH/releases`

Download the source code for the version you want to use.

For `v1.1.0`, use the `v1.1.0` release.

For `v1.0.1`, use the `v1.0.1` release.

Unzip the downloaded source code.

### Step 3 - Go to the source-code directory

In Anaconda PowerShell Prompt, move to the folder where the source code was extracted.

Example for `v1.1.0`:

```powershell
cd "$env:USERPROFILE\Downloads\pySAred_EH-1.1.0"
```

If your folder is somewhere else, replace the path with your actual folder path.

Check the folder contents:

```powershell
dir
```

For `v1.1.0`, you should see files such as:

```text
pySAred_EH_v110.py
requirements.txt
README.md
```

For `v1.0.1`, you should see files such as:

```text
pySAred_EH_v1.0.1.py
requirements.txt
README.md
```

### Step 4 - Create a clean conda environment

Run:

```powershell
conda create -n pysared_env python=3.10 -y
```

This creates a new Python environment named:

`pysared_env`

### Step 5 - Activate the environment

Run:

```powershell
conda activate pysared_env
```

After this, the beginning of the prompt should show:

```text
(pysared_env)
```

### Step 6 - Install the required packages

Run:

```powershell
conda install -c conda-forge pyqt=5 numpy scipy h5py matplotlib pyqtgraph -y
```

This may take a few minutes.

### Step 7 - Start pySAred

For `v1.1.0`, run:

```powershell
python pySAred_EH_v110.py
```

For `v1.0.1`, run:

```powershell
python pySAred_EH_v1.0.1.py
```

The pySAred graphical interface should open. It may take from a few seconds up to a couple of minutes depending on the device, especially on the first launch.

## 10. Running from source code on Windows using normal PowerShell

This method is only recommended if Python is already installed on the computer.

If you are not sure whether Python is installed, use the Anaconda method above instead.

### Step 1 - Open PowerShell

Open the Windows Start menu and search for:

`PowerShell`

Then open it.

### Step 2 - Go to the source-code folder

Example for `v1.1.0`:

```powershell
cd "$env:USERPROFILE\Downloads\pySAred_EH-1.1.0"
```

If your folder is somewhere else, replace the path with your actual folder path.

Check the folder contents:

```powershell
dir
```

### Step 3 - Create a Python virtual environment

Run:

```powershell
python -m venv pysared_env
```

### Step 4 - Activate the environment

Run:

```powershell
.\pysared_env\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then try again:

```powershell
.\pysared_env\Scripts\Activate.ps1
```

After activation, the beginning of the prompt should show:

```text
(pysared_env)
```

### Step 5 - Install the required packages

Run:

```powershell
python -m pip install --upgrade pip
```

Then run:

```powershell
python -m pip install -r requirements.txt
```

### Step 6 - Start pySAred

For `v1.1.0`, run:

```powershell
python pySAred_EH_v110.py
```

For `v1.0.1`, run:

```powershell
python pySAred_EH_v1.0.1.py
```

The pySAred graphical interface should open.

## 11. Running from source code on macOS using the validated short Terminal procedure

No macOS application package is provided yet.

This procedure is recommended for macOS users who do not normally use Terminal. It avoids repeatedly creating environments, avoids relying on temporary folders such as Downloads or Desktop, and creates a reusable launcher.

You only do the setup once. After that, you reuse the same PySAred_EH environment every time.

### What you need

- A macOS computer with internet access.
- The PySAred_EH Python file, for example `pySAred_EH_v110.py`.
- If provided, the `requirements.txt` file that comes with the same release.
- Python 3.12 is recommended. Python 3.10 or newer is acceptable.

Do not worry about where the downloaded files are located. The setup will ask you to select the Python file and will copy it into a safe permanent folder.

After setup, PySAred_EH will live here:

```text
$HOME/PySAred_EH
```

The reusable Python environment will live here:

```text
$HOME/PySAred_EH/pysared_venv
```

### First-time setup

#### Step 1 - Open Terminal

Press `Command + Space`, type `Terminal`, then press `Return`.

Alternatively, open:

```text
Applications -> Utilities -> Terminal
```

#### Step 2 - Copy-paste this whole block

Copy the entire grey box below into Terminal, then press `Return`.

Do not copy it line by line.

```zsh
set -e
conda deactivate 2>/dev/null || true

APP_DIR="$HOME/PySAred_EH"
APP_SCRIPT="$APP_DIR/pySAred_EH.py"
VENV_DIR="$APP_DIR/pysared_venv"
PY_CMD=""

for CANDIDATE in python3.12 python3.11 python3.10 python3; do
  if command -v "$CANDIDATE" >/dev/null 2>&1; then
    if "$CANDIDATE" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
      PY_CMD="$CANDIDATE"
      break
    fi
  fi
done

if [ -z "$PY_CMD" ]; then
  echo "Python 3.10 or newer was not found. Install Python 3.12, then run this setup again."
  open "https://www.python.org/downloads/macos/"
  exit 1
fi

SOURCE_FILE="$(osascript -e 'POSIX path of (choose file with prompt "Select the PySAred_EH Python file")')" || exit 1
SOURCE_DIR="$(dirname "$SOURCE_FILE")"

mkdir -p "$APP_DIR"
cp "$SOURCE_FILE" "$APP_SCRIPT"

if [ -f "$SOURCE_DIR/requirements.txt" ]; then
  cp "$SOURCE_DIR/requirements.txt" "$APP_DIR/requirements.txt"
else
  cat > "$APP_DIR/requirements.txt" <<'REQUIREMENTS'
PyQt5==5.15.11
numpy
h5py
pyqtgraph
scipy
matplotlib
REQUIREMENTS
fi

if [ -x "$VENV_DIR/bin/python" ]; then
  if ! "$VENV_DIR/bin/python" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
    rm -rf "$VENV_DIR"
  fi
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
  rm -rf "$VENV_DIR"
  "$PY_CMD" -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/python" -m pip install --upgrade pip setuptools wheel
"$VENV_DIR/bin/python" -m pip install -r "$APP_DIR/requirements.txt"

mkdir -p "$HOME/Desktop"
cat > "$HOME/Desktop/run_PySAred_EH.command" <<'LAUNCHER'
#!/bin/zsh
"$HOME/PySAred_EH/pysared_venv/bin/python" "$HOME/PySAred_EH/pySAred_EH.py"
LAUNCHER
chmod +x "$HOME/Desktop/run_PySAred_EH.command"

echo "Setup finished. PySAred_EH is starting."
"$VENV_DIR/bin/python" "$APP_SCRIPT"
```

#### Step 3 - Select the Python file

A file-selection window will open.

Select the PySAred_EH Python file, for example:

```text
pySAred_EH_v110.py
```

Then wait. The first setup can take a few minutes because it installs the required packages.

When setup finishes, PySAred_EH should open.

### How to open PySAred_EH later on macOS

After setup, do not create a new environment and do not reinstall packages.

Use either method below.

#### Easiest method

Double-click this file on the Desktop:

```text
run_PySAred_EH.command
```

#### Terminal method

Open Terminal and copy-paste this single command:

```zsh
"$HOME/PySAred_EH/pysared_venv/bin/python" "$HOME/PySAred_EH/pySAred_EH.py"
```

That command uses the already-created `pysared_venv` environment directly.

### How to update PySAred_EH later on macOS

Use this when you receive a new version of the code.

If the release includes a new `requirements.txt` file, keep it in the same folder as the new Python file before running the update command below.

Open Terminal and copy-paste this whole block:

```zsh
set -e
conda deactivate 2>/dev/null || true

APP_DIR="$HOME/PySAred_EH"
APP_SCRIPT="$APP_DIR/pySAred_EH.py"
VENV_DIR="$APP_DIR/pysared_venv"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "The PySAred_EH environment was not found. Please run the first-time setup again."
  exit 1
fi

SOURCE_FILE="$(osascript -e 'POSIX path of (choose file with prompt "Select the new PySAred_EH Python file")')" || exit 1
SOURCE_DIR="$(dirname "$SOURCE_FILE")"

cp "$SOURCE_FILE" "$APP_SCRIPT"

if [ -f "$SOURCE_DIR/requirements.txt" ]; then
  cp "$SOURCE_DIR/requirements.txt" "$APP_DIR/requirements.txt"
  "$VENV_DIR/bin/python" -m pip install --upgrade pip setuptools wheel
  "$VENV_DIR/bin/python" -m pip install -r "$APP_DIR/requirements.txt"
else
  echo "No requirements.txt file was found next to the new code. The existing packages will be reused."
fi

echo "Update finished. PySAred_EH is starting."
"$VENV_DIR/bin/python" "$APP_SCRIPT"
```

Select the new Python file when the file-selection window opens.

The existing `pysared_venv` environment will be reused.

If a new `requirements.txt` file was provided, the required packages will be installed or updated automatically.

### If you are asked to install one extra package manually on macOS

Only do this if the person supporting you gives you a specific package name.

Replace `package_name` with the real package name:

```zsh
"$HOME/PySAred_EH/pysared_venv/bin/python" -m pip install package_name
```

For example, if you were told to install a package named `examplepackage`, the command would be:

```zsh
"$HOME/PySAred_EH/pysared_venv/bin/python" -m pip install examplepackage
```

Do not install random packages unless instructed.

### Important macOS rules

Do not move or rename this folder after setup:

```text
$HOME/PySAred_EH
```

Do not delete this environment folder:

```text
$HOME/PySAred_EH/pysared_venv
```

Do not create a new environment each time.

Do not run old commands that point to Downloads, Desktop, or another temporary folder.

### If Python is missing on macOS

If Terminal opens the Python download page, install Python 3.12 from that page.

After installing Python, close Terminal, open Terminal again, and repeat the first-time setup block.

### If something fails on macOS

Do not try random alternative commands.

Send the person supporting you a screenshot of the Terminal error message.

## 12. Running from source code on Linux using conda

Linux users should run pySAred_EH from the Python source code.

The easiest recommended method on Linux is to use conda.

### Step 1 - Open Terminal

Open the Terminal application.

### Step 2 - Download and unzip the source code

Go to the GitHub Releases page:

`https://github.com/ehadden92/pySAred_EH/releases`

Download the source code for the version you want to use.

For `v1.1.0`, use the `v1.1.0` release.

For `v1.0.1`, use the `v1.0.1` release.

Unzip the downloaded source code.

### Step 3 - Go to the source-code folder

Example for `v1.1.0`:

```bash
cd ~/Downloads/pySAred_EH-1.1.0
```

If your folder is somewhere else, replace the path with your actual folder path.

Check the folder contents:

```bash
ls
```

For `v1.1.0`, you should see files such as:

```text
pySAred_EH_v110.py
requirements.txt
README.md
```

### Step 4 - Create a clean conda environment

Run:

```bash
conda create -n pysared_env python=3.10 -y
```

### Step 5 - Activate the environment

Run:

```bash
conda activate pysared_env
```

After this, the beginning of the prompt should show:

```text
(pysared_env)
```

### Step 6 - Install the required packages

Run:

```bash
conda install -c conda-forge pyqt=5 numpy scipy h5py matplotlib pyqtgraph -y
```

This may take a few minutes.

### Step 7 - Start pySAred

For `v1.1.0`, run:

```bash
python pySAred_EH_v110.py
```

For `v1.0.1`, run:

```bash
python pySAred_EH_v1.0.1.py
```

The pySAred graphical interface should open. It may take from a few seconds up to a couple of minutes depending on the device, especially on the first launch.

## 13. Common issues

### `conda` is not recognized

This usually means Anaconda or Miniconda is not installed, or the wrong terminal was opened.

On Windows, use:

`Anaconda PowerShell Prompt`

instead of normal PowerShell.

On Linux, make sure conda is installed and initialized for your shell.

On macOS, the validated procedure in Section 11 does not require conda. The line `conda deactivate 2>/dev/null || true` is only there to safely leave an active conda environment if one happens to be active.

### `python` is not recognized

Python is not installed, or it is not available in the current terminal.

On Windows, the simplest solution is to install Anaconda or Miniconda and then use:

`Anaconda PowerShell Prompt`

On macOS, run the Section 11 setup. If Python 3.10 or newer is missing, the setup opens the official Python download page.

### The graphical interface does not open

Make sure the environment is activated or that you are using the launcher created by the setup procedure.

For Windows or Linux conda users, run:

```powershell
conda activate pysared_env
```

Then run the appropriate source file:

```powershell
python pySAred_EH_v110.py
```

or:

```powershell
python pySAred_EH_v1.0.1.py
```

For macOS users who followed Section 11, open Terminal and run:

```zsh
"$HOME/PySAred_EH/pysared_venv/bin/python" "$HOME/PySAred_EH/pySAred_EH.py"
```

### A package is missing

If an error says that a module is missing, reinstall the required packages.

For Windows or Linux conda users, run:

```powershell
conda install -c conda-forge pyqt=5 numpy scipy h5py matplotlib pyqtgraph -y
```

For pip users, run:

```powershell
python -m pip install -r requirements.txt
```

For macOS users who followed Section 11, keep `requirements.txt` next to the PySAred_EH Python file and run the macOS update block in Section 11. This updates the reusable `$HOME/PySAred_EH/pysared_venv` environment.

### PowerShell blocks activation of the virtual environment

If this command fails:

```powershell
.\pysared_env\Scripts\Activate.ps1
```

run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then try again:

```powershell
.\pysared_env\Scripts\Activate.ps1
```

This changes the execution policy only for the current PowerShell window.

### The Windows executable is blocked by SmartScreen

This can happen because the executable is not code-signed.

Users should:

1. make sure the file was downloaded from the official GitHub Releases page,
2. verify the SHA256 checksum,
3. if they trust the source, choose `More info` -> `Run anyway` or equivalent wording.

## 14. Summary

Recommended for most current Windows users:

1. Download `pySAred_EH_v1.1.0_Windows_x64.zip` from the GitHub Releases page.
2. Verify the SHA256 checksum published in the release notes or in `SHA256SUMS.txt`.
3. Extract the complete ZIP folder.
4. Run `pySAred_EH_v110.exe`.
5. If SmartScreen appears, use `More info` -> `Run anyway` only if the source and checksum are trusted.

Recommended for users reproducing pre-Nomad reductions:

1. Download `pySAred_EH_v1.0.1.exe` from the GitHub Releases page.
2. Verify the SHA256 hash.
3. Run the executable.

Recommended for macOS users:

1. Download the repository source code for the desired release.
2. Keep the PySAred_EH Python file and `requirements.txt`, if provided, in the same folder.
3. Run the validated first-time setup block in Section 11.
4. Later, open PySAred_EH by double-clicking `run_PySAred_EH.command` on the Desktop.

Recommended for Linux users, or users who prefer conda source-code installation:

1. Download the repository source code for the desired release.
2. Create a clean conda environment.
3. Install the required packages.
4. Run the appropriate source file:

```bash
python pySAred_EH_v110.py
```

or:

```bash
python pySAred_EH_v1.0.1.py
```
