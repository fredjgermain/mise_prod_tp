# Environment setup with uv

An alternative to the conda environment (`setup.md`). It uses the same packages, listed in `requirements.txt`, installed into a `.venv\` folder at the project root. The conda environment `mise_prod_tp` can stay installed as a fallback.

Why: Smart App Control keeps blocking files in the conda environment (see `env_issues.md`). A uv environment built on 2026-10-26 has not been blocked so far, but it is still unsigned, so this is not guaranteed.

**Python 3.12, not 3.13:** on 2026-10-27, SAC blocked pandas 3.1.0's Python 3.13 build (`algos.cp313-win_amd64.pyd`) in every environment, conda and uv alike. The Python 3.12 build of the same pandas version is a different file, and it was allowed (see `env_issues.md`).

All commands are PowerShell, run from the project root (`tp\`).

## 1. Install uv (once per machine)

```powershell
winget install --id astral-sh.uv -e
```

Open a new terminal afterwards, then check: `uv --version`.

## 2. Create the environment

```powershell
uv venv --python 3.12 --managed-python
```

Creates `.venv\` (already in `.gitignore`). uv downloads Python 3.12 if it doesn't have it yet.

## 3. Install the packages

```powershell
uv pip install -r requirements.txt
```

`uv pip` finds `.venv\` in the current folder without activating it.

## 4. Check that everything loads

```powershell
.venv\Scripts\python -c "import sys, unicodedata, bz2, lzma, queue, hashlib, ssl, sqlite3, numpy, pandas, pyarrow, pandera, sqlalchemy, sklearn, xgboost, statsmodels.api, statsmodels.tsa.stattools, matplotlib, seaborn, requests, portion, holidays, flask, supabase; pandas.DataFrame({'a':[1]}).to_json(); print(sys.version); print('ok')"
```

If it fails with "An Application Control policy has blocked this file", see section 9.

## 5. Save the exact versions (lock file)

```powershell
uv pip freeze > requirements.lock.txt
```

`requirements.txt` stays loose for development. `requirements.lock.txt` records the exact versions that worked, so a rebuild can reproduce them:

```powershell
uv pip sync requirements.lock.txt
```

`sync` makes the environment match the file exactly. It also removes packages that aren't listed.

## 6. Use the environment

Activate it in a terminal:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell says "running scripts is disabled", allow scripts for this terminal only, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Leave it with `deactivate`. Without activating, call the interpreter directly: `.venv\Scripts\python src\main.py`.

The executables in `.venv\Scripts\` (`pytest.exe`, `flask.exe`, ...) are small unsigned launchers. If one is blocked, use `python -m` instead: `python -m pytest`, `python -m flask`.

**VS Code:** Ctrl+Shift+P, then "Python: Select Interpreter", then `.venv\Scripts\python.exe`. New terminals will activate it automatically. For `exploration.ipynb`, pick the same interpreter as the kernel (top right of the notebook).

## 7. Add a package

1. Add it to `requirements.txt` (and to `environment.yml`, to keep both in step).
2. Install it and refresh the lock file:
   ```powershell
   uv pip install -r requirements.txt
   ```
   ```powershell
   uv pip freeze > requirements.lock.txt
   ```
3. Rerun the check in section 4, including the new package.

## 8. Rebuild from scratch

Close VS Code terminals, the debugger and Jupyter kernels using `.venv` first, since files in use can't be deleted.

```powershell
Remove-Item -Recurse -Force .venv
```

Then repeat sections 2 to 4, or section 2 plus `uv pip sync requirements.lock.txt`.

## 9. If Smart App Control blocks a file

See which file was blocked in the last hour:

```powershell
Get-WinEvent -LogName 'Microsoft-Windows-CodeIntegrity/Operational' -MaxEvents 50 | Where-Object { $_.Id -in 3033,3077 -and $_.TimeCreated -gt (Get-Date).AddHours(-1) } | Format-List TimeCreated, Message
```

- **Interpreter file** (`python312.dll`, `DLLs\*.pyd`): uv's Python is unsigned like conda-forge's. A Python from python.org is signed and avoids this (see below).
- **Package file** (`.venv\Lib\site-packages\...`): PyPI packages are unsigned whichever Python loads them. Waiting a few hours has lifted blocks before (see `env_issues.md`). Turning Smart App Control off is the only lasting fix.

### Optional: signed Python from python.org

```powershell
winget install --id Python.Python.3.12 -e
```

Remove the existing `.venv` first (section 8), then:

```powershell
uv venv --python "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
```

Then sections 3 and 4 as usual. This covers Python's own files, not the compiled packages.
