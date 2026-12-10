# Packaging

| File | Purpose |
| --- | --- |
| `../ClipForge.bat` | Double-click launcher for a normal checkout. First run installs a portable Python, the libraries and ffmpeg **inside the project folder** (via `run.ps1`); later runs just start the app. |
| `run.ps1` | What `ClipForge.bat` runs. Works on local files only — it never downloads application code. |
| `build_launcher.ps1` | Builds `launcher\dist\ClipForge\` (PyInstaller, **one-dir**): `ClipForge.exe` plus its `_internal` folder. A native launcher with an Open / Quit window that starts the bundled server without a console, opens the browser, and stops the server when closed or if it crashes. One-dir avoids the "Failed to remove temporary directory" warning that one-file builds can show on exit. |
| `build_portable.ps1` | Builds a self-contained folder / ZIP (embedded Python, CUDA libs, ffmpeg, `Start.bat`) to hand to people who have nothing installed. |
| `ClipForge.iss` | Inno Setup script that wraps the portable folder in a per-user Windows installer. |
| `Launch.ps1`, `ClipForge.vbs`, `Stop ClipForge.vbs` | Hidden-console launcher and stopper used by the installer's shortcuts. |

## Build a portable bundle

```powershell
cd web; npm ci; npm run build; cd ..
powershell -ExecutionPolicy Bypass -File packaging\build_launcher.ps1         # ClipForge.exe
powershell -ExecutionPolicy Bypass -File packaging\build_portable.ps1          # folder + zip (add -SkipModel to leave out the 1.5-3 GB whisper model)
powershell -ExecutionPolicy Bypass -File packaging\build_portable.ps1 -SkipZip # folder only
```

The output lands in `..\dist_portable`. Install [7-Zip](https://www.7-zip.org/) first: the
bundle is several GB and `Compress-Archive` struggles with that. Test the folder
(`Start.bat`) with a short video before publishing a ZIP.

## Build the installer

```powershell
& "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe" packaging\ClipForge.iss
```

## Distribution notes

- Release hosts such as GitHub Releases cap single files at 2 GB; split the ZIP
  (`7z a -v1900m`) or host it elsewhere.
- The bundle is unsigned, so Windows SmartScreen shows a warning: *More info → Run anyway*.
- `VCRUNTIME140.dll` errors mean the Microsoft Visual C++ Redistributable (x64) is missing.
- Port 8000 busy means another ClipForge/uvicorn is already running.
- The whisper model is not bundled (≈1.5 GB); it downloads on first launch into `models\`.
