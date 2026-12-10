<#
  build_launcher.ps1 - builds launcher\dist\ClipForge\ (PyInstaller, "one-dir", no console).

  ClipForge.exe is only a launcher: it must sit next to the python\, app\ and ffmpeg\
  folders that build_portable.ps1 creates (which copies the whole launcher folder in).

  One-dir on purpose: a one-file build unpacks itself into %TEMP% on every start and,
  on exit, can fail to delete that folder and show a "Failed to remove temporary
  directory" warning. One-dir has nothing to unpack, starts faster, and is less
  likely to trip antivirus heuristics.

  Run:  powershell -ExecutionPolicy Bypass -File packaging\build_launcher.ps1
#>

$ErrorActionPreference = "Stop"
$Root   = Split-Path -Parent $PSScriptRoot
$Venv   = Join-Path $env:TEMP "cf_launcher_venv"
$Work   = Join-Path $env:TEMP "cf_pyi_work"
$Dist   = Join-Path $Root "launcher\dist"
$Icon   = Join-Path $Root "packaging\ClipForge.ico"
$Script = Join-Path $Root "launcher\clipforge_launcher.py"

if (Test-Path $Venv) { Remove-Item $Venv -Recurse -Force }
python -m venv $Venv 2>$null
if (-not (Test-Path (Join-Path $Venv "Scripts\pip.exe"))) {
  # Some Python builds ship a broken ensurepip: create the venv without pip and
  # let the system pip install into it instead.
  if (Test-Path $Venv) { Remove-Item $Venv -Recurse -Force }
  python -m venv --without-pip $Venv
  python -m pip --python (Join-Path $Venv "Scripts\python.exe") install --quiet pyinstaller
} else {
  & (Join-Path $Venv "Scripts\python.exe") -m pip install --quiet pyinstaller
}
$VPy = Join-Path $Venv "Scripts\python.exe"

if (Test-Path $Dist) { Remove-Item $Dist -Recurse -Force }
& $VPy -m PyInstaller --noconfirm --clean --onedir --noconsole --name ClipForge `
  --icon $Icon --add-data "$Icon;." `
  --distpath $Dist --workpath $Work --specpath $Work $Script

if (-not (Test-Path (Join-Path $Dist "ClipForge\ClipForge.exe"))) { throw "ClipForge.exe was not produced." }
Write-Host "Built $Dist\ClipForge\ClipForge.exe (with its _internal folder)" -ForegroundColor Green
