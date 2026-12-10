<#
  run.ps1 - ClipForge Windows setup + launcher (works from a normal checkout/zip).

  First run installs everything INSIDE the project folder (nothing global):
    python\   portable Python runtime (no system Python needed)
    ffmpeg\   ffmpeg.exe / ffprobe.exe
    .deps_ok  marker - libraries (incl. NVIDIA CUDA runtime) are installed
  Later runs skip whatever is already there and just start the app.
  The whisper model and caption fonts are fetched by the app itself on first use.

  Start it with ClipForge.bat in the project root.
#>

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

# --- Config ----------------------------------------------------------------
$PyVer = "3.11.9"
$Base  = Split-Path -Parent $PSScriptRoot          # project root (contains app\, web\, requirements.txt)
Set-Location $Base
$Py = Join-Path $Base "python\python.exe"
$TotalSteps = 4

function Say($m)  { Write-Host "==> $m" -ForegroundColor Cyan }
function Warn($m) { Write-Host "!!  $m" -ForegroundColor Yellow }
# Native commands (python/pip) do not throw on failure in PowerShell, so check the
# exit code - otherwise a failed install would still be marked as done.
function Assert-Ok($what) {
  if ($LASTEXITCODE -ne 0) {
    throw "Failed while $what (exit code $LASTEXITCODE). If this folder's path is very long, move ClipForge to a shorter path such as C:\ClipForge and run it again."
  }
}
# Run python quietly and report success. Windows PowerShell 5.1 turns a native
# command's stderr into a terminating error under ErrorActionPreference=Stop, so
# relax it for this probe only.
function Test-Py {
  $old = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try { & $Py @args 2>&1 | Out-Null; return ($LASTEXITCODE -eq 0) }
  catch { return $false }
  finally { $ErrorActionPreference = $old }
}
function Step($n, $label, $already) {
  Write-Host ""
  if ($already) { Write-Host "[$n/$TotalSteps] $label -- already installed, skipping" -ForegroundColor DarkGray }
  else { Write-Host "[$n/$TotalSteps] $label -- installing now..." -ForegroundColor Green }
}

# Download with a visible progress bar and one retry, so a slow connection looks
# like progress instead of a frozen window.
function Get-FileWithProgress($Url, $OutFile, $Label) {
  for ($attempt = 1; $attempt -le 2; $attempt++) {
    $prev = $ProgressPreference
    try {
      Write-Host "    Downloading $Label ..." -ForegroundColor DarkCyan
      $ProgressPreference = "Continue"
      Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $OutFile -TimeoutSec 180
      $ProgressPreference = $prev
      return
    } catch {
      $ProgressPreference = $prev
      if ($attempt -ge 2) {
        Warn "Could not download $Label after 2 tries: $($_.Exception.Message)"
        Warn "Check your internet connection and run ClipForge.bat again."
        throw
      }
      Warn "$Label download failed once, retrying in 3s..."
      Start-Sleep -Seconds 3
    }
  }
}

if (-not (Test-Path (Join-Path $Base "app\main.py"))) {
  throw "app\main.py not found next to this script. Run ClipForge.bat from the project folder."
}

Write-Host ""
Write-Host "  ============================================" -ForegroundColor Magenta
Write-Host "   ClipForge -- 100% local video clipper" -ForegroundColor Magenta
Write-Host "  ============================================" -ForegroundColor Magenta
Write-Host "  Project folder: $Base"

# --- 1) Portable Python -----------------------------------------------------
Step 1 "Python (portable runtime)" (Test-Path $Py)
if (-not (Test-Path $Py)) {
  $z = Join-Path $env:TEMP "cf_py.zip"
  Get-FileWithProgress "https://www.python.org/ftp/python/$PyVer/python-$PyVer-embed-amd64.zip" $z "Python $PyVer"
  Expand-Archive $z (Join-Path $Base "python") -Force
  # Enable `import site` so pip and installed libraries work.
  $pth = Get-ChildItem (Join-Path $Base "python") -Filter "python*._pth" | Select-Object -First 1
  (Get-Content $pth.FullName) -replace '^\s*#\s*import site\s*$', 'import site' | Set-Content $pth.FullName -Encoding Ascii
  if (-not (Select-String -Path $pth.FullName -Pattern '^import site' -Quiet)) {
    Add-Content $pth.FullName "import site" -Encoding Ascii
  }
}
# pip is checked on its own: a first run that stopped after unpacking Python
# would otherwise leave a Python without pip that is never repaired.
if (-not (Test-Py -m pip --version)) {
  $pth = Get-ChildItem (Join-Path $Base "python") -Filter "python*._pth" | Select-Object -First 1
  if ($pth -and -not (Select-String -Path $pth.FullName -Pattern '^import site' -Quiet)) {
    Add-Content $pth.FullName "import site" -Encoding Ascii
  }
  Say "Bootstrapping pip..."
  $gp = Join-Path $env:TEMP "cf_getpip.py"
  Get-FileWithProgress "https://bootstrap.pypa.io/get-pip.py" $gp "pip installer"
  & $Py $gp --no-warn-script-location
  Assert-Ok "pip bootstrap"
}

# --- 2) Libraries -----------------------------------------------------------
$marker = Join-Path $Base ".deps_ok"
# The marker holds a hash of requirements.txt: a new library in an update (e.g.
# streamlink for the Live clipper) triggers a reinstall. A quick import check
# also repairs a marker left behind by an install that did not finish.
$reqHash = (Get-FileHash (Join-Path $Base "requirements.txt") -Algorithm SHA256).Hash
$depsOk = (Test-Path $marker) -and ((Get-Content $marker -Raw).Trim() -eq $reqHash)
if ($depsOk -and -not (Test-Py -c "import uvicorn, fastapi, faster_whisper, streamlink")) { $depsOk = $false }
Step 2 "Python libraries + GPU (CUDA) support" $depsOk
if (-not $depsOk) {
  Say "Installing libraries (one time, needs internet and a few minutes)..."
  & $Py -m pip install --no-warn-script-location -r (Join-Path $Base "requirements.txt")
  Assert-Ok "installing the Python libraries"
  Say "Installing NVIDIA CUDA runtime (used only if you have an NVIDIA GPU)..."
  & $Py -m pip install --no-warn-script-location `
      "faster-whisper==1.2.1" "ctranslate2==4.8.0" `
      "nvidia-cublas-cu12==12.9.2.10" "nvidia-cuda-nvrtc-cu12==12.9.86" "nvidia-cudnn-cu12==9.23.2.1"
  Assert-Ok "installing the CUDA runtime"
  $reqHash | Out-File $marker -Encoding Ascii
  Say "Libraries ready."
}

# --- 3) ffmpeg --------------------------------------------------------------
$ffExe = Join-Path $Base "ffmpeg\ffmpeg.exe"
Step 3 "ffmpeg" (Test-Path $ffExe)
if (-not (Test-Path $ffExe)) {
  $z = Join-Path $env:TEMP "cf_ff.zip"
  Get-FileWithProgress "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" $z "ffmpeg"
  $fx = Join-Path $env:TEMP "cf_ff"; if (Test-Path $fx) { Remove-Item $fx -Recurse -Force }
  Expand-Archive $z $fx -Force
  New-Item -ItemType Directory -Force (Join-Path $Base "ffmpeg") | Out-Null
  Copy-Item (Get-ChildItem $fx -Recurse -Filter ffmpeg.exe | Select-Object -First 1).FullName $ffExe -Force
  $fp = Get-ChildItem $fx -Recurse -Filter ffprobe.exe | Select-Object -First 1
  if ($fp) { Copy-Item $fp.FullName (Join-Path $Base "ffmpeg\ffprobe.exe") -Force }
}

if (-not (Test-Path (Join-Path $Base "web\dist\index.html"))) {
  Warn "web\dist is missing - build the frontend once: cd web; npm ci; npm run build"
}

# --- 4) Launch --------------------------------------------------------------
Step 4 "Starting ClipForge" $false
$env:PATH = (Join-Path $Base "ffmpeg") + ";" + (Join-Path $Base "python") + ";" + $env:PATH
$env:HF_HOME = Join-Path $Base "models"          # the whisper model is cached here
$env:HF_HUB_DISABLE_TELEMETRY = "1"

Write-Host ""
Write-Host "  Your browser will open http://127.0.0.1:8000 in a few seconds."
Write-Host "  First run only: the whisper model downloads inside the app, with a progress bar."
Write-Host "  Close this window to stop ClipForge."
Write-Host ""

Start-Process "cmd" -ArgumentList '/c timeout /t 6 >nul & start "" http://127.0.0.1:8000' -WindowStyle Hidden
& $Py -m uvicorn app.main:app --host 127.0.0.1 --port 8000
