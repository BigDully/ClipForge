@echo off
REM Double-click to install (first run only) and start ClipForge.
REM Everything is installed inside this folder; nothing is downloaded from GitHub.
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0packaging\run.ps1"

echo.
echo   ClipForge has stopped. You can close this window.
pause >nul
