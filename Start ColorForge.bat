@echo off
title ColorForge
rem Double-click to start ColorForge. The first start installs it (internet, about 2 GB, 5 to 15 minutes, once).
cd /d "%~dp0"
if not exist "env\cf\.ready" (
  echo First start: installing ColorForge. This needs internet, about 2 GB of disk and 5 to 15 minutes.
  echo It happens only once. Please keep this window open.
  echo.
  call "env\setup.bat"
  if errorlevel 1 (pause & exit /b 1)
)
echo Starting ColorForge. The app opens in its own window; close this window to stop it.
call "env\run_colorforge.bat"
if errorlevel 1 pause
