@echo off
title ColorForge - add CineForge models
rem Double-click once to add CineForge's two optional vision models (Depth Anything V2 Small and SigLIP 2 base, Apache-2.0).
cd /d "%~dp0"
if not exist "env\cf\.ready" (echo Start ColorForge once first: double-click "Start ColorForge.bat". & pause & exit /b 1)
set "PY=env\cf\python.exe"
if not exist "%PY%" set "PY=env\cf\Scripts\python.exe"
echo Adds CineForge's depth look and scene-matched film colours.
echo Needs internet, about 2 GB of downloads (deleted afterwards; 450 MB stays) and 5 to 10 minutes.
echo Close ColorForge first.
echo.
"%PY%" -m pip install --disable-pip-version-check transformers==5.21.0 || goto fail
"%PY%" -W ignore "env\add_cineforge_models.py" || goto fail
pause
exit /b 0
:fail
echo.
echo Adding the models did not finish. Check the internet connection and run this file again.
pause
exit /b 1
