@echo off
rem One-time setup for ColorForge: makes env\cf with Python 3.12 and the packages ColorForge needs.
rem Needs internet, about 2 GB of disk and 5 to 15 minutes. If Python 3.12 is not installed, it fetches uv
rem (a small open-source Python installer by Astral, MIT/Apache-2.0) into env\uv, which brings its own Python.
setlocal
set "HERE=%~dp0"
if exist "%HERE%cf\.ready" (echo ColorForge is already set up. & exit /b 0)
call :findpy
if defined PY goto pip
py -3.12 -c "" >nul 2>&1
if not errorlevel 1 (
  echo Making the Python environment with the installed Python 3.12 ...
  py -3.12 -m venv "%HERE%cf" || goto fail
  goto made
)
set "UV=%HERE%uv\uv.exe"
if not exist "%UV%" (
  echo Downloading uv 0.13.7, which installs Python 3.12 for ColorForge only ...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest 'https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-pc-windows-msvc.zip' -OutFile '%HERE%uv.zip'; Expand-Archive -Force '%HERE%uv.zip' '%HERE%uv'; Remove-Item '%HERE%uv.zip'"
  if not exist "%UV%" goto fail
)
set "UV_PYTHON_INSTALL_DIR=%HERE%uv\python"
echo Installing Python 3.12 for ColorForge ...
"%UV%" venv --python 3.12 --seed "%HERE%cf" || goto fail
:made
call :findpy
if not defined PY goto fail
:pip
echo Installing packages (the largest is PyTorch, about 200 MB) ...
"%PY%" -m pip install --disable-pip-version-check --upgrade pip || goto fail
"%PY%" -m pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu || goto fail
"%PY%" -m pip install --disable-pip-version-check -r "%HERE%..\requirements.txt" || goto fail
echo ok> "%HERE%cf\.ready"
echo.
echo Setup done. Start ColorForge with "Start ColorForge.bat".
exit /b 0
:findpy
set "PY="
if exist "%HERE%cf\python.exe" set "PY=%HERE%cf\python.exe"
if exist "%HERE%cf\Scripts\python.exe" set "PY=%HERE%cf\Scripts\python.exe"
exit /b 0
:fail
echo.
echo Setup did not finish. Check the internet connection and run it again; it continues where it stopped.
exit /b 1
