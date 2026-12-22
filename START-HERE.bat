@echo off
rem SPDX-License-Identifier: Apache-2.0
rem kaiLLM One-Click Windows Deployment (double-click in Explorer or run from PowerShell/CMD).
rem First run: checks your GPU, recommends the best Chimachima/Dondon/Public model for your VRAM
rem at up to 262k context, installs kaiLLM, downloads the model, optionally auto-tunes, and starts
rem the local OpenAI-compatible server with auto-adjusted Consensus decoding.
rem Later runs: jumps straight into starting your saved model (pass --setup to reconfigure).
setlocal
set "PYTHONUTF8=1"
title kaiLLM - One-Click Local Deployment
cd /d "%~dp0"

call :findpy
if defined PY_EXE goto run

echo.
echo  Python 3.12 (64-bit) was not found. Installing Python 3.12 for your user account (no admin needed)...
where winget >nul 2>nul
if errorlevel 1 goto pyorg
winget install -e --id Python.Python.3.12 --scope user --silent --source winget --accept-package-agreements --accept-source-agreements --disable-interactivity
call :findpy
if defined PY_EXE goto run

:pyorg
echo  Downloading official 64-bit Python 3.12 installer from python.org...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest -UseBasicParsing https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe -OutFile \"$env:TEMP\kaillm-python-setup.exe\""
if exist "%TEMP%\kaillm-python-setup.exe" "%TEMP%\kaillm-python-setup.exe" /quiet InstallAllUsers=0 PrependPath=1 Include_launcher=1 Include_test=0
call :findpy
if defined PY_EXE goto run

echo.
echo  Python 3.12 could not be installed automatically.
echo  Please install 64-bit Python 3.12 from https://www.python.org/downloads/ ("Add python.exe to PATH"),
echo  then double-click START-HERE.bat again.
pause
exit /b 1

:run
if defined PY_ARG (
  "%PY_EXE%" %PY_ARG% "%~dp0tools\deploy.py" %*
) else (
  "%PY_EXE%" "%~dp0tools\deploy.py" %*
)
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo  kaiLLM exited with code %RC%.
  pause
)
exit /b %RC%

:findpy
set "PY_EXE="
set "PY_ARG="
py -3.12 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if not errorlevel 1 (
  set "PY_EXE=py"
  set "PY_ARG=-3.12"
  goto :eof
)
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if not errorlevel 1 (
  set "PY_EXE=py"
  set "PY_ARG=-3"
  goto :eof
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if not errorlevel 1 (
  set "PY_EXE=python"
  goto :eof
)
for %%V in (312 313 311 310) do (
  if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
    if not errorlevel 1 (
      set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
      goto :eof
    )
  )
)
goto :eof
