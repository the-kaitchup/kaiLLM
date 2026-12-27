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
echo  64-bit Python 3.10+ (3.12 recommended) was not found.
echo.
echo  Please install Python once using either option below, then double-click START-HERE.bat again:
echo    1. In PowerShell or Terminal:  winget install Python.Python.3.12
echo    2. Official installer:         https://www.python.org/downloads/windows/
echo       (Check "Add python.exe to PATH" during setup)
echo.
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
where /q py >nul 2>nul
if not errorlevel 1 (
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
)
for %%V in (312 313 311 310) do (
  if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
    if not errorlevel 1 (
      set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
      goto :eof
    )
  )
  if exist "%ProgramFiles%\Python%%V\python.exe" (
    "%ProgramFiles%\Python%%V\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
    if not errorlevel 1 (
      set "PY_EXE=%ProgramFiles%\Python%%V\python.exe"
      goto :eof
    )
  )
)
for /f "delims=" %%P in ('where python 2^>nul') do (
  echo "%%P" | findstr /i "\\WindowsApps\\" >nul 2>nul
  if errorlevel 1 (
    "%%P" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
    if not errorlevel 1 (
      set "PY_EXE=%%P"
      goto :eof
    )
  )
)
goto :eof
