# SPDX-License-Identifier: Apache-2.0
# Native Windows PowerShell installer for kaiLLM (x86-64: NVIDIA CUDA 13 OR Intel Arc / AMD Vulkan / CPU).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\install.ps1
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 -Deploy
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 --backend vulkan
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 --vllm-wheel C:\path\to\vllm-windows.whl
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 --dry-run

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DeployFlag = $false
$ForwardArgs = @()
foreach ($a in $args) {
    if ($a -eq "-Deploy" -or $a -eq "--deploy") {
        $DeployFlag = $true
    } else {
        $ForwardArgs += $a
    }
}
$Installer = if ($DeployFlag) { Join-Path $ScriptDir "tools\deploy.py" } else { Join-Path $ScriptDir "tools\install_windows.py" }

function Test-PythonCandidate {
    param([string]$Exe, [string[]]$ExtraArgs)
    try {
        $null = & $Exe @ExtraArgs -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Find-Python {
    $candidates = @(
        @("py", "-3.12"),
        @("py", "-3"),
        @("python"),
        @("python3")
    )
    if ($env:LOCALAPPDATA) {
        foreach ($ver in @("312", "313", "311", "310")) {
            $localPy = Join-Path $env:LOCALAPPDATA "Programs\Python\Python$ver\python.exe"
            if (Test-Path $localPy) {
                $candidates += ,@($localPy)
            }
        }
    }
    foreach ($entry in $candidates) {
        $cmdName = $entry[0]
        $extra = if ($entry.Length -gt 1) { $entry[1..($entry.Length - 1)] } else { @() }
        $resolved = if (Test-Path $cmdName) { $cmdName } else {
            $c = Get-Command $cmdName -ErrorAction SilentlyContinue
            if ($c) { $c.Source } else { $null }
        }
        if ($resolved -and (Test-PythonCandidate -Exe $resolved -ExtraArgs $extra)) {
            return ,$resolved + $extra
        }
    }
    throw "64-bit Python 3.10+ (3.12 recommended) is required to install kaiLLM on Windows. Install Python 3.12 from https://www.python.org/downloads/ and re-run install.ps1."
}

$PyCmd = Find-Python
$Exe = $PyCmd[0]
$PrefixArgs = @()
if ($PyCmd.Length -gt 1) {
    $PrefixArgs = $PyCmd[1..($PyCmd.Length - 1)]
}

& $Exe @PrefixArgs $Installer @ForwardArgs
exit $LASTEXITCODE
