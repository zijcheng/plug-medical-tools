# Plug Medical Tools on your own laptop, with Windows 10 or 11. One line in PowerShell:
#
#   irm https://raw.githubusercontent.com/zijcheng/plug-medical-tools/main/install.ps1 | iex
#
# This script fetches two things, uv (a program that brings Python) and the files of this repository, and hands over to
# src\medgemma_tools\install.py, which does the rest and says what it does. Everything goes into one folder, medgemma-tools in
# %LOCALAPPDATA%. It asks for no administrator and changes nothing else on the laptop, but for the icon of the app.
# The same line again brings the newest version. With options:
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/zijcheng/plug-medical-tools/main/install.ps1))) --help
& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'                # its bar makes a download many times slower
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $chip = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
    if ($chip -ne 'AMD64') {
        Write-Host "This app needs a PC with an Intel or AMD chip of 64 bits. This one is $chip."
        return
    }
    $there = if ($env:MEDGEMMA_TOOLS_HOME) { $env:MEDGEMMA_TOOLS_HOME } else { Join-Path $env:LOCALAPPDATA 'medgemma-tools' }
    $files = if ($env:MEDGEMMA_TOOLS_FILES) { $env:MEDGEMMA_TOOLS_FILES } else { 'https://github.com/zijcheng/plug-medical-tools/archive/refs/heads/main.zip' }
    $names = 'UV_NO_CONFIG', 'UV_SYSTEM_CERTS', 'UV_CACHE_DIR', 'UV_PYTHON_INSTALL_DIR', 'UV_PYTHON_INSTALL_BIN', 'UV_PYTHON_INSTALL_REGISTRY', 'MEDGEMMA_TOOLS_HOME', 'PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'CONDA_PREFIX'
    $before = @{}
    foreach ($name in $names) { $before[$name] = [Environment]::GetEnvironmentVariable($name) }
    try {
        Write-Host 'Plug Medical Tools: fetching Python and the files of the app ...'
        $new = Join-Path $there "new.$PID"                  # a folder of this run alone: another window may be at work beside it
        $uv = Join-Path $new 'uv.zip'
        if (Test-Path $new) { Remove-Item -Recurse -Force $new }
        New-Item -ItemType Directory -Force (Join-Path $new 'files') | Out-Null
        Invoke-WebRequest -UseBasicParsing 'https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip' -OutFile $uv
        # Get-FileHash and Expand-Archive are not found where PowerShell 7 started this older PowerShell, and the second one is slow
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $came = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes($uv))) -replace '-'
        if ($came -ne '4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f') {
            throw 'uv did not arrive as it was published: its checksum is another one. Try again.'
        }
        [IO.Compression.ZipFile]::ExtractToDirectory($uv, $new)
        $uv = Join-Path $there 'uv.exe'
        try { Copy-Item -Force (Join-Path $new 'uv.exe') $uv } catch { if (-not (Test-Path $uv)) { throw } }     # in use by another window: then it is there
        Invoke-WebRequest -UseBasicParsing $files -OutFile (Join-Path $new 'files.zip')
        [IO.Compression.ZipFile]::ExtractToDirectory((Join-Path $new 'files.zip'), (Join-Path $new 'files'))
        # Windows fetches the certificate of an address when one of its own programs asks there, and Python reads only those that it has
        try { Invoke-WebRequest -UseBasicParsing -Method Head 'https://huggingface.co/ggml-org/medgemma-2-E4B-it-GGUF/resolve/main/medgemma-2-E4B-it-Q4_K_M.gguf' | Out-Null } catch { }
        $script = Get-ChildItem -Recurse -Path (Join-Path $new 'files') -Filter install.py | Select-Object -First 1

        foreach ($name in 'PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'CONDA_PREFIX') { Remove-Item "Env:$name" -ErrorAction SilentlyContinue }      # nothing of another Python of this user
        $env:UV_NO_CONFIG = '1'
        $env:UV_SYSTEM_CERTS = '1'
        $env:UV_CACHE_DIR = Join-Path $there 'cache'
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $there 'python'
        $env:UV_PYTHON_INSTALL_BIN = '0'
        $env:UV_PYTHON_INSTALL_REGISTRY = '0'
        $env:MEDGEMMA_TOOLS_HOME = $there
        $ErrorActionPreference = 'Continue'                 # what a program writes beside its output is no error of this script
        & $uv run --quiet --no-project --managed-python --python 3.12 $script.FullName @args
    }
    catch {
        Write-Host "It could not be finished. $_"
    }
    finally {
        foreach ($name in $names) {                         # this window is as it was
            if ($null -eq $before[$name]) { Remove-Item "Env:$name" -ErrorAction SilentlyContinue } else { Set-Item "Env:$name" $before[$name] }
        }
    }
} @args
