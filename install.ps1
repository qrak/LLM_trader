param([Parameter(ValueFromRemainingArguments=$true)][string[]]$InstallerArgs)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root
$UvVersion = '0.13.16'
$UvHash = '340717c4fb84fe07e4ffe8fa44c2108626992f7a0c8607dfe780ff7cb915c351'
$UvUrl = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"

function Test-Python313([string]$Exe) {
    if (-not $Exe -or -not (Test-Path -LiteralPath $Exe)) { return $false }
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'SilentlyContinue'
    & $Exe -c "import sys; raise SystemExit(0 if sys.implementation.name == 'cpython' and sys.version_info[:2] == (3, 13) and sys.maxsize > 2**32 else 1)" 2>$null | Out-Null
    $code = $LASTEXITCODE
    $ErrorActionPreference = $previous
    return $code -eq 0
}

if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
    Write-Error 'The installer requires Windows x64 10 or newer.'
    exit 2
}

$Python = $null
if ($env:LLM_TRADER_PYTHON) {
    if (Test-Python313 $env:LLM_TRADER_PYTHON) { $Python = $env:LLM_TRADER_PYTHON } else { Write-Error 'LLM_TRADER_PYTHON is not a 64-bit CPython 3.13 interpreter.'; exit 2 }
} elseif ($env:LLM_TRADER_FORCE_UV -ne '1') {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd -and (Test-Python313 $cmd.Source)) { $Python = $cmd.Source }
}

if (-not $Python) {
    $Tools = Join-Path $Root '.installer\tools'
    $Uv = Join-Path $Tools 'uv.exe'
    New-Item -ItemType Directory -Force -Path $Tools, (Join-Path $Root '.installer\cache') | Out-Null
    if (-not (Test-Path -LiteralPath $Uv)) {
        $Archive = Join-Path $Tools 'uv.zip'
        $Extract = Join-Path $Tools 'uv-extract'
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Write-Host 'Downloading project-local uv 0.13.16 into .installer/tools...'
        & curl.exe -fL --retry 2 --silent --show-error -o $Archive $UvUrl
        if ($LASTEXITCODE -ne 0) { Write-Error 'Failed to download uv 0.13.16.'; exit 1 }
        $sha = [Security.Cryptography.SHA256]::Create()
        $stream = [IO.File]::OpenRead($Archive)
        try { $actual = ([BitConverter]::ToString($sha.ComputeHash($stream))).Replace('-', '').ToLowerInvariant() }
        finally { $stream.Dispose(); $sha.Dispose() }
        if ($actual -ne $UvHash) { Remove-Item -LiteralPath $Archive -Force; Write-Error 'uv SHA-256 mismatch. Aborting.'; exit 1 }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        if (Test-Path -LiteralPath $Extract) { Remove-Item -LiteralPath $Extract -Recurse -Force }
        [IO.Compression.ZipFile]::ExtractToDirectory($Archive, $Extract)
        $found = Get-ChildItem -LiteralPath $Extract -Recurse -Filter 'uv.exe' | Select-Object -First 1
        if (-not $found) { Write-Error 'uv.exe not found in the archive.'; exit 1 }
        Copy-Item -LiteralPath $found.FullName -Destination $Uv -Force
    }
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $Root '.installer\python'
    $env:UV_CACHE_DIR = Join-Path $Root '.installer\cache'
    Write-Host 'Installing a private CPython 3.13...'
    & $Uv python install 3.13 --no-bin --no-registry | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Error 'Failed to install the private Python 3.13 runtime.'; exit 1 }
    $Python = (& $Uv python find 3.13 --managed-python --no-python-downloads | Select-Object -Last 1).Trim()
    if (-not (Test-Python313 $Python)) { Write-Error 'uv did not provide a 64-bit CPython 3.13 interpreter.'; exit 1 }
}

& $Python -m installer @InstallerArgs
exit $LASTEXITCODE
