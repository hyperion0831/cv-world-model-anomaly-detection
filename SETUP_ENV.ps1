param(
    [string]$PythonExe = 'py',
    [switch]$DownloadAssets
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$iwsPythonArgs = @()
if ($PythonExe -eq 'py') { $iwsPythonArgs = @('-3.11') }

& $PythonExe @iwsPythonArgs -c "import sys; assert sys.version_info[:2] == (3, 11), 'Python 3.11 is required'; print(sys.version)"
if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.11, or pass -PythonExe with its executable path.' }

& $PythonExe @iwsPythonArgs -X utf8 scripts\setup_upstream.py
if ($LASTEXITCODE -ne 0) { throw 'The pinned upstream checkout could not be prepared.' }

$iwsVenvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $iwsVenvPython)) {
    if (Test-Path -LiteralPath (Join-Path $PSScriptRoot '.venv')) {
        throw '.venv exists but does not contain the expected Python executable. Keep it elsewhere before retrying.'
    }
    & $PythonExe @iwsPythonArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv.' }
}
& $iwsVenvPython -c "import sys; assert sys.version_info[:2] == (3, 11), 'Existing .venv must use Python 3.11'"
if ($LASTEXITCODE -ne 0) { throw 'Existing .venv uses another Python version; it was not replaced.' }

& $iwsVenvPython -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw 'Could not install CUDA-enabled PyTorch.' }
& $iwsVenvPython -m pip install -r requirements-runtime.txt
if ($LASTEXITCODE -ne 0) { throw 'Could not install runtime dependencies.' }
& $iwsVenvPython -m pip install --no-deps -e .\interactive_world_sim
if ($LASTEXITCODE -ne 0) { throw 'Could not register the upstream Python package.' }
& $iwsVenvPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency verification failed.' }

if ($DownloadAssets) {
    & $iwsVenvPython -X utf8 scripts\download_assets.py
    if ($LASTEXITCODE -ne 0) { throw 'Asset download or checksum verification failed.' }
}

& $iwsVenvPython -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw 'PyTorch import failed.' }
Write-Output 'Environment installed. See docs/runtime.md for asset download and startup.'
Write-Output 'The interactive simulator needs an NVIDIA GPU with a working CUDA driver.'
