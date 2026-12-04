param(
    [ValidateSet('Shape', 'Multiview', 'Paint', 'All', 'None')]
    [string]$Weights = 'Shape',
    [string]$Python,
    [string]$CaptureZip
)

$ErrorActionPreference = 'Stop'
$projectWork = Join-Path $PSScriptRoot 'work'
$venvPath = Join-Path $projectWork '.venv'
$venvPython = Join-Path $venvPath 'Scripts\python.exe'

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with code $LASTEXITCODE" }
}

if (!(Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    if ($Python) {
        Invoke-Checked $Python @('-m', 'venv', $venvPath)
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        Invoke-Checked 'py' @('-3.11', '-m', 'venv', $venvPath)
    } else {
        throw 'Install Python 3.11 x64 or pass -Python with the path to its executable.'
    }
}
Invoke-Checked $venvPython @('-c', 'import sys; assert sys.version_info[:2] == (3, 11), "Use Python 3.11"')
Invoke-Checked $venvPython @('-m', 'pip', 'install', 'torch==2.6.0', 'torchvision==0.21.0', '--index-url', 'https://download.pytorch.org/whl/cu124')
Invoke-Checked $venvPython @('-m', 'pip', 'install', '-r', (Join-Path $PSScriptRoot 'requirements.txt'))

$vendorDir = Join-Path $projectWork 'Hunyuan3D-2'
if (!(Test-Path -LiteralPath (Join-Path $vendorDir 'hy3dgen\__init__.py') -PathType Leaf)) {
    if (Test-Path -LiteralPath $vendorDir) { throw "The upstream source folder is incomplete. Move it aside and rerun setup: $vendorDir" }
    $sourceRevision = 'f8db63096c8282cb27354314d896feba5ba6ff8a'
    $sourceZip = Join-Path $projectWork 'hunyuan-source.zip'
    Invoke-WebRequest -UseBasicParsing -Uri "https://codeload.github.com/Tencent-Hunyuan/Hunyuan3D-2/zip/$sourceRevision" -OutFile $sourceZip
    Expand-Archive -LiteralPath $sourceZip -DestinationPath $projectWork -Force
    Move-Item -LiteralPath (Join-Path $projectWork "Hunyuan3D-2-$sourceRevision") -Destination $vendorDir
    Remove-Item -LiteralPath $sourceZip
}

$oldPythonPath = $env:PYTHONPATH
$oldOffline = $env:HF_HUB_OFFLINE
$oldCache = $env:HF_HOME
try {
    $env:PYTHONPATH = @((Join-Path $projectWork 'paint-runtime'), $vendorDir) -join [IO.Path]::PathSeparator
    $env:HF_HOME = Join-Path $projectWork 'hf-cache'
    $env:HF_HUB_OFFLINE = '0'
    Invoke-Checked $venvPython @('-B', '-c', 'import torch, cv2, trimesh, xatlas; from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline; assert torch.cuda.is_available(), "CUDA is unavailable. Check your NVIDIA driver."; print(torch.cuda.get_device_name(0))')
    if ($Weights -ne 'None') {
        Invoke-Checked $venvPython @('-B', (Join-Path $PSScriptRoot 'scripts\download_models.py'), $Weights.ToLowerInvariant())
    }
} finally {
    $env:PYTHONPATH = $oldPythonPath
    $env:HF_HUB_OFFLINE = $oldOffline
    $env:HF_HOME = $oldCache
}

if ($CaptureZip) {
    Expand-Archive -LiteralPath $CaptureZip -DestinationPath (Join-Path $projectWork 'capture')
}
Write-Host 'Ready. See README.md for the geometry and texture commands.'
