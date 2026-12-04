param(
    [ValidateSet('All', 'Geometry', 'Prepare', 'Generate', 'Review', 'Paint', 'Retry', 'Export')]
    [string]$Stage = 'All',
    [string[]]$Only,
    [string]$BatchDir,
    [string]$CaptureDir,
    [string]$RuntimeDir,
    [switch]$IncludeFlagged,
    [switch]$FourViews,
    [switch]$OnePhoto
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$projectWork = Join-Path $project 'work'
$runtime = if ($RuntimeDir) { (Resolve-Path -LiteralPath $RuntimeDir).Path } else { $projectWork }
$python = Join-Path $runtime '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    $python = Join-Path $runtime 'python\tools\python.exe'
}
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Run setup.ps1 first or pass -RuntimeDir with the installed project work folder.'
}
$batch = $PSScriptRoot
if ($BatchDir) {
    $batch = (Resolve-Path -LiteralPath $BatchDir).Path
}
$capture = if ($CaptureDir) {
    (Resolve-Path -LiteralPath $CaptureDir).Path
} elseif (Test-Path -LiteralPath (Join-Path $projectWork 'capture') -PathType Container) {
    Join-Path $projectWork 'capture'
} else {
    $projectWork
}
$paths = @($projectWork, (Join-Path $projectWork 'paint-runtime')) + @(
    'paint-deps', 'shape-deps', 'Hunyuan3D-2' | ForEach-Object { Join-Path $runtime $_ }
)
$settings = @{
    PYTHONPATH = $paths -join [IO.Path]::PathSeparator
    PYTHONDONTWRITEBYTECODE = '1'
    SHOE_BATCH_DIR = $batch
    SHOE_CAPTURE_DIR = $capture
    SHOE_MODEL_DIR = Join-Path $runtime 'model'
    SHOE_PAINT_MODEL_DIR = Join-Path $runtime 'paint-model'
    HF_HUB_OFFLINE = '1'
    HF_HOME = Join-Path $projectWork 'hf-cache'
    NUMBA_CACHE_DIR = Join-Path $projectWork 'numba-cache'
}
$oldSettings = @{}
$logDir = Join-Path $batch 'logs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log = Join-Path $logDir ('{0}-{1}.log' -f (Get-Date -Format 'yyyyMMdd-HHmmss-fff'), $Stage.ToLowerInvariant())

function Invoke-Phase {
    param([string]$Script, [string[]]$Options = @(), [switch]$KeepGoing)
    Write-Output "Starting $Script" | Tee-Object -FilePath $log -Append
    $ErrorActionPreference = 'Continue'
    & $python -B -u (Join-Path $PSScriptRoot $Script) @Options 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    $exitCode = $LASTEXITCODE
    "Finished $Script with exit code $exitCode" | Tee-Object -FilePath $log -Append
    if ($exitCode -ne 0) {
        if (!$KeepGoing) { throw "$Script exited with code $exitCode. See $log" }
        Write-Warning "$Script had per-shoe failures. Continuing with the files it created."
    }
}

$selection = @()
if ($Only) { $Only = @($Only | ForEach-Object { $_.PadLeft(2,'0') }); $selection = @('--only') + $Only }
$paint = $selection.Clone()
if ($IncludeFlagged) { $paint += '--include-flagged' }
if ($FourViews) { $paint += '--four-views' }
if ($OnePhoto) { $paint += '--one-photo' }

Push-Location -LiteralPath $project
try {
    foreach ($key in $settings.Keys) {
        $oldSettings[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $settings[$key], 'Process')
    }
    if ($Stage -in @('Prepare', 'Geometry', 'All')) {
        Invoke-Phase 'prepare.py'
    }
    if ($Stage -in @('Generate', 'Geometry', 'All')) {
        Invoke-Phase 'generate.py' $selection -KeepGoing:($Stage -eq 'All')
    }
    if ($Stage -in @('Review', 'Geometry', 'All', 'Retry')) {
        Invoke-Phase 'review.py' @('--collar-pose')
    }
    if ($Stage -in @('Retry', 'All')) {
         $review = Join-Path $batch 'review\geometry.csv'
        $retry = @(Import-Csv -LiteralPath $review | Where-Object {
            $_.flags -and (!$Only -or $_.id -in $Only)
        } | Select-Object -ExpandProperty id)
        if ($retry.Count) {
            Invoke-Phase 'generate.py' (@('--alternate', '--only') + $retry) -KeepGoing
            Invoke-Phase 'review.py' @('--collar-pose')
            $references = Join-Path $batch 'references'
            $multiview = @(Import-Csv -LiteralPath $review | Where-Object {
                $_.flags -and $_.id -in $retry -and
                (Test-Path -LiteralPath (Join-Path $references "$($_.id)-gige1.png")) -and
                (Test-Path -LiteralPath (Join-Path $references "$($_.id)-gige3.png"))
            } | Select-Object -ExpandProperty id)
            if ($multiview.Count) {
                Invoke-Phase 'generate-mv.py' (@('--only') + $multiview) -KeepGoing
                Invoke-Phase 'review.py' @('--collar-pose')
            }
        }
    }
    if ($Stage -in @('Paint', 'All')) {
        Invoke-Phase 'paint.py' $paint -KeepGoing:($Stage -eq 'All')
    }
    if ($Stage -in @('Export', 'Geometry', 'All')) {
        $views = if ($FourViews) { 4 } else { 8 }
        $photos = if ($OnePhoto) { 1 } else { 2 }
        Invoke-Phase 'export.py' @('--variant', "${views}v-${photos}ref-384px-20s")
    }
}
finally {
    Pop-Location
    foreach ($key in $oldSettings.Keys) {
        [Environment]::SetEnvironmentVariable($key, $oldSettings[$key], 'Process')
    }
}






