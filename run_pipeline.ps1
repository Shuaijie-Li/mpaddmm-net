# Durable revision pipeline for MPADMM-Net step 2.
#
# WHY A SINGLE LONG-LIVED SCRIPT: processes started from an interactive agent
# session are killed when that session ends, which is what killed the earlier
# runs.  Here the whole pipeline is owned by one Windows scheduled task, and
# every python job is a child of this process, so it survives for hours.
#
# Stages (all resumable, so a re-run never redoes finished folds):
#   1. scalar-only MPADMM-Net, 18 folds x 30 epochs      (checkpointed per fold)
#   2. fair U-Net solo, 18 folds x 30 epochs + pred dump (checkpointed per fold)
#   3. merge_revision.py -> outputs\revision_v1\merged_tables.md
#
# ASCII only: launched by Windows PowerShell 5.1, which reads .ps1 as ANSI.
# The project path comes from $PSScriptRoot (it contains Chinese characters).

$root = $PSScriptRoot
Set-Location $root
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
$py = 'C:\Users\Haust\anaconda3\python.exe'

$out      = Join-Path $root 'outputs'
$log      = Join-Path $out 'pipeline.log'
$scalarCsv = Join-Path $out 'scalar_matched\results_per_case.csv'
$soloCsv   = Join-Path $out 'fair_unet_solo\results_per_case.csv'
$doneFlag  = Join-Path $out 'revision_v1\ALL_DONE.txt'

function Log($m) {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $m" | Add-Content -Encoding utf8 $log
}

function PyRunning($pattern) {
    $p = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue
    return [bool]($p | Where-Object { $_.CommandLine -and ($_.CommandLine -match $pattern) })
}

function Run-Python($tag, $argList) {
    Log "$tag : launching python"
    $outLog = Join-Path $out "$tag.log"
    $errLog = Join-Path $out "$tag.log.err"
    $proc = Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory $root `
        -RedirectStandardOutput $outLog -RedirectStandardError $errLog `
        -WindowStyle Hidden -PassThru
    Log "$tag : pid $($proc.Id), waiting for it to finish"
    $proc.WaitForExit()
    Log "$tag : python exited with code $($proc.ExitCode)"
}

Log '----------- pipeline starting -----------'

# single-instance guard: a second copy must never start a concurrent GPU job
$lock = Join-Path $out 'pipeline.lock'
if (Test-Path $lock) {
    $oldPid = 0
    try { $oldPid = [int](Get-Content $lock -Raw).Trim() } catch { $oldPid = 0 }
    if ($oldPid -gt 0 -and (Get-Process -Id $oldPid -ErrorAction SilentlyContinue)) {
        Log "another pipeline instance (pid $oldPid) is alive - exiting"
        exit
    }
}
$PID | Set-Content $lock

# ---------------------------------------------------------------- scalar only
if (-not (Test-Path $scalarCsv)) {
    if (-not (PyRunning 'scalar_matched')) {
        Run-Python 'scalar_matched' @(
            'run_ibsr_experiments.py', '--root', './data/IBSR_nifti_stripped',
            '--out', './outputs/scalar_matched', '--max-subjects', '18',
            '--epochs', '30', '--methods', 'mpadmm', '--mpadmm-variant', 'scalar',
            '--n-stages', '8', '--batch-size', '4', '--max-slices-per-subject', '0',
            '--mem-guard', 'auto', '--train-mem-guard', 'off',
            '--resume', '--device', 'cuda'
        )
    } else {
        Log 'scalar_matched : already running elsewhere, not starting a second copy'
    }
}
Log "scalar-only CSV present: $(Test-Path $scalarCsv)"

# ------------------------------------------------------------------- fair U-Net
if (-not (Test-Path $soloCsv)) {
    if (-not (PyRunning 'fair_unet_solo')) {
        New-Item -ItemType Directory -Force -Path (Join-Path $out 'preds_unet_fair') | Out-Null
        Run-Python 'fair_unet_solo' @(
            'run_ibsr_experiments.py', '--root', './data/IBSR_nifti_stripped',
            '--out', './outputs/fair_unet_solo', '--max-subjects', '18',
            '--epochs', '30', '--methods', 'unet', '--n-stages', '8',
            '--batch-size', '4', '--max-slices-per-subject', '0',
            '--mem-guard', 'auto', '--train-mem-guard', 'off',
            '--unet-mask-input', '--full-fov-loss', '--resume',
            '--dump-preds', './outputs/preds_unet_fair', '--device', 'cuda'
        )
    } else {
        Log 'fair_unet_solo : already running elsewhere, not starting a second copy'
    }
}
Log "U-Net solo CSV present: $(Test-Path $soloCsv)"

# ----------------------------------------------------------------------- merge
if ((Test-Path $scalarCsv) -and (Test-Path $soloCsv)) {
    New-Item -ItemType Directory -Force -Path (Join-Path $out 'revision_v1') | Out-Null
    Log 'merging tables'
    & $py '_dev\merge_revision.py' --base 'outputs\ibsr_results\results_per_case.csv' `
        --replace 'U-Net=outputs/fair_unet_solo/results_per_case.csv' `
        --replace 'MPADMM-Scalar=outputs/scalar_matched/results_per_case.csv' `
        --out-dir 'outputs\revision_v1' *>> (Join-Path $out 'merge_revision.log')
    if (Test-Path (Join-Path $out 'revision_v1\merged_tables.md')) {
        "U-Net solo + merged tables ready $(Get-Date -Format s)" | Set-Content $doneFlag
        Log 'done: outputs\revision_v1\merged_tables.md'
    } else {
        Log 'merge failed: see outputs\merge_revision.log'
    }
} else {
    Log 'one of the stage CSVs is missing - merge skipped, run the task again'
}

Log '----------- pipeline finished -----------'
Remove-Item $lock -ErrorAction SilentlyContinue
