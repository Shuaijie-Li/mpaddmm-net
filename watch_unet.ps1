# Watcher for the MPADMM-Net revision step 2.
# ASCII-only on purpose: it must survive being launched by Windows PowerShell
# 5.1, which reads .ps1 as ANSI unless the file has a BOM.  The project path is
# Chinese, so it is taken from $PSScriptRoot instead of a literal.
#
# Runs every 15 minutes.  Idempotent: waits for the scalar-only run to finish,
# then starts the solo fair U-Net run (with prediction dumping), then rebuilds
# the merged tables.  The U-Net run uses --resume, so a killed or slept-through
# run is simply continued on the next tick.

$root = $PSScriptRoot
Set-Location $root
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
$py = 'C:\Users\Haust\anaconda3\python.exe'

$outRoot   = Join-Path $root 'outputs'
$log       = Join-Path $outRoot 'watch_unet.log'
$scalarCsv = Join-Path $outRoot 'scalar_matched\results_per_case.csv'
$soloDir   = Join-Path $outRoot 'fair_unet_solo'
$soloCsv   = Join-Path $outRoot 'fair_unet_solo\results_per_case.csv'
$soloLog   = Join-Path $outRoot 'fair_unet_solo.log'
$mergeDir  = Join-Path $outRoot 'revision_v1'
$doneFlag  = Join-Path $mergeDir 'ALL_DONE.txt'

function Log($msg) {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Add-Content -Encoding utf8 $log
}

function PythonBusy($pattern) {
    $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue
    return [bool]($procs | Where-Object { $_.CommandLine -and ($_.CommandLine -match $pattern) })
}

# ---------------------------------------------------------------- 1. all done?
if (Test-Path $doneFlag) { exit }

if (Test-Path $soloCsv) {
    Log 'U-Net solo run finished -> rebuilding merged tables'
    New-Item -ItemType Directory -Force -Path $mergeDir | Out-Null
    & $py '_dev\merge_revision.py' --base 'outputs\ibsr_results\results_per_case.csv' `
        --replace 'U-Net=outputs/fair_unet_solo/results_per_case.csv' `
        --replace 'MPADMM-Scalar=outputs/scalar_matched/results_per_case.csv' `
        --out-dir 'outputs\revision_v1' *>> (Join-Path $outRoot 'merge_revision.log')
    if (Test-Path (Join-Path $mergeDir 'merged_tables.md')) {
        "U-Net solo + merged tables ready $(Get-Date -Format s)" | Set-Content $doneFlag
        Log 'merged tables written to outputs\revision_v1\merged_tables.md'
    } else {
        Log 'merge failed - see outputs\merge_revision.log'
    }
    exit
}

# ------------------------------------------------- 2. wait for scalar-only run
if (-not (Test-Path $scalarCsv)) {
    # Safety net: if every fold is already checkpointed but the final CSV was
    # never written (crash between the last fold and the summary step), re-run
    # once with --resume: all folds are skipped and the CSVs get written.
    $partialMeta = Join-Path $outRoot 'scalar_matched\_partial_MPADMM-Scalar.json'
    if ((Test-Path $partialMeta) -and -not (PythonBusy 'scalar_matched')) {
        $n = 0
        try { $n = (Get-Content $partialMeta -Raw | ConvertFrom-Json).test_ids.Count } catch { $n = 0 }
        if ($n -ge 18) {
            Log 'scalar partial has all 18 folds but no CSV -> finishing it up'
            Start-Process -FilePath $py -ArgumentList @(
                'run_ibsr_experiments.py', '--root', './data/IBSR_nifti_stripped',
                '--out', './outputs/scalar_matched', '--max-subjects', '18',
                '--epochs', '30', '--methods', 'mpadmm',
                '--mpadmm-variant', 'scalar', '--n-stages', '8',
                '--batch-size', '4', '--max-slices-per-subject', '0',
                '--mem-guard', 'auto', '--train-mem-guard', 'off',
                '--resume', '--device', 'cuda'
            ) -WorkingDirectory $root `
                -RedirectStandardOutput (Join-Path $outRoot 'scalar_finishup.log') `
                -RedirectStandardError (Join-Path $outRoot 'scalar_finishup.log.err') `
                -WindowStyle Hidden
            Start-Sleep -Seconds 20
            exit
        }
    }
    Log 'scalar-only run still in progress - waiting'
    exit
}

# --------------------------------------------- 3. do not double-launch python
if (PythonBusy 'fair_unet_solo') { Log 'U-Net solo run already in flight'; exit }

# ------------------------------------------------------------- 4. launch it
Log 'scalar-only done -> launching fair U-Net solo (~3 h, --resume)'
New-Item -ItemType Directory -Force -Path $soloDir, (Join-Path $outRoot 'preds_unet_fair') | Out-Null

$argList = @(
    'run_ibsr_experiments.py',
    '--root', './data/IBSR_nifti_stripped',
    '--out', './outputs/fair_unet_solo',
    '--max-subjects', '18',
    '--epochs', '30',
    '--methods', 'unet',
    '--n-stages', '8',
    '--batch-size', '4',
    '--max-slices-per-subject', '0',
    '--mem-guard', 'auto',
    '--train-mem-guard', 'off',
    '--unet-mask-input',
    '--full-fov-loss',
    '--resume',
    '--dump-preds', './outputs/preds_unet_fair',
    '--device', 'cuda'
)

Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory $root `
    -RedirectStandardOutput $soloLog -RedirectStandardError ($soloLog + '.err') `
    -WindowStyle Hidden

Start-Sleep -Seconds 20
if (PythonBusy 'fair_unet_solo') {
    Log 'U-Net solo run started (log: outputs\fair_unet_solo.log)'
} else {
    Log 'launch did not take - see outputs\fair_unet_solo.log.err'
}
