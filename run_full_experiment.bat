@echo off
REM ============================================================
REM  MPADMM-Net  --  Step 3: FULL leave-one-subject-out run
REM  18 subjects x 4 methods x 30 epochs.
REM  WARNING: on CPU this can take tens of hours.
REM  Run the smoke test first and get it approved.
REM ============================================================

REM --- 1. your Anaconda python (edit this one line if needed) ---
if "%PYTHON%"=="" set PYTHON=python

REM --- 2. your IBSR data root (forward slashes!) ---
set IBSR=./data/IBSR_nifti_stripped

REM --- 3. go to the folder that contains this .bat file ---
cd /d "%~dp0"

REM --- 4. avoid the Windows/Anaconda OpenMP clash (OMP: Error #15) ---
set KMP_DUPLICATE_LIB_OK=TRUE

echo.
echo Using interpreter : %PYTHON%
echo Working directory : %CD%
echo IBSR root         : %IBSR%
echo.

"%PYTHON%" run_ibsr_experiments.py ^
  --root %IBSR% ^
  --out ./outputs/ibsr_results ^
  --max-subjects 18 ^
  --epochs 30 ^
  --methods admm mpadmm unet pottsmgnet ^
  --admm-K 2 4 8 ^
  --n-stages 8 ^
  --batch-size 4 ^
  --max-slices-per-subject 0 ^
  --mem-guard auto ^
  --train-mem-guard auto ^
  --device auto

REM  --max-slices-per-subject 0  : score EVERY surviving axial slice (~106 per
REM  subject, ~1900 slices in total).  That is the clean protocol, and with the
REM  lean slice cache it now needs ~1.0 GiB of RAM instead of ~2.9 GiB.
REM  On a machine with little free memory, or to shorten the CPU run, set it to
REM  40: 720 slices instead of 1900, ~0.4 GiB RAM, ~2.6x faster.
REM  Whichever you choose, use the SAME value for the run that produces the
REM  numbers you put in the paper.
REM
REM  --mem-guard auto : reads the NIfTI headers first, predicts the RAM the
REM  slice cache will need, and lowers the slice count automatically if it does
REM  not fit the *currently free* memory minus a 900 MiB headroom for torch.
REM  The console prints the number it settled on -- put that number in the
REM  protocol section of the paper.  Use --ram-headroom-mib to tune the margin.
REM  If you want to score every slice no matter what, pass --mem-guard off, but
REM  only on a machine with clearly enough free RAM (the log will say how much
REM  is needed and how much is free).

echo.
echo ============================================================
echo  Done. Results are in  outputs\ibsr_results\
echo  Panels, tables and figures of the paper:
echo    "%PYTHON%" run_ibsr_experiments.py --methods unet --unet-mask-input ^
echo        --full-fov-loss --out ./outputs/fair_unet_solo --dump-preds ./outputs/preds_unet_fair
echo    "%PYTHON%" run_ibsr_experiments.py --methods mpadmm --mpadmm-variant scalar ^
echo        --out ./outputs/scalar_matched --resume
echo    "%PYTHON%" _dev\merge_revision.py --base outputs/ibsr_results/results_per_case.csv ^
echo        --replace U-Net=outputs/fair_unet_solo/results_per_case.csv ^
echo        --replace MPADMM-Scalar=outputs/scalar_matched/results_per_case.csv ^
echo        --out-dir outputs/revision_v1
echo    "%PYTHON%" _dev\make_bars.py --results outputs/revision_v1/merged_results_per_case.csv ^
echo        --scalar outputs/scalar_matched/results_per_case.csv --outdir paper_figs
echo   See README, section "Reproducing the paper".
echo ============================================================
pause
