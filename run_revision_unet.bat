@echo off
REM ============================================================
REM  MPADMM-Net  --  Revision step 2A: FAIR U-Net baseline
REM  Same 18-fold LOSO, 30 epochs, every slice, CPU (same device
REM  as the original run, so the training-time sentence in the
REM  paper still applies).  Two things change vs. the original:
REM    --unet-mask-input : the brain mask is a second input channel
REM    --full-fov-loss   : cross-entropy over the whole image
REM  Expect ~3 h on CPU.
REM ============================================================
setlocal
if "%PYTHON%"=="" set PYTHON=python
set IBSR=./data/IBSR_nifti_stripped
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE

"%PYTHON%" run_ibsr_experiments.py ^
  --root %IBSR% ^
  --out ./outputs/fair_unet ^
  --max-subjects 18 ^
  --epochs 30 ^
  --methods unet ^
  --n-stages 8 ^
  --batch-size 4 ^
  --max-slices-per-subject 0 ^
  --mem-guard auto ^
  --train-mem-guard auto ^
  --unet-mask-input ^
  --full-fov-loss ^
  --device cpu

echo.
echo Done. Next:
echo   "%PYTHON%" _dev\merge_revision.py --base outputs/ibsr_results/results_per_case.csv --replace "U-Net=outputs/fair_unet/results_per_case.csv" --out-dir outputs/revision_v1
pause
endlocal
