@echo off
REM ============================================================
REM  MPADMM-Net  --  Step 2: SMOKE TEST
REM  2 subjects, 2 epochs, 3 methods. Takes ~10-20 min on CPU.
REM  Just double-click this file.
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
  --out ./outputs/ibsr_smoke ^
  --max-subjects 2 ^
  --epochs 2 ^
  --methods admm mpadmm unet ^
  --admm-K 2 4 ^
  --n-stages 8 ^
  --batch-size 4 ^
  --device auto

echo.
echo ============================================================
echo  Done. Open the folder  outputs\ibsr_smoke\
echo    results_summary.md   ^<-- send me this
echo    predictions.png      ^<-- check the slice direction
echo ============================================================
pause
