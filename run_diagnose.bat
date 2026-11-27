@echo off
REM ============================================================
REM  MPADMM-Net  --  Step 1: check the IBSR label mapping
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

"%PYTHON%" diagnose_ibsr.py --root %IBSR% --show 4 --save diagnose_ibsr.png --json report.json

echo.
echo ============================================================
echo  Done. Two things to look at:
echo    report.json          (full text report)
echo    diagnose_ibsr.png    (visual check)
echo  Check: meanT1 must decrease as 3 ^> 2 ^> 1 ^> 0
echo ============================================================
pause
