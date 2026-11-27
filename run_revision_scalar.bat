@echo off
REM ============================================================
REM  MPADMM-Net  --  Revision step 2B: SCALAR-ONLY at FULL BUDGET
REM  The pilot ablation row is replaced by 18 folds x 30 epochs on
REM  every slice, i.e. exactly the budget of the full model.
REM  60 parameters (5 scalars per stage + c0 + 1x1 mix).
REM  Runs on the GPU because Table 4 reports no timing.
REM ============================================================
setlocal
if "%PYTHON%"=="" set PYTHON=python
set IBSR=./data/IBSR_nifti_stripped
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE

"%PYTHON%" run_ibsr_experiments.py ^
  --root %IBSR% ^
  --out ./outputs/scalar_matched ^
  --max-subjects 18 ^
  --epochs 30 ^
  --methods mpadmm ^
  --mpadmm-variant scalar ^
  --n-stages 8 ^
  --batch-size 4 ^
  --max-slices-per-subject 0 ^
  --mem-guard auto ^
  --train-mem-guard off ^
  --device cuda

echo.
echo Done. The CSV should say method = MPADMM-Scalar, 18 rows.
echo   "%PYTHON%" _dev\merge_revision.py --base outputs/ibsr_results/results_per_case.csv ^
echo       --replace "U-Net=outputs/fair_unet/results_per_case.csv" ^
echo       --replace "MPADMM-Scalar=outputs/scalar_matched/results_per_case.csv" ^
echo       --out-dir outputs/revision_v1
pause
endlocal
