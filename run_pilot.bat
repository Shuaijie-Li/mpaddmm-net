@echo off
REM ============================================================
REM  MPADMM-Net  --  Step 3: PILOT RUN (staging before the full run)
REM  6 subjects, 8 epochs, 3 methods. Roughly 1/10 of the full run.
REM  Purpose: confirm that the deep models actually converge and that
REM  the GM/WM numbers move in the right direction before committing
REM  to the 18-subject x 30-epoch run.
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
echo PILOT: 6 subjects, 8 epochs. Expect the GM/WM Dice to rise above
echo the 2-epoch smoke numbers, and U-Net WM recall to recover.
echo.

"%PYTHON%" run_ibsr_experiments.py ^
  --root %IBSR% ^
  --out ./outputs/ibsr_pilot ^
  --max-subjects 6 ^
  --epochs 8 ^
  --methods admm mpadmm unet ^
  --admm-K 2 4 8 ^
  --n-stages 8 ^
  --batch-size 4 ^
  --max-slices-per-subject 40 ^
  --mem-guard auto ^
  --train-mem-guard auto ^
  --device auto

REM  --max-slices-per-subject 40 : keeps 40 evenly spaced axial slices per
REM  subject instead of ~106.  It is a ~2.6x cut in both RAM and runtime, and
REM  it is what makes this pilot finish in minutes on a CPU.  Drop the option
REM  (or set it to 0) for the full run if you want every slice scored.
REM  --mem-guard auto : before allocating anything, read the NIfTI headers,
REM  predict the RAM the slice cache will need, and lower the slice count if it
REM  does not fit the free memory (this is what prevents the
REM  "numpy ... Unable to allocate 4.00 MiB" crash).  It prints what it did;
REM  use --mem-guard warn to only warn, or strict to abort instead.
REM
REM  --batch-size 4 and --train-mem-guard auto : the second crash was in torch,
REM  not numpy -- the unrolled net kept every stage's activations for the
REM  backward pass.  Batch 4 keeps that footprint small, and the training memory
REM  guard measures one real training step before the run and lowers the batch
REM  further if the machine cannot take it.  Gradient checkpointing (on by
REM  default) is what makes an 8-stage net trainable at all on 8 GB of RAM; add
REM  --no-checkpoint only on a machine with plenty of memory.  If it is still
REM  tight, add  --train-crop 192  to train on a centred 192x192 window.

echo.
echo ============================================================
echo  Done. Open the folder  outputs\ibsr_pilot\
echo    results_summary.md   ^<-- send me this
echo    predictions.png      ^<-- check the slice direction
echo  If GM/WM improved and U-Net WM recall recovered, run
echo  run_full_experiment.bat next.
echo ============================================================
pause
