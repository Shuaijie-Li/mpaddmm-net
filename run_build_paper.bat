@echo off
REM ============================================================
REM  MPADMM-Net -- refresh the Word manuscript from the run
REM    Step A: _dev\collect_results.py  -> _dev\paper_data.json
REM    Step B: _dev\build_paper.js      -> MPADMM-Net_Paper.docx
REM ============================================================
setlocal

REM --- 1. your Anaconda python (edit this line if needed) ---
if "%PYTHON%"=="" set PYTHON=python

REM --- 2. the run folder whose numbers go into the paper ---
set RUNDIR=outputs\ibsr_results

REM --- 3. work from the folder that contains this .bat file ---
cd /d "%~dp0"

REM --- 4. avoid the Windows/Anaconda OpenMP clash (OMP: Error #15) ---
set KMP_DUPLICATE_LIB_OK=TRUE

echo.
echo Using interpreter  : %PYTHON%
echo Run directory      : %RUNDIR%
echo Working directory  : %CD%
echo.

if not exist "%PYTHON%" (
  echo [ERROR] python not found at "%PYTHON%".
  echo         Edit the PYTHON line at the top of this file.
  pause & exit /b 1
)
if not exist "%RUNDIR%\results_per_case.csv" (
  echo [ERROR] "%RUNDIR%\results_per_case.csv" not found.
  echo         Run run_full_experiment.bat first to produce the results.
  pause & exit /b 1
)

"%PYTHON%" -c "import numpy, scipy" 2>nul
if errorlevel 1 (
  echo [WARN] numpy/scipy missing in this python -- the paired-test p-values
  echo        in Table 3 will come out as "n/a". Install with:
  echo            "%PYTHON%" -m pip install numpy scipy
  echo.
)

REM --- keep a copy of the previous data file, nothing is overwritten blind ---
if exist "_dev\paper_data.json" (
  copy /y "_dev\paper_data.json" "_dev\paper_data.json.bak" >nul
  echo [backup] _dev\paper_data.json -^> _dev\paper_data.json.bak
)

echo.
echo [1/2] collecting results into _dev\paper_data.json ...
"%PYTHON%" _dev\collect_results.py --main %RUNDIR%
if errorlevel 1 (
  echo [ERROR] collect_results.py failed.
  pause & exit /b 1
)

echo.
echo [2/2] rebuilding MPADMM-Net_Paper.docx ...
where node >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Node.js not found. Install it from https://nodejs.org and retry.
  pause & exit /b 1
)

REM make the globally installed "docx" package visible to node
set "NODE_PATH="
for /f "delims=" %%i in ('npm root -g 2^>nul') do set "NODE_PATH=%%i"
if not defined NODE_PATH set "NODE_PATH=%APPDATA%\npm\node_modules"
echo        NODE_PATH = %NODE_PATH%

node -e "require('docx')" 2>nul
if errorlevel 1 (
  echo [ERROR] the "docx" package is not visible to Node.
  echo         Install it once with:   npm install -g docx
  pause & exit /b 1
)

node _dev\build_paper.js
if errorlevel 1 (
  echo [ERROR] build_paper.js failed.
  pause & exit /b 1
)

echo.
echo ============================================================
echo  Done.
echo  Manuscript : %CD%\MPADMM-Net_Paper.docx
echo  Data file  : %CD%\_dev\paper_data.json
echo  Backup     : %CD%\_dev\paper_data.json.bak
echo ============================================================
pause
endlocal
