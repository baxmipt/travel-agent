@echo off
setlocal
cd /d "%~dp0.."
rem Use only the local trip database. Do not inherit external chat storage.
set "DATABASE_URL="
set "PYTHONPATH=%CD%\src;%CD%"
set "PYTHONUTF8=1"
if not defined OMP_NUM_THREADS set "OMP_NUM_THREADS=3"
if not defined MKL_NUM_THREADS set "MKL_NUM_THREADS=3"
if not defined GIGACHAT_CA_BUNDLE_FILE if exist "%USERPROFILE%\Downloads\Russian_Trusted_Root_CA.cer" set "GIGACHAT_CA_BUNDLE_FILE=%USERPROFILE%\Downloads\Russian_Trusted_Root_CA.cer"
if not defined CHAINLIT_PORT set "CHAINLIT_PORT=8019"
".venv-ui\Scripts\python.exe" -m chainlit run ui/app.py --host 127.0.0.1 --port %CHAINLIT_PORT%
