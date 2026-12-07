@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
rem B2c no tochuu keika no matome (seito AI wa ugokasanai. itsu jikkou shitemo yoi)
"%~dp0..\tools\python-3.12.10-embed\python.exe" "%~dp0analyze_loop.py" --config "%~dp0..\configs\b2c.json" --dir "%~dp0..\data\loop\B2c"
echo.
echo Summary: data\loop\B2c\summary.md
echo.
echo Finished. Press any key to close.
pause >nul
