@echo off
chcp 65001 >nul
rem B2c (honmono no saitengakari): 2 jouken x seed 3 x round 5. yaku 12-14 jikan. tochuu de tomete mo, mou ichido daburu kurikku de tsuzuki kara.
rem jikkou mae ni ComfyUI nado GPU wo tsukau apuri wo tojiru koto.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_loop.ps1" -Mode full -Config configs\b2c.json
echo.
echo Finished. Press any key to close.
pause >nul
