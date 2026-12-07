@echo off
chcp 65001 >nul
rem B2c (honmono no saitengakari) no dousa kakunin: gakushuuyou/hyoukayou 16 mon, round 2 kai. seito AI to saitengakari no server no irekae wo tameusu. yaku 40-60 pun.
rem jikkou mae ni ComfyUI nado GPU wo tsukau apuri wo tojiru koto.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_loop.ps1" -Mode smoke -Config configs\b2c.json
echo.
echo Finished. Press any key to close.
pause >nul
