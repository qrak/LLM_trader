@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" echo The installer failed with exit code %RC%. Read the error above.
if "%RC%"=="0" echo The installer finished successfully.
if defined CI exit /b %RC%
if defined LLM_TRADER_NO_PAUSE exit /b %RC%
echo Press any key to close this window...
pause >nul
exit /b %RC%
