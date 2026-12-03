@echo off
rem HomeSwarm installer: offline from offline\ if present, otherwise online (git clone). Double-click, or run from a terminal: INSTALL.cmd [-WithExtras] [-SkipPrereqs] ...
rem Runs scripts\windows\install.ps1 without needing a changed PowerShell execution policy.
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\install.ps1" %*
set RC=%ERRORLEVEL%
echo.
if "%RC%"=="3010" (echo Restart Windows, then run INSTALL.cmd again.) else if not "%RC%"=="0" (echo INSTALL FAILED with code %RC% - see the messages above.)
pause
exit /b %RC%
