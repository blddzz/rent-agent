@echo off
title Rent Agent
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" -OpenBrowser
if errorlevel 1 (
    echo.
    echo Rent Agent stopped with an error. See the message above.
    pause
)
