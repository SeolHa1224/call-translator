@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 실시간 번역기 - 이 창을 닫으면 종료됩니다
echo 실시간 번역기 실행 중... 이 창을 닫으면 종료됩니다.
".venv\Scripts\python.exe" app.py
if errorlevel 1 pause
