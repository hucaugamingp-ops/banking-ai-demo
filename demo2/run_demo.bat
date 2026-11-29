@echo off
title Banking AI demo
cd /d "%~dp0"
echo Starting the demo... close this window to stop it.
py -m streamlit run app.py
if errorlevel 1 pause
