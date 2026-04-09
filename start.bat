@echo off
title AI Hedge Fund
set PATH=%PATH%;%APPDATA%\Python\Scripts
cd /d C:\Users\Empirio\ai-hedge-fund
poetry run python web_server.py
pause
