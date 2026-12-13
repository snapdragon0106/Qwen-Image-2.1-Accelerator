@echo off
setlocal
if not defined Q21_HOME set "Q21_HOME=%~dp0.."
set "RUNTIME=%Q21_HOME%\ComfyUI_windows_portable"
if not exist "%RUNTIME%\python_embeded\python.exe" (
  echo Place this repository next to ComfyUI_windows_portable or set Q21_HOME to its parent.
  pause
  exit /b 1
)
set "PATH=%RUNTIME%\python_embeded;%RUNTIME%\python_embeded\Scripts;%PATH%"
"%RUNTIME%\python_embeded\python.exe" -s -X utf8 "%~dp0launch.py" --comfy "%RUNTIME%\ComfyUI" %*
if errorlevel 1 (
  pause
  exit /b 1
)
