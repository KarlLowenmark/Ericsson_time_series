@echo off
setlocal
python main.py
if errorlevel 1 (
  echo Run failed. Ensure your conda env has the required packages.
  exit /b 1
)
echo Done.
