@echo off
rem Root length measurement tool launcher
cd /d "%~dp0"
python -c "import numpy, scipy, skimage, PIL" 2>nul
if errorlevel 1 (
    echo Installing required libraries ^(numpy, scipy, scikit-image, pillow^)...
    python -m pip install --user numpy scipy scikit-image pillow
)
python root_tool.py
if errorlevel 1 pause
