@echo off
rem Compile le noyau CUDA (noyau.dll) ; demande CUDA Toolkit et Visual Studio.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0"
"%CUDA_PATH%\bin\nvcc" -O3 -shared -o noyau.dll noyau.cu
