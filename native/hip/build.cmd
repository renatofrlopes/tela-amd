@echo off
rem tela-rocm (new file): configure + build the HIP backend on Windows.
rem Usage: native\hip\build.cmd [extra cmake -D options]
rem Needs: AMD HIP SDK (sets HIP_PATH), Visual Studio 2022 Build Tools (C++), CMake 3.28+.
setlocal EnableDelayedExpansion
rem A stray double quote in PATH breaks vcvars64.bat parsing; strip quotes for this script only.
set "PATH=!PATH:"=!"
setlocal DisableDelayedExpansion
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS%" >nul || (echo vcvars64.bat not found & exit /b 1)
if "%HIP_PATH%"=="" set "HIP_PATH=C:\Program Files\AMD\ROCm\7.2\"
set "ROCM=%HIP_PATH:\=/%"
if not "%ROCM:~-1%"=="/" set "ROCM=%ROCM%/"
set "SRC=%~dp0.."
set "BUILD=%~dp0..\build\hip"
cmake -S "%SRC%" -B "%BUILD%" -G Ninja -DTELA_HIP=ON -DCMAKE_BUILD_TYPE=Release ^
  "-DCMAKE_CXX_COMPILER=%ROCM%bin/clang++.exe" "-DCMAKE_HIP_COMPILER=%ROCM%bin/clang++.exe" ^
  "-DROCM_PATH=%ROCM%" %* || exit /b 1
cmake --build "%BUILD%" -- -k 0
