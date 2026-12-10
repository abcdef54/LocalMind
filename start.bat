@echo off
setlocal enabledelayedexpansion

:: Default fallback values
set CONTEXT_LENGTH=32
set PORT=18000

:parse
if "%~1"=="" goto validate
if "%~1"=="-c" goto context_value
if "%~1"=="--context-length" goto context_value
if "%~1"=="-p" goto port_value
if "%~1"=="--port" goto port_value
if "%~1"=="-h" goto usage_ok
if "%~1"=="--help" goto usage_ok
echo Unknown argument: %~1 1>&2
goto usage_error

:context_value
if "%~2"=="" (
    echo Missing value for %~1 1>&2
    goto usage_error
)
set CONTEXT_LENGTH=%~2
shift
shift
goto parse

:port_value
if "%~2"=="" (
    echo Missing value for %~1 1>&2
    goto usage_error
)
set PORT=%~2
shift
shift
goto parse

:validate
echo !CONTEXT_LENGTH!| findstr /R "^[1-9][0-9]*$" >nul
if errorlevel 1 (
    echo Context length must be a positive integer 1>&2
    goto usage_error
)
echo !PORT!| findstr /R "^[1-9][0-9]*$" >nul
if errorlevel 1 (
    echo Port must be between 1 and 65535 1>&2
    goto usage_error
)
set /a PORT_NUMBER=!PORT!
if !PORT_NUMBER! GTR 65535 (
    echo Port must be between 1 and 65535 1>&2
    goto usage_error
)

echo Starting LocalMind Docker Containers...
echo ----------------------------------------
echo Context Length  : !CONTEXT_LENGTH!K tokens
echo llama-swap Port : !PORT!
echo ----------------------------------------

:: Expose environment variables to Docker Compose
set DEFAULT_CONTEXT_LENGTH_K=!CONTEXT_LENGTH!
set LLAMA_SWAP_PORT=!PORT!

where docker-compose >nul 2>nul
if errorlevel 1 (
    docker compose up --build -d
) else (
    docker-compose up --build -d
)
exit /b !ERRORLEVEL!

:usage_ok
echo Usage: %~nx0 [-c^|--context-length ^<positive integer^>] [-p^|--port ^<1-65535^>]
exit /b 0

:usage_error
echo Usage: %~nx0 [-c^|--context-length ^<positive integer^>] [-p^|--port ^<1-65535^>] 1>&2
exit /b 2
