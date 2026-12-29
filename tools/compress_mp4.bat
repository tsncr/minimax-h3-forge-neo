@echo off
setlocal EnableExtensions DisableDelayedExpansion

rem ============================================================
rem  compress_mp4.bat - shrink an MP4 to a target file size
rem  using two-pass H.264 (libx264) encoding via ffmpeg.
rem
rem  Usage:
rem    compress_mp4.bat input.mp4 SIZE_MB [-na] [-o output.mp4]
rem
rem    SIZE_MB   target size in megabytes (MiB), decimals OK (9.5)
rem    -na       strip audio (also: --no-audio, /na)
rem    -o FILE   output path (default: input_SIZEMB.mp4)
rem
rem  Examples:
rem    compress_mp4.bat clip.mp4 10
rem    compress_mp4.bat clip.mp4 9.5 -na
rem    compress_mp4.bat clip.mp4 25 -o "D:\out\small.mp4"
rem
rem  You can also drag-and-drop a video onto this script or
rem  double-click it; it will prompt for anything missing.
rem
rem  Requires ffmpeg + ffprobe on PATH (or next to this script).
rem ============================================================

rem ---- Settings -------------------------------------------------
rem x264 preset: ultrafast..veryslow (slower = better quality per MB)
set "PRESET=slow"
rem Aim this % of the target to leave room for container overhead
set "SAFETY_PCT=97"
rem Refuse to encode if the video bitrate would drop below this
set "MIN_VIDEO_KBPS=50"
rem ----------------------------------------------------------------

set "PATH=%~dp0;%PATH%"
set "INPUT="
set "SIZE="
set "OUTPUT="
set "NOAUDIO=0"
set "PROMPTED=0"

rem ---- Parse arguments ----
:parse
if "%~1"=="" goto parsed
if /i "%~1"=="-h"         goto usage
if /i "%~1"=="--help"     goto usage
if /i "%~1"=="/?"         goto usage
if /i "%~1"=="-na"        (set "NOAUDIO=1" & shift & goto parse)
if /i "%~1"=="/na"        (set "NOAUDIO=1" & shift & goto parse)
if /i "%~1"=="--no-audio" (set "NOAUDIO=1" & shift & goto parse)
if /i "%~1"=="-o" (
    if "%~2"=="" (set "ERR=-o needs a file name." & goto fail)
    set "OUTPUT=%~2"
    shift & shift & goto parse
)
if not defined INPUT  (set "INPUT=%~1"  & shift & goto parse)
if not defined SIZE   (set "SIZE=%~1"   & shift & goto parse)
if not defined OUTPUT (set "OUTPUT=%~1" & shift & goto parse)
set "ERR=Unexpected argument: %~1"
goto fail

:parsed
rem ---- Input file ----
if not defined INPUT (
    set "PROMPTED=1"
    set /p "INPUT=Input video file: "
)
if defined INPUT set "INPUT=%INPUT:"=%"
if not defined INPUT (set "ERR=No input file given." & goto fail)
if not exist "%INPUT%" (set "ERR=File not found: %INPUT%" & goto fail)

rem ---- Tools ----
where ffmpeg  >nul 2>&1 || (set "ERR=ffmpeg not found on PATH or next to this script." & goto fail)
where ffprobe >nul 2>&1 || (set "ERR=ffprobe not found on PATH or next to this script." & goto fail)

rem ---- Probe duration ----
set "DUR="
for /f "usebackq delims=" %%D in (`ffprobe -v error -show_entries format^=duration -of default^=noprint_wrappers^=1:nokey^=1 "%INPUT%"`) do set "DUR=%%D"
if not defined DUR (set "ERR=Could not read duration from input." & goto fail)
if /i "%DUR:~0,3%"=="N/A" (set "ERR=Input has no duration info." & goto fail)

set "SEC=" & set "FRAC="
for /f "tokens=1,2 delims=." %%a in ("%DUR%") do (set "SEC=%%a" & set "FRAC=%%b")
if not defined SEC set "SEC=0"
set "FRAC=%FRAC%0"
set "FRAC=%FRAC:~0,1%"
rem Duration in deciseconds (integer math only in batch)
set /a DS=SEC*10+FRAC
if %DS% LEQ 0 (set "ERR=Input duration is too short or zero." & goto fail)

rem ---- Probe audio ----
set "HASAUDIO=0"
for /f "usebackq delims=" %%s in (`ffprobe -v error -select_streams a -show_entries stream^=index -of csv^=p^=0 "%INPUT%"`) do set "HASAUDIO=1"

for %%F in ("%INPUT%") do set "INBYTES=%%~zF"
call :fmt_mb "%INBYTES%" INMB
echo.
echo Input    : %INPUT%
echo Size     : %INMB% MB
echo Duration : %SEC%.%FRAC% s
if "%HASAUDIO%"=="0" echo Audio    : none
echo.

rem ---- Target size ----
if not defined SIZE (
    set "PROMPTED=1"
    set /p "SIZE=Target size in MB (e.g. 10 or 9.5): "
)
if defined SIZE set "SIZE=%SIZE: =%"
echo %SIZE%| findstr /r /x /c:"[0-9][0-9]*" /c:"[0-9][0-9]*[.][0-9]*" /c:"[.][0-9][0-9]*" >nul || (set "ERR=Invalid size '%SIZE%'. Use a number of MB, e.g. 10 or 9.5" & goto fail)

rem ---- Optional audio prompt (interactive mode only) ----
set "ANS="
if "%PROMPTED%"=="1" if "%NOAUDIO%"=="0" if "%HASAUDIO%"=="1" set /p "ANS=Strip audio? [y/N]: "
if /i "%ANS%"=="y"   set "NOAUDIO=1"
if /i "%ANS%"=="yes" set "NOAUDIO=1"
if "%HASAUDIO%"=="0" set "NOAUDIO=1"

rem ---- Size -> hundredths of MB (MB100), octal-safe ----
set "SZ=%SIZE%"
if "%SZ:~0,1%"=="." set "SZ=0%SZ%"
set "MBI=" & set "MBF="
for /f "tokens=1,2 delims=." %%a in ("%SZ%") do (set "MBI=%%a" & set "MBF=%%b")
for /f "tokens=* delims=0" %%z in ("%MBI%") do set "MBI=%%z"
if not defined MBI set "MBI=0"
set "MBF=%MBF%00"
set "MBF=%MBF:~0,2%"
set /a MB100=MBI*100 + 1%MBF% - 100
if %MB100% LEQ 0 (set "ERR=Target size must be greater than 0." & goto fail)
if %MB100% GTR 1000000 (set "ERR=Target size too large (max 10000 MB)." & goto fail)

rem ---- Bitrate math ----
rem 1 MiB = 8388.608 kbit  ->  MB100 * 2097/25 ~= kbit (slightly under)
set /a TOTAL_KBIT=MB100*2097/25
set /a TOTAL_KBPS=TOTAL_KBIT*10/DS*SAFETY_PCT/100

set "AKBPS=0"
if "%NOAUDIO%"=="0" (
    set "AKBPS=128"
    if %TOTAL_KBPS% LSS 1000 set "AKBPS=96"
    if %TOTAL_KBPS% LSS 500  set "AKBPS=64"
    if %TOTAL_KBPS% LSS 200  set "AKBPS=32"
)
set /a VKBPS=TOTAL_KBPS-AKBPS

if %VKBPS% LSS %MIN_VIDEO_KBPS% (
    set "ERR=Target too small for a %SEC%s video (video would be %VKBPS% kbps). Use a bigger size or -na."
    goto fail
)

rem ---- Output path ----
if not defined OUTPUT for %%F in ("%INPUT%") do set "OUTPUT=%%~dpnF_%SIZE%MB.mp4"
set "OUTPUT=%OUTPUT:"=%"
for %%A in ("%INPUT%") do for %%B in ("%OUTPUT%") do if /i "%%~fA"=="%%~fB" (set "ERR=Output would overwrite the input file." & goto fail)

if "%NOAUDIO%"=="1" (
    set "AARGS=-an"
    set "ADESC=stripped"
) else (
    set "AARGS=-map 0:a:0 -c:a aac -b:a %AKBPS%k"
    set "ADESC=AAC %AKBPS% kbps"
)
set "VARGS=-c:v libx264 -preset %PRESET% -b:v %VKBPS%k -pix_fmt yuv420p"
set "PASSLOG=%TEMP%\x264pass_%RANDOM%%RANDOM%"

echo Target   : %SIZE% MB
echo Video    : H.264 %VKBPS% kbps (preset %PRESET%)
echo Audio    : %ADESC%
echo Output   : %OUTPUT%
echo.

rem ---- Pass 1 ----
echo === Pass 1 of 2 ===
ffmpeg -hide_banner -loglevel error -stats -y -i "%INPUT%" -map 0:v:0 %VARGS% -pass 1 -passlogfile "%PASSLOG%" -an -sn -f null NUL
if errorlevel 1 (set "ERR=ffmpeg pass 1 failed." & goto cleanup_fail)

rem ---- Pass 2 ----
echo.
echo === Pass 2 of 2 ===
ffmpeg -hide_banner -loglevel error -stats -i "%INPUT%" -map 0:v:0 %AARGS% %VARGS% -pass 2 -passlogfile "%PASSLOG%" -sn -movflags +faststart "%OUTPUT%"
if errorlevel 1 (set "ERR=ffmpeg pass 2 failed." & goto cleanup_fail)

del /q "%PASSLOG%-0.log" "%PASSLOG%-0.log.mbtree" 2>nul

rem ---- Report ----
for %%F in ("%OUTPUT%") do set "OUTBYTES=%%~zF"
call :fmt_mb "%OUTBYTES%" OUTMB
echo.
echo Done: %OUTPUT%
echo Final size: %OUTMB% MB (target %SIZE% MB)
if defined OUTMB100 if %OUTMB100% GTR %MB100% echo WARNING: slightly over target - rerun with a smaller size or lower SAFETY_PCT.
if "%PROMPTED%"=="1" pause
exit /b 0

rem ================= helpers =================

:fmt_mb
rem %1 = byte count, %2 = name of var to receive "X.YY" (also sets OUTMB100)
set "OUTMB100="
set "_B=%~1"
if not defined _B (set "%~2=?" & exit /b)
if not "%_B:~9,1%"=="" (set "%~2=%_B% bytes /1048576" & exit /b)
set /a OUTMB100=_B/10486
set /a _I=OUTMB100/100, _F=100+OUTMB100%%100
set "%~2=%_I%.%_F:~1%"
exit /b

:usage
echo.
echo Compress an MP4 to a target size (two-pass H.264).
echo.
echo   %~nx0 input.mp4 SIZE_MB [-na] [-o output.mp4]
echo.
echo   SIZE_MB   target size in MB, decimals allowed (e.g. 9.5)
echo   -na       strip audio (also --no-audio)
echo   -o FILE   output file (default: input_SIZEMB.mp4)
echo.
echo   Drag a video onto this script to be prompted interactively.
exit /b 0

:cleanup_fail
del /q "%PASSLOG%-0.log" "%PASSLOG%-0.log.mbtree" 2>nul

:fail
echo.
echo ERROR: %ERR%
if "%PROMPTED%"=="1" pause
exit /b 1
