@echo off
setlocal EnableExtensions DisableDelayedExpansion

rem ============================================================
rem  compress_mp4.bat - shrink an MP4 to a target file size
rem  using two-pass H.264 (libx264) encoding via ffmpeg.
rem
rem  Usage:
rem    compress_mp4.bat input.mp4 SIZE_MB [-na] [-y] [-o output.mp4]
rem
rem    SIZE_MB   target size in MiB (1048576 bytes), decimals OK (9.5).
rem              For a strict 10 MB decimal upload limit (e.g. Discord),
rem              pass 9.5 or lower.
rem    -na       strip audio (also: --no-audio, /na)
rem    -y        overwrite output file if it exists (also: --overwrite, /y)
rem    -o FILE   output path (also: --output FILE; default: input_SIZEMB.mp4)
rem
rem  Examples:
rem    compress_mp4.bat clip.mp4 10
rem    compress_mp4.bat clip.mp4 9.5 -na
rem    compress_mp4.bat clip.mp4 25 -y -o "D:\out\small.mp4"
rem
rem  You can also drag-and-drop a video onto this script or
rem  double-click it; it will prompt for anything missing.
rem
rem  Requires ffmpeg + ffprobe on PATH (or next to this script).
rem ============================================================

rem ---- Settings -------------------------------------------------
rem x264 preset: ultrafast..veryslow (slower = better quality per MB)
set "PRESET=slow"
rem Aim this % of the target to leave room for container overhead (95-97 typical)
set "SAFETY_PCT=95"
rem Refuse to encode if the video bitrate would drop below this
set "MIN_VIDEO_KBPS=50"
rem ----------------------------------------------------------------

set "PATH=%~dp0;%PATH%"
set "INPUT="
set "SIZE="
set "OUTPUT="
set "NOAUDIO=0"
set "OVERWRITE=0"
set "PROMPTED=0"

rem ---- Parse arguments ----
:parse
if "%~1"=="" goto parsed
if /i "%~1"=="-h"          goto usage
if /i "%~1"=="--help"      goto usage
if /i "%~1"=="/?"          goto usage
if /i "%~1"=="-na"         (set "NOAUDIO=1" & shift & goto parse)
if /i "%~1"=="/na"         (set "NOAUDIO=1" & shift & goto parse)
if /i "%~1"=="--no-audio"  (set "NOAUDIO=1" & shift & goto parse)
if /i "%~1"=="-y"          (set "OVERWRITE=1" & shift & goto parse)
if /i "%~1"=="/y"          (set "OVERWRITE=1" & shift & goto parse)
if /i "%~1"=="--overwrite" (set "OVERWRITE=1" & shift & goto parse)
if /i "%~1"=="-o"          goto parse_out
if /i "%~1"=="--output"    goto parse_out
set "_ARG=%~1"
if not defined _ARG goto parse_next
if "%_ARG:~0,1%"=="-" if not exist "%~1" goto bad_opt
:parse_next
if not defined INPUT  goto set_input
if not defined SIZE   goto set_size
if not defined OUTPUT goto set_output
set "ERR=Unexpected argument: %~1"
goto fail

:set_input
set "INPUT=%~1"
shift
goto parse

:set_size
set "SIZE=%~1"
shift
goto parse

:set_output
set "OUTPUT=%~1"
shift
goto parse

:parse_out
if "%~2"=="" goto missing_out_arg
set "OUTPUT=%~2"
shift
shift
goto parse

:missing_out_arg
set "ERR=%~1 needs a file name."
goto fail

:bad_opt
set "ERR=Unknown option: %~1"
goto fail

:parsed
rem ---- Input file ----
if not defined INPUT (
    set "PROMPTED=1"
    set /p "INPUT=Input video file: "
)
if defined INPUT set "INPUT=%INPUT:"=%"
if not defined INPUT (set "ERR=No input file given." & goto fail)
if not exist "%INPUT%" goto input_missing
goto tools_check

:input_missing
set "ERR=File not found: %INPUT%"
goto fail

:tools_check
rem ---- Tools ----
where ffmpeg  >nul 2>&1 || (set "ERR=ffmpeg not found on PATH or next to this script." & goto fail)
where ffprobe >nul 2>&1 || (set "ERR=ffprobe not found on PATH or next to this script." & goto fail)

rem ---- Probe duration ----
set "DUR="
for /f "usebackq delims=" %%D in (`ffprobe -v error -show_entries format^=duration -of default^=noprint_wrappers^=1:nokey^=1 "%INPUT%"`) do set "DUR=%%D"
if not defined DUR goto probe_stream_dur
if /i "%DUR:~0,3%"=="N/A" goto probe_stream_dur
goto have_dur

:probe_stream_dur
set "DUR="
for /f "usebackq delims=" %%D in (`ffprobe -v error -select_streams v:0 -show_entries stream^=duration -of default^=noprint_wrappers^=1:nokey^=1 "%INPUT%"`) do set "DUR=%%D"

:have_dur
if not defined DUR (set "ERR=Could not read duration from input." & goto fail)
if /i "%DUR:~0,3%"=="N/A" (set "ERR=Input has no duration info." & goto fail)

set "SEC=" & set "FRAC="
for /f "tokens=1,2 delims=." %%a in ("%DUR%") do (set "SEC=%%a" & set "FRAC=%%b")
if not defined SEC set "SEC=0"
set "_SEC_RAW=%SEC%"
set "SEC="
for /f "tokens=* delims=0" %%z in ("%_SEC_RAW%") do set "SEC=%%z"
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
set "INMB100=%FMT_MB100%"
echo.
set "_LINE=Input    : %INPUT%"
call :say _LINE
set "_LINE=Size     : %INMB% MB"
call :say _LINE
echo Duration : %SEC%.%FRAC% s
if "%HASAUDIO%"=="0" echo Audio    : none
echo.

rem ---- Target size ----
if not defined SIZE (
    set "PROMPTED=1"
    set /p "SIZE=Target size in MB (e.g. 10 or 9.5): "
)
if defined SIZE set "SIZE=%SIZE:"=%"
if defined SIZE set "SIZE=%SIZE: =%"
call :validate_size SIZE || goto bad_size
goto size_ok

:bad_size
set "ERR=Invalid size '%SIZE%'. Use a number of MB, e.g. 10 or 9.5"
goto fail

:size_ok
rem ---- Optional audio prompt (interactive mode only) ----
set "ANS="
if "%PROMPTED%"=="1" if "%NOAUDIO%"=="0" if "%HASAUDIO%"=="1" set /p "ANS=Strip audio? [y/N]: "
if defined ANS set "ANS=%ANS:"=%"
if /i "%ANS%"=="y"   set "NOAUDIO=1"
if /i "%ANS%"=="yes" set "NOAUDIO=1"
if "%HASAUDIO%"=="0" set "NOAUDIO=1"

rem ---- Size -> hundredths of MB (MB100), octal-safe and overflow-safe ----
set "SZ=%SIZE%"
if "%SZ:~0,1%"=="." set "SZ=0%SZ%"
set "MBI=" & set "MBF="
for /f "tokens=1,2 delims=." %%a in ("%SZ%") do (set "MBI=%%a" & set "MBF=%%b")
set "_MBI_RAW=%MBI%"
set "MBI="
for /f "tokens=* delims=0" %%z in ("%_MBI_RAW%") do set "MBI=%%z"
if not defined MBI set "MBI=0"
if not "%MBI:~5,1%"=="" (set "ERR=Target size too large (max 10000 MB)." & goto fail)
set "MBF=%MBF%00"
set "MBF=%MBF:~0,2%"
set /a MB100=MBI*100 + 1%MBF% - 100
if %MB100% LEQ 0 (set "ERR=Target size must be greater than 0." & goto fail)
if %MB100% GTR 1000000 (set "ERR=Target size too large (max 10000 MB)." & goto fail)

rem ---- Warn if input is already smaller than or equal to target ----
if not defined INMB100 goto bitrate_math
if %INMB100% GTR %MB100% goto bitrate_math
set "_LINE=NOTE: Input (%INMB% MB) is already <= target (%SIZE% MB)."
call :say _LINE
if not "%PROMPTED%"=="1" goto bitrate_math
set "ANS="
set /p "ANS=Re-encode anyway? [y/N]: "
if defined ANS set "ANS=%ANS:"=%"
if /i "%ANS%"=="y" goto bitrate_math
if /i "%ANS%"=="yes" goto bitrate_math
echo Cancelled.
exit /b 0

:bitrate_math
rem ---- Bitrate math (overflow-safe for MB100 <= 1000000, DS >= 1) ----
rem 1 MiB = 8388.608 kbit  ->  MB100 * 2097/25 ~= kbit (slightly under)
set /a TOTAL_KBIT=MB100*2097/25
set /a SAFE_KBIT=TOTAL_KBIT/100*SAFETY_PCT + (TOTAL_KBIT%%100)*SAFETY_PCT/100
set /a TOTAL_KBPS=SAFE_KBIT*10/DS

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

rem ---- Output path & upfront checks ----
if not defined OUTPUT for %%F in ("%INPUT%") do set "OUTPUT=%%~dpnF_%SIZE%MB.mp4"
set "OUTPUT=%OUTPUT:"=%"
for %%A in ("%INPUT%") do for %%B in ("%OUTPUT%") do if /i "%%~fA"=="%%~fB" goto same_file
for %%D in ("%OUTPUT%") do set "_OUTDIR=%%~dpD"
if not exist "%_OUTDIR%" goto outdir_missing
if not exist "%OUTPUT%" goto ready
if "%OVERWRITE%"=="1" goto ready
if "%PROMPTED%"=="1" goto ask_overwrite
set "ERR=Output already exists (use -y to overwrite): %OUTPUT%"
goto fail

:same_file
set "ERR=Output would overwrite the input file."
goto fail

:outdir_missing
set "ERR=Output folder does not exist: %_OUTDIR%"
goto fail

:ask_overwrite
set "_LINE=Output already exists: %OUTPUT%"
call :say _LINE
set "ANS="
set /p "ANS=Overwrite? [y/N]: "
if defined ANS set "ANS=%ANS:"=%"
if /i "%ANS%"=="y" goto ready
if /i "%ANS%"=="yes" goto ready
echo Cancelled.
exit /b 0

:ready
if "%NOAUDIO%"=="1" (
    set "AARGS=-an"
    set "ADESC=stripped"
) else (
    set "AARGS=-map 0:a:0 -c:a aac -ac 2 -b:a %AKBPS%k"
    set "ADESC=AAC %AKBPS% kbps stereo"
)
set "VARGS=-c:v libx264 -preset %PRESET% -b:v %VKBPS%k -pix_fmt yuv420p -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2""
set "PASSLOG=%TEMP%\x264pass_%RANDOM%_%RANDOM%"

set "_LINE=Target   : %SIZE% MB (MiB)"
call :say _LINE
echo Video    : H.264 %VKBPS% kbps (preset %PRESET%)
echo Audio    : %ADESC%
set "_LINE=Output   : %OUTPUT%"
call :say _LINE
echo.

rem ---- Pass 1 ----
echo === Pass 1 of 2 ===
ffmpeg -nostdin -hide_banner -loglevel error -stats -y -i "%INPUT%" -map 0:v:0 %VARGS% -pass 1 -passlogfile "%PASSLOG%" -an -sn -f null NUL
if errorlevel 1 (set "ERR=ffmpeg pass 1 failed." & goto cleanup_fail)

rem ---- Pass 2 ----
echo.
echo === Pass 2 of 2 ===
ffmpeg -nostdin -hide_banner -loglevel error -stats -y -i "%INPUT%" -map 0:v:0 %AARGS% %VARGS% -pass 2 -passlogfile "%PASSLOG%" -sn -movflags +faststart "%OUTPUT%"
if errorlevel 1 (set "ERR=ffmpeg pass 2 failed." & goto cleanup_fail)

del /q "%PASSLOG%-0.log" "%PASSLOG%-0.log.mbtree" 2>nul

rem ---- Report ----
for %%F in ("%OUTPUT%") do set "OUTBYTES=%%~zF"
call :fmt_mb "%OUTBYTES%" OUTMB
set "OUTMB100=%FMT_MB100%"
echo.
set "_LINE=Done: %OUTPUT%"
call :say _LINE
set "_LINE=Final size: %OUTMB% MB (target %SIZE% MB)"
call :say _LINE
if defined OUTMB100 if %OUTMB100% GTR %MB100% echo WARNING: slightly over target - rerun with a smaller size or lower SAFETY_PCT.
if "%PROMPTED%"=="1" pause
exit /b 0

rem ================= helpers =================

:say
rem Safe print for strings that may contain & | < > ^ ( ) or !
setlocal EnableDelayedExpansion
echo(!%~1!
endlocal & exit /b

:validate_size
rem Pure-batch decimal validator (no pipes / no command injection)
setlocal EnableDelayedExpansion
set "_S=!%~1!"
if not defined _S (endlocal & exit /b 1)
for /f "delims=0123456789." %%C in ("!_S!") do (endlocal & exit /b 1)
set "_D=!_S:.=!"
if not defined _D (endlocal & exit /b 1)
if not "!_S:..=!"=="!_S!" (endlocal & exit /b 1)
set "_EXTRA="
for /f "tokens=1,2,3 delims=." %%a in ("0!_S!0") do set "_EXTRA=%%c"
if defined _EXTRA (endlocal & exit /b 1)
if "!_S:~-1!"=="." (endlocal & exit /b 1)
endlocal & exit /b 0

:fmt_mb
rem %1 = byte count, %2 = name of var to receive "X.YY" (also sets FMT_MB100)
set "FMT_MB100="
set "_B=%~1"
if not defined _B (set "%~2=?" & exit /b)
if not "%_B:~12,1%"=="" (set "%~2=>1000000" & exit /b)
if not "%_B:~9,1%"=="" goto fmt_mb_gb
set /a FMT_MB100=(_B+5243)/10486
goto fmt_mb_out

:fmt_mb_gb
set "_K=%_B:~0,-3%"
if not "%_B:~10,1%"=="" goto fmt_mb_big
set /a FMT_MB100=_K*100/1049
goto fmt_mb_out

:fmt_mb_big
set /a FMT_MB100=_K/1049*100 + (_K%%1049)*100/1049

:fmt_mb_out
set /a _I=FMT_MB100/100, _F=100+FMT_MB100%%100
set "%~2=%_I%.%_F:~1%"
exit /b

:usage
echo.
echo Compress an MP4 to a target size (two-pass H.264).
echo.
echo   %~nx0 input.mp4 SIZE_MB [-na] [-y] [-o output.mp4]
echo.
echo   SIZE_MB   target size in MiB (1048576 bytes), decimals allowed (e.g. 9.5)
echo   -na       strip audio (also --no-audio, /na)
echo   -y        overwrite existing output file (also --overwrite, /y)
echo   -o FILE   output file (also --output FILE; default: input_SIZEMB.mp4)
echo.
echo   Drag a video onto this script to be prompted interactively.
exit /b 0

:cleanup_fail
del /q "%PASSLOG%-0.log" "%PASSLOG%-0.log.mbtree" 2>nul

:fail
echo.
set "_LINE=ERROR: %ERR%"
call :say _LINE
if "%PROMPTED%"=="1" pause
exit /b 1
