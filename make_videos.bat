@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

rem ==========================================================================
rem  make_videos.bat  --  批量给「一个大组」下的每个小组生成叠加视频
rem
rem  用法:   make_videos.bat "D:\data_cl\1.5ms-1"
rem          （也可以把下面的 ROOT_DEFAULT 改成你的大组路径，直接双击）
rem
rem  只处理含 jet_angle\result.json 的子文件夹；视频放在各小组文件夹里，
rem  文件名 = <组文件夹名>_overlay_fps30_s1.5_k1_jet.mp4
rem  （TAG 里带的是下面 FPS/SCALE/STRIDE/MODE 这几个参数）
rem ==========================================================================

rem ------------------------- 可改参数 -------------------------
set "ROOT_DEFAULT=D:\data_cl\1.5ms-1"
set "PY=python"
set "SCRIPT=%~dp0scripts\12_overlay_video.py"

set "FPS=30"
set "SCALE=1.5"
set "STRIDE=1"
set "START=0"
set "END=-1"
set "MODE=jet"
rem 额外传给 12_overlay_video.py 的参数（例如 --workers 4），没有就留空
set "EXTRA="

rem 文件名里的参数标签
set "TAG=_fps%FPS%_s%SCALE%_k%STRIDE%_%MODE%"

rem 同名视频已存在时：1=跳过，0=覆盖
set "SKIP_EXISTING=1"
rem ------------------------------------------------------------

set "ROOT=%~1"
if "%ROOT%"=="" set "ROOT=%ROOT_DEFAULT%"

if not exist "%ROOT%" (
  echo [错误] 找不到大组目录: %ROOT%
  exit /b 1
)
if not exist "%SCRIPT%" (
  echo [错误] 找不到脚本: %SCRIPT%
  echo        请确认 make_videos.bat 放在 jetreflect 文件夹里，或改上面的 SCRIPT
  exit /b 1
)

echo 大组: %ROOT%
echo 参数: fps=%FPS% scale=%SCALE% stride=%STRIDE% start=%START% end=%END% mode=%MODE%
echo ------------------------------------------------------------

set /a COUNT=0
set /a DONE=0
set /a SKIPPED=0
set /a FAILED=0

rem 大组本身就是一个小组的情况
if exist "%ROOT%\jet_angle\result.json" (
  call :one "%ROOT%"
  goto :report
)

for /d %%D in ("%ROOT%\*") do call :one "%%~fD"

:report
echo ------------------------------------------------------------
echo 共 %COUNT% 个小组: 生成 %DONE%，跳过 %SKIPPED%，失败 %FAILED%
if %FAILED% GTR 0 (
  echo 有 %FAILED% 个小组失败，请看上面的输出。
  exit /b 1
)
exit /b 0

rem ------------------------- 单个小组 -------------------------
:one
set "GDIR=%~1"
if not exist "%GDIR%\jet_angle\result.json" goto :eof

set /a COUNT+=1
set "GNAME=%~nx1"
set "OUTFILE=%GDIR%\%GNAME%_overlay%TAG%.mp4"

echo.
echo [%COUNT%] %GNAME%
if "%SKIP_EXISTING%"=="1" if exist "%OUTFILE%" (
  echo     跳过（已存在）: %OUTFILE%
  set /a SKIPPED+=1
  goto :eof
)

"%PY%" "%SCRIPT%" "%GDIR%" --out "%OUTFILE%" --fps %FPS% --scale %SCALE% --stride %STRIDE% --start %START% --end %END% --overlay %MODE% %EXTRA%
if errorlevel 1 (
  echo     [失败] %GNAME%
  set /a FAILED+=1
) else (
  set /a DONE+=1
)
goto :eof
