@echo off
chcp 65001 >nul
title DialogueMMT training watch

rem ============================================================
rem  双击运行 -> 提示输入 SSH 端口 -> 自动连上看板
rem
rem  AutoDL 每次开机都会重新分配端口，在控制台「SSH 登录」里
rem  看冒号后面那串数字。直接回车则沿用默认的 YOUR_PORT。
rem
rem  也可以带参数运行： watch.bat 41234
rem ============================================================
set HOST=root@YOUR_INSTANCE_HOST
set DEFPORT=YOUR_PORT
set KEY=%USERPROFILE%\.ssh\id_rsa

set PORT=%~1
if "%PORT%"=="" set /p PORT=SSH端口（回车沿用 %DEFPORT%）:
if "%PORT%"=="" set PORT=%DEFPORT%

echo.
echo Connecting to %HOST%:%PORT% ...
echo.

ssh -t -i "%KEY%" -p %PORT% -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=30 %HOST% "bash /root/dmmt/watch_train.sh"

if errorlevel 1 (
  echo.
  echo [连接失败] 依次检查：
  echo    1. AutoDL 实例是不是关机了
  echo    2. 端口是不是变了（控制台「SSH 登录」）
  echo    3. 重建过实例？SSH 公钥没了，需要重新追加
)

echo.
echo Disconnected. Press any key to close.
pause >nul
