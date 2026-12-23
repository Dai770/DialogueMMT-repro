@echo off
chcp 65001 >nul
title DialogueMMT live log - tail -f

rem ============================================================
rem  双击运行 -> 输入 SSH 端口 -> 实时看模型逐条输出
rem
rem  两个窗口的分工：
rem    tail.bat   = 原始日志流，模型每出一条就滚一行
rem                 （想盯"这一条金标是什么、模型答成什么"用这个）
rem    watch.bat  = 看板，每 5 秒刷新汇总
rem                 （想看进度、loss、每轮准确率用这个）
rem
rem  能开几个开几个，互不影响。按 Ctrl+C 只退出查看，训练照常跑。
rem
rem  也可以带参数运行： tail.bat 41234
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

ssh -t -i "%KEY%" -p %PORT% -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=30 %HOST% "bash /root/dmmt/tail_latest.sh"

if errorlevel 1 (
  echo.
  echo [连接失败] 依次检查：
  echo    1. AutoDL 实例是不是关机了 / 还停在无卡模式
  echo    2. 端口是不是变了（控制台「SSH 登录」）
)

echo.
echo Disconnected. Press any key to close.
pause >nul
