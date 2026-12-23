#!/bin/bash
# ===========================================================================
# 训练跑完自动关机（省掉人不在旁边时空转的钱）
#
#   不单独调用，由 run_sub.sh 在 AUTO_SHUTDOWN=1 时拉起：
#     AUTO_SHUTDOWN=1 bash run_sub.sh 2000 3 150
#
# 参数：$1 = 日志路径
#
# 为什么要单独一个脚本：
#   run_sub.sh 是 ssh 里执行的，你断开后它的子进程可能被回收。
#   这里被 setsid 拉起来，脱离终端会话，ssh 断了也照样跑完、照样关机。
#
# 注意：AutoDL 是容器环境，shutdown 不一定可用。这里按顺序试三种，
#       都失败会在日志里留下醒目提示，需要你手动去控制台关机。
#
# 成功跑完后不会立刻关机，而是：
#   1) 调 pack_results.sh 把权重 / 评估记录打成 tar
#   2) 等你本机 scp 拉完，执行 touch /root/autodl-tmp/dmmt/upload/ALLOW_SHUTDOWN
#   3) 最多等 HOLD_MINUTES 分钟（默认 20），超时也自动关机
# 这样即使实例之后被释放，权重在本机也有一份。
# ===========================================================================
set -u

LOG=${1:-/root/dmmt/auto_shutdown.log}

T0=$(date +%s)
bash /root/dmmt/run_full3.sh > "$LOG" 2>&1
RC=$?
T1=$(date +%s)
MIN=$(( (T1 - T0) / 60 ))

{
  echo ""
  echo "=============================================================="
  echo "[auto] 训练进程已退出，退出码 $RC，运行 ${MIN} 分钟，时间 $(date '+%F %T')"
} >> "$LOG"

# 存盘，避免断电丢日志
sync

# ---- 失败保护：启动阶段就崩的，不要关机，否则日志还没看机器就断了 ----
# 成功（RC=0）-> 关机
# 失败（RC!=0）-> 默认不关机，只留醒目提示；确需关机设 AUTO_SHUTDOWN_ON_FAIL=1
if [ "$RC" -ne 0 ] && [ "${AUTO_SHUTDOWN_ON_FAIL:-0}" != "1" ]; then
  {
    echo ""
    echo "[auto] !!! 训练失败退出（RC=$RC），为保留现场【没有关机】!!!"
    echo "[auto] 报错在上面：grep -n -A40 Traceback $LOG | head -60"
    echo "[auto] 看完请到控制台手动关机，否则一直计费"
  } >> "$LOG"
  echo ""
  echo "[auto] 训练失败退出（RC=$RC），已保留机器不关机。请查看 $LOG"
  exit 0
fi

# ---- 成功：先打包产物，再留出本机拉取窗口 ----
if [ "$RC" -eq 0 ] && [ -f /root/dmmt/pack_results.sh ]; then
  {
    echo ""
    echo "[auto] 开始打包产物 ..."
  } >> "$LOG"
  LOG="$LOG" bash /root/dmmt/pack_results.sh >> "$LOG" 2>&1

  UPLOAD=/root/autodl-tmp/dmmt/upload
  HOLD=${HOLD_MINUTES:-20}
  if [ -f "$UPLOAD/READY" ] && [ "$HOLD" -gt 0 ]; then
    {
      echo ""
      echo "[auto] 产物已就绪，等待本机拉取（最多 ${HOLD} 分钟）..."
      echo "[auto] 拉取：scp -P <端口> root@<实例>:$UPLOAD/*_results_*.tar ."
      echo "[auto] 拉完：ssh -p <端口> root@<实例> 'touch $UPLOAD/ALLOW_SHUTDOWN'"
    } >> "$LOG"
    WAITED=0
    while [ "$WAITED" -lt $((HOLD * 60)) ]; do
      [ -f "$UPLOAD/ALLOW_SHUTDOWN" ] && break
      sleep 5
      WAITED=$((WAITED + 5))
    done
    if [ -f "$UPLOAD/ALLOW_SHUTDOWN" ]; then
      echo "[auto] 收到 ALLOW_SHUTDOWN，立即关机" >> "$LOG"
    else
      echo "[auto] 等待超时（${HOLD} 分钟），自动关机" >> "$LOG"
    fi
  fi
fi

sleep 5
OK=0
if command -v shutdown >/dev/null 2>&1; then
  if shutdown -h now >> "$LOG" 2>&1; then OK=1; echo "[auto] shutdown -h now 已发出" >> "$LOG"; fi
fi
if [ "$OK" = "0" ] && command -v poweroff >/dev/null 2>&1; then
  if poweroff >> "$LOG" 2>&1; then OK=1; echo "[auto] poweroff 已发出" >> "$LOG"; fi
fi
if [ "$OK" = "0" ] && [ -x /usr/bin/shutdown ]; then
  if /usr/bin/shutdown -h now >> "$LOG" 2>&1; then OK=1; echo "[auto] /usr/bin/shutdown 已发出" >> "$LOG"; fi
fi

if [ "$OK" = "0" ]; then
  {
    echo "[auto] !!! 关机命令全都失败，机器还在计费 !!!"
    echo "[auto] 请立刻到 AutoDL 控制台点「关机」"
  } >> "$LOG"
fi
