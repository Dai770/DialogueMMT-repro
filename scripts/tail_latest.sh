#!/bin/bash
# ===========================================================================
# 看最新那个日志的实时输出（tail -f）
#   bash /root/dmmt/tail_latest.sh          自动跟最近写入的日志
#   bash /root/dmmt/tail_latest.sh -n 50    先回显 50 行历史，再流式跟
#
# 配合 tail.bat 双击使用；也可以直接在 ssh 里跑。
# 按 Ctrl+C 退出查看，训练不受影响。
# ===========================================================================
N=25
if [ "${1:-}" = "-n" ] && [ -n "${2:-}" ]; then
  N="$2"
fi

# 优先跟 run_sub / run_full 产生的日志，其次才是冒烟日志
LOG=$(ls -t /root/dmmt/sub*.log /root/dmmt/full*.log /root/dmmt/*run*.log \
          /root/dmmt/smoke*.log 2>/dev/null | head -1)

if [ -z "$LOG" ]; then
  echo "[没有找到日志] 训练还没启动过。"
  echo "启动后再来看："
  echo "  cd /root/dmmt && AUTO_SHUTDOWN=1 bash run_sub.sh 2000 3 150"
  exit 1
fi

echo "==== 正在跟踪: $LOG ===="
echo "==== 按 Ctrl+C 退出查看（训练不受影响）===="
echo ""

exec tail -n "$N" -f "$LOG"
