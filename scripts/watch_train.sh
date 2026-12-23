#!/bin/bash
# ============================================================================
# 训练实时看板：每 5 秒刷新一次
#   bash /root/dmmt/watch_train.sh              # 自动跟"最新写入"的日志
#   LOG=/root/dmmt/full_run.log bash ...        # 指定看某个日志
#   INTERVAL=2 bash ...                         # 改刷新间隔
# ============================================================================

# 不指定 LOG 时，自动挑 /root/dmmt 下最近被写过的 smoke*/full*/*run* 日志。
# 换一轮实验不用改脚本，也不会再看错成上一次的旧日志。
if [ -z "$LOG" ]; then
  LOG=$(ls -t /root/dmmt/smoke*.log /root/dmmt/full*.log /root/dmmt/*run*.log 2>/dev/null | head -1)
  [ -z "$LOG" ] && LOG=/root/dmmt/smoke_run.log
fi
INTERVAL=${INTERVAL:-5}

while true; do
  # 只在真终端里 clear，被管道/重定向调用时不要吐转义码
  [ -t 1 ] && clear 2>/dev/null

  # 日志"最后写入距今多少分钟"：用来判断这个日志是不是这一轮跑出来的
  NOW=$(date +%s)
  MT=$(stat -c %Y "$LOG" 2>/dev/null || echo 0)
  AGE=$(( (NOW - MT) / 60 ))

  echo "=============== DialogueMMT 训练看板  $(date '+%H:%M:%S') ==============="
  echo "  日志: $(basename "$LOG")   最后写入: ${AGE} 分钟前"
  echo ""

  echo "[GPU]"
  if nvidia-smi -L >/dev/null 2>&1; then
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu \
        --format=csv,noheader,nounits 2>/dev/null \
        | awk -F", " '{printf "  利用率 %s%%   显存 %s / %s MiB   温度 %s C\n", $1,$2,$3,$4}'
  else
    echo "  GPU 未就绪（仍是无卡模式）"
  fi

  echo ""
  echo "[进程]"
  P=$(pgrep -af "videollama2/train.py" | head -1)
  if [ -n "$P" ]; then
    echo "  运行中  $(echo "$P" | cut -c1-90)"
  elif [ "$AGE" -gt 3 ]; then
    echo "  已结束（日志 ${AGE} 分钟无新写入，下面是最终结果）"
  else
    echo "  无训练进程（但日志刚还在写，可能在收尾）"
  fi

  echo ""
  echo "[进度]"
  # tqdm 的进度条用 \r 原地刷新，必须先转成换行，否则整行混在一起
  PR=$(tr '\r' '\n' < "$LOG" 2>/dev/null | grep -aoE '[0-9]+/[0-9]+ \[[0-9:]+<[0-9:]+' | tail -1)
  if [ -n "$PR" ]; then echo "  $PR"; else echo "  暂无"; fi

  echo ""
  echo "[最近 6 步 loss / lr / epoch]"
  L=$(tr '\r' '\n' < "$LOG" 2>/dev/null | grep -aE "\{['\"]loss['\"]" | tail -6 | sed 's/^/  /')
  if [ -n "$L" ]; then echo "$L"; else echo "  暂无"; fi

  echo ""
  echo "[实时评估 · 逐条生成]"
  # 评估阶段每条样本生成完就打一行 [gen]，这里取最近 6 条。
  # 训练阶段没有这种行（训练只算 loss、不生成文本），所以会显示"暂无"。
  GENL=$(tr '\r' '\n' < "$LOG" 2>/dev/null | grep -aE "^\[gen\]" | tail -6)
  if [ -n "$GENL" ]; then
    CNT=$(tr '\r' '\n' < "$LOG" 2>/dev/null | grep -acE "^\[eval\] ===== 第")
    echo "  第 ${CNT} 次评估进行中 / 已完成  ·  下面是最近 6 条（含滚动准确率）"
    echo "$GENL" | cut -c1-124 | sed 's/^/  /'
  else
    echo "  暂无（训练阶段只算 loss，不生成文本；每轮练完才进入评估）"
  fi

  echo ""
  echo "[每轮指标]"
  E=$(tr '\r' '\n' < "$LOG" 2>/dev/null \
      | grep -aE "\[eval\] epoch|情感 acc|解析失败" | tail -12 | sed 's/^/  /')
  if [ -n "$E" ]; then echo "$E"; else echo "  暂无（第 1 轮评估还没开始）"; fi

  echo ""
  echo "[日志尾部]"
  tail -c 4000 "$LOG" 2>/dev/null | tr '\r' '\n' | grep -av '^[[:space:]]*$' | tail -4 \
      | cut -c1-160 | sed 's/^/  /'

  echo ""
  echo "---------------------------------------------------------------------"
  echo "  Ctrl+C 退出  |  日志文件 $LOG"
  sleep "$INTERVAL"
done
