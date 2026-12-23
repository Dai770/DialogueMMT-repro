#!/bin/bash
# ===========================================================================
# 小规模基线训练：从全量 17,540 条里分层抽 N 条，跑 E 轮
#
#   用法：
#     bash run_sub.sh 2000 3 150                    # 2000 条 × 3 轮 × 每轮评估 150 条
#     AUTO_SHUTDOWN=1 bash run_sub.sh 2000 3 150    # 同上，但跑完自动断电
#     bash run_sub.sh 1500 2 300                    # 最省
#
#   参数： 数据条数   训练轮数   每轮评估条数
#
#   子集已存在就直接复用；不存在会先按 (数据集 × 情绪) 分层抽一份。
#   训练完看：双击 watch.bat（自动跟最新日志），或 tail -f 下面打印的日志路径。
#
#   AUTO_SHUTDOWN=1 会多拉一个守护进程，训练结束后执行 shutdown。ssh 断开也生效。
#   注意 AutoDL 是容器，shutdown 不一定成功，失败会在日志里留醒目提示。
#
# 这个跑法能回答什么、不能回答什么：
#   能  —— 链路是否通、是否收敛、分数是否朝着 65+ 走、模板有没有硬伤
#   不能 —— 直接对标论文 71.19。样本少必然低几个点，别拿这个数当复现结果。
# ===========================================================================
set -u

ROOT=/root/autodl-tmp/dmmt
DATA=$ROOT/data/dialoguemmt

# 默认 2000 条：余额 25 元、按 8.3 元/时算，2000×3轮×评150 约 16 元，留足缓冲。
# 忘了传参也不会把余额跑穿。
N=${1:-2000}
EP=${2:-3}
# 第三个参数：每轮评估多少条。评估很贵（300 条 × 3 轮约 1.2 小时），
# 余额紧张时传 150，省一半时间，代价是指标噪声变大。
EVN=${3:-300}

SUB=$DATA/dialoguemmt_train_sub${N}.json
OUT=sub${N}_lora
LOG=/root/dmmt/sub${N}_e${EP}.log

# ---- 子集不存在就先抽 ----
if [ ! -f "$SUB" ]; then
  echo "[1/2] 子集不存在，正在分层抽样 $N 条 ..."
  python /root/dmmt/make_subset.py \
      --train "$DATA/dialoguemmt_train.json" \
      --n "$N" --seed 42 || exit 1
  echo ""
else
  echo "[1/2] 复用已有子集：$SUB"
  python -c "import json;print('      条数',len(json.load(open('$SUB'))))"
fi

# ---- 防重复启动 ----
# train.py 的命令行里带 --output_dir .../work_dirs/<OUT>，用它做进程识别
if pgrep -f "work_dirs/$OUT" > /dev/null 2>&1; then
  echo "[错误] $OUT 已经有进程在跑，先确认是不是要重跑"
  pgrep -af "work_dirs/$OUT" | cut -c1-140
  exit 1
fi
if [ -d "$ROOT/work_dirs/$OUT" ]; then
  echo "[注意] $ROOT/work_dirs/$OUT 已存在，本轮会覆盖其中的权重"
fi

# ---- 启动 ----
if [ "${AUTO_SHUTDOWN:-0}" = "1" ]; then
  SHUT_MSG="开启（训练完自动断电）"
else
  SHUT_MSG="关闭（跑完要自己关机）"
fi

echo "[2/2] 启动训练：$N 条 × $EP 轮，每轮评估 $EVN 条，输出 $OUT"
echo "      自动关机 $SHUT_MSG"
echo "      日志 $LOG"
echo ""

cd /root/dmmt || exit 1
export TRAIN_JSON="$SUB" NUM_EPOCHS="$EP" OUT_NAME="$OUT" EVAL_N="$EVN"

# setsid 让进程脱离终端会话，ssh 断开也照跑
if [ "${AUTO_SHUTDOWN:-0}" = "1" ]; then
  if command -v setsid > /dev/null 2>&1; then
    setsid bash /root/dmmt/run_auto.sh "$LOG" < /dev/null > /dev/null 2>&1 &
  else
    nohup bash /root/dmmt/run_auto.sh "$LOG" > /dev/null 2>&1 &
  fi
else
  if command -v setsid > /dev/null 2>&1; then
    setsid bash /root/dmmt/run_full3.sh > "$LOG" 2>&1 < /dev/null &
  else
    nohup bash /root/dmmt/run_full3.sh > "$LOG" 2>&1 &
  fi
fi

sleep 5
echo "已启动（PID $!）。前 30 秒输出："
echo "--------------------------------------------------------------"
tail -n 25 "$LOG" 2>/dev/null
echo "--------------------------------------------------------------"
echo "接下来："
echo "  跟进度   tail -f $LOG"
echo "  或双击   watch.bat（输端口即可）"
