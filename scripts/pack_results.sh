#!/bin/bash
# ===========================================================================
# 训练结束打包产物，供本机 scp 拉走（避免"关机 / 释放实例后权重丢失"）
#
#   由 run_auto.sh 自动调用；也可手动：
#     OUT_NAME=sub2000_lora bash /root/dmmt/pack_results.sh
#
# 产物：/root/autodl-tmp/dmmt/upload/<OUT_NAME>_results_<时间>.tar
#   含 work_dirs/<OUT_NAME>/            LoRA adapter + non_lora_trainables
#      work_dirs/<OUT_NAME>_eval.jsonl   逐条评估记录（gold / gen / parsed）
#      训练子集 json、评估集 json、训练日志
#   另写 .sha256 和 READY 标记（run_auto.sh 靠它进入"等待拉取"状态）
#
# 用不压缩的 tar：adapter 是 bf16 随机权重，gzip 压不动，省 CPU 时间。
# ===========================================================================
set -u

ROOT=${ROOT:-/root/autodl-tmp/dmmt}
OUT_NAME=${OUT_NAME:-sub2000_lora}
UPLOAD=${UPLOAD:-$ROOT/upload}
LOG=${LOG:-}
mkdir -p "$UPLOAD"

WORK="$ROOT/work_dirs/$OUT_NAME"
if [ ! -d "$WORK" ]; then
  echo "[pack] 找不到输出目录：$WORK"
  exit 1
fi

STAMP=$(date +%m%d_%H%M)
TAR="$UPLOAD/${OUT_NAME}_results_${STAMP}.tar"

ARGS=(-C "$ROOT/work_dirs" "$OUT_NAME")
[ -f "$ROOT/work_dirs/${OUT_NAME}_eval.jsonl" ] && ARGS+=(-C "$ROOT/work_dirs" "${OUT_NAME}_eval.jsonl")

SUB="$ROOT/data/dialoguemmt/dialoguemmt_train_sub2000.json"
[ -f "$SUB" ] && ARGS+=(-C "$(dirname "$SUB")" "$(basename "$SUB")")

DEV="$ROOT/data/dialoguemmt/dialoguemmt_dev300.json"
[ -f "$DEV" ] && ARGS+=(-C "$(dirname "$DEV")" "$(basename "$DEV")")

if [ -n "$LOG" ] && [ -f "$LOG" ]; then
  ARGS+=(-C "$(dirname "$LOG")" "$(basename "$LOG")")
fi

tar -cf "$TAR" "${ARGS[@]}" || { echo "[pack] tar 失败"; exit 1; }
sha256sum "$TAR" > "$TAR.sha256"
date +%F_%T > "$UPLOAD/READY"

echo "[pack] 已打包：$TAR"
ls -lh "$TAR" | awk '{print "[pack]   大小 " $5}'
tar -tf "$TAR" | head -20
echo "[pack] 拉取后执行： touch $UPLOAD/ALLOW_SHUTDOWN  可立即关机"
echo "$TAR"
