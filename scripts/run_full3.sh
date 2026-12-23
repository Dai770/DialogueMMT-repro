#!/bin/bash
# ===========================================================================
# DialogueMMT 全量 ERC 训练：17,540 条 × 3 epoch，每轮在 dev 300 条上评估
#
#   启动：
#     cd /root/dmmt && nohup bash run_full3.sh > full3_run.log 2>&1 &
#
#   看进度：
#     双击 watch.bat（新版会自动跟最新日志，不用改路径）
#
#   断线续跑（比如跑到第 2 轮被中断）：
#     RESUME=/root/autodl-tmp/dmmt/work_dirs/full3_lora/checkpoint-1096 \
#       nohup bash run_full3.sh > full3_resume.log 2>&1 &
#
# 为什么是 3 轮：论文没写 epoch 数，1 轮多半欠拟合，5 轮成本翻倍。
# 先跑 3 轮、每轮存一个 checkpoint，看 dev 曲线在哪一轮最好，
# 再决定要不要加轮次。这样比一次押 5 轮更省。
# ===========================================================================
set -u

ROOT=/root/autodl-tmp/dmmt
CKPT=$ROOT/ckpt
DATA=$ROOT/data/dialoguemmt

export CUDA_HOME=/usr/local/cuda-11.8
export PATH=$ROOT/conda/dmmt/bin:$CUDA_HOME/bin:$PATH

# ---- 模型三件套 ----
export MODEL_PATH=$CKPT/mistral
export VISION_TOWER=$CKPT/clip
export MM_ADAPTER=$CKPT/vllama2_7b_base

# ---- 数据 ----
# 这三个可以用环境变量覆盖，用来跑子集基线而不动全量脚本：
#   TRAIN_JSON=.../xxx_sub3000.json NUM_EPOCHS=3 OUT_NAME=sub3k_lora bash run_full3.sh
export DATA_DIR=$DATA
export TRAIN_JSON=${TRAIN_JSON:-$DATA/dialoguemmt_train.json}
export VIDEO_DIR=$DATA/videos_train

# ---- 训练规模 ----
export NUM_EPOCHS=${NUM_EPOCHS:-3}
# 每轮末存一个 checkpoint，这样曲线出来能挑最好那轮直接拿去评测
export SAVE_STRATEGY=epoch
export SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-3}
export OUTP_DIR=$ROOT/work_dirs
export OUT_NAME=${OUT_NAME:-full3_lora}
export LOGGING_DIR=/root/tf-logs/dmmt

# ---- 单卡不用 ZeRO-3 ----
export DS_CONFIG=

# ---- 每轮评估 ----
export EVAL_JSON=${EVAL_JSON:-$DATA/dialoguemmt_dev300.json}
# 评估是成本大头：300 条 × 3 轮 ≈ 1.2 小时。余额紧张时降到 150 条，省一半。
export EVAL_N=${EVAL_N:-300}
export EVAL_EVERY_EPOCH=1
export EVAL_MAX_NEW_TOKENS=48
export EVAL_DUMP=$OUTP_DIR/${OUT_NAME}_eval.jsonl

# ---- 环境杂项 ----
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export NCCL_IB_DISABLE=1

echo "=============================================================="
echo " 全量 ERC 训练   $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================================="

# ---- 预检：宁可现在报错，也别跑十小时才发现缺文件 ----
for f in "$MODEL_PATH/config.json" "$VISION_TOWER" "$TRAIN_JSON"; do
  [ -e "$f" ] || { echo "[错误] 缺少 $f"; exit 1; }
done
[ -d "$VIDEO_DIR" ] || { echo "[错误] 视频目录不存在：$VIDEO_DIR"; exit 1; }

N_TRAIN=$(python -c "import json;print(len(json.load(open('$TRAIN_JSON'))))" 2>/dev/null || echo 0)
[ "$N_TRAIN" -gt 0 ] 2>/dev/null || { echo "[错误] 读不出训练集条数：$TRAIN_JSON"; exit 1; }

if [ ! -f "$EVAL_JSON" ]; then
  echo "[预检] dev300 不存在，正在从 dev 分层抽样..."
  python /root/dmmt/make_dev300.py \
      --dev "$DATA/dialoguemmt_dev.json" --out "$EVAL_JSON" --n 300 || exit 1
fi
N_EVAL=$(python -c "import json;print(len(json.load(open('$EVAL_JSON'))))" 2>/dev/null || echo 0)

# 旧的评估明细清掉，避免重跑时在同一个月 jsonl 里追加重复记录
rm -f "$EVAL_DUMP"

# 按冒烟训练的实测速度（11.7 秒/步）估个时间，让等着的人心里有数
STEPS=$(( N_TRAIN * NUM_EPOCHS / 16 ))
EST=$(python -c "print(round($STEPS * 11.7 / 3600, 1))" 2>/dev/null || echo "?")

echo ""
echo "  训练集   $(basename "$TRAIN_JSON")    $N_TRAIN 条"
echo "  评估集   $(basename "$EVAL_JSON")    $N_EVAL 条"
echo "  epoch    $NUM_EPOCHS"
echo "  步数     约 $STEPS 步（batch 16）"
echo "  预计     训练约 $EST 小时，评估再加约 1.5 小时"
echo "  输出     $OUTP_DIR/$OUT_NAME"
echo "  存盘     每轮一个 checkpoint，最多留 $SAVE_TOTAL_LIMIT 个"
echo "=============================================================="
echo ""

if [ -n "${RESUME:-}" ]; then
  echo "[续跑] 从 ${RESUME} 恢复"
elif [ -d "$OUTP_DIR/$OUT_NAME" ]; then
  echo "[注意] 输出目录已存在，本轮会覆盖其中的权重：$OUTP_DIR/$OUT_NAME"
fi

cd "$ROOT/VideoLLaMA2" || exit 1
bash scripts/custom/finetune_dialoguemmt.sh 1 1 0
