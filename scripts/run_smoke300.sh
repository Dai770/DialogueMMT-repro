#!/bin/bash
# ---------------------------------------------------------------------------
# DialogueMMT 冒烟训练（300 条 x 5 epoch，每轮评估 60 条）
# 单卡 A800-80G：不用 ZeRO-3，走原生单卡训练
# ---------------------------------------------------------------------------
set -u

ROOT=/root/autodl-tmp/dmmt
CKPT=$ROOT/ckpt
DATA=$ROOT/data/dialoguemmt

export CUDA_HOME=/usr/local/cuda-11.8
export PATH=/root/autodl-tmp/dmmt/conda/dmmt/bin:$CUDA_HOME/bin:$PATH

# ---- 模型三件套 ----
export MODEL_PATH=$CKPT/mistral
export VISION_TOWER=$CKPT/clip
export MM_ADAPTER=$CKPT/vllama2_7b_base

# ---- 数据 ----
export DATA_DIR=$DATA
export TRAIN_JSON=${TRAIN_JSON:-$DATA/dialoguemmt_smoke300.json}
export VIDEO_DIR=$DATA/videos_train

# ---- 训练规模 ----
export NUM_EPOCHS=${NUM_EPOCHS:-5}
export OUTP_DIR=$ROOT/work_dirs
export OUT_NAME=${OUT_NAME:-smoke300_lora}
export LOGGING_DIR=/root/tf-logs/dmmt

# ---- 单卡不用 ZeRO-3（置空即可，脚本用 ${DS_CONFIG-默认} 语义）----
export DS_CONFIG=

# ---- 每轮评估 ----
export EVAL_JSON=${EVAL_JSON:-$DATA/dialoguemmt_eval60.json}
export EVAL_N=${EVAL_N:-60}
export EVAL_EVERY_EPOCH=1
export EVAL_MAX_NEW_TOKENS=48
# 每轮把模型的原话追加到 JSONL，用来核查「它到底说了什么」
export EVAL_DUMP=${EVAL_DUMP:-$OUTP_DIR/${OUT_NAME}_eval.jsonl}

# ---- 环境杂项 ----
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export NCCL_IB_DISABLE=1

echo "=============================================="
echo " 冒烟配置"
echo "  训练集 : $(basename $TRAIN_JSON)  ($(python -c "import json;print(len(json.load(open('$TRAIN_JSON'))))" 2>/dev/null) 条)"
echo "  评估集 : $(basename $EVAL_JSON)  (每轮 ${EVAL_N} 条)"
echo "  生成明细: $EVAL_DUMP"
echo "  epoch  : $NUM_EPOCHS"
echo "  输出   : $OUTP_DIR/$OUT_NAME"
echo "  deepspeed: ${DS_CONFIG:-<不使用，单卡原生>}"
echo "=============================================="

cd $ROOT/VideoLLaMA2 || exit 1

bash scripts/custom/finetune_dialoguemmt.sh 1 1 0
