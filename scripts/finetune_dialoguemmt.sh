#!/bin/bash
# ============================================================================
# DialogueMMT 复现用 LoRA 微调脚本
# 基于 VideoLLaMA2 的 scripts/custom/finetune_lora.sh 改造
#
# 依据：
#   He et al., COLING 2025, 4.4 Implementation Details (印刷页 2503)
#   VideoLLaMA2 README "Model Zoo" / "Data Format" 两节
#
# 放到 VideoLLaMA2 根目录的 scripts/custom/ 下，在 Linux 服务器运行：
#   bash scripts/custom/finetune_dialoguemmt.sh 1 2 0
#   三个参数依次为 WORLD_SIZE / NPROC_PER_NODE / RANK
#
# 注意：torchrun + deepspeed 在 Windows 上基本跑不通，本机只适合读代码、
#       写数据处理脚本；训练需要 Linux + 多卡（论文用 2 x 48G A40）。
#
# 相对上游脚本改动一览（README 只让改 5 个，实际至少要改这些）：
#   model_type            qwen2 -> mistral      README 未提，不改会架构/权重不匹配
#   model_path            Qwen2 -> Mistral-7B-Instruct-v0.2
#   vision_tower          SigLIP -> CLIP ViT-L/14-336
#   mm_projector_type     stc_connector_v35 -> stc_connector   README 未提
#   pretrain_mm_mlp_adapter  2.1 -> 2.0 的 8F Base
#   num_frames            16 -> 8
#   data_folder           必须一起改，否则视频/图片路径拼错  README 未提
#   GLOBAL_BATCH_SIZE     128 -> 16
# 其余（lora_r=128, lora_alpha=256, lr=2e-5, bf16, max_len=2048）论文与
# 上游默认值完全一致，不用动。
#
# 论文没有给出的量：num_train_epochs、各任务数据配比/采样权重、
# warmup 之外的 schedule 细节、LoRA dropout。这里沿用上游默认，需自己调。
# ============================================================================

ARG_WORLD_SIZE=${1:-1}
ARG_NPROC_PER_NODE=${2:-2}
ARG_MASTER_ADDR="127.0.0.1"
ARG_MASTER_PORT=16666
ARG_RANK=${3:-0}

if [ ! -n "$WORLD_SIZE" ] || [ ! -n "$NPROC_PER_NODE" ]; then
    WORLD_SIZE=$ARG_WORLD_SIZE
    NPROC_PER_NODE=$ARG_NPROC_PER_NODE
fi
if [ ! -n "$MASTER_ADDR" ] || [ ! -n "$MASTER_PORT" ] || [ ! -n "$RANK" ]; then
    MASTER_ADDR=$ARG_MASTER_ADDR
    MASTER_PORT=$ARG_MASTER_PORT
    RANK=$ARG_RANK
fi

echo "WORLD_SIZE: $WORLD_SIZE / NPROC_PER_NODE: $NPROC_PER_NODE"

# 论文：global batch size = 16。2 卡 x per_device 2 x grad_accum 4 = 16
GLOBAL_BATCH_SIZE=16
LOCAL_BATCH_SIZE=${LOCAL_BATCH_SIZE:-2}
GRADIENT_ACCUMULATION_STEPS=$[$GLOBAL_BATCH_SIZE/($WORLD_SIZE*$NPROC_PER_NODE*$LOCAL_BATCH_SIZE)]

# 路径用环境变量覆盖，默认值保留上游的 HF repo id 写法。
# 首次搭环境务必 export TRANSFORMERS_OFFLINE=0，否则权重没下全会直接崩。
MODEL_PATH=${MODEL_PATH:-mistralai/Mistral-7B-Instruct-v0.2}
VISION_TOWER=${VISION_TOWER:-openai/clip-vit-large-patch14-336}
MM_ADAPTER=${MM_ADAPTER:-./checkpoints/videollama2_7b_base}

export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export WANDB_PROJECT=dialoguemmt_erc
RUN_NAME=${RUN_NAME:-mistral7b_clip336_8f_lora}
# 数据目录约定（与本仓库 build_erc_data.py 的输出对齐）：
#   $DATA_DIR/dialoguemmt_train.json     <- build_erc_data.py 生成
#   $DATA_DIR/videos_train/dia0_utt0.mp4 ...  <- MELD 训练集视频，扁平放在这一个目录里
# 注意 data_folder 必须是「放视频的目录」，因为 train.py 用
# os.path.join(data_folder, sample['video']) 拼路径。
# 为什么不是 videos/：MELD 每个 split 的视频编号都从 dia0 重新开始，
# train 和 test 都有 dia0_utt0.mp4 但内容不同，混在一起会串数据。
DATA_DIR=${DATA_DIR:-datasets/dialoguemmt}
TRAIN_JSON=${TRAIN_JSON:-$DATA_DIR/dialoguemmt_train.json}
VIDEO_DIR=${VIDEO_DIR:-$DATA_DIR/videos_train}
OUTP_DIR=${OUTP_DIR:-work_dirs}
OUT_NAME=${OUT_NAME:-finetune_$RUN_NAME}

# 单卡可把 DS_CONFIG 置空，直接走原生 DDP，避免 ZeRO-3 在生成式评估时
# 需要 gather 分片参数（单卡 80G 显存足够，ZeRO-3 没有收益）。
DS_CONFIG=${DS_CONFIG-scripts/zero3.json}
DS_ARG=""
if [ -n "$DS_CONFIG" ]; then DS_ARG="--deepspeed $DS_CONFIG"; fi
echo "deepspeed config: ${DS_CONFIG:-<不使用>}"

# 断线续跑：export RESUME=<某个 checkpoint 目录> 就能接着训练，
# 不然跑十小时断一次电就全白费。
RESUME_ARG=""
if [ -n "${RESUME:-}" ]; then
  RESUME_ARG="--resume_from_checkpoint ${RESUME}"
  echo "resume from: ${RESUME}"
fi

torchrun --nnodes $WORLD_SIZE \
    --nproc_per_node $NPROC_PER_NODE \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    --node_rank $RANK \
    videollama2/train.py \
    --lora_enable True --lora_r 128 --lora_alpha 256 --mm_projector_lr 2e-5 \
    ${DS_ARG} \
    ${RESUME_ARG} \
    --model_type videollama2_mistral \
    --model_path ${MODEL_PATH} \
    --vision_tower ${VISION_TOWER} \
    --mm_projector_type stc_connector \
    --pretrain_mm_mlp_adapter ${MM_ADAPTER} \
    --data_path   ${TRAIN_JSON} \
    --data_folder ${VIDEO_DIR} \
    --mm_vision_select_layer -2 \
    --image_aspect_ratio pad \
    --num_frames 8 \
    --bf16 True \
    --tf32 True \
    --fp16 False \
    --output_dir ${OUTP_DIR}/${OUT_NAME} \
    --num_train_epochs ${NUM_EPOCHS:-1} \
    --per_device_train_batch_size $LOCAL_BATCH_SIZE \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps $GRADIENT_ACCUMULATION_STEPS \
    --save_strategy "${SAVE_STRATEGY:-steps}" \
    --save_steps 500 \
    --save_total_limit ${SAVE_TOTAL_LIMIT:-3} \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --model_max_length 2048 \
    --gradient_checkpointing False \
    --dataloader_num_workers 4 \
    --report_to tensorboard \
    --logging_dir ${LOGGING_DIR:-$OUTP_DIR/runs} \
    --run_name $RUN_NAME

# ---------------------------------------------------------------------------
# 为什么 --gradient_checkpointing 必须是 False（2026-12-06 踩过的坑）
#
#   现象：第一步 backward 就崩
#     RuntimeError: Expected to mark a variable ready only once.
#     Parameter ... layers.31.mlp.down_proj.lora_B.default.weight
#     has been marked as ready twice.
#   堆栈经过 torch/utils/checkpoint.py -> 说明走的是 reentrant 检查点。
#
#   原因：reentrant checkpointing 会重算一次前向，同一个 LoRA 参数在一次
#   backward 里被两段重计算各标一次 ready；DDP 的 reducer 不允许重复标记。
#   torchrun 即使只起 1 个进程，train.py 仍会包一层 DDP（local_rank=0），
#   所以单卡也躲不开。
#
#   冒烟训练那次日志里 use_reentrant 警告出现 0 次 —— 说明它根本没开检查点，
#   64.9GB 的显存峰值就是不开检查点测出来的，80G 卡装得下。所以这里关掉，
#   回到已验证能跑的配置。
#
#   万一以后换小卡真的 OOM，正确开法是 use_reentrant=False，即：
#     --gradient_checkpointing True \
#     --gradient_checkpointing_kwargs '{"use_reentrant": false}'
#   （HfArgumentParser 会对 dict 字段做 json.loads，注意整段要用单引号包住）
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 关于 --pretrain_mm_mlp_adapter：
# 代码 videollama2/model/projector.py:load_mm_projector 接受「本地目录」或
# HuggingFace repo id，会自动找目录下的 mm_projector.bin。建议先手动下载
# DAMO-NLP-SG/VideoLLaMA2-7B-Base 里的 mm_projector.bin 到
# ./checkpoints/videollama2_7b_base/，再填这个目录路径，最不容易出错。
# 上游脚本写成 "repo_id/mm_projector.bin" 的形式，在部分环境下会被当成
# 非法 repo id，不要照抄。
# 若拿不到 8F 版，可退而用 VideoLLaMA2-7B-16F-Base 的 connector，
# 但与论文的 8 帧设定不完全一致，属于近似复现。
# ---------------------------------------------------------------------------
