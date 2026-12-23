#!/bin/bash
# ============================================================================
# DialogueMMT 开卡后的一键执行脚本
#   bash run_gpu_stage.sh flash   # 编译安装 flash-attn
#   bash run_gpu_stage.sh smoke   # 跑冒烟训练（60 条 x 10 epoch）
#   bash run_gpu_stage.sh check   # 只检查环境
# ============================================================================
set -u

CONDA_PY=/root/autodl-tmp/dmmt/conda/dmmt/bin/python
PIP=/root/autodl-tmp/dmmt/conda/dmmt/bin/pip
ROOT=/root/autodl-tmp/dmmt
FA_SRC=/root/dmmt/fa_src/flash_attn-2.5.9.post1
CUDA_HOME=/usr/local/cuda-11.8
export CUDA_HOME
export PATH=$CUDA_HOME/bin:$PATH

STAGE=${1:-check}

check_env() {
  echo "=== GPU ==="
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -3
  echo "=== 内存限额 ==="
  cat /sys/fs/cgroup/memory.max 2>/dev/null
  echo "=== 内存可用 ==="
  free -g | head -2
  echo "=== 核心库 ==="
  $CONDA_PY -c "import torch,transformers,peft,deepspeed,decord,cv2;print('core ok | torch',torch.__version__,'| cuda',torch.cuda.is_available())" 2>&1 | tail -2
  $CONDA_PY -c "import flash_attn;print('flash-attn',flash_attn.__version__)" 2>&1 | tail -1
  echo "=== 数据 ==="
  ls -1 $ROOT/data/dialoguemmt/*.json | wc -l
  for d in videos_train videos_dev videos_test; do printf "%s %s\n" "$d" "$(ls $ROOT/data/dialoguemmt/$d 2>/dev/null | wc -l)"; done
}

stage_flash() {
  echo "########## 1. 编译 flash-attn ##########"
  $CONDA_PY -c "import flash_attn" 2>/dev/null && { echo "flash-attn 已安装，跳过"; return 0; }
  $PIP install ninja --progress-bar off -q -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn 2>&1 | tail -2
  cd $FA_SRC || exit 1
  rm -rf build dist
  echo "开始编译 $(date +%H:%M:%S)"
  MAX_JOBS=16 \
  TORCH_CUDA_ARCH_LIST=8.0 \
  FLASH_ATTENTION_FORCE_BUILD=TRUE \
  $CONDA_PY setup.py bdist_wheel 2>&1 | tail -30
  echo "编译结束 $(date +%H:%M:%S)"
  ls -l dist/*.whl 2>/dev/null || { echo "!! 没有产出 whl"; return 1; }
  $PIP install --no-deps --force-reinstall dist/*.whl 2>&1 | tail -3
  $CONDA_PY -c "import flash_attn;print('flash-attn OK',flash_attn.__version__)"
}

stage_smoke() {
  echo "########## 2. 冒烟训练 ##########"
  export MODEL_PATH=$ROOT/ckpt/mistral
  export VISION_TOWER=$ROOT/ckpt/clip
  export MM_ADAPTER=$ROOT/ckpt/vllama2_7b_base
  export DATA_DIR=$ROOT/data/dialoguemmt
  export TRAIN_JSON=$DATA_DIR/dialoguemmt_smoke.json
  export VIDEO_DIR=$DATA_DIR/videos_train
  export OUTP_DIR=$ROOT/work_dirs
  export OUT_NAME=smoke_lora
  export LOGGING_DIR=/root/tf-logs/dmmt
  export NUM_EPOCHS=10
  export RUN_NAME=smoke_lora
  export TRANSFORMERS_OFFLINE=1
  export CUDA_VISIBLE_DEVICES=0
  export TOKENIZERS_PARALLELISM=false
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

  mkdir -p $LOGGING_DIR $OUTP_DIR
  cd $ROOT/VideoLLaMA2 || exit 1
  echo "启动时间 $(date +%H:%M:%S)"
  bash scripts/custom/finetune_dialoguemmt.sh 1 1 0 2>&1 | tee /root/dmmt/smoke_run.log
  echo "结束时间 $(date +%H:%M:%S)"
}

case "$STAGE" in
  flash) stage_flash ;;
  smoke) stage_smoke ;;
  check) check_env ;;
  *) echo "用法: bash run_gpu_stage.sh [flash|smoke|check]" ;;
esac
