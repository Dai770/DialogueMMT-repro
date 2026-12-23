#!/bin/bash
# ============================================================================
# AutoDL 专用启动器
#
# AutoDL 的坑：系统盘只有 30G（/root），数据盘才大（/root/autodl-tmp）。
# 本脚本把「工作目录 + conda 环境 + pip 临时目录 + 权重 + 视频 + 输出」全部
# 指到数据盘，避免下到一半把系统盘写满。
#
# 用法（在 /root/dmmt 下）：
#   bash autodl.sh setup          # 一键部署（环境 + 权重 + 数据 + 视频 + 验收）
#   bash autodl.sh check          # 只验收
#   bash autodl.sh env            # 只建环境（clone 失败时先 source /etc/network_turbo）
#   bash autodl.sh meld 1         # 只训 MELD 多模态子集（9,989 条，全带视频）
#   bash autodl.sh train 1        # 全量训练（ERC 17,540 + DDP 9,829）
# ============================================================================
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

export WORKDIR=${WORKDIR:-/root/autodl-tmp/dmmt}
export VLLAMA_DIR=$WORKDIR/VideoLLaMA2
export CKPT_DIR=$WORKDIR/ckpt
export DATA_ROOT=$WORKDIR/data
export ENV_PREFIX=$WORKDIR/conda/dmmt
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
mkdir -p "$WORKDIR"

# 非交互 SSH 下 conda 不在 PATH，自动探测（AutoDL 镜像在 /root/miniconda3）
if ! command -v conda >/dev/null; then
    for c in "$HOME/miniconda3" /root/miniconda3 /opt/conda; do
        if [ -x "$c/bin/conda" ]; then export PATH="$c/bin:$PATH"; break; fi
    done
fi

log() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok()  { printf '\033[1;32m  ✓ %s\033[0m\n' "$*"; }
die() { printf '\033[1;31m  ✗ %s\033[0m\n' "$*"; exit 1; }

activate_env() {
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda 初始化失败"
    conda activate "$ENV_PREFIX" || die "激活 $ENV_PREFIX 失败（先跑 bash autodl.sh env）"
}

# 公共准备：环境、训练脚本、各类路径
prepare() {
    activate_env
    [ -f "$VLLAMA_DIR/videollama2/train.py" ] || die "代码库不存在，先跑 bash autodl.sh setup"

    # 训练脚本要放在 VideoLLaMA2/scripts/custom/ 下（torchrun 用相对路径）
    mkdir -p "$VLLAMA_DIR/scripts/custom"
    cp -f "$HERE/finetune_dialoguemmt.sh" "$VLLAMA_DIR/scripts/custom/"

    export MODEL_PATH=$CKPT_DIR/mistral
    export VISION_TOWER=$CKPT_DIR/clip
    export MM_ADAPTER=$CKPT_DIR/vllama2_7b_base
    export DATA_DIR=$DATA_ROOT/dialoguemmt          # 内含 videos_train/ videos_dev/ videos_test/
    export VIDEO_DIR=$DATA_DIR/videos_train         # MELD 三个 split 视频同名不同内容，必须分开
    export OUTP_DIR=$WORKDIR/work_dirs
    # AutoDL 自带 TensorBoard 服务（实例页 → 自定义服务），默认读 /root/tf-logs
    export LOGGING_DIR=${LOGGING_DIR:-$HOME/tf-logs/dmmt}
    mkdir -p "$LOGGING_DIR"
    export TRANSFORMERS_OFFLINE=1
}

# launch_train <卡数> <训练json> <输出目录名>
launch_train() {
    local ngpu=$1 njson=$2 oname=${3:-}
    export TRAIN_JSON=$njson
    [ -f "$TRAIN_JSON" ] || die "训练数据不存在：$TRAIN_JSON"
    # 单卡 80G：per_device 4 x 累积 4 = 16；双卡：per_device 2 x 累积 4
    export LOCAL_BATCH_SIZE=$([ "$ngpu" -ge 2 ] && echo 2 || echo 4)
    [ -n "$oname" ] && export OUT_NAME=$oname

    log "启动训练：${ngpu} 卡，per_device=${LOCAL_BATCH_SIZE}，epoch=${NUM_EPOCHS:-1}"
    log "数据 $TRAIN_JSON"
    log "视频 $VIDEO_DIR"
    cd "$VLLAMA_DIR" || die "进入代码库失败"
    bash scripts/custom/finetune_dialoguemmt.sh 1 "$ngpu" 0
}

what=${1:-setup}

case "$what" in
    setup)
        exec bash "$HERE/setup_server.sh" all
        ;;
    env|ckpt|data|video|disk|check)
        exec bash "$HERE/setup_server.sh" "$what"
        ;;
    meld)
        # 只训 MELD：9,989 条，每条都带视频，是五个数据集里唯一的多模态子集
        prepare
        SUB=$DATA_ROOT/processed/dialoguemmt_meld_train.json
        python - "$DATA_ROOT/processed/dialoguemmt_train.json" "$SUB" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
d = [x for x in json.load(open(src, encoding="utf-8")) if x.get("source") == "meld"]
json.dump(d, open(dst, "w", encoding="utf-8"), ensure_ascii=False)
nvid = sum(1 for x in d if "video" in x)
print(f"  MELD 子集 {len(d):,} 条（带视频 {nvid:,} 条）-> {dst}")
PY
        launch_train "${2:-1}" "$SUB" meld_8f_lora
        ;;
    train)
        prepare
        launch_train "${2:-1}" "$DATA_ROOT/processed/dialoguemmt_train.json" ""
        ;;
    *)
        die "未知参数：$what（setup|env|ckpt|data|video|disk|check|meld|train）"
        ;;
esac
