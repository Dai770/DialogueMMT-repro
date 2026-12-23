#!/bin/bash
# ============================================================================
# DialogueMMT 服务器一键部署
#
# 用法（在服务器上，任意目录）：
#   bash setup_server.sh                     # 全流程
#   bash setup_server.sh env                 # 只建环境
#   bash setup_server.sh ckpt                # 只下权重
#   bash setup_server.sh data                # 只放数据
#   bash setup_server.sh video               # 只下 MELD 视频
#   bash setup_server.sh check               # 只做验收
#
# 前提：本脚本和 dialogue...zip / finetune_dialoguemmt.sh 放在同一目录。
# 设计为幂等：任意一步失败，修好后重跑该步即可，不会重复下载。
# ============================================================================
set -uo pipefail

WORKDIR=${WORKDIR:-$HOME/dmmt}
VLLAMA_DIR=${VLLAMA_DIR:-$WORKDIR/VideoLLaMA2}
CKPT_DIR=${CKPT_DIR:-$WORKDIR/ckpt}
DATA_ROOT=${DATA_ROOT:-$WORKDIR/data}
# AutoDL 等平台系统盘只有 30G，conda 环境必须建到数据盘：
#   export ENV_PREFIX=$WORKDIR/conda/dmmt
# 不设则用常见的 -n dmmt（装在系统盘）
ENV_PREFIX=${ENV_PREFIX:-}
# 国内服务器默认走镜像，海外机注释掉这行
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

log()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok()   { printf '\033[1;32m  ✓ %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m  ! %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31m  ✗ %s\033[0m\n' "$*"; exit 1; }

# 激活 dmmt 环境：ENV_PREFIX 有值时用绝对路径环境，否则用 -n dmmt
activate_env() {
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda 初始化失败"
    if [ -n "$ENV_PREFIX" ]; then
        conda activate "$ENV_PREFIX" || die "激活 $ENV_PREFIX 失败"
    else
        conda activate dmmt || die "激活 dmmt 失败"
    fi
}

# ---------------------------------------------------------------------------
step_disk() {
    log "磁盘空间检查"
    local need=${1:-50}
    local avail; avail=$(df -Pk "$WORKDIR" 2>/dev/null | awk 'NR==2{print int($4/1048576)}')
    [ -n "${avail:-}" ] || { warn "无法读取 $WORKDIR 所在分区"; return 0; }
    ok "$WORKDIR 所在分区可用 ${avail} GB"
    if [ "$avail" -lt "$need" ]; then
        warn "可用空间 < ${need}GB。运行期需要约 45GB（权重 30G + 视频 10G + 环境 10G）"
        warn "AutoDL：把 WORKDIR 指到数据盘，例如 WORKDIR=/root/autodl-tmp/dmmt"
        warn "并 export ENV_PREFIX=\$WORKDIR/conda/dmmt，否则 30G 系统盘一定会满"
    fi
}

# ---------------------------------------------------------------------------
step_gpu() {
    log "显卡检查"
    if ! command -v nvidia-smi >/dev/null; then
        warn "找不到 nvidia-smi，按无卡模式处理：只准备环境与数据"
        return 0
    fi
    if ! nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
        warn "读不到 GPU（无卡模式？）。环境、权重、数据、视频都可以照常准备，"
        warn "训练要等开卡后再跑。"
        return 0
    fi
    local n; n=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    local minmem; minmem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1)
    ok "检测到 ${n} 张卡，最小显存 ${minmem} MiB"
    if [ "$minmem" -lt 40000 ]; then
        warn "显存 < 40G。裸跑 8 帧会 OOM，需要先改 num_frames=4 且 model_max_length=1024"
        warn "（那就不是原设定复现了，建议换 48G 及以上的卡）"
    fi
}

# ---------------------------------------------------------------------------
step_env() {
    log "Python 环境"
    cd "$WORKDIR" || die "无法进入 $WORKDIR"
    # flash-attn 编译与 pip 解包会往 /tmp 写好几 GB，系统盘小的机器必须改到大盘
    export TMPDIR="$WORKDIR/.tmp"
    mkdir -p "$TMPDIR"

    # 非交互式 SSH（如脚本、CI）下 conda 往往不在 PATH，先自己找一遍
    if ! command -v conda >/dev/null; then
        for c in "$HOME/miniconda3" /root/miniconda3 /opt/conda /usr/local/miniconda3; do
            if [ -x "$c/bin/conda" ]; then export PATH="$c/bin:$PATH"; break; fi
        done
    fi
    if ! command -v conda >/dev/null; then
        die "没装 conda。先装 Miniconda：https://docs.conda.io/en/latest/miniconda.html"
    fi
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"

    if [ -n "$ENV_PREFIX" ]; then
        if [ ! -d "$ENV_PREFIX" ]; then
            mkdir -p "$(dirname "$ENV_PREFIX")"
            conda create -p "$ENV_PREFIX" python=3.10 -y || die "建环境失败"
        fi
    elif ! conda env list | grep -qE '^dmmt\s'; then
        conda create -n dmmt python=3.10 -y || die "建环境失败"
    fi
    activate_env
    ok "python $(python -V 2>&1)  (环境：${ENV_PREFIX:-dmmt})"

    # 代码库
    if [ ! -f "$VLLAMA_DIR/videollama2/train.py" ]; then
        warn "没找到 $VLLAMA_DIR，尝试克隆"
        git clone https://github.com/DAMO-NLP-SG/VideoLLaMA2.git "$VLLAMA_DIR" \
            || die "克隆失败，手动上传代码库到 $VLLAMA_DIR"
    fi
    ok "代码库就位：$VLLAMA_DIR"

    cd "$VLLAMA_DIR" || die "进入代码库失败"

    # ------------------------------------------------------------------
    # 网络这一段是整套部署里最费时间的，实测数据（AutoDL 北京 B 区）：
    #   download.pytorch.org 直连      25-60 KB/s   一个 cudnn 700MB 要 5 小时
    #   download.pytorch.org 走学术加速 4.2 MB/s    但 pip 自己只跑 25 KB/s
    #   阿里云 pytorch-wheels + curl    2.9 MB/s    稳定
    #   清华 PyPI 镜像                  快，小包秒下
    # 结论：大轮子用 curl 拉，pip 只负责离线安装 + 装小包。
    # ------------------------------------------------------------------
    PYPI_MIRROR=${PYPI_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}
    export PIP_INDEX_URL=$PYPI_MIRROR
    export PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST:-pypi.tuna.tsinghua.edu.cn}
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

    WHEEL_DIR=${WHEEL_DIR:-$WORKDIR/wheels}
    PT_WHEELS=${PT_WHEELS:-https://mirrors.aliyun.com/pytorch-wheels/cu118}

    pip install -q --upgrade pip

    fetch_torch_wheels() {
        mkdir -p "$WHEEL_DIR"
        # 版本必须与 torch 2.2.0 在 METADATA 里声明的 == 完全一致，
        # 差一个补丁号 pip 就会去联网重下。
        local f
        for f in \
            torch-2.2.0%2Bcu118-cp310-cp310-linux_x86_64.whl \
            torchvision-0.17.0%2Bcu118-cp310-cp310-linux_x86_64.whl \
            torchaudio-2.2.0%2Bcu118-cp310-cp310-linux_x86_64.whl \
            nvidia_cublas_cu11-11.11.3.6-py3-none-manylinux1_x86_64.whl \
            nvidia_cudnn_cu11-8.7.0.84-py3-none-manylinux1_x86_64.whl \
            nvidia_cusparse_cu11-11.7.5.86-py3-none-manylinux1_x86_64.whl \
            nvidia_cusolver_cu11-11.4.1.48-py3-none-manylinux1_x86_64.whl \
            nvidia_nccl_cu11-2.19.3-py3-none-manylinux1_x86_64.whl \
            nvidia_cufft_cu11-10.9.0.58-py3-none-manylinux1_x86_64.whl \
            nvidia_curand_cu11-10.3.0.86-py3-none-manylinux1_x86_64.whl \
            nvidia_cuda_nvrtc_cu11-11.8.89-py3-none-manylinux1_x86_64.whl \
            nvidia_cuda_runtime_cu11-11.8.89-py3-none-manylinux1_x86_64.whl \
            nvidia_cuda_cupti_cu11-11.8.87-py3-none-manylinux1_x86_64.whl \
            nvidia_nvtx_cu11-11.8.86-py3-none-manylinux1_x86_64.whl
        do
            if [ -s "$WHEEL_DIR/$f" ]; then
                continue
            fi
            curl -sL --retry 5 --retry-delay 3 -o "$WHEEL_DIR/$f" "$PT_WHEELS/$f" \
                || warn "下载失败：$f"
        done
    }

    # 顺序很关键：必须「先装 cu118 的 torch，再装 requirements」。
    # 反过来的话，requirements 里的 torch==2.2.0 会从 PyPI 拉 cu121 版，
    # 与镜像自带的 nvcc 11.8 不一致，flash-attn 编译时报
    # "The detected CUDA version (11.8) mismatches the version that was used
    #  to compile PyTorch (12.1)"。
    install_torch() {
        # 三个容易踩的点：
        # 1) torchvision 用 0.17.0 配套 torch 2.2.0，但 torchaudio 从 2.0 起
        #    改成与 torch 同号，是 2.2.0 不是 0.17.0。
        # 2) torch 2.2 起把 CUDA 运行库拆成独立包（nvidia-nccl-cu11 等），
        #    绝不能加 --no-deps，否则 import torch 就报
        #    libnccl.so.2: cannot open shared object file。
        # 3) 用 +cu118 本地版本号锁死，PyPI 上的 2.2.0 不带本地标签，不会被选中。
        fetch_torch_wheels
        pip install -q --find-links "$WHEEL_DIR" \
            "torch==2.2.0+cu118" "torchvision==0.17.0+cu118" "torchaudio==2.2.0+cu118" \
            || die "torch 安装失败（本地轮子在 $WHEEL_DIR）"
        # triton 不在 pytorch-wheels 的 cu118 目录里，只能从 PyPI 拿
        pip install -q "triton==2.2.0" || warn "triton 安装失败，训练时可能报错"
    }

    check_torch_import() {
        python -c "import torch" >/dev/null 2>&1 && return 0
        warn "torch 装上了但导入失败，缺失的共享库："
        local tlib
        tlib=$(python -c "import site,os;print(os.path.join(site.getsitepackages()[0],'torch','lib','libtorch_cuda.so'))" 2>/dev/null)
        ldd "$tlib" 2>/dev/null | grep "not found" | head -5
        die "缺 CUDA 运行库。补装：pip install nvidia-nccl-cu11==2.19.3 nvidia-cudnn-cu11==8.7.0.84 nvidia-cublas-cu11==11.11.3.6"
    }

    if ! python -c "import torch" 2>/dev/null; then
        warn "安装 torch 2.2.0 (cu118)"
        install_torch || die "torch 安装失败"
    fi
    check_torch_import
    ok "torch $(python -c 'import torch;print(torch.__version__)')"

    # 无卡模式下 torch 看不到 GPU，编译 CUDA 扩展时拿不到架构参数会直接报错。
    # A800 / A40 都是 sm_80，显式指定即可，编译不需要 GPU 在场。
    if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.0}
        warn "无 GPU，CUDA 扩展按 sm_80 (A800/A40) 编译"
    fi

    # requirements.txt 第一行是 --extra-index-url https://download.pytorch.org/whl/cu118，
    # 会让 pip 对每个包都去 pytorch.org 问一遍（国内几十 KB/s，全程卡死）。
    # 装之前把这行剔掉，其余包全部走阿里云。
    grep -v -- '--extra-index-url' requirements.txt > /tmp/req_nopt.txt
    pip install -q -r /tmp/req_nopt.txt || die "requirements 安装失败"

    # requirements 有可能把 torch 换成 PyPI 版，装完必须复核一次
    local tver
    tver=$(python -c "import torch;print(torch.__version__)" 2>/dev/null)
    case "$tver" in
        *+cu118) ok "torch ${tver}（CUDA 版本匹配）" ;;
        *)  warn "torch 被换成了 ${tver}，重装 cu118 版"
            install_torch || die "torch 重装失败"
            check_torch_import
            tver=$(python -c "import torch;print(torch.__version__)")
            ok "torch ${tver}" ;;
    esac

    pip install -q ninja packaging

    # flash-attn 要从源码编译，必须有 nvcc，且版本要与 torch 的 cu118 一致
    if [ -z "${CUDA_HOME:-}" ]; then
        for c in /usr/local/cuda-11.8 /usr/local/cuda; do
            if [ -x "$c/bin/nvcc" ]; then export CUDA_HOME=$c; break; fi
        done
    fi
    if [ -n "${CUDA_HOME:-}" ] && [ -x "$CUDA_HOME/bin/nvcc" ]; then
        local cv; cv=$("$CUDA_HOME/bin/nvcc" --version | awk -F'release ' '/release/{print $2}' | cut -d, -f1)
        ok "CUDA_HOME=$CUDA_HOME  nvcc=${cv}"
        case "$cv" in
            11.8) ;;
            *) warn "nvcc 是 ${cv}，与 torch 的 cu118 不一致，flash-attn 很可能编译失败" ;;
        esac
    else
        warn "找不到 nvcc，flash-attn 无法编译。换带 CUDA toolkit 的镜像"
    fi

    if ! python -c "import flash_attn" 2>/dev/null; then
        # 优先装预编译轮子（免编译，无卡模式下 0.5 核 / 2GB 也能过）；
        # 失败再回退源码编译。架构必须对得上：cp310 + torch2.2 + cu118 + abiFALSE。
        FA_WHL_URL=${FA_WHL_URL:-https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8+cu118torch2.2cxx11abiFALSE-cp310-cp310-linux_x86_64.whl}
        if curl -sL --connect-timeout 10 --max-time 180 -o "$WHEEL_DIR/flash_attn.whl" "$FA_WHL_URL" && \
           pip install -q "$WHEEL_DIR/flash_attn.whl" 2>/dev/null; then
            ok "flash-attn 预编译轮子安装成功"
        else
            warn "预编译轮子不可用，回退源码编译（10-30 分钟）"
            export MAX_JOBS=${MAX_JOBS:-1}   # 无卡模式内存小，限制并行编译
            pip install flash-attn==2.5.8 --no-build-isolation \
                || die "flash-attn 编译失败：确认 nvcc 与 torch 的 CUDA 版本一致，且 CUDA_HOME 已设置"
        fi
    fi
    ok "flash-attn $(python -c 'import flash_attn;print(flash_attn.__version__)')"
}

# ---------------------------------------------------------------------------
step_ckpt() {
    log "下载权重（约 16 GB）"
    mkdir -p "$CKPT_DIR"
    cd "$WORKDIR" || die "无法进入 $WORKDIR"

    command -v huggingface-cli >/dev/null || pip install -q huggingface_hub

    dl() {  # dl <repo> <target>
        if [ -d "$2" ] && [ -n "$(ls -A "$2" 2>/dev/null)" ]; then
            ok "已存在，跳过：$2"
        else
            huggingface-cli download "$1" --local-dir "$2" --exclude "*.md" \
                || die "下载 $1 失败（Mistral 是 gated 模型，需先 huggingface-cli login）"
            ok "$1 -> $2"
        fi
    }

    dl mistralai/Mistral-7B-Instruct-v0.2   "$CKPT_DIR/mistral"
    dl openai/clip-vit-large-patch14-336    "$CKPT_DIR/clip"

    # VideoLLaMA2-7B-Base 整包 14 GB，但训练只用到里面的 mm_projector.bin。
    # train.py 的 --pretrain_mm_mlp_adapter 收到目录后只找这个文件，
    # 所以只下它一个，省 14 GB 和半小时。失效时退回整包。
    local bdir="$CKPT_DIR/vllama2_7b_base"
    mkdir -p "$bdir"
    if [ -f "$bdir/mm_projector.bin" ]; then
        ok "已存在，跳过：$bdir/mm_projector.bin"
    else
        warn "只抓 mm_projector.bin（避开 14 GB 整包）"
        huggingface-cli download DAMO-NLP-SG/VideoLLaMA2-7B-Base \
            --include "mm_projector.bin" --local-dir "$bdir" >/dev/null 2>&1
        if [ ! -f "$bdir/mm_projector.bin" ]; then
            warn "单文件没抓到，退回整包下载"
            huggingface-cli download DAMO-NLP-SG/VideoLLaMA2-7B-Base \
                --local-dir "$bdir" --exclude "*.md" || die "下载 VideoLLaMA2-7B-Base 失败"
        fi
        find "$bdir" -name "mm_projector.bin" -exec cp -n {} "$bdir/" \; 2>/dev/null
    fi
    [ -f "$bdir/mm_projector.bin" ] || die "缺少 mm_projector.bin，无法加载 STC connector"
    ok "mm_projector.bin 就位（$(du -h "$bdir/mm_projector.bin" | cut -f1)）"
}

# ---------------------------------------------------------------------------
step_data() {
    log "放置指令数据"
    local zip="$HERE/dialoguemmt_data.zip"
    [ -f "$zip" ] || zip=$(ls "$HERE"/*data*.zip 2>/dev/null | head -1)
    [ -n "${zip:-}" ] && [ -f "$zip" ] || die "本目录找不到 dialoguemmt_data.zip"

    local dst="$DATA_ROOT/processed"
    mkdir -p "$dst"
    unzip -oq "$zip" -d "$dst" || die "解压失败"
    ok "数据解压到 $dst"

    for f in dialoguemmt_train.json dialoguemmt_dev.json dialoguemmt_smoke.json preds_template.jsonl; do
        [ -f "$dst/$f" ] || die "缺少 $f"
    done
    python - "$dst" <<'PY'
import json, sys, os
d = sys.argv[1]
for n in ["dialoguemmt_train", "dialoguemmt_dev", "dialoguemmt_test",
          "dialoguemmt_smoke", "ddp_all_train"]:
    p = os.path.join(d, n + ".json")
    if os.path.exists(p):
        print(f"  {n}: {len(json.load(open(p, encoding='utf-8'))):,} 条")
PY
}

# ---------------------------------------------------------------------------
step_video() {
    log "下载 MELD 原始视频（10.9 GB，最慢的一步）"
    local raw="$WORKDIR/meld_raw"
    mkdir -p "$raw"

    if [ ! -d "$raw/MELD.Raw/train_splits" ]; then
        # declare-lab/MELD 的仓库根目录就是一个 MELD.Raw.tar.gz（10.9 GB），
        # 既没有 raw/ 子目录，也没有分卷，别照网上旧教程找 raw/*.part*。
        if [ ! -s "$raw/MELD.Raw.tar.gz" ]; then
            warn "下载 MELD.Raw.tar.gz（10.9 GB，约 15 分钟）"
            curl -L --retry 5 --retry-delay 3 -C - \
                -o "$raw/MELD.Raw.tar.gz" \
                "${HF_ENDPOINT:-https://hf-mirror.com}/datasets/declare-lab/MELD/resolve/main/MELD.Raw.tar.gz" \
                || die "下载失败，可手动从 https://hf-mirror.com/datasets/declare-lab/MELD 拉"
        fi
        # 两层压缩：外层解出 train/dev/test 三个 tar.gz，再逐个解开。
        # 边解边删，峰值占用从 33 GB 降到 21 GB。
        tar -xzf "$raw/MELD.Raw.tar.gz" -C "$raw" || die "外层解压失败"
        rm -f "$raw/MELD.Raw.tar.gz"
        ( cd "$raw/MELD.Raw" && for f in train dev test; do
              [ -f "$f.tar.gz" ] || continue
              tar -xzf "$f.tar.gz" && rm -f "$f.tar.gz" || exit 1
          done ) || die "内层解压失败"
    fi
    ok "已解出 $(find "$raw/MELD.Raw" -name '*.mp4' | wc -l) 个 mp4"

    # ---------------------------------------------------------------
    # 关键：MELD 原始视频的编号在每个 split 里都从 dia0 重新开始，
    # train/dev/test 之间存在「同名不同内容」的文件（都有 dia0_utt0.mp4）。
    # 如果拍平到同一个目录，后拷的会把先拷的顶掉，训练就会读到测试集的视频，
    # 而且不报错 —— 结果直接失真。所以必须按 split 分目录。
    # train.py 用 os.path.join(data_folder, sample['video'])，不递归，
    # 进到每个目录内部仍然是扁平的。
    # ---------------------------------------------------------------
    link_split() {  # link_split <源目录> <目标目录>
        mkdir -p "$2"
        find "$1" -name '*.mp4' -exec cp -l -n {} "$2/" \; 2>/dev/null
        find "$1" -name '*.mp4' -exec cp -n {} "$2/" \; 2>/dev/null
        ok "$(basename "$2"): $(ls "$2" | wc -l) 个"
    }
    link_split "$raw/MELD.Raw/train_splits"              "$DATA_ROOT/dialoguemmt/videos_train"
    link_split "$raw/MELD.Raw/dev_splits_complete"       "$DATA_ROOT/dialoguemmt/videos_dev"
    link_split "$raw/MELD.Raw/output_repeated_splits_test" "$DATA_ROOT/dialoguemmt/videos_test"

    # 数据里引用的视频必须全都在，缺一个训练就会崩
    python - "$DATA_ROOT" <<'PY'
import json, os, sys
root = sys.argv[1]
for split in ["train", "dev", "test"]:
    vdir = os.path.join(root, "dialoguemmt", "videos_" + split)
    p = os.path.join(root, "processed", f"dialoguemmt_{split}.json")
    need = {s["video"] for s in json.load(open(p, encoding="utf-8")) if s.get("video")}
    miss = sorted(v for v in need if not os.path.exists(os.path.join(vdir, v)))
    note = "，全部齐备" if not miss else f"，缺 {len(miss)} 个 {miss[:3]}"
    print(f"  {split:<5} 需 {len(need):5d} 个{note}")
PY
}

# ---------------------------------------------------------------------------
step_check() {
    log "总体验收"
    cd "$VLLAMA_DIR" 2>/dev/null || die "代码库不存在"
    activate_env

    python - <<PY
import os, sys
ok = True
def chk(name, cond, hint=""):
    global ok
    print(("  ✓ " if cond else "  ✗ ") + name + ("" if cond else f"  -> {hint}"))
    ok = ok and cond

import torch
if torch.cuda.is_available():
    chk("torch 可用", True)
    print(f"    GPU: {torch.cuda.get_device_name(0)}  "
          f"{torch.cuda.get_device_properties(0).total_memory/1024**3:.0f} GB")
else:
    # 无卡模式只做环境与文件准备，开卡后再复跑一次 check
    print("  ! 无卡模式：GPU 不可用，跳过显卡检查（开卡后再 bash setup_server.sh check）")
try:
    import deepspeed; chk("deepspeed", True)
except Exception as e: chk("deepspeed", False, e)
try:
    import flash_attn; chk("flash-attn", True)
except Exception as e: chk("flash-attn", False, e)

base = "$CKPT_DIR"
for p, n in [("mistral/config.json", "Mistral-7B"),
             ("clip/config.json", "CLIP-336"),
             ("vllama2_7b_base/mm_projector.bin", "STC connector")]:
    chk(n, os.path.exists(os.path.join(base, p)), f"缺 {p}")

d = "$DATA_ROOT/processed"
chk("训练数据", os.path.exists(os.path.join(d, "dialoguemmt_train.json")))
for sub, low in [("videos_train", 9900), ("videos_test", 2600)]:
    v = os.path.join("$DATA_ROOT", "dialoguemmt", sub)
    cnt = len(os.listdir(v)) if os.path.isdir(v) else 0
    chk(f"MELD {sub} ({cnt} 个)", cnt >= low, "数量不足")

sys.exit(0 if ok else 1)
PY
    [ $? -eq 0 ] && ok "全部通过，可以开始冒烟训练" || die "有项目未通过，见上"
}

# ---------------------------------------------------------------------------
main() {
    local what=${1:-all}
    mkdir -p "$WORKDIR"
    log "工作目录 $WORKDIR"
    case "$what" in
        env)   step_env ;;
        ckpt)  step_ckpt ;;
        data)  step_data ;;
        video) step_video ;;
        check) step_check ;;
        disk)  step_disk ;;
        all)   step_gpu; step_disk; step_env; step_ckpt; step_data; step_video; step_check ;;
        *)     die "未知参数：$what（可选 env|ckpt|data|video|disk|check|all）" ;;
    esac
    log "完成：$what"
}

main "$@"
