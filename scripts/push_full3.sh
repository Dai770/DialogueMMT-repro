#!/bin/bash
# ===========================================================================
# 一键上传 3 轮训练所需的 4 个文件，并做部署自检
#
#   用法： bash push_full3.sh <SSH端口>
#
# 端口在 AutoDL 控制台「SSH 登录」里，每次开机都会变。
# 上传完会顺便检查补丁是否已打进 train.py，没打就自动打。
# ===========================================================================
set -u

PORT=${1:-}
if [ -z "$PORT" ]; then
  echo "用法: bash push_full3.sh <SSH端口>"
  echo "端口在 AutoDL 控制台「SSH 登录」那一栏，冒号后面的数字"
  exit 1
fi

HOST=root@YOUR_INSTANCE_HOST
KEY="$USERPROFILE/.ssh/id_rsa"
SSHOPT="-o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15"

echo "==> 连接 $HOST:$PORT"
ssh -i "$KEY" -p "$PORT" $SSHOPT "$HOST" 'echo "已连接：$(hostname) $(date "+%H:%M:%S")"' || {
  echo "[失败] 连不上。检查：1) 实例是否开机 2) 端口是否变了"
  exit 1
}

echo ""
echo "==> 上传文件"

scp -i "$KEY" -P "$PORT" $SSHOPT \
    run_full3.sh "$HOST:/root/dmmt/run_full3.sh" || exit 1
echo "  ✓ run_full3.sh        -> /root/dmmt/"

scp -i "$KEY" -P "$PORT" $SSHOPT \
    make_dev300.py "$HOST:/root/dmmt/make_dev300.py" || exit 1
echo "  ✓ make_dev300.py      -> /root/dmmt/"

scp -i "$KEY" -P "$PORT" $SSHOPT \
    make_subset.py "$HOST:/root/dmmt/make_subset.py" || exit 1
echo "  ✓ make_subset.py      -> /root/dmmt/"

scp -i "$KEY" -P "$PORT" $SSHOPT \
    run_sub.sh "$HOST:/root/dmmt/run_sub.sh" || exit 1
echo "  ✓ run_sub.sh          -> /root/dmmt/"

scp -i "$KEY" -P "$PORT" $SSHOPT \
    show_sample.py "$HOST:/root/dmmt/show_sample.py" || exit 1
echo "  ✓ show_sample.py      -> /root/dmmt/"

scp -i "$KEY" -P "$PORT" $SSHOPT \
    run_auto.sh "$HOST:/root/dmmt/run_auto.sh" || exit 1
echo "  ✓ run_auto.sh         -> /root/dmmt/"

scp -i "$KEY" -P "$PORT" $SSHOPT \
    patch_eval.py "$HOST:/root/dmmt/patch_eval.py" || exit 1
echo "  ✓ patch_eval.py       -> /root/dmmt/"

# 这个必须在 videollama2 包里面，patch 用的是 from videollama2.eval_callback import
scp -i "$KEY" -P "$PORT" $SSHOPT \
    eval_callback.py "$HOST:/root/autodl-tmp/dmmt/VideoLLaMA2/videollama2/eval_callback.py" || exit 1
echo "  ✓ eval_callback.py    -> VideoLLaMA2/videollama2/"

scp -i "$KEY" -P "$PORT" $SSHOPT \
    finetune_dialoguemmt.sh "$HOST:/root/autodl-tmp/dmmt/VideoLLaMA2/scripts/custom/finetune_dialoguemmt.sh" || exit 1
echo "  ✓ finetune_...sh      -> scripts/custom/"

echo ""
echo "==> 部署自检"
ssh -i "$KEY" -p "$PORT" $SSHOPT "$HOST" 'bash -s' <<'REMOTE'
set -u
R=/root/autodl-tmp/dmmt
V=$R/VideoLLaMA2
P=$R/conda/dmmt/bin/python
chmod +x /root/dmmt/run_full3.sh /root/dmmt/make_dev300.py /root/dmmt/run_sub.sh /root/dmmt/run_auto.sh

# 1) 补丁：train.py 里要能 import 到评估回调
cd "$V" || exit 1
if grep -q "maybe_attach_erc_eval" videollama2/train.py; then
  echo "  ✓ train.py 补丁已存在"
else
  python /root/dmmt/patch_eval.py && echo "  ✓ 补丁已写入 train.py"
fi

# 2) 语法
$P -c "import ast;ast.parse(open('videollama2/eval_callback.py',encoding='utf-8').read())" \
  && echo "  ✓ eval_callback.py 语法通过"

for f in /root/dmmt/run_full3.sh /root/dmmt/run_sub.sh /root/dmmt/run_auto.sh scripts/custom/finetune_dialoguemmt.sh; do
  bash -n "$f" && echo "  ✓ $(basename $f) 语法通过"
done
python -c "import ast;ast.parse(open('/root/dmmt/make_subset.py',encoding='utf-8').read())" \
  && echo "  ✓ make_subset.py 语法通过"

# 3) 数据齐不齐
T=$R/data/dialoguemmt/dialoguemmt_train.json
n=$($P -c "import json;print(len(json.load(open('$T'))))" 2>/dev/null || echo 0)
echo "  · 训练集 $n 条"
[ -d "$R/data/dialoguemmt/videos_train" ] && echo "  · videos_train 存在" || echo "  ! videos_train 缺失"
[ -d "$R/data/dialoguemmt/videos_dev" ]   && echo "  · videos_dev 存在"   || echo "  ! videos_dev 缺失"
n=$(ls "$R/data/dialoguemmt/videos_dev" 2>/dev/null | wc -l)
echo "  · videos_dev 内文件数 $n"

# 4) 显存空不空
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/  · GPU 已用 /'
REMOTE

echo ""
echo "=============================================================="
echo " 部署完成。开机后执行："
echo ""
echo "   ssh -p $PORT root@YOUR_INSTANCE_HOST"
echo "   cd /root/dmmt"
echo ""
echo "   # 小规模基线（推荐先跑这个）"
echo "   bash run_sub.sh 3000 3      # 3000 条 × 3 轮，约 3.3 小时 / 28 元"
echo ""
echo "   # 全量（基线确认没问题后再跑）"
echo "   nohup bash run_full3.sh > full3_run.log 2>&1 &"
echo ""
echo " 然后用 watch.bat 看进度（自动跟最新日志）"
echo "=============================================================="
