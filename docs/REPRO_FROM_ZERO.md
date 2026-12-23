# DialogueMMT 复现：从零开始

> 目标不是"跑起来"，是**拿到能和论文表 2 对照的数字**。
> 全程约 4–5 天，其中真正占时间的是租卡训练那一两天。

## 一、你手里已经有什么

| 资产 | 位置 | 状态 |
|---|---|---|
| 论文 + 中文译稿（页边批注版） | `DialogueMMT/` | ✅ |
| VideoLLaMA2 源码 | `<VideoLLaMA2 源码目录>` | ✅ 完整（含 `train.py`、`zero3.json`、`finetune_lora.sh`） |
| ERC 指令数据 | `data/processed/dialoguemmt_{train,dev,test}.json` | ✅ 17,540 / 2,063 / 3,594 |
| DDP 指令数据 | `data/processed/ddp_all_{train,dev,test}.json` | ✅ 9,829 / 588 / 596 |
| 冒烟集（60 条） | `data/processed/dialoguemmt_smoke.json` | ✅ |
| 评测模板（3,594 行） | `data/processed/preds_template.jsonl` | ✅ |
| 数据打包 | `dist/dialoguemmt_data.zip` | ✅ 3.75 MB |
| 训练脚本 | `scripts/finetune_dialoguemmt.sh` | ✅ 论文超参 |
| 部署脚本 | `scripts/setup_server.sh` | ✅ 本次新增 |

**缺的三样，全是外部依赖**：GPU、MELD 视频（10 GB）、模型权重（20 GB）。后两个脚本能自动下，**只有 GPU 得你自己搞**。

## 二、三个硬门槛

1. **卡**：单卡需 28–31 GB 显存（详见上一轮估算）。24G 卡必须改帧数才算跑得动，等于换设定。**48G 起，A100-80G 最省心**。
2. **Windows 跑不了**：`torchrun + deepspeed + flash-attn` 在 Windows 上装不起来，必须 Linux。
3. **数据申请有周期**：IEMOCAP 和 AffectNet 要发邮件，几周起步。**别等它们，先用现有数据出数**。

## 三、五个阶段

### D0｜今天，本机，不需要 GPU（2 小时）

- [x] 数据打包 → `dist/dialoguemmt_data.zip`
- [x] 写部署脚本 → `scripts/setup_server.sh`
- [ ] **读一遍 `videollama2/train.py` 的 `preprocess_llama2`**，确认 `conversations[0]` 走 human、`conversations[1]` 走 gpt，label 只对 gpt 段计算
- [ ] **手动核对 3 条样本**：打开 `dialoguemmt_train.json`，抽一条带 video 的、一条不带 video 的，对照论文 Figure 1 的指令格式，确认 `<ui>` 编号从 1 开始连续、`### context:` 与 `### input:` 分隔符位置正确
- [ ] 租卡（见第四节），把 `dist/*.zip` 和 `scripts/*.sh` 传到服务器

### D1｜服务器，半天

```bash
mkdir -p ~/dmmt && cd ~/dmmt
# 上传 setup_server.sh + dialoguemmt_data.zip + finetune_dialoguemmt.sh 到本目录
bash setup_server.sh all
```

脚本依次做：显卡自检 → conda 环境 + torch + flash-attn → 下三个权重 → 解压数据 → 下 MELD 视频并拍平 → 总体验收。

**验收**：最后一步输出一排 `✓`，包括 `MELD 视频 (13708 个)` 和 `缺失视频 0 个`。任何一项 `✗` 都别往下走。

> 最慢的是 flash-attn 编译（10–30 分钟）和 MELD 视频下载（10 GB）。可以 `nohup` 挂着去吃饭。

### D2｜冒烟训练，2 小时

**这一步的目的是抓数据 bug，不是看效果。60 条样本，1 分钟就训完。**

```bash
cd ~/dmmt/VideoLLaMA2
cp ~/dmmt/finetune_dialoguemmt.sh scripts/custom/
export DATA_DIR=~/dmmt/data
export TRAIN_JSON=$DATA_DIR/processed/dialoguemmt_smoke.json
export VIDEO_DIR=$DATA_DIR/dialoguemmt/videos
export RUN_NAME=smoke60 OUT_NAME=smoke60
export MODEL_PATH=~/dmmt/ckpt/mistral
export VISION_TOWER=~/dmmt/ckpt/clip
export MM_ADAPTER=~/dmmt/ckpt/vllama2_7b_base
bash scripts/custom/finetune_dialoguemmt.sh 1 1 0
```

三条判据，缺一不可：

1. **loss 从 2.x 起步并下降**。如果一直平在 2.3 附近，说明 label 全被 mask 了（`preprocess` 的 IGNORE_INDEX 没对上）
2. **不 OOM**。OOM 就先降 `per_device_train_batch_size` 到 1
3. **打印一个 batch 的 `input_ids`**，确认 `<video>` token 被替换成 `-201` 且数量对得上 8 帧

### D3–D4｜全量训练

```bash
export TRAIN_JSON=$DATA_DIR/processed/dialoguemmt_train.json
export OUT_NAME=full_e1
bash scripts/custom/finetune_dialoguemmt.sh 1 2 0   # 2 卡
```

- 17,540 条 / global batch 16 = **1,096 step/epoch**，2×A40 约 1–2 小时
- 论文**没给 epoch 数**，脚本默认 1。这是最大的自由参数，建议 1 / 2 / 3 各存一个 checkpoint
- 显存吃紧时优先调 `per_device_train_batch_size=1` + `gradient_accumulation_steps=8`，**别动 `num_frames`**

### D5｜推理与评测

```bash
python eval_dialoguemmt.py --pred preds_filled.jsonl --dataset MELD
python eval_dialoguemmt.py --pred preds_filled.jsonl --dataset EmoryNLP
```

推理脚本要自己接 LoRA 加载（`RUN_ON_SERVER.md` 第 6 节有代码）。**必须按 `source` 分开算**——三个数据集类别空间不同，混算出来的数没有意义。

## 四、租卡怎么选

| 平台类型 | 建议 | 说明 |
|---|---|---|
| AutoDL / 恒源云等按量平台 | **2×A100-80G 或 2×A40** | 按小时计费，跑完就关，最省钱 |
| 学校集群 | 优先问师兄有没有现成配额 | 论文就是 2×A40 跑的，同配置最稳 |
| 单卡 A100-80G | 也可以，bs=4 | 省一半钱，慢一倍，但结果等价 |

**别选**：24G 卡（4090/3090）、任何 Windows 环境、CPU 机器。

按 2 卡跑 3 天算，租卡费用大概几百元量级，具体以平台实时价为准。**先只租 1 天**把 D1–D2 跑通，确认没坑了再续，避免白烧钱。

## 五、跑完怎么判断成功

对照论文表 2（Acc / w-F1）：

| 数据集 | 论文 | 你能接受的范围 |
|---|---|---|
| MELD | 71.19 / 70.66 | 69–72 |
| EmoryNLP | 45.02 / 40.36 | 42–46 |
| IEMOCAP | 72.58 / 72.71 | 暂时没有（数据没申请） |

**数字差 1–3 个点是正常的**，原因在 `RUN_ON_SERVER.md` 第 7 节列了六条，核心是 epoch 数、任务配比、标签映射三处论文没公开。把偏差讲清楚比硬凑数字可信——组会上老师问的会是"你为什么这么设"，不是"你差 0.5 分"。

## 六、最容易崩的五个地方

1. **`<video>` 路径拼接**：`train.py` 用 `os.path.join(data_folder, sample['video'])`，不递归。视频必须拍平在一个目录
2. **`mm_projector.bin` 没下**：`--pretrain_mm_mlp_adapter` 指向目录时内部找这个文件，缺了会静默用随机初始化，loss 看起来正常但学不到东西
3. **`TRANSFORMERS_OFFLINE=1`**：脚本里有这行，首次搭环境务必注释掉
4. **Mistral 是 gated 模型**：得先在 HF 网页接受协议，再 `huggingface-cli login`
5. **纯文本样本走无模态分支**：EmoryNLP / IEMOCAP 数据没有 `video` 字段，如果预处理没处理 `None`，会直接抛异常

---

**现在的第一步**：去租一张 48G 以上的卡，把 `dist/dialoguemmt_data.zip` 和 `scripts/` 下三个脚本传上去，然后 `bash setup_server.sh all`。等下载的时候，回来读 `train.py` 的 `preprocess_llama2`。
