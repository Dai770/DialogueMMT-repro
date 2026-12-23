# DialogueMMT 复现手册

> 对应论文：He et al., *DialogueMMT: Dialogue Scenes Understanding Enhanced Multi-modal Multi-task Tuning for Emotion Recognition in Conversations*, COLING 2025 (pp. 2497–2512)

## 0. 当前进度

> 本文档是**细节参考**。若要按顺序从头走一遍，先看 `REPRO_FROM_ZERO.md`。

| 阶段 | 状态 | 产物 |
|---|---|---|
| ERC 数据构造（MELD + EmoryNLP） | ✅ 完成 | `data/processed/dialoguemmt_{train,dev,test}.json` |
| 格式校验 | ✅ 通过 | `validate_erc_json.py` |
| 冒烟集 | ✅ 完成 | `dialoguemmt_smoke.json`（60 条） |
| 评测模板 | ✅ 完成 | `preds_template.jsonl`（3594 行） |
| DDP 数据构造（Molweni + STAC） | ✅ 完成 | `data/processed/ddp_all_{train,dev,test}.json` |
| 数据打包 | ✅ 完成 | `dist/dialoguemmt_data.zip`（3.75 MB） |
| 服务器部署脚本 | ✅ 完成 | `setup_server.sh` |
| IEMOCAP 数据 | ⬜ 缺原始数据 | 需向 USC SAIL 申请后导出 CSV |
| FER / ASD 数据 | ⬜ 未开始 | 边际贡献仅 0.88 / 0.70，优先级低 |
| 训练 | ⬜ 需 Linux GPU | 本机 6GB 显存 + Windows 无法运行 |

**本机为什么不训**：论文 §4.4 是 `2 × 48G A40`；本机笔记本 GPU（6GB），且 `torchrun + deepspeed + flash-attn` 在 Windows 上装不起来。本机只做数据与代码。

## 1. 服务器环境

```bash
conda create -n dmmt python=3.10 -y && conda activate dmmt
cd /path/to/VideoLLaMA2
pip install -r requirements.txt
pip install flash-attn==2.5.8 --no-build-isolation
```

验收：

```bash
python -c "import torch, deepspeed, videollama2; print(torch.__version__, torch.cuda.is_available())"
# 期望：2.2.0 True
```

常见失败：`flash-attn` 编译要求 nvcc 与 torch 的 CUDA 版本一致（这版是 cu118），报错先 `pip install ninja`；`deepspeed` 失败多为 CUDA_HOME 未设置。

## 2. 权重（三个都要）

```bash
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download mistralai/Mistral-7B-Instruct-v0.2 --local-dir ckpt/mistral
huggingface-cli download openai/clip-vit-large-patch14-336 --local-dir ckpt/clip
huggingface-cli download DAMO-NLP-SG/VideoLLaMA2-7B-Base --local-dir ckpt/vllama2_7b_base
```

验收：`ckpt/vllama2_7b_base/mm_projector.bin` 存在。

注意：Mistral 是 gated 模型，需先在网页接受协议并 `huggingface-cli login`。脚本里有 `export TRANSFORMERS_OFFLINE=1`，**首次搭建阶段先注释掉**，否则权重没下全会直接崩。

## 3. 数据放置

```
VideoLLaMA2/
├── datasets/dialoguemmt/
│   ├── dialoguemmt_train.json      # 从本仓库 data/processed/ 拷过去
│   ├── dialoguemmt_dev.json
│   ├── dialoguemmt_smoke.json
│   └── videos/
│       ├── dia0_utt0.mp4
│       └── ...
```

MELD 原始视频在 `MELD.Raw.tar.gz`（约 10GB）里，分 `train_splits/`、`dev_splits/`、`test_splits/` 三个目录，文件名已经是 `dia{ID}_utt{UID}.mp4`。**必须扁平化到一个文件夹**，因为 `train.py` 用 `os.path.join(data_folder, sample['video'])` 直接拼路径，不会递归查找：

```bash
mkdir -p datasets/dialoguemmt/videos
find /path/to/MELD.Raw -name "*.mp4" -exec cp {} datasets/dialoguemmt/videos/ \;
# 只剩几十 G 空间的话用软链接：-exec ln -s {} datasets/dialoguemmt/videos/ \;
ls datasets/dialoguemmt/videos | wc -l   # 期望 13708
```

## 4. 冒烟训练（先跑这个，别直接上全量）

```bash
cd VideoLLaMA2
cp /path/to/scripts/finetune_dialoguemmt.sh scripts/custom/

export DATA_DIR=datasets/dialoguemmt
export TRAIN_JSON=$DATA_DIR/dialoguemmt_smoke.json
export VIDEO_DIR=$DATA_DIR/videos
export RUN_NAME=smoke60
export OUT_NAME=smoke60

bash scripts/custom/finetune_dialoguemmt.sh 1 1 0
```

三条验收标准，缺一不可：

1. **loss 从 2.x 开始下降**，不是一直平在 2.3 左右（那说明 label 全被 mask 了）
2. **不 OOM**
3. **抽一个 batch 打印 `input_ids`，确认 `<video>` 被替换成 `-201` 且有足够数量**——这一步能提前暴露 90% 的数据问题

## 5. 全量训练

```bash
export TRAIN_JSON=$DATA_DIR/dialoguemmt_train.json
export RUN_NAME=mistral7b_clip336_8f_lora
export OUT_NAME=full_e1
bash scripts/custom/finetune_dialoguemmt.sh 1 2 0    # 2 卡
```

17540 条 / batch 16 ≈ 1096 step/epoch。单 epoch 视视频解码速度约 1–2 小时量级，以实测为准；`dataloader_num_workers` 可调到 8。

论文**没给** epoch 数，脚本默认 1。这是复现里最大的自由参数，建议 1 / 2 / 3 各跑一次看验证集。

## 6. 推理与评测

上游没有 ERC 推理脚本，需要自己接。训练产物是 `adapter_model.*` + `non_lora_trainables.bin`（投影层），加载方式与 LLaVA 一致：

```python
from peft import PeftModel
from videollama2 import model_init, mm_infer

model, processor, tokenizer = model_init("ckpt/mistral")          # 先加载底座
model = PeftModel.from_pretrained(model, "work_dirs/full_e1")     # 再挂 LoRA
sd = torch.load("work_dirs/full_e1/non_lora_trainables.bin")      # 再补投影层
model.load_state_dict(sd, strict=False)
model = model.merge_and_unload()
```

逐条喂 `preds_template.jsonl` 的 `prompt`，把生成结果填回 `response` 字段：

```bash
python eval_dialoguemmt.py --pred preds_filled.jsonl --dataset MELD
```

评测脚本不依赖额外标注——gold 就在训练数据的 `gpt` 侧，`make_pred_template.py` 已抽好。**按 `source` 字段分开评测**：三个数据集的类别空间不同（MELD 7 类、EmoryNLP 7 类、IEMOCAP 6 类），混算会得到没有意义的数。

对照目标（表 2，Acc / w-F1）：

| 数据集 | 目标 |
|---|---|
| MELD | 71.19 / 70.66 |
| EmoryNLP | 45.02 / 40.36 |
| IEMOCAP | 72.58 / 72.71 |

## 7. 复现时最可能出现的偏差来源

按影响从大到小：

1. **epoch 数与任务配比未公开**——直接影响收敛点
2. **标签映射只公开了两组示例**，本仓库据 Figure 4 反推（含 `Scared → Fear`），可能与作者不同
3. **无 Sentiment 列的数据集极性是派生的**（`POLARITY_FALLBACK`），论文没说明
4. **指令措辞自拟**——论文只给了 persona 开场白，任务句和分隔符是推断的
5. **说话人匿名化**——论文示例是 `speaker1/2`，本仓库默认照此；改成 `--speaker-style name` 可保留人名
6. **IEMOCAP 缺失**，当前只有 17540 条（论文 22703 条）

数字对不上是正常的，把设定和偏差讲清楚比硬凑更可信。

## 8. 还没做的部分

| 任务 | 数据 | 工作量 |
|---|---|---|
| IEMOCAP | 需申请原始数据，导出 `Dialogue_ID/Utterance_ID/Speaker/Utterance/Emotion` 五列 CSV | 小，等数据 |
| FER | AffectNet（需申请，8 类，论文报 7 类，Contempt 处理方式未说明） | 中 |
| ASD | MELD 原始视频 + VideoLLaMA2 零样本生成五维描述（Figure 3） | 中，需先训好或直接用官方权重 |
| DDP | STAC + Molweni，转 `GraphName/entity_list/triple_list` 伪代码格式，16 种关系 | 大 |

建议顺序：**先把 MELD+EmoryNLP 的 ERC 单任务跑通并出数**，再谈加辅助任务。四类任务一起上但没有配比依据，很可能越加越差。
