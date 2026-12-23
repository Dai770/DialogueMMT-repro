# DialogueMMT 复现（DialogueMMT-repro）

对 **DialogueMMT: Dialogue Scenes Understanding Enhanced Multi-modal Multi-task Tuning for Emotion Recognition in Conversations**（He et al., COLING 2025）的独立复现。

- 基座：**VideoLLaMA2-7B**（Mistral-7B-Instruct-v0.2 + CLIP-ViT-L/14-336 + STC Connector）
- 方式：LoRA（`r=128, alpha=256`），8 帧，`max_len=2048`，`lr=2e-5`
- 硬件：单卡 A800 80G；2,000 条 × 3 轮约 50 分钟

> 说明：原论文仓库只提供了 `README.md`（数据集链接 + 基座链接 + 五处待填路径），没有代码、没有模板、没有权重。本仓库是依据论文正文、图和 VideoLLaMA2 源码重建的完整复现链路。

## 复现结果

训练集 17,540 条（MELD 9,989 + EmoryNLP 7,551），按 `(source × emotion)` 分层抽样 **2,000 条**（MELD 1,139 + EmoryNLP 861，占 11.4%）。
评估集 150 条（MELD 82 含视频 + EmoryNLP 68 纯文本）。

| 轮次 | 总体-情感 | 总体-情绪 | MELD-情感 | MELD-情绪 | Emory-情感 | Emory-情绪 |
|---|---|---|---|---|---|---|
| 第 1 轮 | 57.33 | 43.33 | 59.76 | 43.90 | 54.41 | 42.65 |
| 第 2 轮 | 65.33 | 50.67 | 75.61 | 60.98 | 52.94 | 38.24 |
| 第 3 轮 | **69.33** | **55.33** | 73.17 | **63.41** | **64.71** | **45.59** |

与论文 Table 2（**情绪 Accuracy**，论文只报了情绪的 Acc / weighted-F1）对比：

| 指标 | 论文 | 本仓库（子集） | 差值 | 95% 置信区间（本仓库） |
|---|---|---|---|---|
| MELD 情绪 Acc | 71.19 | 63.41（82 条） | −7.78 | ±10.4 |
| EmoryNLP 情绪 Acc | 45.02 | 45.59（68 条） | +0.57 | ±11.8 |

两点口径提醒：

1. 论文 Table 2 没有单列 3 类「情感极性」的准确率，因此本仓库的「情感」列不能与论文数字直接比较；论文的 Avg 62.93 是 MELD + EmoryNLP + IEMOCAP 三数据集平均，本仓库未做 IEMOCAP。
2. 评估集仅 82 / 68 条，单条样本即值 1.22 / 1.47 个点，上述差异均在统计误差范围之内。

## 仓库结构

```
.
├── README.md
├── docs/
│   ├── REPRO_FROM_ZERO.md     # 从零开始的复现路线（环境、数据、训练、判定标准）
│   ├── RUN_ON_SERVER.md       # 服务器部署与评测细节
│   └── RESULTS.md             # 实验结果、分析、与论文的差异来源
├── scripts/
│   ├── build_dialoguemmt_data.py   # ERC 指令数据构造（MELD + EmoryNLP）
│   ├── build_erc_data.py           # 各数据集标签映射与指令模板
│   ├── build_ddp_data.py           # DDP 辅助任务数据构造
│   ├── make_smoke.py               # 60 条冒烟集
│   ├── make_subset.py              # (source × emotion) 分层抽样
│   ├── make_dev300.py              # 评估集构造
│   ├── make_pred_template.py       # 推理模板
│   ├── validate_erc_json.py        # 数据格式校验
│   ├── check_token_budget.py       # 长度体检
│   ├── show_sample.py              # 样本查看
│   ├── baseline_text_nb.py         # 文本朴素贝叶斯基线
│   ├── finetune_dialoguemmt.sh     # LoRA 训练脚本（基于 VideoLLaMA2 改造）
│   ├── run_sub.sh / run_full3.sh   # 子集 / 全量 3 轮训练入口
│   ├── run_auto.sh                 # 训练结束自动关机（失败保留现场；成功先打包等拉取）
│   ├── pack_results.sh             # 把权重/评估记录/子集/日志打成 tar 供 scp 回传
│   ├── eval_callback.py            # 逐条打印的评估回调
│   ├── eval_dialoguemmt.py         # 离线评测
│   ├── patch_eval.py               # 为 train.py 打评估钩子
│   ├── setup_server.sh / autodl.sh # 环境部署
│   ├── push_full3.sh               # 上传脚本（需替换主机/端口）
│   └── watch_train.sh / tail_latest.sh / tail.bat / watch.bat  # 实时监控
├── data/samples/
│   ├── demo_unified_train.json     # 统一后的数据样例
│   └── dialoguemmt_smoke.json      # 60 条冒烟集
├── data/subset/
│   ├── dialoguemmt_train_sub2000.json  # 分层抽样 2,000 条（seed=42，与结果一致）
│   └── dialoguemmt_dev300.json         # 评估集候选 300 条（每轮评前 150 条）
├── results/eval_smoke300.jsonl     # 评测输出样例（逐条 gold / gen / parsed）
└── weights/                        # LoRA 权重（见 weights/README.md）
```

## 快速开始

### 训练产物自动回传（避免关机/释放丢权重）

`run_auto.sh` 在训练成功后会：

1. 调 `pack_results.sh` 把 `work_dirs/<OUT_NAME>/`、`<OUT_NAME>_eval.jsonl`、训练子集/评估集 json、日志打包成 tar，写到 `/root/autodl-tmp/dmmt/upload/`；
2. 写 `READY` 标记，然后**最多等 20 分钟**（`HOLD_MINUTES` 可调）供本机 `scp`；
3. 本机拉完后在服务器 `touch /root/autodl-tmp/dmmt/upload/ALLOW_SHUTDOWN` 立即关机；超时也会自动关机。

重建流程（实例被释放后从零重来）：

```bash
# 0) 把 dialoguemmt_data.zip 和 scripts/ 传到 /root/dmmt
# 1) 无卡模式：搭环境 + 下权重/视频 + 放数据（约 0.1 元/时）
cd /root/dmmt && bash autodl.sh setup
# 2) 切 GPU（单卡 A800 80G）：训练 2000 条 × 3 轮，每轮评估 150 条
cd /root/dmmt && AUTO_SHUTDOWN=1 bash run_sub.sh 2000 3 150
# 3) 本机拉回 tar 后通知关机
scp -P <PORT> root@<HOST>:/root/autodl-tmp/dmmt/upload/*_results_*.tar .
ssh -p <PORT> root@<HOST> 'touch /root/autodl-tmp/dmmt/upload/ALLOW_SHUTDOWN'
```

依赖 Linux + GPU（单卡 ≥ 48G 推荐；24G 需改帧数，属改设定），以及：

- VideoLLaMA2 源码：<https://github.com/DAMO-NLP-SG/VideoLLaMA2>
- 基座权重：`mistralai/Mistral-7B-Instruct-v0.2`、`openai/clip-vit-large-patch14-336`、`DAMO-NLP-SG/VideoLLaMA2-7B-Base`
- 数据集原始来源：MELD、EmoryNLP（见论文与 `scripts/build_dialoguemmt_data.py` 头部注释）

```bash
# 1. 构造 ERC 指令数据（MELD + EmoryNLP）
python scripts/build_dialoguemmt_data.py --help

# 2. 分层抽样 2000 条
python scripts/make_subset.py --train data/processed/dialoguemmt_train.json --n 2000 --out data/processed/dialoguemmt_sub2000.json

# 3. 训练（需把 finetune_dialoguemmt.sh 拷到 VideoLLaMA2 的 scripts/custom/）
bash scripts/run_sub.sh 2000 3 150

# 4. 评测
python scripts/eval_dialoguemmt.py --pred <preds>.jsonl --dataset MELD
python scripts/eval_dialoguemmt.py --pred <preds>.jsonl --dataset EmoryNLP
```

## 关键实现决定（论文未写明，或与论文不同）

| 项 | 论文 | 本仓库 |
|---|---|---|
| 输出标签空间 | 合并后 7 类（Table 5） | MELD 7 类 ∪ EmoryNLP 7 类 = **9 类**（含 Peaceful / Powerful / Surprise / Disgust） |
| 说话人 | 示例为 `speaker1/2` | `speaker1/2`（匿名化）；可 `--speaker-style name` 保留人名 |
| 指令模板 | 未公开 | 依据论文 Figure 1 / Figure 6 重建；无视频样本的指令句自动去掉 "the video and" |
| CoT | 称 CoT | 实际形态是**同一句内先情感极性、后情绪标签**的两级联合解码 |
| 微调方式 | Stage-2 全参微调 | **LoRA**（仅训 adapter，与论文量级不同，不可直接比） |
| epoch 数 | 未公开 | 3 轮；脚本默认 1 |
| 数据量 | 22,703 条（含 IEMOCAP 等） | 17,540 条（MELD + EmoryNLP），未做 IEMOCAP / FER / ASD / DDP |

## 踩坑记录

1. **`gradient_checkpointing + LoRA + DDP` 三者同开会崩溃**：`RuntimeError: Expected to mark a variable ready only once`。即使单卡，`torchrun` 也会包一层 DDP，所以单卡同样中招。关掉 `gradient_checkpointing` 后不但不崩，速度反而从 11.7 s/step 提升到 6.4 s/step，显存余 14G。
2. **MELD 视频必须拍平在一个目录**：VideoLLaMA2 用 `os.path.join(data_folder, sample['video'])` 直接拼路径，不递归。
3. **无视频样本（EmoryNLP）不带 `video` 字段**，指令里不能出现 `<video>` 占位符，否则会触发视觉分支。
4. **`<video>` 占位符写在 human 文本中**，由 VideoLLaMA2 的 `mm_utils` 替换为特殊 token 并展开为视觉 token。

## 引用

```bibtex
@inproceedings{he-etal-2025-dialoguemmt,
  title     = {DialogueMMT: Dialogue Scenes Understanding Enhanced Multi-modal Multi-task Tuning for Emotion Recognition in Conversations},
  author    = {He, ChenYuan and Zhu, Senbin and Liu, Hongde and Gao, Fei and Jia, Yuxiang and Zan, Hongying and Peng, Min},
  booktitle = {Proceedings of the 31st International Conference on Computational Linguistics},
  year      = {2025},
  pages     = {2497--2512}
}
```

本仓库的代码与数据基于 [VideoLLaMA2](https://github.com/DAMO-NLP-SG/VideoLLaMA2) 改造；原论文仓库：[he2720/DialogueMMT](https://github.com/he2720/DialogueMMT)。
