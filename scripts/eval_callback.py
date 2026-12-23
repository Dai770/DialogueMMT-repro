# -*- coding: utf-8 -*-
"""
按 epoch 计算 ERC 指标（情感 3 类 / 情绪 9 类）的训练回调。

背景：DialogueMMT 是生成式模型，训练只产出 loss，仓库里 eval_dataset=None，
所以默认拿不到任何准确率。这个回调在每轮结束时用贪心解码生成答案，
再用正则解析出标签，和 ground truth 比对算 accuracy / weighted-F1。

用法（由 train.py 调用，不需要手动引入）：
    export EVAL_JSON=/path/eval.json   # 评估集，格式与训练集一致
    export EVAL_N=60                   # 每轮评估多少条
    export EVAL_MAX_NEW_TOKENS=48
    export EVAL_EVERY_EPOCH=1
训练日志里就会出现 eval/acc_sent、eval/f1w_sent、eval/acc_emo、eval/f1w_emo。
"""

import os
import re
import json
import traceback

import torch
from transformers import TrainerCallback

from videollama2.constants import MODAL_INDEX_MAP
from videollama2.mm_utils import tokenizer_multimodal_token, process_video, process_image

# 模型是自由生成，同一件事会有很多种说法。实测 60 条里至少出现 5 种句式：
#   Based on the context, the sentiment of the input is neutral and the emotion is neutral.
#   Based on the video and context, the sentiment polarity is negative and the emotion is anger.
#   sentiment polarity: positive\nemotion: neutral
#   the input "..." from speaker4 is negative in sentiment
#   ... and there is no clear emotion detected.
# 只认标准句式会把答对的样本判成解析失败（实测 60/60 全被判错），所以多模式依次尝试。
TRUNC_RE = re.compile(r"(###|\n\s*<u\d+>)")

_SENT_PATTERNS = [
    r"sentiment\s+(?:label\s+|polarity\s+)*(?:of\s+the\s+input\s+)?(?:is|:)\s*[\"']?(positive|negative|neutral)",
    r"sentiment[^.]{0,80}?\b(positive|negative|neutral)\b",
    r"\b(positive|negative|neutral)\b[^.]{0,25}?\bin sentiment\b",
]
_EMO_PATTERNS = [
    r"emotion\s+(?:label\s+)*(?:of\s+the\s+input\s+)?(?:is|:)\s*[\"']?([A-Za-z]+)",
    r"emotion\s+associated\s+with[^.]{0,60}?\bis\s+([A-Za-z]+)",
    r"emotion[^.]{0,40}?\b(joyful|joy|happy|sad|sadness|angry|anger|mad|fear|scared|"
    r"surprise|surprised|disgust|disgusted|neutral|peaceful|powerful)\b",
]
# "there is no clear emotion detected" / "does not contain any emotion" 等价于 neutral
_NO_EMO_RE = re.compile(
    r"no clear (?:emotion|indication of emotion)|"
    r"does not (?:contain|have) any (?:clear )?(?:emotion|emotional)|no emotion",
    re.I,
)
# 模型明确拒答，算作答错（不能丢弃，否则准确率虚高）
REFUSE_RE = re.compile(
    r"difficult to determine|cannot determine|does not contain (?:any|sufficient)|"
    r"insufficient information|not contain any sentiment",
    re.I,
)

EMO_ALIAS = {
    "joy": "joyful",
    "joyful": "joyful",
    "happiness": "joyful",
    "happy": "joyful",
    "sadness": "sad",
    "sad": "sad",
    "anger": "angry",
    "angry": "angry",
    "mad": "angry",
    "scared": "fear",
    "fearful": "fear",
    "fear": "fear",
    "surprised": "surprise",
    "surprise": "surprise",
    "disgusted": "disgust",
    "disgust": "disgust",
    "neutral": "neutral",
    "peaceful": "peaceful",
    "powerful": "powerful",
}
SENT_ALIAS = {
    "positive": "positive",
    "neutral": "neutral",
    "negative": "negative",
}


def report_one(idx, tot, sample, g, p, text, tag, gold, pred):
    """
    评估时逐条打印一行，让人能实时看到「这一条金标是什么、模型答成什么」。

    终端第一行是给人看的，所以刻意压在一行内：
        [gen]  12/150 meld_538_7   金 pos/Joyful  预 pos/Joyful  OK  情感 75.0 情绪 58.3 | <模型原话前38字>
    情感/情绪那两个数是「到目前为止的滚动准确率」，不是这一轮的最终值 ——
    能看到它一路往上爬，比等一轮结束才知道结果直观得多。
    """
    def fmt(t):
        if t is None:
            return "?"
        sent, emo = t
        return f"{str(sent)[:3]}/{emo}"

    n = max(1, len(gold))
    acc_s = sum(1 for a, b in zip(gold, pred) if a[0] == b[0]) * 100.0 / n
    acc_e = sum(1 for a, b in zip(gold, pred) if a[1] == b[1]) * 100.0 / n

    if p is not None and g is not None:
        mark = "OK" if p == g else "XX"
    else:
        mark = tag or "??"

    gen = (text or "?").replace("\n", " ").replace("\r", " ")[:38]
    sid = (sample.get("id") or "?")[:16]
    print(
        f"[gen] {idx:3d}/{tot} {sid:<16} 金 {fmt(g):<13} 预 {fmt(p):<13} "
        f"{mark:<3} 情感 {acc_s:5.1f} 情绪 {acc_e:5.1f} | {gen}",
        flush=True,
    )


def parse_answer(text):
    """从自由文本里抽出 (sentiment, emotion)。

    返回 None 表示完全无法判定（该条计入 fails）。
    情绪缺失时返回 "unknown" 占位，既让 sklearn 能处理，又保证不会误判为答对。
    """
    if not text:
        return None
    # 模型偶尔会复读输入（"### input:\n<u1>speaker2: ..."），先截掉
    body = TRUNC_RE.split(text)[0].strip()
    if not body:
        return None

    sent = None
    for p in _SENT_PATTERNS:
        m = re.search(p, body, re.I)
        if m:
            sent = SENT_ALIAS.get(m.group(1).strip().lower())
            if sent:
                break

    no_emo = bool(_NO_EMO_RE.search(body))

    emo = None
    for p in _EMO_PATTERNS:
        m = re.search(p, body, re.I)
        if m:
            emo = EMO_ALIAS.get(m.group(1).strip().strip(".,;").lower())
            if emo:
                break

    # "is neutral and there is no clear emotion"：情感和情绪都按 neutral 记
    if no_emo:
        sent = sent or "neutral"
        emo = emo or "neutral"

    if sent is None:
        return None
    return sent, emo or "unknown"


def parse_gold(text):
    """同样逻辑解析标准答案，用于自检。"""
    return parse_answer(text)


class PerEpochERCCallback(TrainerCallback):
    """每轮结束跑一次生成式评估，把指标写进日志。"""

    def __init__(self, tokenizer, samples, data_args, trainer=None, max_new_tokens=48, tag="dev"):
        self.tokenizer = tokenizer
        self.samples = samples
        self.data_args = data_args
        self.trainer = trainer
        self.max_new_tokens = max_new_tokens
        self.tag = tag
        self.num_frames = data_args.num_frames or 8

    def _build_inputs(self, sample):
        """拼出「只有问题、没有答案」的 prompt，和训练时的 instruction 完全一致。"""
        conv = sample["conversations"]
        human = conv[0]["value"]
        images = []
        modal_token = None

        if sample.get("video"):
            modal_token = "<video>"
            # MELD 各 split 的视频编号都从 dia0 重新计数，dia19_utt22.mp4 在
            # videos_train 和 videos_dev 里都存在但内容完全不同。所以样本必须
            # 自带 video_dir 指向正确的 split 目录，否则会静默读到错视频。
            vdir = sample.get("video_dir") or self.data_args.data_folder
            path = os.path.join(vdir, sample["video"])
            frame = process_video(
                path,
                self.data_args.video_processor,
                aspect_ratio=self.data_args.image_aspect_ratio,
                num_frames=self.num_frames,
            )
            images.append((frame, "video"))
            human = modal_token + "\n" + human.replace(modal_token, "").strip()
        elif sample.get("image"):
            modal_token = "<image>"
            path = os.path.join(self.data_args.data_folder, sample["image"])
            frame = process_image(path, self.data_args.image_processor,
                                  aspect_ratio=self.data_args.image_aspect_ratio)
            images.append((frame, "image"))
            human = modal_token + "\n" + human.replace(modal_token, "").strip()
        elif self.data_args.is_multimodal:
            # 纯文本样本：训练时会被补一张全零图，这里保持一致
            images.append(
                (torch.zeros(3, self.data_args.image_size, self.data_args.image_size), "image")
            )

        message = [{"role": "user", "content": human}]
        text = self.tokenizer.apply_chat_template(
            message, tokenize=False, add_generation_prompt=True
        )
        ids = tokenizer_multimodal_token(
            text, self.tokenizer, modal_token, return_tensors="pt"
        )
        return ids.unsqueeze(0), images

    def _metrics(self, gold, pred):
        from sklearn.metrics import accuracy_score, f1_score

        ys = [g[0] for g in gold]
        ps = [p[0] for p in pred]
        ye = [g[1] for g in gold]
        pe = [p[1] for p in pred]
        return {
            "acc_sent": accuracy_score(ys, ps),
            "f1w_sent": f1_score(ys, ps, average="weighted", zero_division=0),
            "acc_emo": accuracy_score(ye, pe),
            "f1w_emo": f1_score(ye, pe, average="weighted", zero_division=0),
        }

    def on_epoch_end(self, args, state, control, **kwargs):
        # 注意：HF Trainer 调 on_epoch_end 时不传 model，只能从 trainer 上取。
        # 早期版本用 kwargs.get("model") 会永远拿到 None，导致评估静默跳过。
        model = kwargs.get("model", None)
        if model is None and self.trainer is not None:
            model = getattr(self.trainer, "model", None)
        if model is None:
            print("[eval] 拿不到模型引用，本轮跳过")
            return control
        try:
            self._run(model, state)
        except Exception:
            print("[eval] 本轮评估失败，训练继续：")
            traceback.print_exc()
        return control

    def _run(self, model, state):
        tok = self.tokenizer
        dev = next(model.parameters()).device
        old_cache = getattr(model.config, "use_cache", None)
        try:
            model.config.use_cache = True
        except Exception:
            pass
        model.eval()

        gold, pred, fails, refused, raw_samples = [], [], 0, 0, []
        srcs = []     # 与 gold/pred 平行，记录样本来源（meld / emorynlp）
        records = []  # 每条样本的模型原话，最后落盘供人眼核查
        # 逐条打印开关：EVAL_VERBOSE=0 可关掉（输出太多嫌吵时用）
        verbose = os.environ.get("EVAL_VERBOSE", "1") not in ("0", "false", "False")
        tot = len(self.samples)
        if verbose:
            print(f"\n[eval] ===== 第 {state.epoch:.0f} 轮评估开始，共 {tot} 条，逐条输出 =====", flush=True)
        with torch.no_grad():
            for idx, s in enumerate(self.samples, 1):
                try:
                    ids, images = self._build_inputs(s)
                except Exception:
                    fails += 1
                    if fails <= 2:
                        print("[eval] 构造输入失败：")
                        traceback.print_exc()
                    if verbose:
                        print(f"[gen] {idx:3d}/{tot} {(s.get('id') or '?')[:16]:<16} 构造输入失败", flush=True)
                    continue
                ids = ids.to(dev)
                # 注意 dtype：这里保持 float32，绝对不要手动转 bf16。
                # 训练时是 HF Trainer 的 bf16 autocast 兜住了类型，而且 bits=16
                # 时 train.py 不会把 mm_projector 转成 bf16（第 529 行只在
                # bits in [4,8] 时生效），所以 projector 权重一直是 fp32。
                # 一旦把输入硬转 bf16，进到 regnet 的 conv 就会炸：
                # "Input type (CUDABFloat16Type) and weight type (FloatTensor)"。
                images = [(t.to(device=dev), k) for t, k in images]
                attn = torch.ones_like(ids, device=dev)
                try:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        out = model.generate(
                            inputs=ids,
                            images=images,
                            attention_mask=attn,
                            max_new_tokens=self.max_new_tokens,
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=tok.pad_token_id or tok.eos_token_id,
                        )
                except Exception:
                    fails += 1
                    if fails <= 2:
                        print("[eval] generate 失败：")
                        traceback.print_exc()
                    records.append({"id": s.get("id"), "gen": None, "err": "generate_failed"})
                    if verbose:
                        print(f"[gen] {idx:3d}/{tot} {(s.get('id') or '?')[:16]:<16} 生成失败", flush=True)
                    continue
                # 解码：VideoLLaMA2 的 generate 走 inputs_embeds 分支，而 HF 在
                # 这种模式下只返回「新生成的 token」，不带输入前缀。如果照搬
                # 纯文本的 out[0][input_len:] 去切，会把整段结果切空，导致
                # 60/60 条全部解析失败。这里用长度判断兼容两种实现。
                gen = out[0]
                if gen.dim() > 1:
                    gen = gen[0]
                if gen.shape[0] > ids.shape[1]:
                    gen = gen[ids.shape[1]:]
                text = tok.decode(gen, skip_special_tokens=True)
                p = parse_answer(text)
                g = parse_gold(s["conversations"][-1]["value"])
                is_ref = bool(REFUSE_RE.search(text))
                if is_ref:
                    refused += 1
                if p is None or g is None:
                    fails += 1
                    if len(raw_samples) < 3:
                        raw_samples.append(text[:160].replace("\n", " "))
                    records.append({
                        "id": s.get("id"), "video": s.get("video"),
                        "gold": s["conversations"][-1]["value"],
                        "gen": text, "parsed": None, "err": "parse_miss",
                        "refuse": is_ref,
                    })
                    # 模型明确拒答（"it is difficult to determine"）意味着它没给出
                    # 答案，必须计入分母算作答错。否则分母缩小，准确率会虚高。
                    if g is not None and is_ref:
                        gold.append(g)
                        pred.append(("unknown", "unknown"))
                        srcs.append(s.get("source", "unknown"))
                    if verbose:
                        report_one(idx, tot, s, g, p, text,
                                   "拒答" if is_ref else "解析失败", gold, pred)
                    continue
                gold.append(g)
                pred.append(p)
                srcs.append(s.get("source", "unknown"))
                records.append({
                    "id": s.get("id"), "video": s.get("video"),
                    "source": s.get("source"),
                    "gold": s["conversations"][-1]["value"],
                    "gen": text,
                    "parsed": {"sentiment": p[0], "emotion": p[1]},
                    "ok": p == g, "refuse": is_ref,
                })
                if verbose:
                    report_one(idx, tot, s, g, p, text, "", gold, pred)

        model.train()
        if old_cache is not None:
            try:
                model.config.use_cache = old_cache
            except Exception:
                pass

        # 落盘：把这一轮每条样本的「模型原话 + 解析结果」存成 JSONL。
        # 只有指标看不出模型到底说了什么，留原文才能人眼核查，
        # 也能直接拿去当论文附录里的 case study。
        dump = os.environ.get("EVAL_DUMP", "")
        if dump and records:
            try:
                os.makedirs(os.path.dirname(dump) or ".", exist_ok=True)
                with open(dump, "a", encoding="utf-8") as f:
                    for r in records:
                        # state.epoch 是 float，第 1 轮末可能是 0.99，int() 会记成 0
                        r["epoch"] = round(state.epoch)
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                print(f"[eval] 生成明细 {len(records)} 条 -> {dump}")
            except Exception:
                print("[eval] 明细落盘失败：")
                traceback.print_exc()

        n = len(gold)
        if n == 0:
            print(f"[eval] epoch {state.epoch:.0f}: 无有效样本（失败 {fails}）")
            if raw_samples:
                print("  [诊断] 模型原始生成（解析未命中）：")
                for t in raw_samples:
                    print("   -", repr(t[:150]))
            return

        m = self._metrics(gold, pred)
        logs = {f"eval/{k}": round(float(v), 4) for k, v in m.items()}
        logs["eval/n"] = n
        logs["eval/fail"] = fails

        # 分数据集统计。论文 MELD 报 71.19、EmoryNLP 报 45.02，两者差 25 个点，
        # 混在一起算出来的数既对不上任何一张表，也看不出是哪边出了问题。
        per_src = {}
        for i, src in enumerate(srcs):
            per_src.setdefault(src, ([], []))
            per_src[src][0].append(gold[i])
            per_src[src][1].append(pred[i])
        src_metrics = {}
        for src, (g_, p_) in per_src.items():
            if len(g_) < 5:          # 样本太少算出来没意义，跳过
                continue
            src_metrics[src] = self._metrics(g_, p_)
            for k, v in src_metrics[src].items():
                logs[f"eval/{src}_{k}"] = round(float(v), 4)

        if self.trainer is not None:
            try:
                self.trainer.log(logs)
            except Exception:
                traceback.print_exc()

        print("\n" + "=" * 66)
        print(f"[eval] epoch {state.epoch:.0f} | 样本 {n} | 解析失败 {fails} | 拒答 {refused}")
        print("  %-10s 情感 acc %.4f  wF1 %.4f   |   情绪 acc %.4f  wF1 %.4f"
              % ("总体", m["acc_sent"], m["f1w_sent"], m["acc_emo"], m["f1w_emo"]))
        for src in sorted(src_metrics):
            sm = src_metrics[src]
            print("  %-10s 情感 acc %.4f  wF1 %.4f   |   情绪 acc %.4f  wF1 %.4f   (n=%d)"
                  % (src, sm["acc_sent"], sm["f1w_sent"],
                     sm["acc_emo"], sm["f1w_emo"], len(per_src[src][0])))
        if raw_samples:
            print("  生成样例:", raw_samples[0])
        print("=" * 66 + "\n")


def maybe_attach_erc_eval(trainer, tokenizer, data_args, training_args):
    """train.py 调用；没设 EVAL_JSON 就什么都不做。"""
    path = os.environ.get("EVAL_JSON", "")
    if not path or not os.path.exists(path):
        return
    if os.environ.get("EVAL_EVERY_EPOCH", "1") != "1":
        return

    samples = json.load(open(path, "r"))
    n = int(os.environ.get("EVAL_N", "0") or 0)
    if n > 0:
        samples = samples[:n]
    max_new = int(os.environ.get("EVAL_MAX_NEW_TOKENS", "48"))

    trainer.add_callback(
        PerEpochERCCallback(
            tokenizer, samples, data_args, trainer=trainer, max_new_tokens=max_new
        )
    )
    print(f"[eval] 已挂载每轮评估：{len(samples)} 条 <- {os.path.basename(path)}")
