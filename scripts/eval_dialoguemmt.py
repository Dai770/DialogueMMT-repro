#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DialogueMMT 生成式输出的评测脚本。

论文 4.3：报告 accuracy、weighted-F1，另报 per-class F1 与 macro-F1。
模型输出是自然语言（Figure 6）：
  "Based on the video and context, the sentiment label of the input is
   negative and the emotion label is fear."
所以用正则抽标签，再与 gold 对齐。VideoLLaMA2 自带评测全是视频 QA，
没有 ERC 评测，这部分必须自己写。

输入 JSONL，每行至少包含：
  {"gold_emotion": "fear", "response": "...模型生成文本...",
   "gold_sentiment": "negative"}   # gold_sentiment 可选

用法：
  python eval_dialoguemmt.py --pred preds.jsonl --dataset MELD
"""

import argparse
import json
import re
from collections import Counter

from sklearn.metrics import accuracy_score, f1_score, classification_report

# 对应 Figure 6 的固定句式；模型措辞有偏差时在这里加备选模式
PATTERNS = [
    re.compile(
        r"sentiment label of the input is\s*['\"]?(\w+)['\"]?"
        r".*?emotion label is\s*['\"]?([\w\-]+)['\"]?",
        re.I | re.S,
    ),
    re.compile(
        r"sentiment[:\s]+['\"]?(\w+)['\"]?.*?emotion[:\s]+['\"]?([\w\-]+)['\"]?",
        re.I | re.S,
    ),
]

# 论文 Table 2 的复现目标（Acc / weighted-F1），仅用于对照打印
TARGETS = {
    "MELD": (71.19, 70.66),
    "EmoryNLP": (45.02, 40.36),
    "IEMOCAP": (72.58, 72.71),
}


def parse_response(text: str):
    for pat in PATTERNS:
        m = pat.search(text or "")
        if m:
            return m.group(1).strip().lower(), m.group(2).strip().lower()
    return None, None


def normalize(label):
    return str(label).strip().lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="模型预测 JSONL")
    ap.add_argument("--dataset", choices=list(TARGETS), default="MELD")
    args = ap.parse_args()

    gold_e, pred_e, gold_s, pred_s, failed = [], [], [], [], 0
    with open(args.pred, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            s, e = parse_response(rec.get("response", ""))
            if e is None:
                failed += 1
                # 解析失败不能静默丢弃，按一个特殊错误类计入，避免虚高
                e = "__parse_failed__"
            gold_e.append(normalize(rec["gold_emotion"]))
            pred_e.append(e)
            if rec.get("gold_sentiment") is not None:
                gold_s.append(normalize(rec["gold_sentiment"]))
                pred_s.append(s if s else "__parse_failed__")

    total = len(gold_e)
    labels = sorted(set(gold_e) | set(pred_e))
    print(f"样本数 {total}，标签解析失败 {failed} 条 ({failed / max(total, 1):.2%})")
    print("\n[情绪分类 emotion]")
    print(f"  accuracy     = {accuracy_score(gold_e, pred_e) * 100:.2f}")
    print(f"  weighted-F1  = {f1_score(gold_e, pred_e, average='weighted', zero_division=0) * 100:.2f}")
    print(f"  macro-F1     = {f1_score(gold_e, pred_e, average='macro', zero_division=0) * 100:.2f}")
    print("\n" + classification_report(gold_e, pred_e, labels=labels, zero_division=0))

    if gold_s:
        print("[情感极性 sentiment 3-cls]")
        print(f"  accuracy     = {accuracy_score(gold_s, pred_s) * 100:.2f}")
        print(f"  weighted-F1  = {f1_score(gold_s, pred_s, average='weighted', zero_division=0) * 100:.2f}")

    acc_t, f1_t = TARGETS[args.dataset]
    print(f"\n论文 Table 2 目标（{args.dataset}）: Acc {acc_t:.2f} / w-F1 {f1_t:.2f}")
    print("提示：解析失败率若偏高，说明模型没学会 Figure 6 的固定句式，"
          "应先修 instruction/response 模板，而不是调超参。")
    print("预测标签分布:", dict(Counter(pred_e)))


if __name__ == "__main__":
    main()
