#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DialogueMMT 复现 —— token 长度体检（不需要 GPU）

作用：
    用 Mistral-7B-Instruct-v0.2 的 tokenizer，按 VideoLLaMA2 的真实对话模板
    还原每条训练样本的 token 数，算出 max_len=2048 够不够。

为什么要做：
    论文只给了 max_len=2048 和 8 帧，没报截断率。
    如果我们的样本大量超过 2048，训出来的数字不可能对上表 2。

模板依据：
    videollama2/conversation.py: conv_mistral (default_conversation)
        [INST] <<SYS>>\n{system}\n<</SYS>>\n\n{human} [/INST] {gpt} </s>
    videollama2/mm_utils.py: tokenizer_multimodal_token
        "<video>" 分词时替换成 1 个特殊 token，训练时再展开成视觉 token

用法：
    python check_token_budget.py --data-dir ../data/processed
    python check_token_budget.py --data-dir ../data/processed --visual-tokens 64 128 256
"""
import argparse
import json
import os
import sys
from collections import defaultdict

# 模板原文，见 videollama2/conversation.py:446
SYSTEM = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)
MAX_LEN = 2048


def build_prompt(human: str, gpt: str) -> str:
    """按 conv_mistral 的 LLAMA2 分支拼完整 prompt。"""
    return f"[INST] <<SYS>>\n{SYSTEM}\n<</SYS>>\n\n{human} [/INST] {gpt} </s>"


def load_tokenizer():
    from transformers import AutoTokenizer
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    name = "mistralai/Mistral-7B-Instruct-v0.2"
    try:
        tok = AutoTokenizer.from_pretrained(name, use_fast=True)
        return tok, name
    except Exception as e:
        print(f"[警告] 无法加载 {name}: {e}", file=sys.stderr)
        print("[提示] 可先执行: export HF_ENDPOINT=https://hf-mirror.com", file=sys.stderr)
        return None, name


def pct(sorted_vals, p):
    if not sorted_vals:
        return 0
    k = (len(sorted_vals) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../data/processed")
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    ap.add_argument("--visual-tokens", nargs="+", type=int, default=[0, 64, 128, 256, 512])
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    args = ap.parse_args()

    tok, tok_name = load_tokenizer()
    if tok is None:
        sys.exit(2)
    print(f"tokenizer: {tok_name}")
    print(f"max_len  : {args.max_len}")
    print(f"模板     : [INST] <<SYS>>...<</SYS>>\n\n{{human}} [/INST] {{gpt}} </s>\n")

    for split in args.splits:
        path = os.path.join(args.data_dir, f"dialoguemmt_{split}.json")
        if not os.path.exists(path):
            print(f"[跳过] 找不到 {path}")
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        lens = []
        by_src = defaultdict(list)
        empties = 0
        for s in data:
            conv = s.get("conversations", [])
            if len(conv) < 2:
                empties += 1
                continue
            human, gpt = conv[0]["value"], conv[1]["value"]
            ids = tok(build_prompt(human, gpt), add_special_tokens=False)["input_ids"]
            n = len(ids)
            lens.append(n)
            by_src[s.get("source", "?")].append(n)

        lens.sort()
        print(f"===== {split}  ({len(lens)} 条, 缺字段 {empties} 条) =====")
        print(f"  token 数  中位 {pct(lens,50):.0f} | P90 {pct(lens,90):.0f} | "
              f"P95 {pct(lens,95):.0f} | P99 {pct(lens,99):.0f} | 最大 {lens[-1]}")
        for src, v in sorted(by_src.items()):
            v.sort()
            print(f"    {src:<10} n={len(v):<6} 中位 {pct(v,50):.0f}  最大 {v[-1]}")

        print("  按视觉 token 数推算截断率:")
        for vt in args.visual_tokens:
            budget = args.max_len - vt
            over = sum(1 for n in lens if n > budget)
            rate = over / len(lens) * 100 if lens else 0
            flag = "" if rate < 1 else ("  <-- 注意" if rate < 10 else "  <-- 严重")
            print(f"    视觉 {vt:>4} tokens | 文本预算 {budget:>4} | 超长 {over:>6} 条 ({rate:5.2f}%){flag}")
        print()


if __name__ == "__main__":
    main()
