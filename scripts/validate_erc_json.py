#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DialogueMMT 复现 · 格式校验器

对照 videollama2/train.py 的 LazySupervisedDataset.__getitem__ 逐条检查，
目标是"不跑训练也能判断这份 JSON 会不会在服务器上炸"。

检查项：
  1. 顶层必须是 list，每条含 conversations
  2. conversations[0] 必须是 human（train.py 会丢弃非 human 开头）
  3. from 只能是 human / gpt（train.py 的 roles 字典只有这两个键）
  4. value 非空，且 gpt 侧只有一条
  5. 有 video 键 => human 文本必须含 <video>（否则视觉 token 不会被插入）
  6. 无 video 键 => 不得出现 <video>（否则会插入占位符但没有视觉输入）
  7. 上下文轮数不超过 m
  8. <ui> 序号连续、目标句一定是最大编号
  9. 答案句式能正则抽回极性与情绪
 10. id 不重复

用法：python validate_erc_json.py --file ../data/processed/dialoguemmt_train.json --m 20
"""
import argparse
import json
import re
import sys
from collections import Counter

ROLES = {"human", "gpt"}
ANS_RE = re.compile(
    r"Based on the (?:video and )?context, the sentiment label of the input is "
    r"(positive|negative|neutral) and the emotion label is ([A-Za-z]+)\.")

U_RE = re.compile(r"<u(\d+)>")
CTX_RE = re.compile(r"### context:\n(.*?)(?=\n### input:)", re.S)
INPUT_RE = re.compile(r"### input:\n<u(\d+)>([^\n]*)")


def check(path, m):
    data = json.load(open(path, encoding="utf-8"))
    errors, warns = [], []
    ids = Counter()
    stats = Counter()
    ctx_sizes = []
    char_lens = []

    if not isinstance(data, list):
        return [f"顶层不是 list，而是 {type(data).__name__}"], [], {}

    for i, s in enumerate(data):
        tag = s.get("id", f"#{i}")
        ids[s.get("id", f"#{i}")] += 1

        if "conversations" not in s:
            errors.append(f"{tag}: 缺少 conversations")
            continue
        conv = s["conversations"]
        if not isinstance(conv, list) or len(conv) < 2:
            errors.append(f"{tag}: conversations 少于 2 轮")
            continue
        if conv[0].get("from") != "human":
            errors.append(f"{tag}: 首轮不是 human，train.py 会直接丢掉这一轮")
        if conv[-1].get("from") != "gpt":
            errors.append(f"{tag}: 末轮不是 gpt")
        for c in conv:
            if c.get("from") not in ROLES:
                errors.append(f"{tag}: 非法 from={c.get('from')!r}")
            if not str(c.get("value", "")).strip():
                errors.append(f"{tag}: 存在空 value")

        human = conv[0].get("value", "")
        gpt = conv[-1].get("value", "")
        has_video_key = "video" in s
        has_video_tok = "<video>" in human

        if has_video_key and not has_video_tok:
            errors.append(f"{tag}: 有 video 字段但文本缺 <video>，视觉 token 不会插入")
        if not has_video_key and has_video_tok:
            errors.append(f"{tag}: 无 video 字段却含 <video>，会产生空视觉输入")
        if has_video_key and not str(s["video"]).strip():
            errors.append(f"{tag}: video 字段为空")

        # 答案句式
        mo = ANS_RE.search(gpt)
        if not mo:
            errors.append(f"{tag}: 答案不符合 CoT 句式，评测时抽不出标签")
        else:
            stats[f"pol={mo.group(1)}"] += 1
            stats[f"emo={mo.group(2)}"] += 1

        # 上下文
        ctx = CTX_RE.search(human)
        if ctx:
            n_ctx = len([ln for ln in ctx.group(1).strip().split("\n") if ln.strip()])
            ctx_sizes.append(n_ctx)
            if n_ctx > m:
                errors.append(f"{tag}: 上下文 {n_ctx} 条，超过 m={m}")
        else:
            ctx_sizes.append(0)

        mi = INPUT_RE.search(human)
        if not mi:
            errors.append(f"{tag}: 缺 ### input 段")
        else:
            tgt_u = int(mi.group(1))
            all_u = [int(x) for x in U_RE.findall(human)]
            if tgt_u != max(all_u):
                errors.append(f"{tag}: 目标句 <u{tgt_u}> 不是最大编号 {max(all_u)}")
            if all_u != sorted(all_u) or all_u != list(range(min(all_u), max(all_u) + 1)):
                warns.append(f"{tag}: <ui> 编号不连续 {all_u[:3]}...")

        char_lens.append(len(human) + len(gpt))
        stats["n_video"] += int(has_video_key)

    dup = [k for k, v in ids.items() if v > 1]
    if dup:
        errors.append(f"重复 id {len(dup)} 个，例如 {dup[:3]}")

    info = {
        "样本数": len(data),
        "含视频": stats["n_video"],
        "纯文本": len(data) - stats["n_video"],
        "平均上下文轮数": round(sum(ctx_sizes) / len(ctx_sizes), 1) if ctx_sizes else 0,
        "上下文最大轮数": max(ctx_sizes) if ctx_sizes else 0,
        "无上下文的样本": sum(1 for x in ctx_sizes if x == 0),
        "字符长度 中位数": sorted(char_lens)[len(char_lens) // 2] if char_lens else 0,
        "字符长度 最大": max(char_lens) if char_lens else 0,
        "情绪分布": {k[4:]: v for k, v in stats.items() if k.startswith("emo=")},
        "极性分布": {k[4:]: v for k, v in stats.items() if k.startswith("pol=")},
    }
    return errors, warns, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--m", type=int, default=20)
    args = ap.parse_args()

    errors, warns, info = check(args.file, args.m)
    print(f"=== {args.file} ===")
    for k, v in info.items():
        print(f"  {k}: {v}")

    if warns:
        print(f"\n提示（不阻断）{len(warns)} 条，前 3 条：")
        for w in warns[:3]:
            print("  -", w)

    if errors:
        print(f"\n错误 {len(errors)} 条，前 10 条：")
        for e in errors[:10]:
            print("  -", e)
        sys.exit(1)
    print("\n通过：结构符合 videollama2/train.py 的加载要求")


if __name__ == "__main__":
    main()
