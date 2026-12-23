#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
看一眼构造好的训练数据长什么样。

15 MB 的 json 直接用编辑器打开会卡，这个脚本只打印你要的那几条。

用法：
    python show_sample.py                       # 随机一条 MELD、带上下文的
    python show_sample.py --id meld_538_7       # 按 id 精确查
    python show_sample.py --random 3            # 随机 3 条
    python show_sample.py --source emorynlp     # 只看 EmoryNLP
    python show_sample.py --list 538            # 列出 dia538 这条对话的所有句
    python show_sample.py --json                # 只输出纯 json，方便复制发给别人
"""
import argparse
import json
import os
import random
import sys

DEFAULT = "data/processed/dialoguemmt_train.json"


def ctx_lines(human):
    if "### context:" not in human:
        return []
    body = human.split("### context:")[1].split("### input:")[0]
    return [l for l in body.strip().split("\n") if l.strip()]


def show(s, as_json=False):
    if as_json:
        print(json.dumps(s, ensure_ascii=False, indent=1))
        return
    human = s["conversations"][0]["value"]
    gpt = s["conversations"][1]["value"]
    n_ctx = len(ctx_lines(human))

    print("=" * 74)
    print(f"id {s.get('id')}   source {s.get('source')}   video {s.get('video')}")
    print(f"上下文 {n_ctx} 条" + ("（对话开头，没有上下文）" if n_ctx == 0 else ""))
    print("=" * 74)
    print("--- human（模型看到的输入，原样）---")
    print(human)
    print("--- gpt（模型要学的答案）---")
    print(gpt)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=DEFAULT, help=f"数据文件，默认 {DEFAULT}")
    ap.add_argument("--id", default="", help="按 id 精确查，如 meld_538_7")
    ap.add_argument("--list", default="", help="列出某条对话全部句子，如 538")
    ap.add_argument("--source", default="", choices=["", "meld", "emorynlp"])
    ap.add_argument("--random", type=int, default=0, help="随机抽几条")
    ap.add_argument("--min-ctx", type=int, default=0, help="至少多少条上下文")
    ap.add_argument("--json", action="store_true", help="只输出纯 json")
    args = ap.parse_args()

    if not os.path.exists(args.file):
        # 服务器上路径不同，自动兜底
        alt = "/root/autodl-tmp/dmmt/data/dialoguemmt/" + os.path.basename(args.file)
        if os.path.exists(alt):
            args.file = alt
        else:
            print(f"[错误] 找不到 {args.file}")
            sys.exit(1)

    with open(args.file, encoding="utf-8") as f:
        data = json.load(f)

    if not args.json:
        print(f"[文件] {args.file}   共 {len(data)} 条\n", file=sys.stderr)

    # 按 id 精确查
    if args.id:
        for s in data:
            if s.get("id") == args.id:
                show(s, args.json)
                return
        print(f"[错误] 没有 id = {args.id} 的样本")
        sys.exit(1)

    # 列出某条对话的全部句子（看上下文怎么滑动最有用）
    if args.list:
        rows = [s for s in data if s.get("id", "").startswith(f"meld_{args.list}_")]
        rows.sort(key=lambda x: int(x["id"].rsplit("_", 1)[1]))
        if not rows:
            print(f"[错误] 没有 meld_{args.list}_* 的样本")
            sys.exit(1)
        print(f"对话 meld_{args.list} 共 {len(rows)} 句\n")
        for s in rows:
            human = s["conversations"][0]["value"]
            inp = human.split("### input:")[1].strip() if "### input:" in human else ""
            ans = s["conversations"][1]["value"]
            emo = ans.split("emotion label is")[-1].strip(" .") if "emotion label is" in ans else "?"
            print(f"  {s['id']:<14} ctx={len(ctx_lines(human)):>2}  {inp[:52]:<54} → {emo}")
        return

    # 过滤
    pool = data
    if args.source:
        pool = [s for s in pool if s.get("source") == args.source]
    if args.min_ctx:
        pool = [s for s in pool if len(ctx_lines(s["conversations"][0]["value"])) >= args.min_ctx]
    if not pool:
        print("[错误] 过滤后没有样本")
        sys.exit(1)

    n = args.random or 1
    picks = random.sample(pool, min(n, len(pool)))
    for s in picks:
        show(s, args.json)


if __name__ == "__main__":
    main()
