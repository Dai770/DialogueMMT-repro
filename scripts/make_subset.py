#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从全量 ERC 训练集里分层抽一个子集，用于低成本基线训练。

为什么分层：直接 random.sample 会让 rare class（disgust 只占 1.5%）在某些子集里
剩不下几条，模型学不到，分数掉下来你还以为是自己数据构造错了。
这里按 (source × emotion) 分层，保持子集的数据分布与全量一致 —— 这样子集
就是一个"缩小版的全量"，跑出来的分数才有可比性。

用法（在服务器 /root/dmmt 下）：
    python make_subset.py --train /root/autodl-tmp/dmmt/data/dialoguemmt/dialoguemmt_train.json \
                          --n 3000 --seed 42

输出默认写在同一目录：dialoguemmt_train_sub3000.json
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

EMO_RE = re.compile(r"emotion label is\s+([A-Za-z]+)", re.I)
SENT_RE = re.compile(r"sentiment label of the input is\s+([A-Za-z]+)", re.I)

# 实测：batch 16 时每步 11.7 秒（A800，冒烟 300 条 5 轮实测）
SEC_PER_STEP = 11.7
BATCH = 16
PRICE_PER_HOUR = 8.3  # 元/小时，按之前全量估算反推


def label_of(sample):
    """从答案里抽出 (情绪, 极性)，抽不出来归到 unknown，不丢样本。"""
    try:
        ans = sample["conversations"][-1]["value"]
    except Exception:
        return "unknown", "unknown"
    m = EMO_RE.search(ans)
    emo = m.group(1).lower() if m else "unknown"
    m2 = SENT_RE.search(ans)
    sent = m2.group(1).lower() if m2 else "unknown"
    return emo, sent


def allocate(cells, n_target):
    """
    最大余数法：把 n_target 按各单元格占比分配，保证总数精确等于 n_target。
    cells: {(src, emo): 实际可用条数}
    返回 {(src, emo): 要抽多少条}
    """
    total = sum(cells.values())
    if n_target >= total:
        return dict(cells)

    exp = {k: n_target * v / total for k, v in cells.items()}
    quota = {k: int(v) for k, v in exp.items()}

    # 余数大的先补，补到总数够
    short = n_target - sum(quota.values())
    order = sorted(exp, key=lambda k: (exp[k] - quota[k]), reverse=True)
    for k in order:
        if short <= 0:
            break
        if quota[k] < cells[k]:
            quota[k] += 1
            short -= 1

    # 保底：只要这个格子在全集里有样本，子集里至少留 1 条
    # （否则 rare class 可能整类消失，评估时那一类永远预测不出来）
    for k, v in cells.items():
        if v > 0 and quota[k] == 0:
            quota[k] = 1

    # 保底可能导致总数略微超出，从配额最大的格子里往回削
    over = sum(quota.values()) - n_target
    if over > 0:
        for k in sorted(quota, key=lambda k: quota[k], reverse=True):
            if over <= 0:
                break
            cut = min(over, quota[k] - 1)  # 不削到 0
            if cut > 0:
                quota[k] -= cut
                over -= cut
    return quota


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="全量训练集 json")
    ap.add_argument("--n", type=int, default=3000, help="想要的总条数")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="输出路径，默认同目录 dialoguemmt_train_sub{N}.json")
    args = ap.parse_args()

    with open(args.train, encoding="utf-8") as f:
        data = json.load(f)
    print(f"[输入] {args.train}  共 {len(data)} 条")

    # 分桶
    buckets = defaultdict(list)
    for s in data:
        emo, _ = label_of(s)
        buckets[(s.get("source", "unknown"), emo)].append(s)

    cells = {k: len(v) for k, v in buckets.items()}
    quota = allocate(cells, args.n)

    rng = random.Random(args.seed)
    picked = []
    for k, q in quota.items():
        pool = buckets[k]
        picked.extend(rng.sample(pool, min(q, len(pool))))

    rng.shuffle(picked)  # 打散顺序，避免训练时同类样本扎堆

    out = args.out or os.path.join(
        os.path.dirname(os.path.abspath(args.train)), f"dialoguemmt_train_sub{args.n}.json"
    )
    with open(out, "w", encoding="utf-8") as f:
        json.dump(picked, f, ensure_ascii=False, indent=1)

    # ---- 报告 ----
    n = len(picked)
    src_cnt = Counter(s.get("source", "unknown") for s in picked)
    emo_cnt = Counter(label_of(s)[0] for s in picked)
    sent_cnt = Counter(label_of(s)[1] for s in picked)
    vid = len({s.get("video") for s in picked})

    print(f"\n[输出] {out}")
    print(f"  条数        {n}  （占全量 {n/len(data)*100:.1f}%）")
    print(f"  unique video {vid}")
    print(f"  数据集      {dict(src_cnt)}")
    print(f"  极性        {dict(sent_cnt)}")
    print("  情绪        按占比从高到低：")
    for k, v in emo_cnt.most_common():
        full = sum(1 for s in data if label_of(s)[0] == k)
        print(f"    {k:<10} {v:>5} 条   全量占比 {full/len(data)*100:5.1f}%  子集占比 {v/n*100:5.1f}%")

    # ---- 规模预估 ----
    for ep in (1, 2, 3):
        steps = n * ep // BATCH
        h = steps * SEC_PER_STEP / 3600
        print(f"\n  预估 {ep} 轮：{steps} 步 ≈ {h:.1f} 小时训练  + 评估 ≈ {ep*0.5:.1f} 小时"
              f"  ≈ {h*PRICE_PER_HOUR + ep*0.5*PRICE_PER_HOUR:.0f} 元")


if __name__ == "__main__":
    main()
