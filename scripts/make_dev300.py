#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从 dev 集分层抽样 300 条，作为每轮评估用的验证集。

为什么不直接用全量 dev：
  dev 共 2,063 条（meld 1,109 + emorynlp 954），生成式推理每条约 6 秒，
  一轮评估要 3.4 小时，3 轮下来比训练还久。抽 300 条后抽样误差约 ±2.8%，
  足够判断「这一轮是不是比上一轮好」。

为什么按 source × emotion 分层：
  MELD 和 EmoryNLP 的类别分布差很多，EmoryNLP 还有 Peaceful、Powerful
  这类 MELD 没有的类别。纯随机抽容易把少数类抽空，导致该类 F1 算不出来。
  分层能保证每个 (数据集, 情绪) 组合至少有 2 条。

为什么必须写 video_dir：
  MELD 各 split 的视频编号都从 dia0 重新计数，videos_train 和 videos_dev
  里都有 dia0_utt0.mp4 但内容完全不同。评估回调优先读样本自带的
  video_dir，不写就会静默回落到训练集目录，读到错的视频。

用法：
  python make_dev300.py --dev data/processed/dialoguemmt_dev.json \
                        --out data/processed/dialoguemmt_dev300.json
"""
import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict

EMO_RE = re.compile(r"emotion label is\s+([A-Za-z]+)", re.I)


def emo_of(sample):
    """从 gpt 侧的答案里抽情绪标签，用于分层。"""
    try:
        ans = sample["conversations"][-1]["value"]
    except (KeyError, IndexError):
        return "unknown"
    m = EMO_RE.search(ans)
    return m.group(1).lower() if m else "unknown"


def split_quota(keys, weights, total):
    """按权重把 total 拆成整数名额，余数给小数部分最大的那几个。"""
    raw = {k: total * weights[k] for k in keys}
    q = {k: int(raw[k]) for k in keys}
    left = total - sum(q.values())
    for k in sorted(keys, key=lambda x: -(raw[x] - int(raw[x])))[:left]:
        q[k] += 1
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--video-dir", default=None)
    args = ap.parse_args()

    random.seed(args.seed)
    with open(args.dev, encoding="utf-8") as f:
        dev = json.load(f)

    by_src = defaultdict(list)
    for s in dev:
        by_src[s.get("source", "unknown")].append(s)
    total = len(dev)

    quota = split_quota(sorted(by_src), {k: len(v) / total for k, v in by_src.items()}, args.n)

    picked = []
    for src in sorted(by_src):
        pool = by_src[src]
        k_src = quota[src]

        grp = defaultdict(list)
        for s in pool:
            grp[emo_of(s)].append(s)

        # 组内按比例分名额，每类至少 2 条
        sub = []
        for emo in sorted(grp):
            items = grp[emo]
            k = max(2, round(k_src * len(items) / len(pool)))
            k = min(k, len(items))
            sub += random.sample(items, k)

        # 名额对齐：多了随机删，少了从剩下的补
        if len(sub) > k_src:
            sub = random.sample(sub, k_src)
        elif len(sub) < k_src:
            chosen = {id(x) for x in sub}
            rest = [x for x in pool if id(x) not in chosen]
            sub += random.sample(rest, min(k_src - len(sub), len(rest)))

        picked += sub

    # 补 video_dir，否则评估时会去训练集目录找同名视频
    vdir = args.video_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.out)), "videos_dev")
    for s in picked:
        if s.get("video"):
            s["video_dir"] = vdir

    random.shuffle(picked)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(picked, f, ensure_ascii=False, indent=1)

    # ---- 报告 ----
    print("=" * 62)
    print("抽样完成：%d 条  <-  %s" % (len(picked), args.dev))
    print("输出：%s" % args.out)
    print("=" * 62)
    print("数据集分布：")
    for k, v in sorted(Counter(s.get("source", "?") for s in picked).items()):
        print("  %-10s %4d  (原集 %d)" % (k, v, len(by_src[k])))
    print("情绪分布：")
    for k, v in sorted(Counter(emo_of(s) for s in picked).items(),
                       key=lambda x: -x[1]):
        print("  %-14s %4d" % (k, v))

    # 视频路径自检：目录存在才查，避免在没挂数据的机器上误报
    n_vid = sum(1 for s in picked if s.get("video"))
    print("带视频样本：%d / %d" % (n_vid, len(picked)))
    if n_vid and os.path.isdir(vdir):
        miss = [s["video"] for s in picked
                if s.get("video") and not os.path.exists(os.path.join(vdir, s["video"]))]
        if miss:
            print("  [警告] %d 个视频在 %s 里找不到，例：%s"
                  % (len(miss), vdir, miss[:3]))
        else:
            print("  ✓ 全部视频都能在 %s 里找到" % vdir)
    elif n_vid:
        print("  [提示] 目录 %s 当前不可访问，跳过视频存在性检查" % vdir)


if __name__ == "__main__":
    main()
