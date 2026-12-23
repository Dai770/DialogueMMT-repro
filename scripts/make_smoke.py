#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从全量训练集里等距抽 N 条做冒烟测试，保证视频样本和纯文本样本都覆盖。

用法：python make_smoke.py --src ../data/processed/dialoguemmt_train.json \
                          --dst ../data/processed/dialoguemmt_smoke.json --n 60
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="../data/processed/dialoguemmt_train.json")
ap.add_argument("--dst", default="../data/processed/dialoguemmt_smoke.json")
ap.add_argument("--n", type=int, default=60)
a = ap.parse_args()

data = json.load(open(a.src, encoding="utf-8"))
step = max(len(data) // a.n, 1)
picked = data[::step][:a.n]
json.dump(picked, open(a.dst, "w", encoding="utf-8"), ensure_ascii=False)

n_v = sum(1 for s in picked if "video" in s)
print(f"{len(picked)} 条 -> {a.dst}  (含视频 {n_v}, 纯文本 {len(picked) - n_v})")
