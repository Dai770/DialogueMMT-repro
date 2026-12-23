#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把测试集转成评测脚本需要的 JSONL 模板：gold 从 gpt 答案里抽，response 留空待填。

这样评测不依赖额外标注文件——因为训练数据里 gpt 那一侧本来就是 gold。

用法：python make_pred_template.py --src ../data/processed/dialoguemmt_test.json \
                                  --dst ../data/processed/preds_template.jsonl
输出每行：
  {"id":..., "video":..., "prompt":..., "gold_sentiment":..., "gold_emotion":..., "response":""}
"""
import argparse
import json
import re

ANS = re.compile(
    r"sentiment label of the input is (\w+) and the emotion label is ([\w\-]+)", re.I)

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="../data/processed/dialoguemmt_test.json")
ap.add_argument("--dst", default="../data/processed/preds_template.jsonl")
a = ap.parse_args()

rows, bad = [], 0
for s in json.load(open(a.src, encoding="utf-8")):
    gpt = s["conversations"][-1]["value"]
    m = ANS.search(gpt)
    if not m:
        bad += 1
        continue
    rows.append({
        "id": s.get("id"),
        "source": s.get("source", ""),
        "video": s.get("video", ""),
        "prompt": s["conversations"][0]["value"],
        "gold_sentiment": m.group(1).lower(),
        "gold_emotion": m.group(2).lower(),
        "response": "",
    })

with open(a.dst, "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"{len(rows)} 行 -> {a.dst}；解析失败 {bad} 条")
