#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DialogueMMT 复现 —— DDP（对话篇章结构解析）数据构造

支持两个数据源：
    Molweni  DP 版  data/raw/molweni/{train,dev,test}.json        （JSON 数组）
    STAC    语言学版 data/raw/s2s/.../data/stac/{train,dev,test}.json （JSONL）

原始字段：
    edus      : [{"speaker", "text", ...}]
    relations : [{"x": i, "y": j, "type": "Comment"}]   # y 依存于 x（0-based）

    两个数据集的标签名不一致，需要统一：
        Molweni  QAP                 <->  STAC  Question_answer_pair
        Molweni  Q-Elab              <->  STAC  Q_Elab
        （Alternation / Clarification_question 等其余标签同名）

输出：
    data/processed/ddp_{source}_{split}.json   分数据集
    data/processed/ddp_all_{split}.json        合并版（--merge）
    纯文本样本：不带 video / image 键，train.py 自动走无模态分支

依据（论文）：
    §3.4  每个话语前加 <ui>，同时充当 DDP 的实体节点
    Fig 6 输出是伪代码块：GraphName + entity_list + triple_list
    App C.3 STAC 里超过 20 轮的对话被删掉（整条丢弃，不截断）

用法：
    python build_ddp_data.py --self-test
    python build_ddp_data.py --out-dir ../data/processed --merge
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

# 统一后的 16 种 SDRT 关系（Asher et al. 2016），以 STAC 命名为准
LABEL_ALIAS = {
    "QAP": "Question_answer_pair",
    "Q-Elab": "Q_Elab",
    "Question-answer_pair": "Question_answer_pair",
    "Alternate": "Alternation",
}

SOURCES = {
    "molweni": "../data/raw/molweni",
    "stac": "../data/raw/s2s/Seq2Seq-DDP-main/data/stac",
}

HEADER = 'Now you are a good graph generator.'


def norm_label(t):
    t = (t or "").strip()
    return LABEL_ALIAS.get(t, t)


def load_dialogues(path):
    """兼容三种形态：JSON 数组 / JSONL / {"data":{"dialogues":[...]}}"""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    stripped = text.lstrip()
    if stripped.startswith("["):
        blob = json.loads(text) if stripped.count("\n") < 2 or stripped.rstrip().endswith("]") else None
        if blob is not None and isinstance(blob, list):
            return blob
    # JSONL：逐行解析
    rows, ok = [], True
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            ok = False
            break
    if ok and rows:
        return rows
    # 兜底：整体 JSON（MRC 版结构）
    blob = json.loads(text)
    if isinstance(blob, dict):
        return (blob.get("data") or {}).get("dialogues") or []
    return blob


def build_human(edus):
    lines = []
    for i, e in enumerate(edus, start=1):
        spk = (e.get("speaker") or "").strip() or "speaker"
        txt = (e.get("text") or "").strip().replace("\n", " ")
        lines.append(f'<u{i}>{spk}: "{txt}"')
    return (
        f"{HEADER}\n"
        f"### context:\n" + "\n".join(lines) + "\n"
        f"### input:\n"
        f"Please generate the discourse structure graph of the dialogue."
    )


def build_answer(n_utt, relations):
    ents = "; ".join(f"<u{i}>" for i in range(1, n_utt + 1))
    triples = [f'(<u{r["x"]+1}> -><u{r["y"]+1}>)[relation="{norm_label(r["type"])}"]'
               for r in relations]
    body = ";\n  ".join(triples)
    return (
        'GraphName="dialogue-structure"\n'
        "{\n"
        f"  entity_list = {ents}\n"
        f"  triple_list = [\n  {body}\n  ]\n"
        "}"
    )


def convert(dialogues, source, max_turns=20):
    out, stat = [], Counter()
    labels = Counter()
    for idx, d in enumerate(dialogues):
        edus = d.get("edus") or []
        n = len(edus)
        if n < 2:
            stat["drop_too_short"] += 1
            continue
        if n > max_turns:
            stat["drop_over_max_turns"] += 1   # App C.3
            continue
        kept = [r for r in (d.get("relations") or [])
                if isinstance(r.get("x"), int) and isinstance(r.get("y"), int)
                and 0 <= r["x"] < n and 0 <= r["y"] < n and r.get("type")]
        if not kept:
            stat["drop_no_relation"] += 1
            continue
        for r in kept:
            labels[norm_label(r["type"])] += 1
        out.append({
            "id": f"{source}_{d.get('id') or idx:0>5}",
            "source": source,
            "conversations": [
                {"from": "human", "value": build_human(edus)},
                {"from": "gpt", "value": build_answer(n, kept)},
            ],
        })
        stat["kept"] += 1
    return out, stat, labels


def self_test():
    demo = {
        "id": "t1",
        "edus": [
            {"speaker": "JuJuBee_", "text": "that i use between linux and windows"},
            {"speaker": "nit-wit", "text": "did you mount it with fstab ?"},
            {"speaker": "ikonia", "text": "it 's treated as a mount mask"},
            {"speaker": "JuJuBee_", "text": "ah that makes sense"},
        ],
        "relations": [
            {"x": 0, "y": 1, "type": "QAP"},          # 应归一为 Question_answer_pair
            {"x": 0, "y": 2, "type": "Comment"},
            {"x": 2, "y": 3, "type": "Q-Elab"},        # 应归一为 Q_Elab
            {"x": 9, "y": 0, "type": "Comment"},       # 越界，丢弃
        ],
    }
    samples, stat, labels = convert([demo], "selftest")
    assert len(samples) == 1, "自检失败：样本数不对"
    ans = samples[0]["conversations"][1]["value"]
    print("=== gpt ===")
    print(ans)
    assert ans.count("[relation=") == 3, "越界关系没有被丢弃"
    assert 'relation="Question_answer_pair"' in ans, "QAP 未归一"
    assert 'relation="Q_Elab"' in ans, "Q-Elab 未归一"
    nums = sorted({int(x) for x in re.findall(r"<u(\d+)>", ans)})
    assert nums == [1, 2, 3, 4], f"编号不连续: {nums}"
    print("\n自检通过：越界丢弃 / 标签归一 / 实体编号连续 / 格式符合 Fig 6")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="../data/processed")
    ap.add_argument("--sources", nargs="+", default=["molweni", "stac"])
    ap.add_argument("--molweni-dir", default=SOURCES["molweni"])
    ap.add_argument("--stac-dir", default=SOURCES["stac"])
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--merge", action="store_true", help="额外输出 ddp_all_{split}.json")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    dirs = {"molweni": args.molweni_dir, "stac": args.stac_dir}
    os.makedirs(args.out_dir, exist_ok=True)
    all_labels = Counter()

    for split in args.splits:
        merged = []
        print(f"\n########## {split} ##########")
        for src in args.sources:
            path = os.path.join(dirs[src], f"{split}.json")
            if not os.path.exists(path):
                print(f"[跳过] 找不到 {path}")
                continue
            dialogues = load_dialogues(path)
            samples, stat, labels = convert(dialogues, src, args.max_turns)
            total_rel = sum(s["conversations"][1]["value"].count("[relation=") for s in samples)
            out = os.path.join(args.out_dir, f"ddp_{src}_{split}.json")
            with open(out, "w", encoding="utf-8") as f:
                json.dump(samples, f, ensure_ascii=False, indent=1)
            print(f"{src:<8} {len(dialogues):>5} 段 -> {len(samples):>5} 条, "
                  f"{total_rel:>6} 条关系 | 丢弃 {dict(stat)}")
            all_labels.update(labels)
            merged.extend(samples)
        if args.merge and merged:
            mout = os.path.join(args.out_dir, f"ddp_all_{split}.json")
            with open(mout, "w", encoding="utf-8") as f:
                json.dump(merged, f, ensure_ascii=False, indent=1)
            print(f"合并 -> {mout}  ({len(merged)} 条)")

    if all_labels:
        print(f"\n统一后关系类型 {len(all_labels)} 种：")
        for k, v in all_labels.most_common():
            print(f"  {k:<28} {v}")


if __name__ == "__main__":
    main()
