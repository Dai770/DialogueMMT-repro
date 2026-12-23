#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DialogueMMT 本地 baseline：纯 Python，零依赖，CPU 几分钟出结果。

用途是给复现**建参照系**，不是复现本身：
  论文 MELD 7 类 Acc/w-F1 = 71.19 / 70.66。先看纯文本能到多少，
  才知道多模态 + 上下文到底贡献了几个点。

为什么用 Bernoulli 而不是 Multinomial：
  Multinomial 按词频累加，20 轮上下文有几倍于目标句的 token，
  会把目标句信号淹没（实测 Acc 从 57.6 掉到 31.8，是词袋缺陷不是数据问题）。
  Bernoulli 只看「出现过没有」，并对全词表补未出现项的常数项，
  长度不再主导，上下文的影响才能被正确测出来。

用法：
    python baseline_text_nb.py
    python baseline_text_nb.py --dataset MELD
    python baseline_text_nb.py --task sentiment
"""
import json
import re
import math
import sys
import os
from collections import Counter, defaultdict

# ---------------------------------------------------------------- 数据解析

RE_SENT = re.compile(r"sentiment label of the input is\s+([A-Za-z]+)", re.I)
RE_EMO = re.compile(r"emotion label is\s+([A-Za-z]+)", re.I)
RE_INPUT = re.compile(r"###\s*input:\s*(.*?)\s*$", re.S | re.I)
RE_CTX = re.compile(r"###\s*context:\s*(.*?)(?=###\s*input:|$)", re.S | re.I)
RE_UTT = re.compile(r"<u(\d+)>\s*(.*?)(?=<u\d+>|$)", re.S)
RE_SPK = re.compile(r"speaker\d+\s*:", re.I)
TOKEN_RE = re.compile(r"[a-z0-9']+|[!?]")


def parse_sample(s):
    """返回 (target, ctx_turns, sentiment, emotion)"""
    human = s["conversations"][0]["value"]
    gpt = s["conversations"][1]["value"]

    m = RE_INPUT.search(human)
    target = re.sub(r"<u\d+>", " ", m.group(1) if m else "")
    target = RE_SPK.sub(" ", target).strip()

    c = RE_CTX.search(human)
    ctx_raw = c.group(1) if c else ""
    turns = [RE_SPK.sub(" ", t).strip() for _, t in RE_UTT.findall(ctx_raw)]

    ms, me = RE_SENT.search(gpt), RE_EMO.search(gpt)
    return (target, turns,
            ms.group(1).lower() if ms else None,
            me.group(1) if me else None)


def tok(text):
    return TOKEN_RE.findall(text.lower())


# ---------------------------------------------------------------- 两个 NB 变体

class BernoulliNB:
    """二值特征朴素贝叶斯，对长度不敏感。"""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, docs, labels):
        self.classes_ = sorted(set(labels))
        n_c = Counter(labels)
        df = defaultdict(Counter)
        vocab = set()
        for d, y in zip(docs, labels):
            for w in set(d):
                df[y][w] += 1
                vocab.add(w)
        self.vocab_ = vocab
        self.p_, self.const_ = {}, {}
        for c in self.classes_:
            n = n_c[c]
            denom = n + 2 * self.alpha
            pc = {w: (df[c][w] + self.alpha) / denom for w in vocab}
            self.p_[c] = pc
            self.const_[c] = sum(math.log1p(-p) for p in pc.values())
        self.logprior_ = {c: math.log(n_c[c] / len(labels)) for c in self.classes_}
        return self

    def predict(self, docs):
        out = []
        for d in docs:
            ws = set(d) & self.vocab_
            best, best_s = self.classes_[0], float("-inf")
            for c in self.classes_:
                s = self.logprior_[c] + self.const_[c]
                pc = self.p_[c]
                for w in ws:
                    p = pc[w]
                    s += math.log(p) - math.log1p(-p)
                if s > best_s:
                    best, best_s = c, s
            out.append(best)
        return out


class MultinomialNB:
    """词频版，作对照用。"""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, docs, labels):
        self.classes_ = sorted(set(labels))
        prior = Counter(labels)
        wc = defaultdict(Counter)
        vocab = set()
        for d, y in zip(docs, labels):
            for w in d:
                wc[y][w] += 1
                vocab.add(w)
        V = len(vocab)
        self.wc_ = wc
        self.total_ = {c: sum(wc[c].values()) + self.alpha * V for c in self.classes_}
        self.logprior_ = {c: math.log(prior[c] / len(labels)) for c in self.classes_}
        return self

    def predict(self, docs):
        out = []
        for d in docs:
            best, best_s = self.classes_[0], float("-inf")
            for c in self.classes_:
                s = self.logprior_[c]
                cnt, total = self.wc_[c], self.total_[c]
                for w in d:
                    s += math.log((cnt[w] + self.alpha) / total)
                if s > best_s:
                    best, best_s = c, s
            out.append(best)
        return out


# ---------------------------------------------------------------- 指标

def _f1(gold, pred, lb):
    tp = sum(1 for g, p in zip(gold, pred) if g == lb and p == lb)
    fp = sum(1 for g, p in zip(gold, pred) if g != lb and p == lb)
    fn = sum(1 for g, p in zip(gold, pred) if g == lb and p != lb)
    if tp == 0:
        return 0.0, sum(1 for g in gold if g == lb)
    pr, rc = tp / (tp + fp), tp / (tp + fn)
    return 2 * pr * rc / (pr + rc), sum(1 for g in gold if g == lb)


def metrics(gold, pred):
    acc = sum(1 for g, p in zip(gold, pred) if g == p) / len(gold)
    f1s, wsum = [], 0.0
    for lb in sorted(set(gold)):
        f, sup = _f1(gold, pred, lb)
        f1s.append(f)
        wsum += f * sup
    return acc, sum(f1s) / len(f1s), wsum / len(gold)


# ---------------------------------------------------------------- 主流程

def feature_sets(target, turns):
    return {
        "仅目标话语": target,
        "仅上下文(全)": " ".join(turns),
        "仅上下文(近3轮)": " ".join(turns[-3:]),
        "目标+上下文(近3轮)": target + " " + " ".join(turns[-3:]),
        "目标+上下文(全)": target + " " + " ".join(turns),
    }


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def run_dataset(name, base, task):
    tr_all = load(os.path.join(base, "dialoguemmt_train.json"))
    te_all = load(os.path.join(base, "dialoguemmt_test.json"))
    key = name.lower()
    tr_all = [x for x in tr_all if x.get("source", "").lower() == key]
    te_all = [x for x in te_all if x.get("source", "").lower() == key]

    def prep(rows):
        out = []
        for s in rows:
            t, turns, sent, emo = parse_sample(s)
            y = emo if task == "emotion" else sent
            if y is None:
                continue
            out.append((t, turns, y))
        return out

    tr, te = prep(tr_all), prep(te_all)
    if not tr or not te:
        print(f"  [{name}] 无数据")
        return None

    print(f"\n{'='*78}")
    print(f"{name}  |  {task}  |  训练 {len(tr):,} / 测试 {len(te):,}  |  "
          f"{len({y for _,_,y in tr})} 类")
    print(f"{'='*78}")
    print(f"{'特征配置':<22}{'Bernoulli Acc':>14}{'w-F1':>9}   {'Multinomial Acc':>16}{'w-F1':>9}")

    ytr = [y for _, _, y in tr]
    yte = [y for _, _, y in te]
    names = list(feature_sets(*tr[0][:2]).keys())
    res = {}

    for nm in names:
        Xtr = [tok(feature_sets(t, cc)[nm]) for t, cc, _ in tr]
        Xte = [tok(feature_sets(t, cc)[nm]) for t, cc, _ in te]

        pb = BernoulliNB().fit(Xtr, ytr).predict(Xte)
        ab, _, wb = metrics(yte, pb)

        pm = MultinomialNB().fit(Xtr, ytr).predict(Xte)
        am, _, wm = metrics(yte, pm)

        res[nm] = ab
        print(f"{nm:<22}{ab*100:>13.2f}%{wb*100:>8.2f}%   {am*100:>15.2f}%{wm*100:>8.2f}%")

    base_acc = res["仅目标话语"]
    both = max(res["目标+上下文(近3轮)"], res["目标+上下文(全)"])
    print(f"\n  上下文净贡献（Bernoulli）：仅目标 {base_acc*100:.2f}%  "
          f"→ 目标+上下文 {both*100:.2f}%  ({(both-base_acc)*100:+.2f})")
    return res


def main():
    args = sys.argv[1:]
    only, task = None, "emotion"
    for i, a in enumerate(args):
        if a == "--dataset" and i + 1 < len(args):
            only = args[i + 1]
        if a == "--task" and i + 1 < len(args):
            task = args[i + 1]

    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                        "data", "processed")
    paper_num = {"MELD": (71.19, 70.66), "EmoryNLP": (45.02, 40.36)}

    all_res = {}
    for name in ["MELD", "EmoryNLP"]:
        if only and only.lower() not in name.lower():
            continue
        r = run_dataset(name, base, task)
        if r:
            all_res[name] = r

    print(f"\n{'='*78}")
    print(f"对照论文表 5（{task}，7 分类）")
    print(f"{'='*78}")
    print(f"{'数据集':<12}{'论文 Acc':>10}{'论文 w-F1':>11}{'NB 最优 Acc':>13}{'差距':>10}")
    for name, r in all_res.items():
        best = max(r.values())
        pa, pw = paper_num[name]
        print(f"{name:<12}{pa:>9.2f}%{pw:>10.2f}%{best*100:>12.2f}%{(pa-best*100):>9.2f}")
    print("\n注：各数据集独立训测的纯文本结果，不含视觉，也不含预训练知识。")
    print("    差距 = 论文数字 − baseline，代表「大模型 + 上下文建模 + 视觉」的总增益。")


if __name__ == "__main__":
    main()
