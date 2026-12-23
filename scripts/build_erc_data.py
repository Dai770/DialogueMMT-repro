#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DialogueMMT 复现 · 第一步：把 ERC 原始标注构造成 VideoLLaMA2 的指令微调格式。

依据：
  - 数据格式：VideoLLaMA2 videollama2/train.py 的 LazySupervisedDataset
      必须字段：conversations = [{"from":"human","value":...},{"from":"gpt","value":...}]
      可选字段：video（文件名，相对 --data_folder）或 image
      模态占位符：<video> / <image> 必须写在 human 文本里，否则不会被替换成视觉 token
  - 上下文构造：论文 §3.4 公式 (4) begin = Max(cur_turn - m, 0)，m 默认 20
  - 编号：<u{i}> 为对话内全局序号（从 1 开始），不是窗口内序号
  - 答案格式：Figure 6 的单句 CoT，"先极性后情绪"

论文没公开的部分（本脚本按最合理推断实现，见各常量注释）：
  1. 完整标签映射表：仅给出 Joy/Happy/Joyful -> Joyful、Anger/Angry/Mad -> Angry 两组。
     本脚本据 Figure 4 的 11 个类别反推，Scared 归入 Fear。
  2. 无 Sentiment 列的数据集（EmoryNLP / IEMOCAP）的极性如何派生：见 POLARITY_FALLBACK。
  3. 指令措辞：论文只给了两段 persona 开场白，任务句为自拟。

用法：
  python build_erc_data.py --raw-dir ../data/raw --out-dir ../data/processed
  python build_erc_data.py --raw-dir ../data/raw --out-dir ../data/processed --limit 200
"""
import argparse
import csv
import json
import os
import re
from collections import Counter, OrderedDict, defaultdict

# ---------------------------------------------------------------- 标签映射
# MELD 原始 7 类
MELD_MAP = {
    "neutral": "Neutral",
    "joy": "Joyful",
    "sadness": "Sad",
    "anger": "Angry",
    "surprise": "Surprise",
    "fear": "Fear",
    "disgust": "Disgust",
}
# EmoryNLP 原始 7 类。注意它用的是 Mad 而不是 Angry、Scared 而不是 Fear，
# 这正是论文 "Anger/Angry/Mad -> Angry" 里 Mad 的来源。
EMORY_MAP = {
    "Neutral": "Neutral",
    "Joyful": "Joyful",
    "Sad": "Sad",
    "Mad": "Angry",
    "Scared": "Fear",
    "Peaceful": "Peaceful",
    "Powerful": "Powerful",
}
# IEMOCAP 原始 6 类
IEMOCAP_MAP = {
    "neutral": "Neutral",
    "happy": "Joyful",
    "sad": "Sad",
    "angry": "Angry",
    "excited": "Excited",
    "frustrated": "Frustrated",
}

# 统一后的 11 类，与论文 Figure 4 横轴完全一致
UNIFIED = ["Neutral", "Joyful", "Sad", "Surprise", "Fear",
           "Disgust", "Angry", "Powerful", "Peaceful", "Excited", "Frustrated"]

# MELD 自带 Sentiment 列，直接用 gold；另外两个数据集没有极性标注，
# 按情绪到极性的常规约定派生（论文未说明，这里是推断）。
POLARITY_FALLBACK = {
    "Neutral": "neutral",
    "Joyful": "positive",
    "Excited": "positive",
    "Sad": "negative",
    "Angry": "negative",
    "Fear": "negative",
    "Disgust": "negative",
    "Frustrated": "negative",
    # Peaceful / Powerful / Surprise 语义上可正可负，归中性最保守
    "Peaceful": "neutral",
    "Powerful": "neutral",
    "Surprise": "neutral",
}

PERSONA = "Now you are an expert of sentiment and emotional analysis."
TASK_LINE = ("Based on the video and context, please identify the sentiment polarity "
             "and the emotion of the input utterance.")
TASK_LINE_TEXT_ONLY = ("Based on the context, please identify the sentiment polarity "
                       "and the emotion of the input utterance.")


def answer(polarity, emotion, has_video=True):
    head = "Based on the video and context" if has_video else "Based on the context"
    return f"{head}, the sentiment label of the input is {polarity} and the emotion label is {emotion}."


# ---------------------------------------------------------------- 工具函数
def clean_emory_speaker(raw):
    """EmoryNLP 的 Speaker 形如 \"['Monica Geller']\"，需要取出人名。"""
    raw = (raw or "").strip()
    names = re.findall(r"[\"']([^\"']+)[\"']", raw)
    return names[0].strip() if names else raw.strip("[]'\" ")


def anonymize(speakers):
    """按首次出现顺序把说话人映射成 speaker1..speakerN，与论文 §3.4 示例一致。
    返回与原列表等长的映射后列表。"""
    order = OrderedDict()
    out = []
    for sp in speakers:
        if sp not in order:
            order[sp] = f"speaker{len(order) + 1}"
        out.append(order[sp])
    return out


def build_human_text(utts, target_idx, m, speaker_style, has_video):
    """按公式 (4) 取窗口并拼成 ### context / ### input 两段。

    论文写法：begin = Max(cur_turn - m, 0)，cur_turn 为 1-based，窗口是 [begin, cur_turn-1]，
    共 m 条。换成 0-based 就是 start = max(target_idx - m, 0)，到 target_idx-1 结束。
    以论文示例校验：target=7（1-based）、m=5 -> start=1（0-based）=u2，正好 5 条 u2..u6。
    """
    cur = target_idx + 1                      # 1-based 全局序号
    start = max(target_idx - m, 0)            # 0-based 窗口左边界
    ctx_idx = list(range(start, target_idx))  # 0-based 的上下文下标
    lines = []
    for i in ctx_idx:
        lines.append(f"<u{i + 1}>{utts[i]['speaker']}: \"{utts[i]['text']}\"")
    tgt = utts[target_idx]
    parts = [f"<video>\n{PERSONA}" if has_video else PERSONA,
             TASK_LINE if has_video else TASK_LINE_TEXT_ONLY]
    if lines:
        parts.append("### context:\n" + "\n".join(lines))
    parts.append(f"### input:\n<u{cur}>{tgt['speaker']}: \"{tgt['text']}\"")
    return "\n".join(parts)


# ---------------------------------------------------------------- 读取器
def read_meld(path, m, speaker_style):
    """MELD：按 Dialogue_ID 分组，Utterance_ID 排序；视频名 dia{ID}_utt{UID}.mp4。"""
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    dialogs = defaultdict(list)
    for r in rows:
        dialogs[int(r["Dialogue_ID"])].append(r)
    samples = []
    for did, rs in dialogs.items():
        rs.sort(key=lambda x: int(x["Utterance_ID"]))
        sp_map = anonymize([x["Speaker"] for x in rs])
        utts = [{"speaker": (sp_map[i] if speaker_style == "index" else x["Speaker"]),
                 "text": x["Utterance"].strip(),
                 "emotion_raw": x["Emotion"],
                 "sentiment_raw": x["Sentiment"],
                 "utt_id": int(x["Utterance_ID"])} for i, x in enumerate(rs)]
        for i, u in enumerate(utts):
            emo = MELD_MAP[u["emotion_raw"]]
            pol = u["sentiment_raw"].lower()
            samples.append({
                "id": f"meld_{did}_{u['utt_id']}",
                "video": f"dia{did}_utt{u['utt_id']}.mp4",
                "conversations": [
                    {"from": "human", "value": build_human_text(utts, i, m, speaker_style, True)},
                    {"from": "gpt", "value": answer(pol, emo, True)},
                ],
                "_meta": {"source": "meld", "dialogue_id": did, "utt_idx": i,
                          "emotion": emo, "polarity": pol},
            })
    return samples


def read_emory(path, m, speaker_style):
    """EmoryNLP：按 Scene_ID 分组；无视频，走纯文本分支（不写 video 键、不加 <video>）。"""
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    # 注意：Scene_ID 每集都会从 1 重新开始，必须用 (Season, Episode, Scene_ID) 才能唯一确定一场景，
    # 否则不同集会被错误合并成一段"超长对话"。
    dialogs = defaultdict(list)
    for r in rows:
        dialogs[(r["Season"], r["Episode"], r["Scene_ID"])].append(r)
    samples = []
    for (season, episode, sid), rs in dialogs.items():
        rs.sort(key=lambda x: int(x["Utterance_ID"]))
        names = [clean_emory_speaker(x["Speaker"]) for x in rs]
        sp_map = anonymize(names)
        utts = [{"speaker": (sp_map[i] if speaker_style == "index" else names[i]),
                 "text": x["Utterance"].strip(),
                 "emotion_raw": x["Emotion"],
                 "utt_id": int(x["Utterance_ID"])} for i, x in enumerate(rs)]
        for i, u in enumerate(utts):
            emo = EMORY_MAP[u["emotion_raw"]]
            pol = POLARITY_FALLBACK[emo]
            samples.append({
                "id": f"emory_s{season}e{episode}_{sid}_{u['utt_id']}",
                "conversations": [
                    {"from": "human", "value": build_human_text(utts, i, m, speaker_style, False)},
                    {"from": "gpt", "value": answer(pol, emo, False)},
                ],
                "_meta": {"source": "emorynlp", "dialogues_key": f"{season}-{episode}-{sid}",
                          "dialogue_id": sid, "utt_idx": i,
                          "emotion": emo, "polarity": pol},
            })
    return samples


def read_iemocap(path, m, speaker_style):
    """IEMOCAP：需要自行申请原始数据后导出 CSV，列名要求：
    Dialogue_ID, Utterance_ID, Speaker, Utterance, Emotion"""
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    dialogs = defaultdict(list)
    for r in rows:
        dialogs[r["Dialogue_ID"]].append(r)
    samples = []
    for did, rs in dialogs.items():
        rs.sort(key=lambda x: int(x["Utterance_ID"]))
        sp_map = anonymize([x["Speaker"] for x in rs])
        utts = [{"speaker": (sp_map[i] if speaker_style == "index" else x["Speaker"]),
                 "text": x["Utterance"].strip(),
                 "emotion_raw": x["Emotion"],
                 "utt_id": int(x["Utterance_ID"])} for i, x in enumerate(rs)]
        for i, u in enumerate(utts):
            emo = IEMOCAP_MAP[u["emotion_raw"].lower()]
            pol = POLARITY_FALLBACK[emo]
            samples.append({
                "id": f"iemocap_{did}_{u['utt_id']}",
                "conversations": [
                    {"from": "human", "value": build_human_text(utts, i, m, speaker_style, False)},
                    {"from": "gpt", "value": answer(pol, emo, False)},
                ],
                "_meta": {"source": "iemocap", "dialogue_id": did, "utt_idx": i,
                          "emotion": emo, "polarity": pol},
            })
    return samples


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="../data/raw")
    ap.add_argument("--out-dir", default="../data/processed")
    ap.add_argument("--m", type=int, default=20, help="最大历史轮数，论文 §4.4 取 20")
    ap.add_argument("--speaker-style", choices=["index", "name"], default="index",
                    help="index 与论文示例 speaker1/2 一致；name 保留真实人名")
    ap.add_argument("--limit", type=int, default=0, help="每个 split 只取前 N 条，用于冒烟")
    ap.add_argument("--keep-meta", action="store_true", help="保留 _meta 便于核查（训练时建议去掉）")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    splits = {"train": ("train_sent_emo.csv", "emorynlp_train_final.csv"),
              "dev": ("dev_sent_emo.csv", "emorynlp_dev_final.csv"),
              "test": ("test_sent_emo.csv", "emorynlp_test_final.csv")}

    summary = {}
    for split, (meld_f, emory_f) in splits.items():
        samples = []
        meld_p = os.path.join(args.raw_dir, meld_f)
        emory_p = os.path.join(args.raw_dir, emory_f)
        if os.path.exists(meld_p):
            samples += read_meld(meld_p, args.m, args.speaker_style)
        if os.path.exists(emory_p):
            samples += read_emory(emory_p, args.m, args.speaker_style)
        iemo_p = os.path.join(args.raw_dir, f"iemocap_{split}.csv")
        if os.path.exists(iemo_p):
            samples += read_iemocap(iemo_p, args.m, args.speaker_style)

        if args.limit:
            samples = samples[:args.limit]

        out = []
        for s in samples:
            # source 保留在顶层：训练代码会忽略未知字段，但评测时要靠它
            # 把 MELD / EmoryNLP / IEMOCAP 分开算分（三个数据集类别空间不同）。
            rec = {k: v for k, v in s.items() if k != "_meta"}
            rec["source"] = s["_meta"]["source"]
            if args.keep_meta:
                rec["_meta"] = s["_meta"]
            out.append(rec)
        dst = os.path.join(args.out_dir, f"dialoguemmt_{split}.json")
        with open(dst, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False)

        emo_c = Counter(s["_meta"]["emotion"] for s in samples)
        pol_c = Counter(s["_meta"]["polarity"] for s in samples)
        src_c = Counter(s["_meta"]["source"] for s in samples)
        summary[split] = {"n": len(out), "by_source": dict(src_c),
                          "by_emotion": dict(emo_c), "by_polarity": dict(pol_c)}
        print(f"[{split}] {len(out)} 条 -> {dst}")
        print(f"   来源: {dict(src_c)}")
        print(f"   极性: {dict(pol_c)}")
        print(f"   情绪: {dict(emo_c)}")

    with open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    # 与论文 Figure 4 的对照：仅 train split
    tr = summary.get("train", {}).get("by_emotion", {})
    total = sum(tr.values()) or 1
    print("\n=== 统一标签分布（train），对照论文 Figure 4 ===")
    for k in UNIFIED:
        v = tr.get(k, 0)
        print(f"  {k:<11}{v:>7}  {v / total * 100:5.2f}%")
    print(f"  {'合计':<11}{total:>7}")
    print(f"  Neutral 占比 {tr.get('Neutral', 0) / total * 100:.2f}%"
          f"（论文全量三数据集为 37.07%）")


if __name__ == "__main__":
    main()
