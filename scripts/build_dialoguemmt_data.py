#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DialogueMMT 指令微调数据构造骨架 —— 转成 VideoLLaMA2 的 SFT JSON 格式。

出处（均为 He et al., COLING 2025, https://aclanthology.org/2025.coling-main.170/）：
  - 3.4 Multi-modal Multi-task Tuning（印刷页 2501-2502）：context 格式、
    历史轮数 m、<ui> 索引、CoT 两步、统一标签映射举例
  - Figure 3（印刷页 2501）：ASD 的 teacher prompt
  - Figure 6（印刷页 2511）：ERC / DDP / ASD&FER 的输出格式
  - 4.4 Implementation Details（印刷页 2503）：m=20
  - Appendix A（印刷页 2510）：m 的消融，最终取 20
  - Appendix C / Table 9：辅助任务数据源与评价口径
  - VideoLLaMA2 README "Data Format"：JSON 字段约定

重要：这是骨架，不是开箱即跑的转换器。论文没有公开数据构造代码，
也没有给完整的标签映射表 / 各任务配比，下面标了 TODO 的地方必须自己补齐。
运行本脚本会生成一份 demo JSON，用来核对格式是否正确：
    python build_dialoguemmt_data.py --out datasets/dialoguemmt/unified_train.json
"""

import argparse
import json
from pathlib import Path

# 论文 4.4 + Appendix A：最大历史轮数
MAX_HISTORY = 20

# ---------------------------------------------------------------------------
# 1) 统一情绪标签
# ---------------------------------------------------------------------------
# 论文 3.4 只明确写了两组映射：
#   'Joy' 'Happy' 'Joyful' -> 'Joyful'
#   'Anger' 'Angry' 'Mad'  -> 'Angry'
# 原始标签来自三个数据集（4.1）：
#   MELD      : Neutral, Joy, Surprise, Sadness, Anger, Disgust, Fear
#   EmoryNLP  : Neutral, Joyful, Peaceful, Powerful, Scared, Mad, Sad
#   IEMOCAP   : Happy, Sad, Angry, Frustrated, Excited, Neutral
# 统一后 Table 5 记为 7(6)-cls，即 7 类（IEMOCAP 只有 6 类）。
# TODO: 下面未列出的标签映射论文没给完整表，需自己按语义对齐后补全，
#       并确认最终 7 个类别名及其与 sentiment 3 类的对应关系。
EMOTION_MAP = {
    "joy": "joyful",
    "happy": "joyful",
    "joyful": "joyful",
    "anger": "angry",
    "angry": "angry",
    "mad": "angry",
    # TODO: surprise, sadness/sad, disgust, fear/scared, neutral,
    #       peaceful, powerful, frustrated, excited ...
}

# 论文 Table 5 / Table 8 都报 3-cls sentiment，但没给三类的名称与映射规则。
# 这里按最常见的 positive / negative / neutral 假定，需按论文核对后固定。
SENTIMENT_3 = ("positive", "negative", "neutral")


def normalize_emotion(raw_label: str) -> str:
    """把各数据集原始情绪标签映射到统一标签。缺映射时直接报错，别静默放过。"""
    key = raw_label.strip().lower()
    if key not in EMOTION_MAP:
        raise KeyError(
            f"标签 {raw_label!r} 尚无统一映射，请补进 EMOTION_MAP（论文未给完整表）"
        )
    return EMOTION_MAP[key]


# ---------------------------------------------------------------------------
# 2) 对话 context（论文 3.4 公式 4 与 m=5 的示例）
# ---------------------------------------------------------------------------
def format_context(dialog: list, target_idx: int, m: int = MAX_HISTORY) -> str:
    """dialog: [{'speaker': str, 'text': str}, ...]，target_idx 为目标话语下标。"""
    begin = max(target_idx - m, 0)
    lines = ["### context:"]
    for i in range(begin, target_idx):
        lines.append(f'<u{i}>{dialog[i]["speaker"]} : "{dialog[i]["text"]}"')
    lines.append("### input:")
    lines.append(f'<u{target_idx}>{dialog[target_idx]["speaker"]} : "{dialog[target_idx]["text"]}"')
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3) 四类任务的 instruction / response 模板
# ---------------------------------------------------------------------------
# 主任务 ERC。输出句式逐字取自 Figure 6：
# "Based on the video and context, the sentiment label of the input is
#  negative and the emotion label is fear."
# 一句里先给 sentiment 再给 emotion，这就是论文说的 CoT 两步，
# 训练时不需要额外写两轮对话。
ERC_INSTRUCTION = (
    "Based on the video and the conversation context above, "
    "identify the sentiment polarity first, then the emotion of the target utterance."
)


def erc_response(sentiment: str, emotion: str) -> str:
    return (
        f"Based on the video and context, the sentiment label of the input is "
        f"{sentiment} and the emotion label is {emotion}."
    )


# ASD：Figure 3 给 teacher 模型（VideoLLaMA2 zero-shot）的 prompt 原文
ASD_TEACHER_PROMPT = (
    "Please briefly describe the speaker in terms of gender, age, "
    "appearance, attire, and actions."
)
# 论文 3.4：用该 prompt 对 MELD 原始视频生成描述作为指令数据；
# 然后再让模型基于视觉信息判断当前说话人的情绪（对应 Table 4 的 Visual 行）。
ASD_INSTRUCTION = (
    "Describe the active speaker in the video, including gender, age, "
    "appearance, attire, and actions, then state the emotion shown by this speaker."
)


def asd_response(teacher_description: str, visual_emotion: str) -> str:
    return (
        f"{teacher_description.strip()} "
        f"The facial expression of the active speaker is {visual_emotion}."
    )


# FER：AffectNet（Appendix C.1，>42,000 张、8 类）。
# Table 10 报告的是 7 类 Neu/Joy/Sad/Sur/Fea/Dis/Ang 的逐类准确率，
# 与 8 类原始标注如何对应论文没交代，TODO。
FER_INSTRUCTION = "What facial expression is shown by the person in the image?"


def fer_response(emotion: str) -> str:
    return f"The facial expression is {emotion}."


# DDP：论文 3.4 说按 Wang et al. (2024) 的 graph instruction tuning，
# 把依存图转成 code-like 格式；Figure 6 给出 entity_list / triple_list 的样式，
# 关系类型用 Asher et al. (2016) 的 16 种 discourse dependency。
# Appendix C.3：STAC 中总轮数 > 20 的对话被删除，Molweni 无此问题。
DDP_INSTRUCTION = (
    "Parse the dialogue discourse structure. Output the utterance entities "
    "and the dependency triples in code-like format."
)


def ddp_response(entities: list, triples: list) -> str:
    entity_str = ", ".join(json.dumps(e) for e in entities)
    triple_str = ", ".join(json.dumps(t) for t in triples)
    return (
        'GraphName="dialogue-structure"\n'
        f"entity_list=[{entity_str}]\n"
        f"triple_list=[{triple_str}]"
    )


# ---------------------------------------------------------------------------
# 4) 转成 VideoLLaMA2 SFT JSON
# ---------------------------------------------------------------------------
def to_vllama2_sample(sample_id: int, instruction: str, response: str,
                      *, video: str = None, image: str = None) -> dict:
    """
    train.py:LazySupervisedDataset 的约定：
      'image' 键 -> <image> token，路径相对 --data_folder
      'video' 键 -> <video> token，路径相对 --data_folder
      两个键都没有 -> 纯文本分支，代码自动补一个全零 image 张量
    注意：README 的示例里把图片路径写在 'video' 键下配 <image> token，
    与代码不一致，不要照抄；AffectNet 图片请用 image= 参数。
    """
    if video and image:
        raise ValueError("一个样本只能有一种视觉模态")
    modal_token = "<video>\n" if video else ("<image>\n" if image else "")
    item = {
        "id": sample_id,
        "conversations": [
            {"from": "human", "value": modal_token + instruction},
            {"from": "gpt", "value": response},
        ],
    }
    if video:
        item["video"] = video
    elif image:
        item["image"] = image
    return item


# ---------------------------------------------------------------------------
# 5) 需要自己接的数据源（README 表格 + 论文 Table 9）
# ---------------------------------------------------------------------------
# MELD      视频+文本  -> ERC 主任务 + ASD 蒸馏
# EmoryNLP  纯文本     -> ERC 主任务
# IEMOCAP   纯文本     -> ERC 主任务
# AffectNet 图片       -> FER
# STAC      文本       -> DDP
# Molweni   文本       -> DDP（注意：Table 9 只列了 STAC，Appendix C 的
#                          Table 11 却报了 Molweni 的 DDP 结果，
#                          是否进训练集论文内部对不齐，需自己确认）
#
# 合并方式：三份 ERC 训练集并成一个 unified dataset（论文 3.4），
# 再与四类任务的样本混在一起做多任务指令微调。
# TODO: 各任务的混合比例 / 采样权重论文完全没给，这是复现里最大的自由参数。


def build_demo() -> list:
    """生成几条格式示例，仅用于验证 JSON 结构，不是真实训练数据。"""
    dialog = [
        {"speaker": "speakerA", "text": "Oh, I know."},
        {"speaker": "speakerB", "text": "I kinda feel like it's my fault."},
        {"speaker": "speakerC", "text": "Kind of? If you just kept this to yourself..."},
    ]
    context = format_context(dialog, target_idx=2, m=5)
    samples = [
        # ERC：MELD 有视频 -> 带 video 键
        to_vllama2_sample(
            0, context + "\n" + ERC_INSTRUCTION,
            erc_response("negative", "sadness"),
            video="videos/meld/dia001_utt002.mp4",
        ),
        # ERC：EmoryNLP / IEMOCAP 纯文本 -> 不给模态键
        to_vllama2_sample(
            1, context + "\n" + ERC_INSTRUCTION,
            erc_response("positive", "joyful"),
        ),
        # FER：AffectNet 图片 -> image 键 + <image> token
        to_vllama2_sample(
            2, FER_INSTRUCTION, fer_response("fear"),
            image="images/affectnet/000001.jpg",
        ),
        # DDP：纯文本，code-like 输出
        to_vllama2_sample(
            3, context + "\n" + DDP_INSTRUCTION,
            ddp_response(
                ["<u0>", "<u1>", "<u2>"],
                ["<u0> -> <u1> [relation='Comment']",
                 "<u1> -> <u2> [relation='Elaboration']"],
            ),
        ),
        # ASD：teacher 描述 + 视觉情绪判断
        to_vllama2_sample(
            4, ASD_INSTRUCTION,
            asd_response(
                "The speaker in the video is a woman. She is young, with long "
                "brown hair, wearing a black shirt.",
                "neutral",
            ),
            video="videos/meld/dia001_utt002.mp4",
        ),
    ]
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="datasets/dialoguemmt/unified_train.json")
    args = parser.parse_args()

    samples = build_demo()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写出 {len(samples)} 条格式示例 -> {out}")
    print("注意：这是 demo。接真实数据时替换 build_demo()，并补齐 EMOTION_MAP 的 TODO。")
    for key, value in samples[0].items():
        print(f"  样例字段 {key}: {str(value)[:100]}")


if __name__ == "__main__":
    main()
