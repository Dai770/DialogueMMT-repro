#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DialogueMMT 数据 → VideoLLaMA2 train.py 加载兼容性校验

不需要 GPU、不需要 torch、不需要 transformers。
只复刻 train.py 里的全部 assert 与分支判断，把会崩的条件提前暴露。

覆盖的代码位置（videollama2/train.py）：
  L149  preprocess_plain:  assert len(source) == 2
  L150                     assert modal_token in source[0]['value']
  L179  preprocess:        roles[source[0]["from"]] 必须是 user
  L188                     assert len(source) % 2 == 0
  L226  preprocess_multimodal: 含 modal_token 的句子会被剥离并前置到开头
  L285/L301 __getitem__:   'image' 与 'video' 是互斥分支，且 image 优先
  L334                     无模态键时塞 torch.zeros(3, image_size, image_size)
  L366 collator:           每个 instance 必须恰好产生 1 个模态条目，否则索引错位
                           （videollama2_arch.py L189: 纯文本样本也消耗 cur_mm_idx）

用法：
  python verify_loading.py data/processed/dialoguemmt_train.json
  python verify_loading.py data/processed/*.json
"""
import json
import sys
import os
from collections import Counter

MODAL_TOKENS = ["<video>", "<image>", "<audio>"]
POLARITY = {"positive", "negative", "neutral"}


class Report:
    def __init__(self, path):
        self.path = path
        self.errors = Counter()
        self.warns = Counter()
        self.samples = {}
        self.n = 0
        self.stats = Counter()

    def err(self, kind, example=None):
        self.errors[kind] += 1
        if example is not None and kind not in self.samples:
            self.samples[kind] = example

    def warn(self, kind, example=None):
        self.warns[kind] += 1
        if example is not None and kind not in self.samples:
            self.samples[kind] = example

    def ok(self):
        return not self.errors


def check_sample(s, rep, idx):
    """逐样本校验，返回 (has_video, has_image) 供后续统计"""
    # ---- 顶层结构 ----
    if not isinstance(s, dict):
        rep.err("样本不是 dict", idx)
        return None, None
    convs = s.get("conversations")
    if not isinstance(convs, list):
        rep.err("缺 conversations 字段", idx)
        return None, None

    # ---- L188: 长度必须偶数 ----
    if len(convs) != 2:
        if len(convs) % 2 != 0:
            rep.err(f"conversations 长度={len(convs)} 是奇数，L188 assert 会崩", idx)
        else:
            rep.warn(f"conversations 长度={len(convs)}（非 2，多轮样例）", idx)

    # ---- L179: 首条必须 human ----
    if not convs or convs[0].get("from") != "human":
        rep.err("首条 from 不是 human，L179 会丢弃首条导致角色错位", idx)
    # ---- 角色必须严格交替 ----
    expect = ["human", "gpt"] * (len(convs) // 2 + 1)
    for i, c in enumerate(convs):
        if c.get("from") != expect[i]:
            rep.err(f"第 {i} 条 from={c.get('from')}，应为 {expect[i]}", idx)
            break
        if not isinstance(c.get("value"), str) or not c["value"].strip():
            rep.err(f"第 {i} 条 value 为空", idx)

    human_text = convs[0].get("value", "") if convs else ""

    # ---- 模态键互斥（L285 先判 image，有 image 就永远走不到 video 分支）----
    has_img = "image" in s
    has_vid = "video" in s
    if has_img and has_vid:
        rep.err("同时有 image 和 video 键，L285 只走 image 分支，video 被忽略且 collator 多产生一条", idx)

    n_vtok = human_text.count("<video>")
    n_itok = human_text.count("<image>")
    n_atok = human_text.count("<audio>")

    # ---- L150: 有 video 键则 <video> 必须出现在 human 里 ----
    if has_vid:
        if n_vtok == 0:
            rep.err("有 video 键但 human 里没有 <video>，L150 assert / 视觉特征无处插入", idx)
        elif n_vtok > 1:
            rep.err(f"human 里有 {n_vtok} 个 <video>，但只给了 1 个视频", idx)
        if not isinstance(s["video"], str) or not s["video"]:
            rep.err("video 字段为空", idx)
        # L227: <video> 会被剥离后前置到开头，若原本不在开头则语义顺序改变
        if n_vtok == 1 and not human_text.lstrip().startswith("<video>"):
            rep.warn("human 里 <video> 不在开头，L227 会强制前移（一般不致命）", idx)

    # ---- 无 video 键却写了 <video> token：模态特征缺失 ----
    if not has_vid and n_vtok > 0:
        rep.err("human 里有 <video> 但样本无 video 键，占位符无法被替换", idx)
    if not has_img and n_itok > 0:
        rep.err("human 里有 <image> 但样本无 image 键", idx)
    if n_atok > 0:
        rep.err("数据里有 <audio>，本任务不支持", idx)

    # ---- 指令格式：论文的分隔符 ----
    # 对话首句没有上文，只有 ### input: 属正常（train 里 1697 条 = 1038 + 659）
    if "### input:" not in human_text:
        rep.err("缺 ### input: 分隔符，模型无法定位待判定话语", idx)
    if "### context:" not in human_text:
        rep.warn("无 ### context: 段（对话首句，正常）", idx)

    # ---- 答案侧格式（按任务区分）----
    gpt_text = convs[1].get("value", "") if len(convs) > 1 else ""
    is_ddp = ("entity_list" in gpt_text or "triple_list" in gpt_text
              or "GraphName" in human_text)
    if is_ddp:
        if "entity_list" not in gpt_text or "triple_list" not in gpt_text:
            rep.err("DDP 样本答案缺 entity_list / triple_list", idx)
    else:
        if "sentiment label" not in gpt_text or "emotion label" not in gpt_text:
            rep.err("ERC 样本答案不是 CoT 句式（缺 sentiment label / emotion label）", idx)

    return has_vid, has_img


def check_file(path):
    rep = Report(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        print(f"[FATAL] {path}: 顶层不是 list（train.py L246 要求 list）")
        return rep

    rep.n = len(data)
    ids = set()
    for idx, s in enumerate(data):
        r = check_sample(s, rep, idx)
        if r is None:
            continue
        has_vid, has_img = r
        rep.stats["video"] += bool(has_vid)
        rep.stats["image"] += bool(has_img)
        rep.stats["text_only"] += (not has_vid and not has_img)
        # L334-336: 无模态键时 __getitem__ 会补 torch.zeros(3,image_size,image_size)，
        # 所以纯文本样本在 collator 里同样产生 1 个条目，索引正好对齐。
        # L119-120: 该零张量会被 .expand(num_frames,...) 扩成 8 帧送进 CLIP，
        # 特征在 arch L185 用 [0:0] 丢弃，不进入 LLM —— 只浪费算力，不影响结果。
        n_entries = 2 if (has_vid and has_img) else 1
        if n_entries != 1:
            rep.err(f"该样本产生 {n_entries} 个模态条目（collator 需恰好 1 个）", idx)

        if "id" in s:
            if s["id"] in ids:
                rep.err("id 重复", s["id"])
            ids.add(s["id"])

    return rep


def has_chat_template(tokenizer_dir):
    """检查 tokenizer 是否带 chat_template，L184 apply_chat_template 依赖它"""
    cfg = os.path.join(tokenizer_dir, "tokenizer_config.json")
    if not os.path.exists(cfg):
        return None
    with open(cfg, encoding="utf-8") as f:
        return bool(json.load(f).get("chat_template"))


def main():
    files = sys.argv[1:]
    if not files:
        print(__doc__)
        sys.exit(1)

    all_ok = True
    for path in files:
        if not os.path.exists(path):
            print(f"[SKIP] 不存在：{path}")
            continue
        rep = check_file(path)
        name = os.path.basename(path)
        print(f"\n{'='*66}\n{name}  ({rep.n:,} 条)")

        if rep.stats:
            print(f"  模态分布: video={rep.stats['video']:,}  "
                  f"image={rep.stats['image']:,}  text_only={rep.stats['text_only']:,}")

        if rep.errors:
            all_ok = False
            print(f"  \033[31m错误 {sum(rep.errors.values())} 处\033[0m")
            for k, v in rep.errors.most_common():
                ex = rep.samples.get(k, "")
                print(f"    ✗ [{v:>5}] {k}" + (f"  （例：索引 {ex}）" if ex != "" else ""))
        else:
            print("  \033[32m✓ 加载兼容性检查全部通过\033[0m")

        if rep.warns:
            print(f"  警告 {sum(rep.warns.values())} 处（不阻断）")
            for k, v in rep.warns.most_common(6):
                print(f"    ! [{v:>5}] {k}")

    # tokenizer 侧的 chat_template 检查
    tok_dir = os.environ.get("TOKENIZER_DIR")
    if tok_dir:
        r = has_chat_template(tok_dir)
        print(f"\n{'='*66}\nchat_template 检查: {tok_dir}")
        if r is None:
            print("  ! 找不到 tokenizer_config.json")
        elif r:
            print("  ✓ 有 chat_template，L184 apply_chat_template 可用")
        else:
            print("  ✗ 无 chat_template，L184 会退回 default 模板，训练格式与预期不符")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
