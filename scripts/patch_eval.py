# -*- coding: utf-8 -*-
"""给 videollama2/train.py 打一个最小补丁：注册每轮评估回调。可重复执行。"""
import sys

PATH = "videollama2/train.py"
ANCHOR = "    trainer = VideoLLaMA2Trainer(model=model, tokenizer=tokenizer, args=training_args, **data_module)\n"
HOOK = ANCHOR + (
    "\n"
    "    # ---- DialogueMMT 复现补丁：按 epoch 计算 accuracy / weighted-F1 ----\n"
    "    from videollama2.eval_callback import maybe_attach_erc_eval\n"
    "    maybe_attach_erc_eval(trainer, tokenizer, data_args, training_args)\n"
    "    # ------------------------------------------------------------------\n"
)

src = open(PATH, encoding="utf-8").read()
if "maybe_attach_erc_eval" in src:
    print("已打过补丁，跳过")
    sys.exit(0)
if ANCHOR not in src:
    print("找不到锚点，补丁失败")
    sys.exit(1)

open(PATH, "w", encoding="utf-8").write(src.replace(ANCHOR, HOOK, 1))
print("补丁已写入", PATH)
