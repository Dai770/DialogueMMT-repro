# LoRA 权重

本目录用于存放复现训练得到的 LoRA adapter（2,000 条 × 3 epoch）。

## 目录结构（训练产出）

```
weights/
├── epoch1/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── non_lora_trainables.bin     # 投影层参数（mm_projector 等）
│   └── ...
├── epoch2/
└── epoch3/
```

由于单文件通常超过 GitHub 100 MB 限制，权重建议通过以下任一方式分发：

- **Git LFS**（`git lfs track "weights/**/*.safetensors" "weights/**/*.bin"`）
- **GitHub Releases** 附件
- **HuggingFace** 模型仓库（推荐，加载方便）

## 加载方式

```python
import torch
from peft import PeftModel
from videollama2 import model_init

model, processor, tokenizer = model_init("ckpt/mistral")           # 先加载底座
model = PeftModel.from_pretrained(model, "weights/epoch3")         # 挂 LoRA
sd = torch.load("weights/epoch3/non_lora_trainables.bin", map_location="cpu")
model.load_state_dict(sd, strict=False)                            # 补投影层
model = model.merge_and_unload()
```

> 注意：`--pretrain_mm_mlp_adapter` 指向的是 **VideoLLaMA2 Stage-1 官方连接器权重**，不是本复现训练出的 adapter。
