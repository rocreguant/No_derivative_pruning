"""Predict the BF16 -> NVFP4 checkpoint size ratio from a model config alone.

Builds the model on the meta device (no weights downloaded), counts the
parameters that NVFP4 would quantize (linears inside transformer blocks) and
prices them at 4.5 bits vs 16 bits for everything else.

    python size_ratio.py Qwen/Qwen3.8-27B       # card claims ~2.8x
    python size_ratio.py Qwen/Qwen3-0.6B
"""

import json
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

import nvfp4


def build_meta(name):
    cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
    with torch.device("meta"):
        for cls in (AutoModelForCausalLM, AutoModelForImageTextToText):
            try:
                return cls.from_config(cfg, trust_remote_code=True)
            except ValueError:
                continue
    raise SystemExit(f"cannot build {name}")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["Qwen/Qwen3-0.6B"]:
        print(name, json.dumps(nvfp4.size_report(build_meta(name)), indent=2))
