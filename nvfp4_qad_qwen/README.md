# NVFP4 + quantization-aware distillation on Qwen

Reproduction of NVIDIA's **[nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD)**,
the checkpoint behind the r/SmallModel post *"NVIDIA shrinks Qwen model 2.8x with new FP4 method"*.
The Reddit page itself could not be fetched from the build environment; the match is based on the model card's
own sentence: *"This optimization reduces the disk size and GPU memory requirements by approximately 2.8x."*

There is **no paper** for this checkpoint. The sources are the model card, NVIDIA's blog post on
[quantization-aware training/distillation](https://developer.nvidia.com/blog/how-quantization-aware-training-enables-low-precision-accuracy-recovery/),
and [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) (v0.48.0 per the card).

## What NVIDIA did (from the card)

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen3.8-27B` (BF16, multimodal, 262k context) |
| Format | NVFP4: FP4 E2M1 values, one FP8 E4M3 scale per 16 values, one FP32 scale per tensor (4.5 bits/weight) |
| What is quantized | weights **and activations** of the linear layers inside transformer blocks (W4A4). Everything else stays BF16 |
| Method | QAD: NVFP4 student with trainable latent weights, frozen BF16 teacher gives token-level probability targets |
| Training data | `nvidia/Nemotron-Cascade-2-SFT-Data` (card lists 1.26B tokens; it does not say how many QAD used) |
| Calibration data | Nemotron-Post-Training-Dataset-v3 |
| Not published | loss details, LR, steps, batch size, PTQ baseline numbers |

Reported results (BF16 → NVFP4 QAD): GPQA Diamond 88.19 → 87.94, IFBench 79.25 → 79.04, MMMU Pro 75.78 → 75.61,
SciCode 48.34 → 48.82, Terminal-Bench 2.1 77.25 → 76.69, AA-LCR 78.63 → 79.13.

"New" in the Reddit title most likely refers to QAD rather than to NVFP4, which has shipped since Blackwell.

## What this folder reproduces

1. **The 2.8x number** (`size_ratio.py`). With 4.5 vs 16 bits the best possible ratio is 3.56x. Getting 2.8x means about
   89-90% of parameters sit in quantized linears; the rest (embeddings, lm_head, vision tower) stays BF16. The script counts
   this from the config alone, on the meta device, without downloading weights.
2. **PTQ vs QAD** (`qad.py`). The card shows only BF16 vs QAD. We add the missing PTQ row, which shows how much the
   distillation step actually buys.
3. **Accuracy** on the card's benchmarks (or cheap proxies at small scale).

### Files

| File | Purpose |
|---|---|
| `nvfp4.py` | Pure-PyTorch NVFP4 fake quantizer, STE, module swapper, size accounting. Runs on CPU |
| `qad.py` | PTQ / QAD driver. `--backend ref` uses `nvfp4.py`; `--backend modelopt` uses Model Optimizer and can `--export` a vLLM-servable NVFP4 checkpoint |
| `size_ratio.py` | Predicts the BF16 → NVFP4 size ratio of any HF model from its config |
| `tests/` | CPU unit tests, including a tiny random Qwen3 end-to-end QAD step (`pytest -q tests`) |

### Status

- Done and tested on CPU: the NVFP4 quantizer, model swapping, distillation loss, eval metrics (8 tests pass).
- Not run yet: anything that needs real Qwen weights or a GPU. The build environment has no GPU, and Hugging Face downloads
  are blocked there, so `size_ratio.py` has not produced the 27B number yet.

## How to run

```bash
pip install -r requirements.txt
pytest -q tests                                     # CPU, seconds

python size_ratio.py Qwen/Qwen3.8-27B               # config only, expect ~2.8x

# Tier 0: smoke, small Qwen, 1 cheap GPU (or slowly on CPU)
python qad.py --model Qwen/Qwen3-0.6B --mode ptq --out runs/0.6b-ptq
python qad.py --model Qwen/Qwen3-0.6B --mode qad --max-tokens 2e7 --out runs/0.6b-qad

# Same with Model Optimizer + export a real NVFP4 checkpoint
pip install nvidia-modelopt[torch]
python qad.py --model Qwen/Qwen3-0.6B --backend modelopt --mode qad --max-tokens 2e7 --export --out runs/0.6b-mo
```

`results.json` in each run directory holds BF16 / PTQ / QAD perplexity and KL-to-teacher.

For the full 27B model, use Model Optimizer's own QAT/QAD example (`examples/llm_qat` in the Model-Optimizer repo, FSDP
multi-GPU) with `nvidia/Nemotron-Cascade-2-SFT-Data`. `qad.py` is single-process and holds two copies of the model, so it
is not meant for 27B. Check that example's current flags before launching, since they change between releases.

Evaluate the exported checkpoint the way the card serves it:

```bash
vllm serve <export_dir> --quantization modelopt --max-model-len 262144 --reasoning-parser qwen3
# then GPQA Diamond / IFBench etc. via an OpenAI-compatible eval harness (e.g. lm-eval-harness local-chat-completions)
```

## Hardware notes

- Fake-quant training (PTQ calibration and QAD) runs on any CUDA GPU, including Hopper and Ampere. Blackwell is **not** needed to train.
- Native W4A4 NVFP4 inference needs Blackwell (B200/GB300/RTX PRO 6000/DGX Spark). On older GPUs, evaluate the fake-quant model in
  PyTorch, which is slower but numerically equivalent.

## GPU cost estimate

Assumptions: H100 80GB at about $2.5/GPU-hour (marketplace on-demand pricing, check current rates), 35-40% MFU,
training cost ≈ 8 × params × tokens FLOPs (6 for the student forward+backward, 2 for the teacher forward), plus ~30% for fake-quant overhead.

| Tier | Model | Work | Hardware | Time | Cost |
|---|---|---|---|---|---|
| 0 smoke | Qwen3-0.6B | PTQ + QAD on 20M tokens + perplexity eval | 1× L4/A10 (~$0.7/h) | ~1-2 h | **~$1-2** |
| 1 pilot | Qwen3-8B | PTQ + QAD on 100M tokens + small evals | 2× H100 | ~3-5 h | **~$15-25** |
| 2a full, PTQ only | Qwen3.8-27B | PTQ + export | 1× H100 | <1 h | **~$3-5** |
| 2b full QAD, 0.5B tokens | Qwen3.8-27B | QAD | 8× H100 | ~12-15 h | **~$250-350** |
| 2c full QAD, 1.26B tokens | Qwen3.8-27B | QAD on the whole listed dataset | 8× H100 | ~30-35 h | **~$600-800** |
| eval | Qwen3.8-27B NVFP4 | the card's 6 benchmarks, long reasoning outputs | 1× B200 (~$5/h) | ~5-10 h | **~$25-50** |

The full QAD run needs ~16 bytes/param for the student with AdamW (~430 GB) plus the BF16 teacher (~54 GB), so 8× H100 with FSDP is the minimum.
The 0.5B-token row matches the QAD budget a third-party write-up reports for NVIDIA's sibling `Qwen3.8-Flash-Next-FP4-Local` checkpoint; the 27B card does not say what it used.

Recommended order: tier 0 (validates the pipeline for about a dollar), then 2a plus `size_ratio.py` (confirms the 2.8x claim
for about $5), and only then decide on 2b.
