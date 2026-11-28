"""NVFP4 post-training quantization (PTQ) and quantization-aware distillation (QAD).

Recipe being reproduced (nvidia/Qwen3.8-27B-NVFP4-QAD model card):
  * student: the model with every linear inside the transformer blocks in NVFP4
    (weights and activations), trainable latent weights, fake-quant forward
  * teacher: the original BF16 model, frozen
  * loss: match the teacher's token-level distribution (KL divergence on logits)
  * data: SFT-style chat data (the card lists nvidia/Nemotron-Cascade-2-SFT-Data)

Modes
  --mode ptq   quantize only, no training (the baseline QAD has to beat)
  --mode qad   quantize, then distill from the BF16 teacher

Backends
  --backend ref       pure-PyTorch NVFP4 from nvfp4.py, runs anywhere (CPU included)
  --backend modelopt  NVIDIA Model Optimizer (mtq.NVFP4_DEFAULT_CFG); needs CUDA,
                      and can export a real NVFP4 checkpoint servable by vLLM/SGLang

Single-process by design; for the full 27B run use Model Optimizer's
examples/llm_qat recipe with FSDP (see README).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time

import torch
import torch.nn.functional as F

import nvfp4


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--mode", choices=["ptq", "qad"], default="qad")
    p.add_argument("--backend", choices=["ref", "modelopt"], default="ref")
    p.add_argument("--dataset", default="nvidia/Nemotron-Cascade-2-SFT-Data")
    p.add_argument("--dataset-config", default=None)
    p.add_argument("--split", default="train")
    p.add_argument("--calib-dataset", default="cnn_dailymail",
                   help="used for modelopt amax calibration")
    p.add_argument("--calib-samples", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-tokens", type=float, default=5e6,
                   help="QAD token budget (student forward tokens)")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--eval-samples", type=int, default=64)
    p.add_argument("--out", default="runs/qad")
    p.add_argument("--export", action="store_true", help="modelopt only: export HF NVFP4 checkpoint")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def device_dtype():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return "cpu", torch.float32


# ---------------------------------------------------------------- data

def _to_text(example, tokenizer):
    for key in ("messages", "conversations", "conversation"):
        if key in example and example[key]:
            msgs = example[key]
            if isinstance(msgs[0], dict) and "from" in msgs[0]:  # sharegpt style
                role = {"human": "user", "gpt": "assistant"}
                msgs = [{"role": role.get(m["from"], m["from"]), "content": m["value"]} for m in msgs]
            return tokenizer.apply_chat_template(msgs, tokenize=False)
    for key in ("text", "article", "content", "prompt"):
        if key in example and example[key]:
            return example[key]
    raise KeyError(f"no text field in example keys {list(example)}")


def token_stream(name, config, split, tokenizer, seq_len, seed):
    """Yield packed (seq_len,) LongTensors from a streamed HF dataset."""
    from datasets import load_dataset

    if name == "cnn_dailymail" and config is None:
        config = "3.0.0"
    ds = load_dataset(name, config, split=split, streaming=True).shuffle(seed=seed, buffer_size=10_000)
    buf: list[int] = []
    for ex in ds:
        buf.extend(tokenizer(_to_text(ex, tokenizer))["input_ids"] + [tokenizer.eos_token_id])
        while len(buf) >= seq_len:
            yield torch.tensor(buf[:seq_len])
            buf = buf[seq_len:]


def batches(stream, bs):
    while True:
        chunk = list(itertools.islice(stream, bs))
        if len(chunk) < bs:
            return
        yield torch.stack(chunk)


# ---------------------------------------------------------------- metrics

@torch.no_grad()
def evaluate(student, teacher, eval_batches, dev):
    """Student perplexity and KL(teacher || student) on held-out batches."""
    student.eval()
    nll = kl = n = 0.0
    for x in eval_batches:
        x = x.to(dev)
        s = student(x).logits[:, :-1].float()
        nll += F.cross_entropy(s.reshape(-1, s.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
        if teacher is not None:
            t = teacher(x).logits[:, :-1].float()
            kl += F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1), log_target=True,
                           reduction="sum").item()
        n += x[:, 1:].numel()
    student.train()
    return {"ppl": math.exp(nll / n), "kl_to_teacher": kl / n if teacher is not None else None}


def distill_loss(s_logits, t_logits, T):
    s = F.log_softmax(s_logits.float() / T, -1)
    t = F.log_softmax(t_logits.float() / T, -1)
    return F.kl_div(s, t, log_target=True, reduction="batchmean") * T * T / s_logits.size(1)


# ---------------------------------------------------------------- main

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev, dtype = device_dtype()
    tok = AutoTokenizer.from_pretrained(args.model)
    load = lambda: AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(dev)

    teacher = load().eval().requires_grad_(False)
    student = load()

    eval_stream = token_stream(args.dataset, args.dataset_config, args.split, tok, args.seq_len, seed=10_000 + args.seed)
    eval_set = list(itertools.islice(batches(eval_stream, args.batch_size), max(1, args.eval_samples // args.batch_size)))
    results = {"args": vars(args), "bf16": evaluate(teacher, None, eval_set, dev)}
    results["size"] = nvfp4.size_report(student)

    if args.backend == "ref":
        swapped = nvfp4.quantize_model(student)
        print(f"NVFP4 fake-quant on {len(swapped)} linears")
    else:
        import modelopt.torch.quantization as mtq

        cfg = mtq.NVFP4_DEFAULT_CFG
        calib = list(itertools.islice(token_stream(args.calib_dataset, None, "train", tok, args.seq_len, args.seed),
                                      args.calib_samples))

        def forward_loop(m):
            for x in calib:
                m(x[None].to(dev))

        student = mtq.quantize(student, cfg, forward_loop)
        # keep lm_head / vision tower in BF16, as on the NVIDIA card
        mtq.disable_quantizer(student, lambda n: "lm_head" in n or "visual" in n or "vision" in n)
        mtq.print_quant_summary(student)

    results["ptq"] = evaluate(student, teacher, eval_set, dev)
    print(json.dumps({k: results[k] for k in ("bf16", "ptq", "size")}, indent=2))

    if args.mode == "qad":
        opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
        tokens_per_step = args.batch_size * args.seq_len * args.grad_accum
        total_steps = max(1, int(args.max_tokens // tokens_per_step))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / args.warmup_steps) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
        train = batches(token_stream(args.dataset, args.dataset_config, args.split, tok, args.seq_len, args.seed), args.batch_size)
        student.train()
        t0, log = time.time(), []
        for step in range(total_steps):
            for _ in range(args.grad_accum):
                x = next(train).to(dev)
                with torch.no_grad():
                    t_logits = teacher(x).logits
                loss = distill_loss(student(x).logits, t_logits, args.temperature) / args.grad_accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if step % 10 == 0 or step == total_steps - 1:
                rec = {"step": step, "loss": loss.item() * args.grad_accum, "lr": sched.get_last_lr()[0],
                       "tokens": (step + 1) * tokens_per_step, "sec": round(time.time() - t0, 1)}
                log.append(rec)
                print(rec, flush=True)
        results["train_log"] = log
        results["qad"] = evaluate(student, teacher, eval_set, dev)
        print(json.dumps(results["qad"], indent=2))

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    if args.export:
        if args.backend != "modelopt":
            raise SystemExit("--export needs --backend modelopt")
        from modelopt.torch.export import export_hf_checkpoint

        export_hf_checkpoint(student, export_dir=os.path.join(args.out, "nvfp4_ckpt"))
        tok.save_pretrained(os.path.join(args.out, "nvfp4_ckpt"))


if __name__ == "__main__":
    main()
