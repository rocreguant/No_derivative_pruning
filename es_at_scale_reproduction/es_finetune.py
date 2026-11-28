"""Full-parameter Evolution Strategies fine-tuning of a causal LM (Qiu et al., 2025).

Algorithm (per iteration t, population N, noise scale sigma, learning rate alpha):
  1. For i = 1..N: sample seed s_i, perturb every weight  theta += sigma * eps(s_i),
     score the perturbed model on the same batch of prompts with greedy decoding,
     then restore theta -= sigma * eps(s_i).  (Noise is regenerated from the seed,
     so no copy of the model is kept.)
  2. z-score the N mean rewards.
  3. theta += (alpha / N) * sum_i z_i * eps(s_i), accumulated in float32.

This is a single-process PyTorch/transformers port of the official Ray+vLLM
trainer (VsonicV/es-at-scale) so it can run on one GPU or on CPU. The
hyper-parameter defaults match the paper's Countdown setting
(sigma=1e-3, alpha=sigma/2, N=30, greedy decoding).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from countdown import countdown_reward, load_countdown


def _noise_like(p: torch.Tensor, seed: int) -> torch.Tensor:
    # Same convention as the official worker: one generator per tensor, seeded with s_i.
    g = torch.Generator(device=p.device)
    g.manual_seed(int(seed))
    return torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=g)


@torch.no_grad()
def add_noise(model, seed: int, scale: float):
    for p in model.parameters():
        p.add_(_noise_like(p, seed), alpha=scale)


@torch.no_grad()
def es_update(model, seeds, coeffs):
    for p in model.parameters():
        acc = torch.zeros_like(p, dtype=torch.float32)
        for s, c in zip(seeds, coeffs):
            acc.add_(_noise_like(p, s).float(), alpha=float(c))
        p.add_(acc.to(p.dtype))


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens, batch_size):
    outs = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return outs


def score(model, tok, rows, args):
    texts = generate(model, tok, [r["prompt"] for r in rows], args.max_tokens, args.gen_batch_size)
    res = [countdown_reward(t, r["numbers"], r["target"]) for t, r in zip(texts, rows)]
    return {
        "reward": float(np.mean([x["reward"] for x in res])),
        "accuracy": float(np.mean([x["correct"] for x in res])),
        "format": float(np.mean([x["format"] for x in res])),
    }, texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--es-repo", required=True, help="path to a clone of VsonicV/es-at-scale (for the datasets)")
    ap.add_argument("--sigma", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=None, help="default: sigma/2")
    ap.add_argument("--population-size", type=int, default=30)
    ap.add_argument("--n-iterations", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=200, help="training prompts per iteration")
    ap.add_argument("--n-eval", type=int, default=None, help="eval prompts (default: full split)")
    ap.add_argument("--eval-freq", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--gen-batch-size", type=int, default=32)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default="runs/es_countdown")
    ap.add_argument("--save-model", action="store_true")
    args = ap.parse_args()
    alpha = args.alpha if args.alpha is not None else args.sigma / 2
    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=getattr(torch, args.dtype)).to(device)
    model.eval()

    train = load_countdown(os.path.join(args.es_repo, "datasets/train/countdown"), "train")
    evals = load_countdown(os.path.join(args.es_repo, "datasets/evaluation_suite/countdown"), "countdown_eval", n=args.n_eval)
    log_path = os.path.join(args.output_dir, "log.jsonl")
    log = open(log_path, "a")

    def write(rec):
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    m, _ = score(model, tok, evals, args)
    write({"iteration": 0, "eval": m, "config": {**vars(args), "alpha": alpha}})

    order = rng.permutation(len(train))
    cursor = 0
    for it in range(1, args.n_iterations + 1):
        t0 = time.time()
        if cursor + args.batch_size > len(order):
            order, cursor = rng.permutation(len(train)), 0
        batch = [train[j] for j in order[cursor : cursor + args.batch_size]]
        cursor += args.batch_size

        seeds = [int(s) for s in rng.integers(0, 2**31 - 1, size=args.population_size)]
        rewards = []
        for s in seeds:
            add_noise(model, s, args.sigma)
            r, _ = score(model, tok, batch, args)
            add_noise(model, s, -args.sigma)
            rewards.append(r["reward"])
        rewards = np.asarray(rewards)
        z = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        es_update(model, seeds, (alpha / args.population_size) * z)

        rec = {
            "iteration": it,
            "train_reward_mean": float(rewards.mean()),
            "train_reward_max": float(rewards.max()),
            "train_reward_std": float(rewards.std()),
            "seconds": round(time.time() - t0, 1),
        }
        if it % args.eval_freq == 0 or it == args.n_iterations:
            rec["eval"], _ = score(model, tok, evals, args)
        write(rec)

    if args.save_model:
        model.save_pretrained(os.path.join(args.output_dir, "model"))
        tok.save_pretrained(os.path.join(args.output_dir, "model"))


if __name__ == "__main__":
    main()
