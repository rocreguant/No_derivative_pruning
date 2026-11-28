# Reproduction: Evolution Strategies at Scale (LLM fine-tuning without backprop)

Paper: Qiu et al., *Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning*,
arXiv:2509.24372. Official code: [VsonicV/es-at-scale](https://github.com/VsonicV/es-at-scale).

**Status: code only, no experiment has been run yet.** The cloud machine used so far has
4 CPU cores, no GPU, and no network access to Hugging Face, so no model weights could be
downloaded. The numbers in "Results" below are still to be filled in.

## What is here

| File | Purpose |
|---|---|
| `es_finetune.py` | Single-process PyTorch/transformers port of the paper's ES trainer (runs on one GPU or on CPU) |
| `countdown.py` | Countdown prompts loader and reward (0.1 × format + answer correctness), as in the paper |
| `test_es.py` | Offline checks: reward rules, perturb/restore round-trip, update formula, and ES improving a toy objective on a tiny Qwen2 model |
| `requirements.txt` | Python dependencies |

The method, per iteration: sample N seeds; for each, add `sigma * eps(seed)` to **all** weights,
score the perturbed model on the same prompt batch with greedy decoding, and subtract the noise
again; z-score the N rewards; apply `theta += alpha/N * sum_i z_i * eps(seed_i)` (accumulated in
float32). Defaults match the paper's Countdown setting: sigma = 1e-3, alpha = sigma/2, N = 30,
200 prompts per iteration, 512 new tokens, 500 iterations.

Differences from the official trainer: no Ray/vLLM (plain `model.generate`, so it is much
slower), and population members are evaluated one after another rather than in parallel. The
noise is generated per tensor from the seed exactly as in the official worker.

## Running

The Countdown train/eval splits ship with the official repo. Its licence allows academic and
educational use only, so the data is loaded from a local clone rather than copied here.

```bash
git clone https://github.com/VsonicV/es-at-scale ../../es-at-scale
pip install -r requirements.txt
python test_es.py                      # offline sanity checks

# Paper setting, scaled to the smallest model (needs a GPU; about 10-20 GPU-hours with this port's
# plain generate, faster with the official vLLM trainer)
python es_finetune.py --es-repo ../../es-at-scale --model-name Qwen/Qwen2.5-0.5B-Instruct \
    --dtype bfloat16 --gen-batch-size 200 --output-dir runs/qwen05b_countdown

# CPU smoke run (heavily cut down: will not reproduce the paper's gains)
python es_finetune.py --es-repo ../../es-at-scale --population-size 8 --batch-size 16 \
    --n-eval 100 --max-tokens 256 --n-iterations 20 --eval-freq 5 --gen-batch-size 16
```

Each run writes `log.jsonl` (per-iteration population reward, periodic eval accuracy).

## Results

| Model | Setting | Base accuracy | ES accuracy | Paper (ES) |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | Countdown, 2,000 eval prompts | not run yet | not run yet | see note |

Note: I could not open the paper from this machine (arXiv is blocked too). Fill the "Paper"
column from its Countdown table before comparing.

## Cost estimate

These are my own estimates. Neither the paper nor the repo states GPU-hours.

- One 0.5B Countdown run (500 iterations × 30 members × 200 prompts): about 10-20 H100-hours,
  roughly $25-60 rented.
- Main Countdown table (about 6-7 Qwen/Llama models, 0.5B to 7B, plus PPO/GRPO baselines) and the
  7B math runs: about 1,000-3,000 GPU-hours, roughly $2,000-9,000.
