"""Countdown task: prompt loading and reward, following the paper's setup.

Reward = 0.1 * format_reward + answer_reward, where
  format_reward = 1.0 for an exact "<think>...</think>\n<answer>...</answer>" envelope,
                  else 0.1 (think tag present) + 0.5 (answer tag present);
  answer_reward = 1.0 iff the last <answer> uses every input number exactly once
                  and evaluates to the target.
This is an independent re-implementation of the rule described in the paper and
used in the official repo (VsonicV/es-at-scale).
"""
import re

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_FULL = re.compile(r"^<think>.*?</think>\n<answer>.*?</answer>$", re.DOTALL)
_SAFE = re.compile(r"^[0-9+\-*/() ]+$")


def format_reward(response: str) -> float:
    if _FULL.match(response):
        return 1.0
    return (0.1 if _THINK.search(response) else 0.0) + (0.5 if _ANSWER.search(response) else 0.0)


def answer_reward(response: str, numbers, target) -> float:
    matches = _ANSWER.findall(response)
    if not matches:
        return 0.0
    expr = matches[-1].strip()
    if not expr or not _SAFE.match(expr):
        return 0.0
    if sorted(int(n) for n in re.findall(r"\d+", expr)) != sorted(int(n) for n in numbers):
        return 0.0
    try:
        value = eval(expr, {"__builtins__": None}, {})  # expr is restricted to digits/operators
    except Exception:
        return 0.0
    return 1.0 if abs(float(value) - float(target)) < 1e-5 else 0.0


def countdown_reward(completion: str, numbers, target) -> dict:
    # The prompt ends with "<think>", so the completion does not repeat it.
    response = "<think>" + completion
    f = format_reward(response)
    a = answer_reward(response, numbers, target)
    return {"reward": 0.1 * f + a, "format": f, "correct": a}


def load_countdown(path: str, split: str, n: int | None = None, offset: int = 0):
    """Load (prompt, numbers, target) rows from a HuggingFace DatasetDict saved on disk.

    The paper's train/eval splits ship with the official repo:
      <es-at-scale>/datasets/train/countdown            (split "train")
      <es-at-scale>/datasets/evaluation_suite/countdown (split "countdown_eval")
    """
    from datasets import load_from_disk

    ds = load_from_disk(path)[split]
    end = len(ds) if n is None else min(len(ds), offset + n)
    rows = ds.select(range(offset, end))
    return [
        {"prompt": r["context"], "numbers": list(r["numbers"]), "target": r["target"]}
        for r in rows
    ]
