"""Offline checks (no model download): reward rules and the ES noise/update maths."""
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from countdown import countdown_reward
from es_finetune import add_noise, es_update, _noise_like


def test_reward():
    good = " 3+4=7, 7*2=14</think>\n<answer>(3+4)*2</answer>"
    assert countdown_reward(good, [3, 4, 2], 14) == {"reward": 1.1, "format": 1.0, "correct": 1.0}
    wrong = " hmm</think>\n<answer>3+4+2</answer>"
    assert countdown_reward(wrong, [3, 4, 2], 14)["reward"] == 0.1
    reuse = " x</think>\n<answer>3*4+2-0</answer>"
    assert countdown_reward(reuse, [3, 4, 2], 14)["correct"] == 0.0
    assert countdown_reward("no tags", [1], 1)["reward"] == 0.0


def _tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2)
    return Qwen2ForCausalLM(cfg).eval()


def test_perturb_restore_exact_enough():
    m = _tiny()
    ref = [p.clone() for p in m.parameters()]
    add_noise(m, 123, 1e-3)
    assert any((p - r).abs().max() > 0 for p, r in zip(m.parameters(), ref))
    add_noise(m, 123, -1e-3)
    assert max((p - r).abs().max().item() for p, r in zip(m.parameters(), ref)) < 1e-6


def test_update_matches_formula():
    m = _tiny()
    ref = [p.clone() for p in m.parameters()]
    seeds, coeffs = [1, 2, 3], [0.5, -0.25, 0.1]
    es_update(m, seeds, coeffs)
    for p, r in zip(m.parameters(), ref):
        expected = r + sum(c * _noise_like(r, s) for s, c in zip(seeds, coeffs))
        assert torch.allclose(p, expected, atol=1e-6)


def test_es_climbs_toy_reward():
    """ES with this update rule should increase a smooth reward on the tiny model."""
    import numpy as np
    m = _tiny()
    x = torch.randint(0, 64, (4, 8))
    tgt = 7

    def reward():
        with torch.no_grad():
            return m(x).logits[:, -1].log_softmax(-1)[:, tgt].mean().item()

    rng = np.random.default_rng(0)
    start = reward()
    sigma, alpha, n = 1e-2, 5e-3, 16
    for _ in range(30):
        seeds = [int(s) for s in rng.integers(0, 2**31 - 1, n)]
        rs = []
        for s in seeds:
            add_noise(m, s, sigma); rs.append(reward()); add_noise(m, s, -sigma)
        rs = np.asarray(rs)
        es_update(m, seeds, alpha / n * (rs - rs.mean()) / (rs.std() + 1e-8))
    assert reward() > start + 0.05, (start, reward())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
