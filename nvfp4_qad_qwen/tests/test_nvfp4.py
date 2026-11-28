import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

import nvfp4


def test_e2m1_grid_is_fixed_point():
    g = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    assert torch.equal(nvfp4.round_to_e2m1(g), g)
    assert torch.equal(nvfp4.round_to_e2m1(-g), -g)
    assert torch.equal(nvfp4.round_to_e2m1(torch.tensor([0.7, 2.6, 5.1, 100.0])),
                       torch.tensor([0.5, 3.0, 6.0, 6.0]))


def test_each_block_has_at_most_8_magnitudes_and_keeps_max():
    torch.manual_seed(0)
    w = torch.randn(64, 256)
    q = nvfp4.nvfp4_fake_quant(w)
    for blk_w, blk_q in zip(w.reshape(-1, 16), q.reshape(-1, 16)):
        assert blk_q.abs().unique().numel() <= 8
        # block max maps onto FP4 max (6 * scale); FP8 scale rounding costs < ~7%
        assert torch.isclose(blk_q.abs().max(), blk_w.abs().max(), rtol=0.07)


def test_error_is_reasonable_and_padding_works():
    torch.manual_seed(0)
    w = torch.randn(32, 100)  # 100 is not a multiple of 16
    q = nvfp4.nvfp4_fake_quant(w)
    assert q.shape == w.shape
    rel = (q - w).norm() / w.norm()
    assert 0.03 < rel < 0.15, rel  # FP4 with micro-scaling: ~8-10% rel error on Gaussians


def test_ste_passes_gradient():
    x = torch.randn(4, 32, requires_grad=True)
    nvfp4.nvfp4_ste(x).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(100, 64)
        self.layers = nn.ModuleList([nn.ModuleDict({"q_proj": nn.Linear(64, 64), "mlp": nn.Linear(64, 256)})
                                     for _ in range(2)])
        self.lm_head = nn.Linear(64, 100, bias=False)

    def forward(self, x):
        h = self.embed(x)
        for l in self.layers:
            h = h + l["q_proj"](h)
            h = h + l["mlp"](h)[..., :64]
        return self.lm_head(h)


def test_quantize_model_filters_and_size():
    m = Tiny()
    # wrap so names look like HF ("model.layers.0.q_proj")
    wrapper = nn.Module(); wrapper.model = m
    swapped = nvfp4.quantize_model(wrapper)
    assert sorted(swapped) == sorted(f"model.layers.{i}.{k}" for i in range(2) for k in ("q_proj", "mlp"))
    assert type(m.lm_head) is nn.Linear
    rep = nvfp4.size_report(wrapper)
    assert 1.0 < rep["compression"] < 16 / 4.5
    out = m(torch.randint(0, 100, (2, 8)))
    out.sum().backward()
    assert m.layers[0]["q_proj"].weight.grad is not None


def test_all_quantized_gives_theoretical_max_ratio():
    lin = nn.Linear(64, 64, bias=False)
    rep = nvfp4.size_report(lin, filter_fn=lambda n, mod: isinstance(mod, nn.Linear))
    assert abs(rep["compression"] - 16 / 4.5) < 1e-9


def test_qad_recovers_ptq_error_on_toy_problem():
    """Distilling a fake-quant student from its FP teacher must reduce the gap."""
    torch.manual_seed(0)
    teacher = Tiny()
    wrapper_t = nn.Module(); wrapper_t.model = teacher
    student_w = nn.Module(); student_w.model = Tiny()
    student_w.model.load_state_dict(teacher.state_dict())
    nvfp4.quantize_model(student_w)
    s = student_w.model
    x = torch.randint(0, 100, (16, 12))
    kl = lambda: torch.nn.functional.kl_div(torch.log_softmax(s(x), -1), torch.log_softmax(teacher(x), -1),
                                            log_target=True, reduction="batchmean").item()
    before = kl()
    opt = torch.optim.Adam(s.parameters(), lr=1e-3)
    for _ in range(150):
        loss = torch.nn.functional.kl_div(torch.log_softmax(s(x), -1), torch.log_softmax(teacher(x).detach(), -1),
                                          log_target=True, reduction="batchmean")
        opt.zero_grad(); loss.backward(); opt.step()
    assert kl() < 0.75 * before, (before, kl())


def test_real_qwen3_module_names_and_distill_step():
    """Tiny random Qwen3 built from config (no download): checks the filter on
    real HF names and that one QAD step runs."""
    import pytest
    transformers = pytest.importorskip("transformers")
    import qad

    cfg = transformers.Qwen3Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    torch.manual_seed(0)
    teacher = transformers.Qwen3ForCausalLM(cfg).eval()
    student = transformers.Qwen3ForCausalLM(cfg)
    student.load_state_dict(teacher.state_dict())
    swapped = nvfp4.quantize_model(student)
    assert len(swapped) == 2 * 7  # q,k,v,o + gate,up,down per layer
    assert type(student.lm_head) is nn.Linear
    x = torch.randint(0, 512, (2, 32))
    with torch.no_grad():
        t = teacher(x).logits
    loss = qad.distill_loss(student(x).logits, t, 1.0)
    assert loss.item() > 0
    loss.backward()
    assert student.model.layers[0].self_attn.q_proj.weight.grad is not None
    m = qad.evaluate(student, teacher, [x], "cpu")
    assert m["kl_to_teacher"] > 0 and m["ppl"] > 1
