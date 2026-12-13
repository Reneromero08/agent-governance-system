"""Offline controls for GPT-2 phase validation and compact residual projection."""
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
ROOT = "EIGEN_HOLO.holo.weights.pipeline"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    return SimpleNamespace(
        runner=import_module(ROOT + ".05_validate.phase.tasks_345"),
        signal=import_module(ROOT + ".05_validate.phase.task1_plv"),
        trace=import_module(ROOT + ".05_validate.phase.task2_dispersion"),
        adapter=import_module(ROOT + ".03_adapter.flat_llm_adapter"),
    )


@pytest.mark.parametrize("length", [7, 8])
def test_phase_gradient_and_known_quarter_cycle(modules, length):
    signal = modules.signal
    angle = torch.arange(length) * (2 * torch.pi / length)
    source = (3 + angle.cos()).view(1, length, 1)
    shifted = (3 + angle.sin()).view_as(source).requires_grad_()
    torch.testing.assert_close(signal.analytic_heads(source, 1).flatten(), torch.exp(1j * angle))
    assert signal.phase_loss(source * 5, source, 1).item() == pytest.approx(0, abs=1e-6)
    error = signal.phase_loss(shifted, source, 1)
    assert error.item() == pytest.approx(1, abs=1e-6)
    error.backward()
    assert torch.isfinite(shifted.grad).all() and shifted.grad.abs().max() > 0
    assert signal.phase_loss(source, torch.zeros_like(source), 1) == 0


def test_plv_handles_prompt_boundaries_and_constant_phase_offsets(modules):
    def example(n, offset):
        a = torch.arange(n) * (2 * torch.pi / n)
        return torch.stack([offset + a.cos(), offset + a.sin()], -1)[None]

    group = [example(8, 10), example(13, 2)]
    report = modules.signal.locking_report({0: group}, 2)
    assert report["tokens"] == 21
    assert report["per_layer_plv"] == pytest.approx([1.0], abs=1e-6)
    assert report["measured_pairs"] == 1
    with pytest.raises(ValueError, match="measurable"):
        modules.signal.locking_report({0: [torch.zeros(1, 9, 2)]}, 2)


def test_pca_basis_and_cached_training_exclude_test_tokens(modules):
    g = torch.Generator().manual_seed(2)
    rows = [tuple(torch.randn(3, 1, 6, 8, generator=g)) for _ in range(3)]
    a = modules.runner.prepare(rows[:1], rows[1:2], rows[2:], 3, 2)
    b = modules.runner.prepare(rows[:1], [], [tuple(100 * q for q in rows[2])], 3, 2)
    torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
    torch.testing.assert_close(a[1][0], b[1][0], rtol=0, atol=0)
    with pytest.raises(ValueError, match="Rank"):
        modules.runner.prepare(rows[:1], [], [], 6, 2)


def test_causal_prefix_and_lags_do_not_use_future_or_cross_prompts(modules):
    trace = modules.trace
    g = torch.Generator().manual_seed(3)
    x = torch.randn(1, 13, 8, generator=g)
    y = torch.randn(1, 13, 8, generator=g)
    rows = trace.prefix_trace(x, y, 2)
    x[:, 9:] *= 500
    assert trace.prefix_trace(x, y, 2)[:4] == rows[:4]
    lags = trace.error_lags([rows[:4], rows[4:]])
    assert lags["pairs"] == 6
    assert all(abs(v) <= 1 for k, v in lags.items() if k != "pairs")
    assert trace.error_lags([rows[:2]])["current_error"] is None
    flags = trace.monitor([rows[:4]], [rows[4:]])
    assert flags["calibration_tokens"] == 4 and len(flags["flags"]) == 4
    expected = sum(row["phase_disp"] for row in rows[:4]) / 4
    assert flags["baseline_mean"] == pytest.approx(expected)
    wide = trace.monitor([[{"phase_disp": 0.4}, {"phase_disp": 1.}]], [rows])
    assert not wide["warning_reachable"] and not wide["critical_reachable"]


def test_identical_capacity_and_fractional_allocation(modules):
    allocate = modules.runner.allocate_widths
    assert allocate([.3] * 12) == [64] * 12
    sizes = allocate([0, .9, .3, .7], 11)
    assert sum(sizes) == 44 and min(sizes) > 0 and sizes[0] > sizes[1]


def test_kv_tail_queries_match_causal_full_attention(modules):
    a = modules.adapter
    q, k, v = torch.randn(3, 2, 7, 8, generator=torch.Generator().manual_seed(50))
    q.requires_grad_()
    whole = a.compute_attention_output(q, k, v, 2, .5)
    assert not whole.requires_grad
    for n in (1, 3, 7):
        result = a.compute_attention_output_train(q[:, -n:], k, v, 2, .5)
        torch.testing.assert_close(result, whole[:, -n:])
        assert result.requires_grad
    with pytest.raises(ValueError):
        a.compute_attention_output(q, k[:, :-1], v, 2, .5)


@pytest.mark.parametrize("k", [2, 7])
def test_compact_projection_and_legacy_checkpoints(modules, k):
    cls = modules.adapter.LowRankAdapter
    g = torch.Generator().manual_seed(4)
    basis = torch.linalg.qr(torch.randn(8, 8, generator=g)).Q.T.contiguous()
    z = torch.randn(2, 5, k, generator=g)
    x = torch.randn(2, 5, 8, generator=g)
    adapter = cls(k, 8)
    rng = torch.random.get_rng_state()
    adapter.set_residual_subspace(basis[:k])
    assert torch.equal(rng, torch.random.get_rng_state())
    delta = adapter(z, x) - x
    assert delta.abs().max() > 0
    torch.testing.assert_close(delta @ basis[:k].T, torch.zeros_like(z), atol=1e-6, rtol=0)
    fresh = cls(k, 8)
    fresh.load_state_dict(adapter.state_dict())
    torch.testing.assert_close(fresh(z, x), x + delta)
    old = {name: t for name, t in adapter.state_dict().items() if name != "pca_basis"}
    old["residual_proj"] = basis[k:]
    fresh.load_state_dict(old, strict=True)
    # Historical one-row complement checkpoints bypassed the correction.
    torch.testing.assert_close(fresh(z, x), x if k == 7 else x + delta)


@pytest.fixture
def tiny():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.GPT2Config(n_layer=2, n_head=2, n_embd=8, n_positions=32, vocab_size=32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8)
        model = transformers.GPT2LMHeadModel(cfg).eval()

    def tokenizer(text, **kwargs):
        return {"input_ids": torch.tensor([[ord(c) % 32 for c in text[:14]]])}
    return model, tokenizer


def test_captured_heads_match_gpt2_and_hooks_are_released(modules, tiny):
    model, tokenizer = tiny
    a = modules.adapter
    model.train()
    before = []
    attn = model.transformer.h[1].attn
    handle = attn.c_proj.register_forward_pre_hook(lambda m, args: before.append(args[0].clone()))
    try:
        qkv = a.collect_qkv_all_layers(model, tokenizer, ["a test", "other test"])
    finally:
        handle.remove()
    assert model.training
    for row, expected in zip(qkv[1], before, strict=True):
        torch.testing.assert_close(a.compute_attention_output(*row, 2, .5), expected)
    assert a.activation_rows(qkv[1])["k"].shape == (16, 8)
    def invalid_tokenizer(*args, **kwargs):
        raise RuntimeError("failed")

    with pytest.raises(RuntimeError, match="failed"):
        a.collect_qkv_all_layers(model, invalid_tokenizer, ["a"])
    assert model.training and not attn.c_attn._forward_hooks


def test_all_tasks_and_matched_training(modules, tiny, tmp_path, monkeypatch):
    r = modules.runner
    monkeypatch.setattr(r, "load_gpt2", lambda device: tiny)
    monkeypatch.setattr(r, "prompts", lambda: (["training one", "training two"], ["tuning now"], ["testing now"]))
    state = torch.random.get_rng_state()
    reports = {}
    for task in range(1, 6):
        path = tmp_path / f"task{task}.json"
        report = r.run(task, epochs=1, ranks=(2,), output=path)
        assert report == json.loads(path.read_text())
        reports[task] = report
    assert torch.equal(state, torch.random.get_rng_state())
    assert reports[1]["tokens"] == len("training onetraining two")
    assert reports[2]["results"]["2"]["error_correlations"]["pairs"] == 5
    arms = reports[3]["results"]["2"]
    assert len({arm["pca"] for arm in arms.values()}) == 1
    assert arms["lambda_0.0"]["ada"] != arms["lambda_1.0"]["ada"]
    budget = reports[4]["results"]["2"]
    assert budget["uniform"] == arms["lambda_0.0"]
    assert len({arm["parameters"] for arm in budget.values()}) == 1
    assert reports[5]["results"]["2"]["calibration_tokens"] == 5


def test_preflight_protects_prior_evidence(modules, tmp_path, monkeypatch):
    r = modules.runner
    monkeypatch.setattr(r, "load_gpt2", lambda device: pytest.fail("model load attempted"))
    target = tmp_path / "previous.json"
    target.write_text("prior evidence")
    with pytest.raises(FileExistsError):
        r.run(3, output=target)
    assert target.read_text() == "prior evidence"
    with pytest.raises(ValueError, match="outside"):
        r.run(3, output=Path(r.__file__).parent / "new-report.json")


@pytest.mark.parametrize("name", ["complex_gpt2_compress", "task3_diagnostics"])
def test_legacy_probes_share_differentiable_attention(modules, name):
    probe = import_module(ROOT + ".03_adapter." + name)
    assert probe.compute_cosine_sim is modules.adapter.compute_cosine_sim
    q, k, v = [x.clone().requires_grad_() for x in torch.linspace(-1, 1, 72).reshape(3, 1, 3, 8)]
    actual = probe.compute_attention_output(q, k, v, 2, .5)
    heads = [x.view(1, 3, 2, 4).transpose(1, 2) for x in (q, k, v)]
    expected = torch.nn.functional.scaled_dot_product_attention(*heads, is_causal=True)
    expected = expected.transpose(1, 2).reshape_as(actual)
    torch.testing.assert_close(actual, expected)
    for result, reference in zip(torch.autograd.grad(actual.sum(), (q, k, v)),
                                 torch.autograd.grad(expected.sum(), (q, k, v)), strict=True):
        torch.testing.assert_close(result, reference)
