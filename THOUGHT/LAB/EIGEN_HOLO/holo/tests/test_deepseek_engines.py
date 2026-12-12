"""Exercise the DeepSeek engines offline with one synthetic layer."""
import importlib
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
LAB = Path(__file__).resolve().parents[3]
MERA = "CAT_CAS.4_holographic.33_mera_compression"
PIPELINE = "EIGEN_HOLO.holo.weights.pipeline.02_wormhole"
ENGINES = {
    "_infinity_engine": "InfinityEngine",
    "_tape_engine": "CatalyticEngine",
    "_unified": "UnifiedEngine",
}
ATTENTION = "deepseek_v4_flash_attention_k256.holo"


def write_model(root, shared):
    """Keep the real head geometry, with a four-wide residual and rank two."""
    shards = root / "experts_shards"
    shards.mkdir(parents=True)
    torch.save({"w1": {"data": torch.eye(2, dtype=torch.int8), "scale": 0.5}},
               shards / "svh_shared.holo")
    table = torch.tensor([[1., -2., 3., 0.5], [0.25, 1., -0.5, 2.]])
    torch.save({"embed.weight": table, "head.weight": table.flip(0),
                "layers.0.attn_norm.weight": torch.tensor([0.5, 1., 1.5, 2.]),
                "layers.0.ffn_norm.weight": torch.ones(4), "norm.weight": torch.ones(4)},
               root / "ds_aux_weights.holo")
    weights = {"_svh": {}, "_svh_scales": {}, "_svh_ref": {}} if shared else {}
    for name, rows, cols in (("wq_a", 2, 4), ("wq_b", 64 * 512, 2),
                             ("wkv", 512, 4), ("wo_a", 8192, 4)):
        key = f"layers.0.attn.{name}.weight"
        left = (torch.arange(rows * 2) % 7 - 3).reshape(rows, 2).to(torch.int8)
        right = (torch.arange(2 * cols) % 5 - 2).reshape(2, cols).to(torch.int8)
        scale = 1 / 512 if name == "wo_a" else 1 / 8
        if shared:
            weights[key + ".U"] = left
            weights[key + ".scale"] = scale
            weights["_svh_ref"][key + ".U"] = name + ".weight.weight"
            weights["_svh"][name + ".weight"] = right
            weights["_svh_scales"][name + ".weight"] = 0.25
        else:
            weights[key + ".U"] = left.float() * scale
            weights[key + ".SVh"] = right.float() * 0.25
    torch.save(weights, root / ATTENTION)
    return table.unsqueeze(0)


@pytest.fixture
def cpu(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("An explicit CPU run touched CUDA")

    for method in ("is_available", "empty_cache", "memory_allocated"):
        monkeypatch.setattr(torch.cuda, method, forbidden)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(LAB))
    monkeypatch.setenv("THOUGHT_MODELS_DIR", str(tmp_path / "unused"))
    return tmp_path / "local weights"


@pytest.mark.parametrize("name", ENGINES)
def test_shared_class_forward_and_store_selection(name, cpu, monkeypatch):
    adapter = importlib.import_module(f"{MERA}.{name}")
    shared = importlib.import_module(f"{PIPELINE}.{name}")
    cls = getattr(adapter, ENGINES[name])
    assert cls is getattr(shared, ENGINES[name])
    assert adapter.main is shared.main
    flat, quantized = cpu / "flat", cpu / "shared"
    x = write_model(flat, False)
    write_model(quantized, True)
    first = cls(model_dir=flat, device="cpu")
    monkeypatch.setenv("THOUGHT_MODELS_DIR", str(quantized))
    second = cls(device="cpu")
    assert first.holo == flat and second.holo == adapter.HOLO == shared.HOLO == quantized
    assert adapter.AUX_PATH == quantized / "ds_aux_weights.holo"
    assert adapter.SHARDS == quantized / "experts_shards"
    original = x.clone()
    one, a = first.forward(x)
    two, b = second.forward(x)
    assert a["layers"] == b["layers"] == 1
    assert torch.isfinite(one).all() and not torch.equal(one, original)
    torch.testing.assert_close(one, two, rtol=0, atol=0)
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    if name == "_tape_engine":
        assert first.global_phase == second.global_phase == adapter.GLOBAL_PHASE != 0
        assert not first.ffn


@pytest.fixture(params=[False, True], ids=["flat", "shared-int8"])
def brain_model(cpu, monkeypatch, request):
    x = write_model(cpu, request.param)
    # This script selects its device and model directory at import time.
    script = LAB / "EIGEN_HOLO/holo/pipeline/05_inference/holographic_engine.py"
    with monkeypatch.context() as setup:
        setup.setenv("THOUGHT_MODELS_DIR", str(cpu))
        setup.setattr(torch.cuda, "is_available", lambda: False)
        brain = runpy.run_path(str(script))["HolographicBrain"]()
    cls = importlib.import_module(f"{PIPELINE}._unified").UnifiedEngine
    return brain, cls(model_dir=cpu, device="cpu"), x


def test_brain_factorized_projections_match_dense_weights(brain_model):
    brain, reference, x = brain_model
    dense = reference.attn_layers[0]

    def project(name, inputs):
        key = f"layers.0.attn.{name}.weight"
        projection = brain.attn[0][key]
        actual = projection.forward(inputs)
        torch.testing.assert_close(actual, inputs @ dense[key].T)
        assert projection.W is None
        return actual

    project("wq_b", project("wq_a", x))
    project("wkv", x)
    torch.testing.assert_close(brain._wo_a[0], dense["layers.0.attn.wo_a.weight"].half())


def test_brain_attention_matches_unified(brain_model):
    brain, reference, x = brain_model
    mixed = torch.cat((x, torch.zeros_like(x[:, :1]), x.flip(1)), dim=1)
    for tokens in (x, mixed):
        actual = brain._attention(tokens, 0)
        expected = reference._attention(tokens, 0)
        torch.testing.assert_close(actual, expected)


@pytest.fixture(params=[False, True], ids=["flat", "shared-int8"])
def tape_model(cpu, request):
    x = write_model(cpu, request.param)
    cls = importlib.import_module(f"{PIPELINE}._tape_engine").CatalyticEngine
    return cls(model_dir=cpu, device="cpu"), x


def test_tape_standard_attention_matches_unified(tape_model):
    tape, x = tape_model
    cls = importlib.import_module(f"{PIPELINE}._unified").UnifiedEngine
    reference = cls(model_dir=tape.holo, device="cpu")
    torch.testing.assert_close(tape._attention(x, 0), reference._attention(x, 0))


def test_tape_hermitian_attention_matches_complex_reference(tape_model):
    """Check the feature axis independently with complex128 matrix products."""
    tape, x = tape_model
    # Different directions in each channel, plus a zero vector in both.
    real = torch.cat((x, torch.zeros_like(x[:, :1])), dim=1)
    imag = torch.cat((x.flip(1) * 0.5, torch.zeros_like(x[:, :1])), dim=1)
    z = torch.complex(real.double(), imag.double())

    def weight(name):
        return tape.attn[0][f"layers.0.attn.{name}.weight"].to(z.dtype)

    def unit(v):
        return v / v.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)

    q = (z @ weight("wq_a").T @ weight("wq_b").T).unflatten(-1, (64, 512)).transpose(1, 2)
    k = (z @ weight("wkv").T).unsqueeze(1)
    q = torch.complex(unit(q.real), unit(q.imag))
    k = torch.complex(unit(k.real), unit(k.imag))
    scores = (q.conj() @ k.mT).real / (k.size(-1) ** 0.5)
    values = scores.softmax(-1).to(z.dtype) @ k
    magnitude = (values.abs().square() + 1e-12).sqrt().transpose(1, 2).flatten(2)
    projection = weight("wo_a").real
    expected = magnitude[..., :projection.size(0)] @ projection
    actual = tape._quantum_attention(real, imag, 0)
    torch.testing.assert_close(actual, expected.float(), rtol=1e-4, atol=1e-6)


def test_tape_forward_peak_on_two_token_fixture(tape_model):
    tape, x = tape_model
    output, _ = tape.forward(x)
    assert output.abs().max().item() == pytest.approx(1.50052309, abs=1e-6)


@pytest.mark.parametrize("package", [MERA, PIPELINE])
@pytest.mark.parametrize("name", ENGINES)
def test_local_command_from_another_directory(name, package, cpu, monkeypatch, capsys):
    write_model(cpu, True)

    def tokenizer(path, **options):
        assert Path(path) == cpu and options["local_files_only"]
        return SimpleNamespace(encode=lambda *a, **kw: torch.tensor([[0, 1]]),
                               decode=lambda ids, **kw: str(ids))

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer)))
    script = LAB.joinpath(*package.split("."), name + ".py")
    monkeypatch.setattr(sys, "argv", [str(script), "--model-dir", str(cpu), "--device", "cpu"])
    # Exercise the script bootstrap without relying on the test runner's Lab path.
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(LAB)])
    before = sys.path.copy()
    runpy.run_path(str(script), run_name="__main__")
    assert sys.path == before
    # Only the tape command changes after correcting its Q/K normalization.
    expected = {
        "_infinity_engine": "Generated tokens: [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]",
        "_tape_engine": "Gen: [0, 1, 0, 1, 0, 1, 0]",
        "_unified": "Generated: [0, 1, 0, 1, 0, 1, 0, 1, 0]",
    }
    assert expected[name] in capsys.readouterr().out


def test_optional_ffn_and_selective_expert_shard(cpu):
    write_model(cpu, True)
    torch.save({f"layers.0.ffn.shared_experts.w{i}.weight": torch.eye(4) for i in (1, 2, 3)},
               cpu / "ds_shared_ffn.holo")
    tape = importlib.import_module(f"{MERA}._tape_engine").CatalyticEngine(model_dir=cpu, device="cpu")
    x = torch.ones(1, 2, 4)
    torch.testing.assert_close(tape._ffn(x, 0), torch.nn.functional.silu(x))
    keys = [f"layers.0.ffn.experts.{i}.w1.weight" for i in (0, 1)]
    shard = {"_svh_ref": {key + ".U": "w1" for key in keys}}
    for key in keys:
        shard[key + ".U"] = torch.eye(2)
        shard[key + ".scale"] = 0.25
    torch.save(shard, cpu / "experts_shards/experts_layer_00.holo")
    inf = importlib.import_module(f"{MERA}._infinity_engine").InfinityEngine(model_dir=cpu, device="cpu")
    selected = inf._load_experts(0, [1])
    assert set(selected) == {1}
    torch.testing.assert_close(selected[1]["w1"], torch.eye(2) * 0.125)


def test_missing_input_does_not_create_model_directory(cpu):
    module = importlib.import_module(f"{PIPELINE}._unified")
    with pytest.raises(FileNotFoundError, match="svh_shared"):
        module.UnifiedEngine(model_dir=cpu, device="cpu")
    assert not cpu.exists()
