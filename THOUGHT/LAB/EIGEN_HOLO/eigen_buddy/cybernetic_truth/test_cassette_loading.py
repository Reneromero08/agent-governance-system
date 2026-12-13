"""Offline checks of the 0.5B cassette commands and projection calibration."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
save_file = pytest.importorskip("safetensors.torch").save_file
nn = torch.nn

_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    from EIGEN_HOLO.eigen_buddy.cybernetic_truth import (
        _cassette,
        _components,
        _oracle_engine,
        test_0_5b_cybernetic,
    )
finally:
    sys.path.remove(_lab)


class TinyRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer("inv_freq", torch.tensor([1., 0.25]), persistent=False)


class TinyCheckpoint(nn.Module):
    def __init__(self, config, dtype=torch.bfloat16):
        super().__init__()
        self.tokens = nn.Embedding(3, 2, dtype=dtype)
        self.lm_head = nn.Linear(2, 3, bias=False, dtype=dtype)
        self.lm_head.weight = self.tokens.weight
        self.proj = nn.Linear(2, 2, dtype=dtype)
        self.norm = nn.LayerNorm(2, dtype=dtype)
        self.rotary = TinyRotaryEmbedding(config)


def cassette():
    return {
        "tokens.weight.U": torch.tensor([[1.], [2.], [3.]]),
        "tokens.weight.SVh": torch.tensor([[2., -1.]]),
        "proj.weight.U": torch.tensor([[1.], [3.]]),
        "proj.weight.SVh": torch.tensor([[1., 2.]]),
        "norm.bias": torch.tensor([7., 8.]),
    }


@pytest.mark.parametrize("entry", [_oracle_engine, test_0_5b_cybernetic])
def test_local_cassette_commands(entry, tmp_path, monkeypatch):
    # Stub only the config/model factories. Read shards and restore buffers through
    # the real local loader, including the shared parameter absent from the shard.
    def config(root, *, local_files_only):
        assert root == tmp_path and local_files_only
        return SimpleNamespace()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=config),
        AutoModelForCausalLM=SimpleNamespace(from_config=TinyCheckpoint),
    ))
    (tmp_path / "config.json").write_text("{}")
    save_file({
        "tokens.weight": torch.full((3, 2), 11.),
        "proj.weight": torch.eye(2),
        "proj.bias": torch.tensor([4., 5.]),
        "norm.weight": torch.tensor([3., 6.]),
        "norm.bias": torch.zeros(2),
    }, str(tmp_path / "model.safetensors"))
    path = tmp_path / "sample.holo"
    torch.save(cassette(), path)
    seen = []
    monkeypatch.setattr(entry, "load_tokenizer", lambda args: None)
    if entry is _oracle_engine:
        callback = "oracle_inference"
    else:
        callback = "cybernetic_inference"
        monkeypatch.setattr(entry, "get_truth_vector_C", lambda *args: None)
    monkeypatch.setattr(entry, callback, lambda model, *args, **kwargs: seen.append(model))
    entry.main(["--device", "cpu", "--model-dir", str(tmp_path), "--holo-path", str(path)])

    model, = seen
    assert not model.training
    assert all(p.dtype == torch.bfloat16 and p.device.type == "cpu" for p in model.parameters())
    torch.testing.assert_close(model.rotary.inv_freq, torch.tensor([1., 0.25]))
    torch.testing.assert_close(model.norm.weight.float(), torch.tensor([3., 6.]))
    torch.testing.assert_close(model.norm.bias.float(), torch.tensor([7., 8.]))
    assert model.lm_head.weight is model.tokens.weight
    torch.testing.assert_close(model.tokens.weight.float(), torch.tensor([[2., -1.], [4., -2.], [6., -3.]]))
    assert isinstance(model.proj, entry.HoloLinear)
    observed = model.proj(torch.eye(2, dtype=torch.bfloat16))
    torch.testing.assert_close(observed.float(), torch.tensor([[5., 8.], [6., 11.]]))


@pytest.mark.parametrize("fault, message", [
    ("missing_u", "Incomplete"),
    ("missing_svh", "Incomplete"),
    ("empty", "No U/SVh"),
    ("bad_rank", "shapes"),
    ("bad_width", "shapes"),
    ("bad_value", "Invalid cassette"),
    ("unknown", "Unsupported"),
    ("ambiguous", "dense tensor"),
])
def test_rejects_invalid_pairs_before_mutation(fault, message):
    model = TinyCheckpoint(None)
    before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    weights = cassette()
    if fault == "missing_u":
        weights.pop("tokens.weight.U")
    elif fault == "missing_svh":
        weights.pop("proj.weight.SVh")
    elif fault == "empty":
        weights = {}
    elif fault == "bad_rank":
        weights["proj.weight.U"] = torch.ones(2, 2)
    elif fault == "bad_width":
        weights["tokens.weight.SVh"] = torch.ones(1, 3)
    elif fault == "bad_value":
        weights["proj.weight.U"][0, 0] = float("nan")
    elif fault == "unknown":
        weights["other.weight.U"] = torch.eye(2)
        weights["other.weight.SVh"] = torch.eye(2)
    elif fault == "ambiguous":
        weights["proj.weight"] = torch.eye(2)

    with pytest.raises(ValueError, match=message):
        _cassette.patch_model_with_holo(model, weights)
    torch.testing.assert_close(model.state_dict(), before)


@pytest.mark.parametrize("rank, modes, has_bias, freeze_bias", [
    (2, None, True, False),
    (128, None, False, True),
    (3, [2, 0], True, True),
])
def test_projection_matches_calibration_math(rank, modes, has_bias, freeze_bias):
    original = torch.tensor([
        [3., -0.25, 1., 0.5],
        [0.75, 1., -2., 0.25],
        [1.5, 0.5, 1., -1.],
    ], dtype=torch.bfloat16)
    linear = nn.Linear(4, 3, bias=has_bias, dtype=original.dtype)
    with torch.no_grad():
        linear.weight.copy_(original)
    bias = linear.bias
    if bias is not None:
        original_bias = bias.detach().clone()

    # Independent reference for the former per-script SVD and mode indexing.
    u, s, vh = torch.linalg.svd(original.float(), full_matrices=False)
    keep = slice(None, rank) if modes is None else modes
    u, s, vh = u[:, keep], s[keep], vh[keep, :]
    expected = u.bfloat16() @ (s.unsqueeze(1) * vh).bfloat16()

    teacher = _components.projection_modes(linear, rank, modes=modes)
    torch.testing.assert_close(teacher, (u, s, vh), atol=0, rtol=0)
    torch.testing.assert_close(linear.weight, original)
    assert linear.weight.requires_grad and all(not tensor.requires_grad for tensor in teacher)

    raw_vh = _components.compress_projection(linear, rank, modes=modes, freeze_bias=freeze_bias)
    torch.testing.assert_close(raw_vh, vh, atol=0, rtol=0)
    torch.testing.assert_close(linear.weight, expected, atol=0, rtol=0)
    assert not linear.weight.requires_grad
    assert linear.bias is bias
    if bias is not None:
        torch.testing.assert_close(bias, original_bias)
        assert bias.requires_grad == (not freeze_bias)
