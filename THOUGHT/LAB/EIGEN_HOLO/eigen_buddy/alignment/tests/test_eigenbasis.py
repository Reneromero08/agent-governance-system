"""Exercise all seven historical injection entry points without a checkpoint."""
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def pair(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    monkeypatch.setenv("THOUGHT_EIGEN_DISTILL_DIR", str(tmp_path))
    from EIGEN_HOLO.eigen_buddy.core.attention import MultiHeadComplexAttention

    def attention():
        return MultiHeadComplexAttention(8, 4, geo_init=False)

    arrays = {
        "unused.k_proj": np.ones((2, 9)),
        "first.k_proj": np.full((1, 8), 2.),
        "second.k_proj": np.full((1, 8), 3j),
        "only.v_proj": np.full((2, 8), 4 + 2j),
    }
    np.savez(tmp_path / "eigenbuddy_distilled.holo.npz", **arrays)
    (tmp_path / "eigenbuddy_distilled.json").write_text(
        json.dumps({"only.v_proj": {"singular_values": [1., 3.]}})
    )
    return attention


@pytest.mark.parametrize("name", [
    "train_code", "train_swarm", "train_adapters", "code_ingestion",
    "train_catalytic", "train_humaneval", "catalytic_train",
])
def test_injection_layouts_and_real_rotation(pair, name):
    module = import_module("EIGEN_HOLO.eigen_buddy.distill.train." + name)
    layers = [pair(), pair()]
    if name == "train_humaneval":
        module.inject_eigenbasis(SimpleNamespace(layers=layers))
    elif name == "catalytic_train":
        module.inject_eigenbasis(SimpleNamespace(layers=[SimpleNamespace(attn=x) for x in layers]))
    else:
        layers = layers[:1]
        inject = module.inject if name == "train_catalytic" else module.inject_eigenbasis
        inject(layers[0])

    # At quarter turns the real and imaginary input components alternate.
    for layer in layers:
        for key in ("qr", "qi", "kr", "ki", "vr", "vi"):
            values = [2., -3., -2., 3.] if key[0] != "v" else [2., -(3**.5), -2., 3**.5]
            expected = torch.tensor(values).repeat_interleave(2)[:, None].expand(8, 8)
            torch.testing.assert_close(getattr(layer, key).weight, expected)


def test_missing_matching_grating_leaves_weights_untouched(pair, tmp_path):
    from EIGEN_HOLO.eigen_buddy.distill.eigenbasis import inject_eigenbasis

    np.savez(tmp_path / "eigenbuddy_distilled.holo.npz", k_proj=np.ones((1, 8)))
    layer = pair()
    before = {k: v.clone() for k, v in layer.state_dict().items()}
    with pytest.raises(ValueError, match="both K and V"):
        inject_eigenbasis(layer)
    torch.testing.assert_close(layer.state_dict(), before, rtol=0, atol=0)
