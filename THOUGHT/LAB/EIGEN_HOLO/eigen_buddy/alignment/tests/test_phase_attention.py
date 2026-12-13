"""CPU regression tests for the Eigen Buddy attention and phase variants."""

from importlib import import_module
from inspect import signature
import math
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
BUDDY = Path(__file__).resolve().parents[2]


@pytest.fixture
def buddy(monkeypatch):
    monkeypatch.syspath_prepend(str(BUDDY.parents[1]))
    return lambda name: import_module(f"EIGEN_HOLO.eigen_buddy.{name}")


def _reference(x, state, heads, merge, rotate):
    """Calculate attention directly with complex matrices."""
    batch, length, width = x.shape

    def project(name):
        weight = torch.complex(state[name + "r.weight"], state[name + "i.weight"])
        return (x @ weight.T).reshape(batch, length, heads, -1).transpose(1, 2)

    q, k, v = project("q"), project("k"), project("v")
    scores = q @ k.mH / math.sqrt(width // heads)
    future = torch.ones(length, length, dtype=torch.bool).triu(1)
    phase = scores.imag.masked_fill(future, 0.0)
    weights = scores.real.masked_fill(future, -torch.inf).softmax(dim=-1)
    weights = weights.to(x.dtype)
    if rotate:
        weights = weights * torch.exp(1j * phase)
    values = weights @ v
    if merge == "born":
        alignment = torch.complex(state["align_r"], state["align_i"])
        output = values.sum(dim=1).conj() @ alignment / math.sqrt(heads)
    else:
        projection = torch.complex(state["or_.weight"], state["oi.weight"])
        output = values.transpose(1, 2).reshape(batch, length, width) @ projection.T
    return output, phase


@pytest.mark.parametrize("source,rotate", [
    ("core.attention", True),
    ("models.language", False),
    ("eigen_buddy_tokenizer", False),
])
@pytest.mark.parametrize("merge,heads", [("concat", 2), ("born", 4)])
def test_checkpoint_and_causal_attention(buddy, source, rotate, merge, heads):
    cls = buddy(source).MultiHeadComplexAttention
    defaults = tuple(p.default for p in signature(cls).parameters.values())
    expected = (896, 16, "concat") if source == "eigen_buddy_tokenizer" else (16, 4, "concat", True)
    assert defaults == expected

    with torch.random.fork_rng(devices=[]):
        layer = cls(d_model=8, n_heads=heads, merge=merge)
    shapes = {f"{name}.weight": (8, 8) for name in ("qr", "qi", "kr", "ki", "vr", "vi")}
    if merge == "concat":
        shapes.update({"or_.weight": (8, 8), "oi.weight": (8, 8)})
    else:
        shapes["align_r"] = shapes["align_i"] = (8 // heads, 8)
        if source == "models.language":
            shapes["head_phase"] = (heads,)
            assert layer.track_c is False and layer.use_temperature is False
    assert {k: tuple(v.shape) for k, v in layer.state_dict().items()} == shapes

    generator = torch.Generator(device="cpu").manual_seed(12)
    state = {key: torch.randn(size, generator=generator) / 4 for key, size in shapes.items()}
    layer.load_state_dict(state, strict=True)
    x = torch.randn(2, 4, 8, dtype=torch.complex64, generator=generator)
    output, phase = layer(x)
    expected_output, expected_phase = _reference(x, state, heads, merge, rotate)
    torch.testing.assert_close(output, expected_output)
    torch.testing.assert_close(phase, expected_phase)
    assert phase.abs().max() > 0
    assert phase.triu(1).count_nonzero() == 0

    # Changing the last token must leave all earlier outputs unchanged.
    changed = x.clone()
    changed[:, -1] += 10 - 4j
    with torch.no_grad():
        torch.testing.assert_close(layer(changed)[0][:, :-1], output[:, :-1])
    gradient, = torch.autograd.grad(output.real.sum(), phase, allow_unused=True)
    if rotate:
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    else:
        assert gradient is None


def test_phase_aliases_and_gradient(buddy):
    phase = buddy("core.phase").PhaseAccumulator
    assert buddy("core.catalytic_core").PhaseAccumulator is phase
    assert buddy("models.language").PhaseAccumulator is phase
    assert buddy("models.language").CurvatureModulator is buddy("core.curvature").CurvatureModulator
    layer = phase(3)
    assert list(layer.state_dict()) == ["ang"]
    torch.testing.assert_close(layer.ang, torch.full((3,), 0.1))
    x = torch.ones(2, 4, 3, dtype=torch.complex64)
    output = layer(x)
    torch.testing.assert_close(output, torch.exp(0.1j * x))
    output.imag.sum().backward()
    torch.testing.assert_close(layer.ang.grad, torch.full((3,), 8 * math.cos(0.1)))


def test_bare_imports_in_fresh_interpreter():
    # Put models first to catch its math.py shadowing the standard library.
    script = """
import sys
from pathlib import Path
buddy = Path(sys.argv[1])
sys.path.insert(0, str(buddy / "models"))
import language
sys.path.insert(0, str(buddy))
import eigen_buddy_tokenizer
from core.phase import PhaseAccumulator
assert language.PhaseAccumulator is PhaseAccumulator
sys.path.insert(0, str(buddy / "core"))
import catalytic_core
import phase
assert catalytic_core.PhaseAccumulator is phase.PhaseAccumulator
"""
    subprocess.run([sys.executable, "-IB", "-c", script, str(BUDDY)], check=True, timeout=60)


def test_order_uses_unit_directions_and_matches_pairwise_loss(buddy, monkeypatch):
    attention = buddy("core.attention")
    phases = torch.tensor([[1+0j, 30j, -2+0j, 0j]], requires_grad=True)
    layer = attention.MultiHeadComplexAttention(8, 4)
    monkeypatch.setattr(layer, "_head_phases", lambda x: x)
    assert layer.kuramoto_order(phases) == pytest.approx(1/3)
    assert layer.kuramoto_order(100 * phases) == pytest.approx(1/3)
    assert layer.kuramoto_order(torch.zeros_like(phases)) == 0
    assert layer.kuramoto_order(torch.full_like(phases, 30j)) == pytest.approx(1)
    angles = phases[0, :3].angle()
    pairs = ((angles[:, None] - angles[None, :]) / 2).sin().square().mean()
    loss = layer.kuramoto_loss(phases, target_r=.7, coupling=.2)
    torch.testing.assert_close(loss, (.7 - 1/3)**2 + .2 * pairs)
    loss.backward()
    assert torch.isfinite(phases.grad).all()


def test_order_loss_propagates_to_all_projections(buddy):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(51)
        layer = buddy("core.attention").MultiHeadComplexAttention(8, 2)
        x = torch.randn(2, 7, 8, dtype=torch.complex64)
        z, _ = layer(x)
        r = layer.kuramoto_order(x)
        assert 0 <= r <= 1
        assert layer.kuramoto_order(100 * x) == pytest.approx(r, abs=1e-6)
        layer.kuramoto_loss(x, z).backward()
        for p in layer.parameters():
            assert torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
