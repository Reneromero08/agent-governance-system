"""CPU controls for the B7 fold, purification and real-reference comparisons."""
from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    package = "EIGEN_HOLO.holo.weights.pipeline.04_inference"
    fold = import_module(package + ".b7_complex_fold")
    purify = import_module(package + ".b7_purify")
    ref = import_module(package + ".b7_refcheck")
finally:
    sys.path.remove(_lab)


class Engine:
    """The mixer and MLP change different coordinates, making trace timing observable."""
    device = torch.device("cpu")
    num_layers = 4

    def __init__(self, scale):
        self.scale = scale

    def _embed(self, ids):
        return ids.float().unsqueeze(-1) + torch.arange(4).float()

    def _exact_weight(self, key):
        return torch.zeros(4)

    def _prefill_layer_mixer(self, layer, x, adapters):
        return self.scale * x.roll(1, dims=-1)

    def _mlp(self, x, layer, adapters):
        return -self.scale * x.roll(-1, dims=-1)

    def _rms_offset(self, x, w):
        return x / (x.square().mean(-1, keepdim=True) + fold.EPS).sqrt()

    def _lm_head(self, x):
        return x

    def prefill(self, ids, capture_hidden=False):
        x = self._embed(ids.unsqueeze(0))
        self.last_hidden_states = []
        for layer in range(self.num_layers):
            x = x + self._prefill_layer_mixer(layer, self._rms_offset(x, None), None)
            x = x + self._mlp(self._rms_offset(x, None), layer, None)
            if capture_hidden:
                self.last_hidden_states.append(x.clone())
        return self._rms_offset(x, None)


def test_corrupt_uses_phase_budget_and_direct_uses_component_budget():
    yH = torch.tensor([[1., 2., 3., 4.]], dtype=torch.complex64)
    yE = yH + torch.tensor([[1j, 4j, 2j, 3j]])
    a = (yE + yH) / (2**0.5)
    b = (yE - yH) / (2**0.5)
    rng = torch.Generator().manual_seed(7)

    def packet(mode):
        return fold.fold_stage(yE, yH, mode, 4, rng) * (2**0.5) - a

    correct = packet("si")
    corrupt = packet("corrupt")
    selected = torch.tensor([[False, True, False, True]])
    torch.testing.assert_close(correct, torch.where(selected, 1j * a.abs(), 0.))
    torch.testing.assert_close(corrupt.abs(), correct.abs())
    torch.testing.assert_close(packet("direct"), torch.where(b.abs() == b.abs().max(), b, 0.))
    assert not torch.allclose(corrupt, packet("corrupt"))


def test_purified_update_keeps_student_and_separates_support_phase_and_amplitude():
    yH = torch.tensor([[1., 2., 3., 4.]], dtype=torch.complex64)
    yE = yH + torch.tensor([[1j, 4j, 2j, 3j]])

    def update(mode):
        return purify._purify_stage(yE, yH, mode, 4, key=(0, "mix"),
                                    generator=torch.Generator().manual_seed(7))

    torch.testing.assert_close(update("baseline"), fold.fold_stage(yE, yH, "si", 4))
    torch.testing.assert_close(update("pure-exact"), yH + torch.tensor([[1j, 0., 3j, 0.]]))
    torch.testing.assert_close(update("exactmag"), yH + torch.tensor([[1j, 0., 2j, 0.]]) / (2**0.5))
    random = update("pure-random") - yH
    support = update("exactsupport") - yH
    torch.testing.assert_close(random.abs(), torch.tensor([[1., 0., 3., 0.]]))
    torch.testing.assert_close(support.abs(), torch.tensor([[0., 2., 0., 4.]]))
    # Both controls draw the same angles while varying only the support.
    torch.testing.assert_close(random[:, ::2].angle(), support[:, 1::2].angle())
    assert not torch.allclose(random, update("pure-exact") - yH)


def test_cache_separates_stages_and_deranges_layers():
    exact, student = Engine(0.3), Engine(0.1)
    cache = purify.run_path(exact, student, torch.tensor([1, 2]), "pure-exact", 4, return_phases=True)
    assert set(cache) == {(layer, stage) for layer in range(4) for stage in ("mix", "mlp")}
    assert not torch.equal(cache[0, "mix"], cache[0, "mlp"])
    y = torch.ones(3, 4, dtype=torch.complex64)
    for mode, source in (("pure-swap", 0), ("pure-swapL", 2)):
        for stage in ("mix", "mlp"):
            update = purify._purify_stage(y, y, mode, 4, key=(0, stage), swap=cache, num_layers=4)
            expected = torch.exp(1j * cache[source, stage][[0, 1, 1]])
            torch.testing.assert_close((update - y)[:, ::2], expected)
    with pytest.raises(ValueError, match="Missing swapped"):
        purify._purify_stage(y, y, "pure-swap", 4, key=(0, "mix"), swap={})


def test_reference_matches_post_mlp_and_uses_conjugated_carrier():
    exact, ids = Engine(0.3), torch.tensor([1, 2, 3])
    layers, cosine, relative = ref.compare_reference(exact, ids)
    assert layers == pytest.approx([1.] * exact.num_layers)
    assert cosine == pytest.approx(1.) and relative < 1e-6
    x, c = ref.manual_loop(exact, ids, with_carrier=True)
    xc, cc = ref.manual_loop(exact, ids, with_carrier=True, conjugate=True)
    torch.testing.assert_close(xc, x)
    torch.testing.assert_close(cc, -c)
    assert c.abs().sum() > 0


def test_prompt_swap_never_borrows_from_itself(monkeypatch):
    lines = ["1", "2", "3"]
    donors = []

    def tokenize(line, return_tensors):
        return {"input_ids": torch.tensor([[int(line)]])}

    def fake_path(exact, student, ids, mode, B, **kwargs):
        if kwargs.get("return_phases"):
            return ids.item()
        if mode == "pure-swap":
            donors.append((ids.item(), kwargs["swap_phases"]))
        elif mode == "pure-swapL":
            assert kwargs["swap_layer_phases"] == ids.item()
        return torch.ones(2)

    args = SimpleNamespace(bandwidth=4, seed=7)
    monkeypatch.setattr(purify.probe, "setup_b7", lambda: (args, None, None, tokenize, lines))
    monkeypatch.setattr(purify, "run_path", fake_path)
    purify.main()
    assert donors == [(1, 3), (2, 1), (3, 2)]


def test_commands_use_cpu_setup_and_do_not_reseed_global_rng(monkeypatch, capsys):
    exact, student = Engine(0.3), Engine(0.1)
    args = SimpleNamespace(bandwidth=4, seed=7)

    def setup(reference=False):
        def tokenize(text, return_tensors):
            return {"input_ids": torch.tensor([[1, int(text)]])}
        return args, exact, student, tokenize, ["2", "3"]

    monkeypatch.setattr(fold.probe, "setup_b7", setup)
    before = torch.random.get_rng_state()
    for command, expected in ((fold, "corrupt"), (purify, "exactsupport"), (ref, "radial null")):
        command.main()
        assert expected in capsys.readouterr().out
    assert torch.equal(before, torch.random.get_rng_state())
