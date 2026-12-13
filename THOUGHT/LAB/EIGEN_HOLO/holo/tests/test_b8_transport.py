"""CPU controls for the two B8 transport conventions and the exact suffix."""
from importlib import import_module
import math
from pathlib import Path
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
ROOT = "EIGEN_HOLO.holo.weights.pipeline.04_inference"


class TinyEngine:
    """One extra layer after the eight transport stages catches early readout."""
    device = torch.device("cpu")
    num_layers = 9

    def __init__(self, gain):
        self.gain = gain
        self.calls = []

    def _embed(self, ids):
        return torch.stack((ids.float(), 1.0 - 0.25 * ids.float()), dim=-1)

    def _exact_weight(self, name):
        return torch.zeros(2)

    def _prefill_layer_mixer(self, layer, x, adapters):
        self.calls.append((2 * layer, x))
        return self.gain * x.flip(-1)

    def _mlp(self, x, layer, adapters):
        self.calls.append((2 * layer + 1, x))
        return self.gain * x * torch.tensor([1., -0.5])

    def _lm_head(self, x):
        return x


@pytest.fixture
def case(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    wilson = import_module(ROOT + ".b8_transport")
    minimal = import_module(ROOT + ".b8min_transport")
    turn = torch.tensor([[0., -1.], [1., 0.]])
    return SimpleNamespace(wilson=wilson, minimal=minimal, exact=TinyEngine(.07),
                           student=TinyEngine(-.04), ids=torch.tensor([2, 5]),
                           frames=[torch.eye(2)] * 8 + [turn] * 8)


def tokens(line, return_tensors):
    return {"input_ids": torch.tensor([[int(c) for c in line]])}


def test_exact_reference_and_suffix_resume_after_completed_stage(case):
    exact, module = case.exact, case.minimal
    states, labels, logits = module.exact_trajectory(exact, case.ids)
    assert labels[-1] == "L7mlp" and len(states) == 16
    assert [t for t, _ in exact.calls] == [t for t in range(18) for _ in range(2)]
    x = exact._embed(case.ids[None])
    c = module.carrier(2, 2, x.device).imag[None]
    for t in range(18):
        stage = "mix" if t % 2 == 0 else "mlp"
        y, _ = module.stage_forward(exact, exact, x, c, t // 2, stage, need_exact=False)
        x, c = x + y.real, c + y.imag
        if t in (14, 15):
            exact.calls.clear()
            suffix = module.exact_suffix(exact, x, c, 7, stage)
            assert [s for s, _ in exact.calls] == [s for s in range(t + 1, 18) for _ in range(2)]
            torch.testing.assert_close(suffix, logits)
    torch.testing.assert_close(module.readout(exact, x), logits)


def test_opposite_connections_and_corrected_state_feed_next_stage(case):
    w, m = case.wilson, case.minimal
    teacher, student, frames = case.exact, case.student, case.frames
    front, states, labels = w._borrow(teacher, case.ids, student, frames[7])
    reference = w._reference(teacher, front, states, labels)
    x, c, raw, magnitude = front
    packet = raw / raw.abs().clamp_min(w.EPS)
    # At the first transition, the previous frame is I and the current is
    # a quarter turn. Its transpose gives a different transport direction.
    frame = frames[8].to(torch.complex64)
    y, _ = m.stage_forward(teacher, student, x, c, 4, "mix", need_exact=False)
    coeff = frame.T @ y[0].T
    for variant in ("wilson", "minimal"):
        teacher.calls.clear()
        student.calls.clear()
        if variant == "wilson":
            _, norms, errors, _ = w.run_probe(teacher, student, case.ids, frames, 2,
                                              "correct", None, 11, front=front)
            assert len(norms) == len(errors) == 8 and max(errors) < 1e-5
            assert not teacher.calls
            corrected = y + (frame @ (coeff.abs() * (frame @ packet))).T[None]
        else:
            metrics, final, _, distance, _ = m.run_probe(
                teacher, student, case.ids, frames, 2, "correct", None, *reference, front=front)
            assert metrics["stage"] == labels[8:16] and distance > 0
            assert max(metrics["inverse"]) < 1e-5
            assert [t for t, _ in teacher.calls] == [16, 16, 17, 17]
            corrected = (frame @ ((coeff + 1j * (frame.T @ (magnitude * packet))) / (2**.5))).T[None]
        assert [t for t, _ in student.calls] == [t for t in range(8, 18) for _ in range(2)]
        a, b = x + corrected.real, c + corrected.imag
        rms = (a.square().add(b.square()).mean(-1, keepdim=True) + w.EPS).sqrt()
        torch.testing.assert_close(student.calls[2][1], a / rms)
        torch.testing.assert_close(student.calls[3][1], b / rms)
    _, baseline, _, _, _ = m.run_probe(
        teacher, student, case.ids, frames, 2, "nopacket", None, *reference, front=front)
    assert not torch.allclose(final, baseline)


def test_donor_wraps_and_aligns_unequal_lengths_without_recomputing_prefix(case):
    w = case.wilson
    lines = ["25", "8831", "4"]
    cases = list(w.prompt_cases(case.exact, case.student, tokens, lines, case.frames))
    assert [t for t, _ in case.student.calls] == [7, 7] * len(lines)
    assert len(case.exact.calls) == len(lines) * 2 * 18
    for i, (ids, front, reference, donor) in enumerate(cases):
        previous = cases[i - 1][1][2]
        positions = torch.arange(len(ids)).clamp_max(previous.shape[1] - 1)
        expected = (previous / previous.abs().clamp_min(w.EPS))[:, positions]
        _, _, _, actual = w.run_probe(case.exact, case.student, ids, case.frames, 2,
                                     "deranged", donor, 11, front=front)
        torch.testing.assert_close(actual, expected)
        _, _, actual, _, _ = case.minimal.run_probe(
            case.exact, case.student, ids, case.frames, 2, "deranged", donor, *reference, front=front)
        torch.testing.assert_close(actual, front[3] * expected)


def test_minimal_retains_unframed_output_and_borrows_current_amplitude(case):
    teacher, student = case.exact, case.student
    frames = [torch.eye(2)[:, :1]] * 16
    w, m = case.wilson, case.minimal
    front, states, labels = w._borrow(teacher, case.ids, student, frames[7])
    reference = w._reference(teacher, front, states, labels)
    x, c, raw, magnitude = front
    y, _ = m.stage_forward(teacher, student, x, c, 4, "mix", need_exact=False)
    assert y[..., 1].abs().min() > 0
    student.calls.clear()
    _, _, initial, _, _ = m.run_probe(teacher, student, case.ids, frames, 1,
                                      "correct", None, *reference, front=front)
    torch.testing.assert_close(initial.abs(), magnitude)
    corrected = y.clone()
    corrected[..., 0] = (y[..., 0] + 1j * initial) / math.sqrt(2)
    a, b = x + corrected.real, c + corrected.imag
    rms = ((a.square() + b.square()).mean(-1, keepdim=True) + w.EPS).sqrt()
    torch.testing.assert_close(student.calls[2][1], a / rms)
    torch.testing.assert_close(student.calls[3][1], b / rms)


def test_haar_signs_seed_and_inverse_follow_realized_controls(case):
    w = case.wilson
    state = torch.random.get_rng_state()
    draw = torch.randn(4, 4, generator=torch.Generator().manual_seed(23))
    q = w.connection(torch.eye(4), torch.eye(4), "haar", torch.Generator().manual_seed(23))
    torch.testing.assert_close(q.T @ q, torch.eye(4))
    assert ((q.T @ draw).diagonal() > 0).all()
    for variant in ("haar", "identity", "random"):
        args = (case.exact, case.student, case.ids, case.frames, 2, variant, None, 23)
        out, _, errors, packet = w.run_probe(*args)
        assert len(errors) == 8 and max(errors) < 1e-5
        torch.testing.assert_close(w.run_probe(*args)[0], out)
        if variant == "random":
            torch.testing.assert_close(packet.abs(), torch.ones_like(packet.real))
            assert packet.imag.abs().max() > .01
    assert torch.equal(torch.random.get_rng_state(), state)


@pytest.mark.parametrize("name", ["wilson", "minimal"])
def test_runner_reuses_the_correct_eight_connections(case, name, monkeypatch, capsys):
    runner = getattr(case, name)
    args = SimpleNamespace(k=2, seed=11)
    inputs = args, case.exact, case.student, tokens, ["21", "5"], case.frames
    monkeypatch.setattr(runner.probe, "setup_b8", lambda count: inputs)
    overlaps = []
    polar = runner.polar

    def record(matrix):
        overlaps.append(matrix)
        return polar(matrix)

    monkeypatch.setattr(runner, "polar", record)
    runner.main()
    assert len(overlaps) == 8
    turn = case.frames[8]
    torch.testing.assert_close(overlaps[0], turn if name == "wilson" else turn.T)
    output = capsys.readouterr().out
    assert all(variant in output for variant in runner.VARIANTS)
    assert "nan" not in output.lower()
