"""Offline checks for the shared B8 stage math and freshness comparisons."""
from importlib import import_module
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
PACKAGE = "EIGEN_HOLO.holo.weights.pipeline.04_inference"


class Engine:
    num_layers = 9
    device = torch.device("cpu")

    def __init__(self, gain):
        self.gain = gain

    def _embed(self, ids):
        return ids[..., None].float() + torch.tensor([-1., 2., 0., 4.])

    def _exact_weight(self, name):
        return torch.linspace(-.1, .1, 4)

    def _prefill_layer_mixer(self, layer, x, adapters):
        return self.gain * (layer + 1) * x.roll(1, -1).tanh()

    def _mlp(self, x, layer, adapters):
        return self.gain * x.flip(-1).square()

    def _lm_head(self, x):
        return torch.cat([x, x[..., :2] * 2], dim=-1)


def tokenize(line, return_tensors):
    return {"input_ids": torch.tensor([[int(c) for c in line]])}


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    fresh = import_module(PACKAGE + ".b8_freshness")
    frames = [torch.eye(4)[:, :2] for _ in range(16)]
    return fresh, Engine(.06), Engine(.025), ["723", "1", "95"], frames


def test_frames_follow_mixer_then_mlp_and_use_thin_svd(inputs):
    probe = inputs[0].probe
    paths = ["0.linear_attn.out_proj", "0.mlp.down_proj", "1.self_attn.o_proj", "1.mlp.down_proj"]
    matrices = {
        f"model.language_model.layers.{path}.weight":
        torch.diag(torch.tensor([4., 3., 2., 1.])).roll(i, 0).to(torch.bfloat16)
        for i, path in enumerate(paths)
    }
    orig = SimpleNamespace(weight_map=matrices, get=matrices.__getitem__)
    frames = probe.build_frames(orig, 2, 1)
    assert len(frames) == 4
    for i, frame in enumerate(frames):
        assert frame.is_contiguous()
        torch.testing.assert_close(frame.abs(), torch.eye(4).roll(i, 0)[:, :2])
    assert probe.build_frames(orig, 5, 0)[0].shape == (4, 4)
    with pytest.raises(ValueError, match="rank"):
        probe.build_frames(orig, 0, 0)


def test_suffix_matches_all_mixer_and_mlp_boundaries(inputs):
    fresh, exact, *_ = inputs
    p = fresh.probe
    ids = torch.tensor([2, 3, 4])
    _, states, final = p.real_forward(exact, exact, ids, range(exact.num_layers))
    for t, state in enumerate([exact._embed(ids[None]), *states], start=-1):
        resumed = p.real_suffix(exact, state, t)
        torch.testing.assert_close(resumed, final, atol=0, rtol=0)
    logits = exact._lm_head(p.rms_norm_real(final, exact._exact_weight("norm")))[0, -1]
    torch.testing.assert_close(p.real_logits(exact, final), logits)
    with pytest.raises(ValueError, match="stage"):
        p.stage_forward(exact, exact, final, final, 1, "typo")


@pytest.mark.parametrize("gauge", [True, False])
def test_cross_prompt_direction_and_alignment(inputs, gauge):
    fresh, exact, student, lines, frames = inputs
    pairs = list(fresh._prompt_pairs(lines, tokenize, exact, student, frames, gauge=gauge))
    assert len(pairs) == 3
    for index, ids, _, _, _, donor in pairs:
        _, _, h, e, _, _ = pairs[index - 1]
        for t in range(8, 16):
            expected = (e[t] - h[t])[0, :, :2].T
            if not gauge:
                expected = expected / math.sqrt(2)
            torch.testing.assert_close(donor[t], expected)
            positions = torch.arange(len(ids)).clamp_max(expected.shape[1] - 1)
            torch.testing.assert_close(fresh.probe.align_packet(donor[t], len(ids)), expected[:, positions])
    with pytest.raises(ValueError, match="two prompts"):
        next(fresh._prompt_pairs(lines[:1], tokenize, exact, student, frames))
    with pytest.raises(ValueError, match="Empty donor"):
        fresh.probe.align_packet(torch.empty(2, 0), 1)


def test_controls_keep_complement_and_neutral_and_use_receiver_magnitudes(inputs):
    fresh, _, _, _, frames = inputs
    gen = torch.Generator().manual_seed(17)
    y, target = torch.randn(2, 1, 3, 4, dtype=torch.complex64, generator=gen)
    donor = torch.tensor([[1j], [1+0j]])
    outputs, err, packets = fresh.gauge_controls(frames[8], y, target, donor, gen)
    assert err < 1e-6
    torch.testing.assert_close(outputs["neutral"], y, rtol=0, atol=0)
    c = y[0, :, :2].T
    for packet in packets.values():
        torch.testing.assert_close(packet.abs(), c.abs())
    assert packets["random"].imag.abs().max() > .01
    torch.testing.assert_close(packets["deranged"], -1j * donor * c.abs())
    expected = y.clone()
    expected[..., :2] = target[..., :2]
    torch.testing.assert_close(outputs["exactframed"], expected)
    controls, err = fresh.freshness_controls(frames[8], y, target, c, donor, gen, oracle=True)
    assert err < 1e-6
    torch.testing.assert_close(controls["oracle"], expected)
    torch.testing.assert_close(controls["nopacket"], y)
    for value in [*outputs.values(), *controls.values()]:
        torch.testing.assert_close(value[..., 2:], y[..., 2:])


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_freshness_runners_are_seeded_and_cover_eight_stages(inputs, version, monkeypatch, capsys):
    fresh, exact, student, lines, frames = inputs
    args = SimpleNamespace(k=2, seed=31)
    setup = args, exact, student, tokenize, lines, frames
    monkeypatch.setattr(fresh.probe, "setup_b8", lambda count: setup)
    if version == 4:
        monkeypatch.setattr(fresh.probe, "real_suffix", lambda *a: pytest.fail("Local control ran suffix"))
    runner = fresh if version == 1 else import_module(PACKAGE + f".b8_freshness{version}")
    rng = torch.random.get_rng_state()
    runner.main()
    report = capsys.readouterr().out
    results = fresh.compare(version)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert report == capsys.readouterr().out
    assert ("SUFFIX cos" in results) == (version != 4)
    for metric in results.values():
        assert {"deranged", "random"} <= metric.keys()
        for scores in metric.values():
            assert list(scores) == list(range(8, 16))
            for values in scores.values():
                assert len(values) == len(lines) and all(math.isfinite(v) for v in values)


def test_exact_mixer_does_not_hide_mlp_contrast(inputs, monkeypatch, capsys):
    fresh, exact, student, lines, frames = inputs
    student._prefill_layer_mixer = exact._prefill_layer_mixer
    setup = SimpleNamespace(k=2, seed=11), exact, student, tokenize, lines, frames
    monkeypatch.setattr(fresh.probe, "setup_b8", lambda count: setup)
    results = fresh.compare(4)
    report = capsys.readouterr().out
    assert "No packet contrast for any prompt at t08 t10 t12 t14\n" in report
    assert fresh._unit(torch.zeros(3, dtype=torch.complex64)).count_nonzero() == 0
    scores = results["OUTPUT cos"]
    assert scores["correct"][8] == pytest.approx(scores["neutral"][8], abs=1e-6)


def test_frame_zero_residual_and_real_only(inputs, monkeypatch, capsys):
    fresh, exact, _, lines, frames = inputs
    frame = import_module(PACKAGE + ".b8_frame")
    setup = SimpleNamespace(k=2), exact, exact, tokenize, lines[:1], frames
    monkeypatch.setattr(fresh.probe, "setup_b8", lambda count, paired: setup if not paired else None)
    monkeypatch.setattr(fresh.probe, "dual_outputs", lambda *a: pytest.fail("Expected real only"))
    frame.main()
    output = capsys.readouterr().out
    assert "in=0.0000 out=0.0000" in output
    assert output.count("t15") == 4
    assert "nan" not in output.lower()


def test_reject_unrelated_or_only_exact_projections(inputs):
    p = inputs[0].probe
    prefix = "model.language_model.layers."
    keys = {prefix + "3.self_attn.k_proj.weight", prefix + "8.mlp.gate_proj.weight"}
    orig = SimpleNamespace(weight_map=keys)
    holo = SimpleNamespace(has_factor=keys.__contains__)
    assert not p.has_student_factors(orig, holo, 8)
    assert p.has_student_factors(orig, holo, 9)
    keys.add(prefix + "3.self_attn.o_proj.weight")
    assert p.has_student_factors(orig, holo, 8)
    with pytest.raises(ValueError, match="distinct"):
        p.check_donors(["a", "b", "a"])


def test_reject_degenerate_arguments_before_loading_weights(inputs, monkeypatch):
    p = inputs[0].probe
    for bad in (["--k", "0"], ["--prompts", "1"], ["--bandwidth", "3"]):
        monkeypatch.setattr(sys, "argv", ["probe", *bad])
        with pytest.raises(SystemExit) as e:
            p.setup_b7() if bad[0] == "--bandwidth" else p.setup_b8(4)
        assert e.value.code == 2
