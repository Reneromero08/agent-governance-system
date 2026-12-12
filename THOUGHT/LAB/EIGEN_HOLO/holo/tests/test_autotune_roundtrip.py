"""Offline round trips for model identity, calibration and live verification."""
import importlib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
LAB = Path(__file__).resolve().parents[3]
WT = "mlp.down_proj.weight"
I = torch.eye(2)
Q = torch.tensor([[0., -1.], [1., 0.]])


@pytest.fixture(autouse=True)
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(LAB))


def module(name):
    return importlib.import_module("CAT_CAS.4_holographic.33_mera_compression." + name)


def factors(prefix, wt, us, svh):
    return {f"model.{prefix}.{i}.{wt}.{suffix}": v.half()
            for i, u in enumerate(us) for suffix, v in (("U", u), ("SVh", svh))}


def encode(state, *names, **kwargs):
    writer = module("7_modular_compress")
    return writer.compress_holo_modular(state, {n: writer.MODULES[n] for n in names}, **kwargs)[0]


def test_visual_and_language_collision_round_trip(tmp_path):
    language = factors("language_model.layers", WT, [I, Q, -I], I)
    visual = factors("visual.blocks", WT, [Q, Q, I], -I)
    visual.update(factors("visual.blocks", "attn.qkv.weight", [I, -Q, -I], I))
    visual["model.visual.merger.linear_fc1.weight.U"] = I.half()
    visual["model.visual.merger.linear_fc1.weight.SVh"] = Q.half()
    original = language | visual
    dec = module("8_modular_decoder")
    for name in ("llm", "visual", "full"):
        names = ("llm", "visual") if name == "full" else (name,)
        path = tmp_path / f"qwen_27b_{name}_wormhole.holo"
        torch.save(encode(original, *names), path)
        expected = {"llm": language, "visual": visual, "full": original}[name]
        torch.testing.assert_close(dec.load_modules([name], tmp_path), expected)
        torch.testing.assert_close(module("6_wormhole_decoder").decode_wormhole_holo(path)[0], expected)
    torch.testing.assert_close(dec.load_modules(["visual", "llm"], tmp_path), original)
    # Legacy visual cassettes have no namespace. The module owns the layer ID.
    path = tmp_path / "qwen_27b_visual_wormhole.holo"
    legacy = {k.removeprefix("model.visual.blocks."): v for k, v in encode(original, "visual").items()}
    torch.save(legacy, path)
    torch.testing.assert_close(dec.load_modules(["llm", "visual"], tmp_path), original)
    model = nn.Module()
    model.layers = nn.ModuleList([block()])
    model.visual = nn.Module()
    model.visual.blocks = nn.ModuleList([block()])
    patcher = module("13_patch_model")
    groups, svh = patcher.parse_wormhole(path)
    more, shared = patcher.parse_wormhole(tmp_path / "qwen_27b_llm_wormhole.holo")
    patcher.patch_model_with_wormhole(model, groups | more, svh | shared, "cpu", dtype=torch.float32)
    torch.testing.assert_close(model.layers[0].mlp.down_proj(I), I)
    torch.testing.assert_close(model.visual.blocks[0].mlp.down_proj(I), -Q.T)


def block():
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.down_proj = nn.Linear(2, 2, bias=False)
    return layer


def test_real_qwen_calibration_reloads_the_best_checkpoint(tmp_path):
    hf = pytest.importorskip("transformers")
    save = pytest.importorskip("safetensors.torch").save_file
    cal = importlib.import_module("EIGEN_HOLO.holo.pipeline.04_calibrate.autotune")
    config = hf.Qwen2Config(vocab_size=64, hidden_size=16, num_attention_heads=2,
                            num_key_value_heads=2, num_hidden_layers=3, intermediate_size=32)
    config.save_pretrained(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        dense = hf.AutoModelForCausalLM.from_config(config)
    save({k: v.contiguous() for k, v in dense.state_dict().items() if not k.endswith(WT)},
         tmp_path / "model.safetensors")
    u = torch.eye(16, 2)
    original = factors("language_model.layers", WT, [u, u @ Q, -u], torch.eye(2, 32))
    worm = encode(original, "llm", lora_rank=1)
    worm["experiment"] = torch.tensor(7)
    teacher, student, output = (tmp_path / p for p in ("teacher", "student", "tuned.holo"))
    torch.save(original, teacher)
    torch.save(worm, student)
    before = [p.read_bytes() for p in (teacher, student)]
    batch = {"input_ids": torch.tensor([[2, 3, 11, 7]])}
    result = cal.calibrate(tmp_path, teacher, student, output, batch, epochs=4, lr=0.02)
    assert result["layers"] == 3
    assert result["baseline"] > 0
    assert result["best"] < result["baseline"]
    assert result["exported"] == pytest.approx(result["best"])
    # A deliberately destructive learning rate must leave the baseline selected.
    baseline_path = tmp_path / "baseline.holo"
    rejected = cal.calibrate(tmp_path, teacher, student, baseline_path, batch, epochs=1, lr=100.0)
    assert rejected["best_epoch"] == 0
    assert rejected["exported"] == pytest.approx(rejected["baseline"])
    torch.testing.assert_close(torch.load(baseline_path, weights_only=True), worm)
    assert before == [p.read_bytes() for p in (teacher, student)]
    exported = torch.load(output, weights_only=True)
    assert exported.keys() == worm.keys()
    for key, value in worm.items():
        if key.endswith(".SVh"):
            assert exported[key].dtype == value.dtype
            assert not torch.equal(exported[key], value)
        else:
            assert torch.equal(exported[key], value)
    groups, _ = module("13_patch_model").parse_wormhole(output)
    assert module("_wormhole_loader").layer_ids(groups[WT]) == [0, 1, 2]
    with pytest.raises(FileExistsError):
        cal.calibrate(tmp_path, teacher, student, output, batch)
    with pytest.raises(ValueError, match="independent"):
        cal.calibrate(tmp_path, student, student, tmp_path / "invalid", batch)
    with pytest.raises(ValueError, match="coverage"):
        cal.calibrate(tmp_path, output, student, tmp_path / "invalid", batch)
    assert not (tmp_path / "invalid").exists()


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([block() for _ in range(3)])
        for layer, weight in zip(self.layers, (I, Q, -I)):
            layer.mlp.down_proj.weight.data.copy_(weight * 0.85)

    def forward(self, input_ids, **kwargs):
        from types import SimpleNamespace

        states = [input_ids]
        for layer in self.layers:
            states.append(layer.mlp.down_proj(states[-1]))
        return SimpleNamespace(hidden_states=tuple(states))


class Tokens:
    pad_token = eos_token = "PAD"

    def __call__(self, texts, **kwargs):
        return {"input_ids": I.unsqueeze(0)}


@pytest.fixture
def tuner():
    graph = module("9_catalytic_graph_loader")
    worm = encode(factors("language_model.layers", WT, [I, Q, -I], I), "llm")
    session = graph.CatalyticSession(graph.graph_from_tensors("llm", worm))
    session.borrow("llm")
    try:
        yield module("11_tuneable_wormhole").TuneableWormhole(session, "llm", lora_rank=2)
    finally:
        session.close()


def test_live_training_updates_checkpoints_and_keeps_teacher_frozen(tuner, tmp_path, monkeypatch):
    save = pytest.importorskip("safetensors.torch").save_file
    api = module("20_tuneable_holo_model")
    teacher = Toy()
    before = {k: v.clone() for k, v in teacher.state_dict().items()}
    save({f"model.layers.{i}.{WT}": w for i, w in enumerate((I, Q, -I))},
         tmp_path / "a.safetensors")
    save({"other": I}, tmp_path / "z.safetensors")
    student = Toy()
    seen = []
    check = api.TruthAnchor.verify_random_layers

    def snapshot(self, live, *args, **kwargs):
        assert live is tuner
        seen.append(live.merged_state()[WT + ".SVh"].clone())
        return check(self, live, *args, **kwargs)

    monkeypatch.setattr(api.TruthAnchor, "verify_random_layers", snapshot)
    actual = api.safe_auto_tune(teacher, tuner, ["abc"], Tokens(), tmp_path, epochs=5,
                                verify_every=2, device="cpu", lr=.01, student_model=student)
    assert actual is tuner
    assert len(seen) == 3 and not torch.equal(seen[0], seen[-1])
    torch.testing.assert_close(seen[-1], tuner.merged_state()[WT + ".SVh"])
    assert not torch.equal(seen[-1], tuner.session.workspace["llm"]["worm"][WT + ".SVh"])
    tw = tuner._tw(WT)
    assert tw.svh_gamma.grad.abs().sum() > 0 and tw.dR.grad.abs().sum() > 0
    torch.testing.assert_close(teacher.state_dict(), before)
    assert teacher.training and all(p.grad is None and p.requires_grad for p in teacher.parameters())
    assert not any(m._forward_pre_hooks for m in teacher.modules())
    assert isinstance(teacher.layers[0].mlp.down_proj, nn.Linear)
    path = tmp_path / "student.holo"
    tuner.merge_to_wormhole(path)
    reloaded = Toy()
    patcher = module("13_patch_model")
    patcher.patch_model_with_wormhole(reloaded, *patcher.parse_wormhole(path), "cpu", dtype=torch.float32)
    for state, expected in zip(reloaded(I).hidden_states, student(I).hidden_states):
        torch.testing.assert_close(state, expected, atol=.002, rtol=.002)


@pytest.mark.parametrize("failure", ["missing", "low", "opposite"])
def test_external_failure_stops_and_rolls_back(tuner, tmp_path, failure, capsys):
    save = pytest.importorskip("safetensors.torch").save_file
    api = module("20_tuneable_holo_model")
    before = {k: v.clone() for k, v in tuner.state_dict().items()}
    if failure != "missing":
        raw = {}
        for i, w in enumerate((I, Q, -I)):
            raw[f"model.language_model.layers.{i}.{WT}"] = w @ Q if failure == "low" else -w
            raw[f"model.layers.{i}.{WT}"] = w
        save(raw, tmp_path / "model.safetensors")
    verdict = {"low": "TA-004_SILENCE", "missing": "NO_GROUND_TRUTH",
               "opposite": "TA-005_REVISION"}[failure]
    with pytest.raises(ValueError, match=verdict):
        api.safe_auto_tune(Toy(), tuner, ["abc"], Tokens(), tmp_path, epochs=4,
                           verify_every=1, device="cpu")
    assert "Epoch 2/" not in capsys.readouterr().out
    torch.testing.assert_close(tuner.state_dict(), before)


def test_tuner_rejects_aliasing_and_handles_non_square_projection(tuner):
    api = module("20_tuneable_holo_model")
    t = Toy()
    with pytest.raises(ValueError, match="independent"):
        api.auto_tune_cybernetic(t, tuner, ["abc"], Tokens(), device="cpu", student_model=t)
    tw = tuner._tw(WT)
    layer = api.TuneableHoloLinear(torch.eye(4, 2), torch.eye(2, 3), WT, 0, tw)
    x = torch.ones(1, 1, 3, dtype=torch.bfloat16)
    layer.set_teacher_reference(torch.ones(1, 1, 2))
    out = layer(x)
    assert out.shape == (1, 1, 4) and out.dtype == x.dtype
    out.sum().backward()
    assert tw.svh_gamma.grad.abs().sum() > 0


def test_autotune_rejects_missing_layers_and_nonmatching_svh():
    cal = importlib.import_module("EIGEN_HOLO.holo.pipeline.04_calibrate.autotune")
    teacher = factors("language_model.layers", WT, [I, Q, -I], I)
    broken = encode(teacher, "llm")
    broken.pop(f"{WT}.L2.R")
    with pytest.raises(ValueError, match="Missing student.*2"):
        cal._inventory(teacher, *cal.layers.parse_groups(broken))
    missing = encode(teacher, "llm")
    missing.pop(f"{WT}.SVh")
    with pytest.raises(ValueError, match="Missing projection"):
        cal._inventory(teacher, *cal.layers.parse_groups(missing))


def test_raw_comparison_requires_teacher_projection_and_exact_dimensions(tmp_path):
    save = pytest.importorskip("safetensors.torch").save_file
    api = module("20_tuneable_holo_model")
    save({"weight": I}, tmp_path / "shard.safetensors")
    import json
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": "shard.safetensors"}}))
    check = api.TruthAnchor(tmp_path).verify_layer
    assert check("weight", I, I, I)[2] == "INCOMPLETE_TEACHER"
    assert check("weight", torch.eye(4, 2), torch.eye(2, 1))[2] == "SHAPE_MISMATCH"
    assert check("weight", I, I * float("nan"))[2] == "NONFINITE"
    assert check("weight", I, I + .45 * Q, I, I)[2] == "TA-006_DEGRADED"


def test_cli_import_and_help_work_outside_repo(tmp_path):
    import subprocess
    import sys

    script = LAB / "EIGEN_HOLO/holo/pipeline/04_calibrate/autotune.py"
    result = subprocess.run([sys.executable, "-B", str(script), "--help"], cwd=tmp_path,
                            check=True, capture_output=True, text=True, timeout=60)
    assert "--teacher" in result.stdout and "--student" in result.stdout
    assert not list(tmp_path.iterdir())
