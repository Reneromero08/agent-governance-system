"""FRAME: calibration. Exercise shared MERA code with synthetic CPU inputs."""
import importlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest


LAB = Path(__file__).resolve().parents[2]
MERA = "CAT_CAS.4_holographic.33_mera_compression"
PIPELINE = "EIGEN_HOLO.holo.weights.pipeline.02_wormhole"
PAIRS = """
1_cross_layer_mera 2_subspace_overlap 3_phase_differential 4_wormhole_compress
5_wormhole_compressor 6_wormhole_decoder 7_modular_compress 8_modular_decoder
10_cavity_sieve 11_tuneable_wormhole 12_memory_hierarchy 14_self_contained
15_temporal_calibration 17_pan_temporal_wormhole 20_tuneable_holo_model
21_goe_validate 22_living_formula_predict 23_wormhole_cassette_bridge
24_wormhole_alignment_key 25_gguf_patcher _check_svh _debug_mtp _k_sweep
_paths _r_diag _shard_experts _test_keys _verify_fidelity _wormhole_loader
_infinity_engine _tape_engine _unified
_catalytic_offload _ds_integrated _ds_wormhole _extract_aux _pre_extract_ffn
""".split()
WEIGHT = "mlp.down_proj.weight"


@pytest.fixture
def cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(LAB))
    return torch


def module(name, package=MERA):
    return importlib.import_module(f"{package}.{name}")


@pytest.mark.parametrize("name", PAIRS)
def test_shared_entry_points(name, cpu, monkeypatch, capsys):
    def fail(*args, **kwargs):
        pytest.fail("Import attempted model I/O or device discovery")

    monkeypatch.setattr(cpu, "load", fail)
    monkeypatch.setattr(cpu, "save", fail)
    monkeypatch.setattr(cpu.cuda, "is_available", fail)
    before = sys.path.copy()
    adapter = module(name)
    shared = module(name, PIPELINE)
    assert sys.path == before
    assert not capsys.readouterr().out
    if name == "_paths":
        assert adapter.REPO == shared.REPO == LAB.parents[1]
        assert adapter.CATALYTIC_MANIFEST == Path(adapter.__file__).with_name("catalytic_manifest.json")
        assert adapter.CATALYTIC_MANIFEST.is_file()
        assert adapter.MODULE_PATHS is shared.MODULE_PATHS
    else:
        assert adapter.main is shared.main
    for key, value in vars(shared).items():
        if not key.startswith("_") and getattr(value, "__module__", None) == shared.__name__:
            assert getattr(adapter, key) is value


def test_standalone_27b_does_not_borrow_student_config(cpu, monkeypatch, tmp_path):
    builder = module("14_self_contained", PIPELINE)
    monkeypatch.setattr(builder._paths, "REPO", tmp_path)
    monkeypatch.setattr(sys, "argv", ["14_self_contained.py"])
    calls = []
    monkeypatch.setattr(builder, "build_self_contained", lambda *args: calls.append(args))
    models = tmp_path / "THOUGHT/LAB/CAT_CAS/3_physics_complexity/16_catalytic_27b_inference/gemini_update"
    student = models / "qwen_0.5b"
    student.mkdir(parents=True)
    (student / "config.json").write_text("{}")
    with pytest.raises(SystemExit) as exc:
        builder.main()
    assert exc.value.code == 1 and not calls
    teacher = models / "qwen_27b"
    teacher.mkdir()
    (teacher / "config.json").write_text("{}")
    builder.main()
    assert len(calls) == 1 and Path(calls[0][1]) == teacher


@pytest.fixture
def worm(cpu):
    return {f"{WEIGHT}.{key}": cpu.eye(4) for key in ("L0.U", "L1.R", "SVh")}


def test_decoder_prefers_cavity_then_legacy_in_requested_directory(cpu, tmp_path, worm):
    modular = module("8_modular_decoder")
    legacy = tmp_path / "qwen_27b_llm_wormhole.holo"
    current = tmp_path / "qwen_27b_llm_cavity_wormhole.holo"
    cpu.save({"sentinel": cpu.ones(1)}, legacy)
    assert set(modular.load_modules(["llm"], tmp_path)) == {"sentinel"}
    cpu.save(worm, current)
    decoded = modular.load_modules(["llm"], tmp_path)
    reference = module("6_wormhole_decoder", PIPELINE).decode_wormhole_holo(current)[0]
    assert len(decoded) == 4
    cpu.testing.assert_close(decoded, reference)
    assert modular.load_modules(["llm"], tmp_path / "absent") == {}
    teacher = tmp_path / "teacher.holo"
    cpu.save(decoded, teacher)
    result = module("15_temporal_calibration").compute_calibration(teacher, current)[WEIGHT]
    assert result["n"] == 2
    assert result["mean"] == pytest.approx(1.0)


def test_compressor_round_trip_preserves_repeated_layers(cpu, tmp_path):
    compressor = module("7_modular_compress")
    teacher = {f"model.language_model.layers.{layer}.{WEIGHT}.{part}": cpu.eye(4).half()
               for layer in (0, 1, 2) for part in ("U", "SVh")}
    encoded, _ = compressor.compress_holo_modular(teacher, {"llm": compressor.MODULES["llm"]})
    assert {key for key in encoded if key.endswith(".skip")} == {f"{WEIGHT}.L{i}.skip" for i in (1, 2)}
    path = tmp_path / "qwen_27b_llm_wormhole.holo"
    cpu.save(encoded, path)
    cpu.testing.assert_close(module("8_modular_decoder", PIPELINE).load_modules(["llm"], tmp_path), teacher)
    cpu.testing.assert_close(module("6_wormhole_decoder").decode_wormhole_holo(path)[0], teacher)


def test_skip_uses_previous_rotation_without_inventing_intermediate_layers(cpu, tmp_path, worm):
    rotation = cpu.eye(4).flip(0)
    worm[f"{WEIGHT}.L1.R"] = rotation
    worm[f"{WEIGHT}.L5.skip"] = cpu.tensor(1)
    path = tmp_path / "qwen_27b_llm_wormhole.holo"
    cpu.save(worm, path)
    decoded = module("8_modular_decoder").load_modules(["llm"], tmp_path)
    assert len(decoded) == 6
    cpu.testing.assert_close(decoded[f"model.language_model.layers.5.{WEIGHT}.U"], rotation.half())
    other, _, layers, _ = module("6_wormhole_decoder").decode_wormhole_holo(path)
    assert layers[WEIGHT] == {0, 1, 5}
    cpu.testing.assert_close(decoded, other)


def test_bad_skip_does_not_silently_drop_a_layer(cpu, tmp_path):
    path = tmp_path / "qwen_27b_llm_wormhole.holo"
    cpu.save({f"{WEIGHT}.L1.skip": cpu.tensor(1)}, path)
    with pytest.raises(ValueError, match="missing anchor"):
        module("8_modular_decoder").load_modules(["llm"], tmp_path)


@pytest.mark.parametrize("package", [MERA, PIPELINE])
def test_decoder_cli_from_another_directory(cpu, tmp_path, worm, package):
    current = tmp_path / "input.holo"
    cpu.save(worm, current)
    expected = module("6_wormhole_decoder").decode_wormhole_holo(current)[0]
    cpu.save(expected, tmp_path / "qwen_27b_catalytic_k256.holo")
    script = LAB.joinpath(*package.split("."), "6_wormhole_decoder.py")
    result = subprocess.run(
        [sys.executable, "-B", str(script), current.name, "decoded.holo"],
        cwd=tmp_path, env=dict(os.environ, THOUGHT_MODELS_DIR=str(tmp_path)),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "Fidelity vs catalytic: mean=1.0000" in result.stdout
    cpu.testing.assert_close(cpu.load(tmp_path / "decoded.holo", weights_only=True), expected)


def test_shared_loader_accepts_mera_tuning_session(cpu, worm):
    graph = module("9_catalytic_graph_loader", PIPELINE).graph_from_tensors("llm", worm)
    session, tuning = module("11_tuneable_wormhole").create_tuneable_session(graph, "llm", 2)
    try:
        assert tuning.num_trainable_params() == 28
    finally:
        session.close()


def test_shards_are_written_only_by_main(cpu, monkeypatch, tmp_path):
    source = tmp_path / "input.holo"
    out = tmp_path / "shards"
    key = "model.layers.0.experts.0.w1.U"
    cpu.save({"_svh": {"t": cpu.eye(2)}, "_svh_scales": {"t": 1.0},
              "_svh_ref": {key: "t"}, key: cpu.eye(2)}, source)
    original = source.read_bytes()
    shared = module("_shard_experts", PIPELINE)
    monkeypatch.setattr(shared, "INPUT", source)
    monkeypatch.setattr(shared, "OUTDIR", out)
    module("_shard_experts").main()
    assert source.read_bytes() == original
    assert {p.name for p in out.iterdir()} == {"manifest.holo", "svh_shared.holo", "experts_layer_00.holo"}
    shard = cpu.load(out / "experts_layer_00.holo", weights_only=True)
    assert shard["_svh_ref"][key] == "t"
    cpu.testing.assert_close(shard[key], cpu.eye(2))


def test_sweep_loads_expert_on_demand(cpu, monkeypatch, tmp_path):
    key = "layers.0.ffn.experts.0.w1.weight"
    index = {"weight_map": {key: "expert.safetensors"}}
    header = json.dumps({key: {"dtype": "I8", "shape": [2, 2], "data_offsets": [0, 4]}}).encode()
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "expert.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(range(4)))
    monkeypatch.setattr(module("_k_sweep", PIPELINE), "MODEL_DIR", tmp_path)
    monkeypatch.setattr(cpu.cuda, "is_available", lambda: False)
    assert module("_k_sweep").DEVICE == "cpu"
    assert module("_k_sweep").idx == index
    load = module("_k_sweep").load_expert
    expected = cpu.arange(4, dtype=cpu.float32).reshape(2, 2)
    cpu.testing.assert_close(load(key), expected)
    cpu.testing.assert_close(load(key, index=index), expected)
