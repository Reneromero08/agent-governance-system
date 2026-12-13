"""Offline DeepSeek preprocessing checks, including the two script layouts."""
import importlib
import json
from pathlib import Path
import runpy
import sys

import pytest


torch = pytest.importorskip("torch")
LAB = Path(__file__).resolve().parents[3]
PIPELINE = "EIGEN_HOLO.holo.weights.pipeline.02_wormhole"
DISTILL = "EIGEN_HOLO.holo.pipeline.01_distill"
MERA = "CAT_CAS.4_holographic.33_mera_compression"
COMMANDS = ("_extract_aux", "_pre_extract_ffn", "_ds_wormhole", "_ds_integrated", "_catalytic_offload")
EXPERTS = "deepseek_v4_flash_experts_k128.holo"


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu")


@pytest.fixture
def store(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected CUDA access")

    for method in ("is_available", "empty_cache", "memory_allocated"):
        monkeypatch.setattr(torch.cuda, method, forbidden)
    monkeypatch.syspath_prepend(str(LAB))
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "local model store"
    monkeypatch.setenv("THOUGHT_MODELS_DIR", str(root))
    return root


def command(package, name, monkeypatch, *args):
    script = LAB.joinpath(*package.split("."), name + ".py")
    with monkeypatch.context() as cli:
        cli.setattr(sys, "argv", [str(script), *map(str, args)])
        cli.setattr(sys, "path", [p for p in sys.path if p != str(LAB)])
        before = sys.path.copy()
        runpy.run_path(str(script), run_name="__main__")
        assert sys.path == before


@pytest.mark.parametrize("package", [MERA, PIPELINE])
def test_help_with_absent_store(package, store, monkeypatch, capsys):
    for name in COMMANDS:
        with pytest.raises(SystemExit) as exit_info:
            command(package, name, monkeypatch, "--help")
        assert exit_info.value.code == 0
        assert "--model-dir" in capsys.readouterr().out
    assert not store.exists()


def write_checkpoint(root):
    save_file = pytest.importorskip("safetensors.torch").save_file
    source = root / "deepseek-ai/DeepSeek-V4-Flash"
    source.mkdir(parents=True)
    aux = {"embed.weight": torch.eye(4, dtype=torch.bfloat16),
           "head.weight": torch.eye(4, dtype=torch.float16) * 2,
           "layers.0.attn_norm.weight": torch.arange(4).float(),
           "layers.42.attn.kv_norm.weight": torch.ones(2, dtype=torch.bfloat16),
           "norm.weight": torch.ones(4)}
    expert = {f"layers.{i}.ffn.experts.0.w1.weight": torch.eye(4, dtype=torch.int8)
              for i in (0, 1, 3, 4, 8)}
    expert["layers.0.ffn.experts.1.w1.weight"] = torch.zeros(4, 4, dtype=torch.int8)
    expert["layers.1.ffn.experts.0.w2.weight"] = torch.eye(4, dtype=torch.int8)
    mapping = {}
    for shard, tensors in (("aux.safetensors", aux), ("experts.safetensors", expert)):
        save_file(tensors, str(source / shard))
        mapping.update(dict.fromkeys(tensors, shard))
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    return aux


@pytest.mark.parametrize("package", [MERA, PIPELINE])
def test_indexed_commands(package, store, monkeypatch):
    aux = write_checkpoint(store)
    command(package, "_extract_aux", monkeypatch)
    result = read(store / "ds_aux_weights.holo")
    torch.testing.assert_close(result, {k: v.float() for k, v in aux.items()})
    command(package, "_ds_integrated", monkeypatch, "--device", "cpu", "--rank", 4)
    encoded = read(store / "ds_experts_wormhole_cavity.holo")
    # Two weight types, four transitions for w1 and a single anchor for w2.
    assert len(encoded) == 2 + 3 * 4
    assert encoded["w2.anchor"].shape == (4, 4)
    current = encoded["w1.anchor"].float()
    for layer in (1, 3, 4, 8):
        prefix = f"w1.L{layer}"
        assert encoded[prefix + ".r"].item() == 4
        current = current @ encoded[prefix + ".R_A"].float() @ encoded[prefix + ".R_B"].float()
        torch.testing.assert_close(current @ current.T, torch.eye(4))
    for name in ("_extract_aux", "_ds_integrated"):
        with pytest.raises(FileExistsError):
            command(package, name, monkeypatch)


def write_shards(root):
    shards = root / "experts_shards"
    shards.mkdir(parents=True)
    refs = {f"layers.ffn.shared_experts.w{i}.weight": {"data": torch.eye(2, dtype=torch.int8), "scale": 0.5}
            for i in (1, 2, 3)}
    torch.save(refs, shards / "svh_shared.holo")
    torch.save({"num_layers": 2}, shards / "manifest.holo")
    expected = {}
    attention = {"_svh": {"q.weight": torch.eye(2, dtype=torch.int8)},
                 "_svh_scales": {"q.weight": 0.25}, "_svh_ref": {}}
    for layer in range(2):
        shard = {"_svh_ref": {}}
        for i, ref in enumerate(refs, 1):
            key = f"layers.{layer}.ffn.shared_experts.w{i}.weight"
            shard[key + ".U"] = torch.eye(2, dtype=torch.int8) * i
            shard[key + ".scale"] = 0.25
            shard["_svh_ref"][key + ".U"] = ref + ".weight"
            expected[key] = (torch.eye(2) * (i / 8)).half()
        torch.save(shard, shards / f"experts_layer_{layer:02d}.holo")
        key = f"layers.{layer}.attn.wq_a.weight"
        attention[key + ".U"] = torch.eye(2, dtype=torch.int8)
        attention["_svh_ref"][key + ".U"] = "q.weight.weight"
    torch.save(attention, root / "deepseek_v4_flash_attention_k128.holo")
    return expected


def test_distill_entry_points(store, monkeypatch, capsys):
    for name in ("extract_aux", "pre_extract_ffn", "extract_attn"):
        importlib.import_module(f"{DISTILL}.{name}")
        with pytest.raises(SystemExit) as info:
            command(DISTILL, name, monkeypatch, "--help")
        assert info.value.code == 0
        assert "--model-dir" in capsys.readouterr().out
    assert not store.exists()

    aux = write_checkpoint(store)
    ffn = write_shards(store)
    for script, filename, expected in (
        ("extract_aux", "ds_aux_weights.holo", {k: v.float() for k, v in aux.items()}),
        ("pre_extract_ffn", "ds_shared_ffn.holo", ffn),
        ("extract_attn", "ds_attn_original.pt", {"layers.42.attn.kv_norm.weight": torch.ones(2)}),
    ):
        command(DISTILL, script, monkeypatch)
        torch.testing.assert_close(read(store / filename), expected)
        with pytest.raises(FileExistsError):
            command(DISTILL, script, monkeypatch)


def test_analysis_sweep_uses_shared_experiment(store, monkeypatch, capsys):
    alias = importlib.import_module("EIGEN_HOLO.holo.analysis.k_sweep")
    owner = importlib.import_module(PIPELINE + "._k_sweep")
    assert alias.main is owner.main and alias.load_expert is owner.load_expert
    assert not store.exists()
    write_checkpoint(store)
    monkeypatch.setattr(owner, "MODEL_DIR", store / "deepseek-ai/DeepSeek-V4-Flash")
    with pytest.raises(ValueError, match="int8 expert"):
        alias.load_expert("embed.weight")
    monkeypatch.setattr(owner, "K_VALUES", [1, 2])
    monkeypatch.setattr(owner, "_device", lambda: "cpu")
    monkeypatch.setattr(owner, "load_expert", lambda key, index: torch.eye(2))
    command("EIGEN_HOLO.holo.analysis", "k_sweep", monkeypatch)
    output = capsys.readouterr().out
    assert "no forward pass" in output
    assert "First rank above heuristic threshold: K=2" in output


def test_empty_attention_index_creates_no_output(store, monkeypatch):
    store.mkdir(parents=True)
    (store / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    output = store / "attention.pt"
    with pytest.raises(ValueError, match="No attention"):
        command(DISTILL, "extract_attn", monkeypatch, "--source-dir", store, "--output", output)
    assert not output.exists()


@pytest.mark.parametrize("package", [MERA, PIPELINE])
def test_shard_commands(package, store, monkeypatch, capsys):
    expected = write_shards(store)
    command(package, "_pre_extract_ffn", monkeypatch)
    torch.testing.assert_close(read(store / "ds_shared_ffn.holo"), expected)
    command(package, "_catalytic_offload", monkeypatch, "--device", "cpu")
    report = capsys.readouterr().out
    assert "Total weights processed: 32," in report
    assert "Output shape: [1, 4, 2]" in report
    reader = importlib.import_module(f"{package}._catalytic_offload")
    shard = reader.load_shard(1, device="cpu")
    torch.testing.assert_close(shard, {k: v.float() for k, v in expected.items() if k.startswith("layers.1.")})
    with pytest.raises(FileExistsError):
        command(package, "_pre_extract_ffn", monkeypatch)


@pytest.mark.parametrize("package", [MERA, PIPELINE])
@pytest.mark.parametrize("lora", [0, 1])
def test_expert_zero_round_trip(package, lora, store, monkeypatch):
    source = store.parent / "external.holo"
    keys = [f"layers.{i}.ffn.experts.0.w1.weight" for i in (0, 2)]
    data = {keys[0] + ".U": torch.eye(2, dtype=torch.int8) * 2, keys[0] + ".scale": 0.5,
            keys[1] + ".U": torch.diag(torch.tensor([1., 0.])),
            "layers.0.ffn.experts.10.w1.weight.U": torch.ones(2, 2)}
    torch.save(data, source)
    command(package, "_ds_wormhole", monkeypatch, "--input", source, "--lora", lora)
    assert not (store / EXPERTS).exists()
    slim = read(store / "ds_experts_slim.holo")
    assert set(slim) == {k + ".U" for k in keys}
    torch.testing.assert_close(slim[keys[0] + ".U"], torch.eye(2).half())
    worm = read(store / "ds_experts_wormhole.holo")
    assert "experts.0.w1.L2." + ("R_A" if lora else "R") in worm
    decoder = importlib.import_module(f"{PIPELINE}._wormhole_loader")
    groups, _ = decoder.parse_groups(worm)
    layers = dict(decoder.iter_layers(groups["experts.0.w1"]))
    assert set(layers) == {0, 2}
    torch.testing.assert_close(layers[2], data[keys[1] + ".U"])


def reference_split(matrix, rank):
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    roots = s[:rank].sqrt()
    return (u[:, :rank] * roots).half(), (roots[:, None] * vh[:rank]).half()


@pytest.mark.parametrize("package,rank", [(PIPELINE, 1), (MERA, 4)])
def test_saved_rotation_factors_and_rank_policies(package, rank, store, monkeypatch):
    first = torch.eye(3, 2)
    second = torch.tensor([[2., -1.], [1., 3.], [1., -1.]])
    rotation = first.T @ second
    expected = reference_split(rotation, rank)
    source = store.parent / "weights.holo"
    torch.save({f"model.layers.{i}.mlp.down_proj.weight.U": u for i, u in ((0, first), (2, second))},
               source)
    command(package, "7_modular_compress", monkeypatch, source,
            "--lora-rank", rank, "--output", store / "modular.holo")
    modular = read(store / "modular.holo")
    actual = tuple(modular[f"mlp.down_proj.weight.L2.R_{suffix}"] for suffix in "AB")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    torch.save({f"layers.{i}.ffn.experts.0.w1.weight.U": u for i, u in ((0, first), (2, second))},
               store / EXPERTS)
    command(package, "_ds_wormhole", monkeypatch, "--lora", rank)
    expert = read(store / "ds_experts_wormhole.holo")
    prefix = "experts.0.w1.L2."
    if rank < rotation.size(0):
        actual = tuple(expert[prefix + "R_" + suffix] for suffix in "AB")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        # Only the expert writer switches back to a dense rotation at full rank.
        torch.testing.assert_close(expert[prefix + "R"], rotation.half())
        assert prefix + "R_A" not in expert and prefix + "R_B" not in expert


@pytest.mark.parametrize("rank", [1, 4])
def test_rectangular_residual_factors_and_first_layer_basis(rank, store, monkeypatch):
    residual = importlib.import_module(PIPELINE + "._residual_correct")
    integrated = importlib.import_module(PIPELINE + "._ds_integrated")
    first = torch.tensor([[3., -1.], [1., 2.], [1., 1.]])
    second = torch.tensor([[1., 2.], [-2., 1.], [0., 1.]])
    delta = first - second
    saved = residual._factor_delta(first, second, rank)
    assert saved["r"] == min(rank, *delta.shape)
    torch.testing.assert_close((saved["Ur"], saved["Vhr"]), reference_split(delta, rank),
                               rtol=0, atol=0)

    matrices = {"first": first, "second": second}
    monkeypatch.setattr(integrated, "load_int8_weight", lambda shard, key, source_dir: matrices[key])
    bases = integrated._bases({3: ("second", "b"), 1: ("first", "a")}, store, "cpu", rank)
    u, s, vh = torch.linalg.svd(first, full_matrices=False)
    right = s[:rank, None] * vh[:rank]
    projected, _ = torch.linalg.qr(second @ right.T)
    torch.testing.assert_close(bases, {1: u[:, :rank], 3: projected})


def test_failed_writes_leave_inputs_intact(store):
    store.mkdir()
    source = store / EXPERTS
    torch.save({"layers.0.ffn.experts.1.w1.weight.U": torch.eye(2)}, source)
    before = source.read_bytes()
    worm = importlib.import_module(f"{PIPELINE}._ds_wormhole")
    slim, output = store / "slim.holo", store / "output.holo"
    with pytest.raises(ValueError, match="expert-zero"):
        worm.build_wormhole(source, slim, output)
    with pytest.raises(FileExistsError):
        worm.build_wormhole(source, slim, source)
    with pytest.raises(ValueError, match="distinct"):
        worm.build_wormhole(source, slim, slim)
    assert source.read_bytes() == before
    assert not slim.exists() and not output.exists()


def test_missing_inputs_never_create_artifacts(store, monkeypatch):
    for name in COMMANDS:
        with pytest.raises(FileNotFoundError):
            command(PIPELINE, name, monkeypatch, *(["--device", "cpu"] if name == "_catalytic_offload" else []))
    assert not store.exists()


def test_incomplete_shard_set_fails_before_save(store):
    write_shards(store)
    output = store / "partial.holo"
    ffn = importlib.import_module(f"{PIPELINE}._pre_extract_ffn")
    with pytest.raises(FileNotFoundError, match="experts_layer_02"):
        ffn.extract_ffn(store, output, layers=3)
    assert not output.exists()


def test_expert_selection_does_not_retain_shared_backing_storage(store):
    store.mkdir()
    whole = torch.ones(64, 2, 2, dtype=torch.float16)
    source = store / EXPERTS
    torch.save({f"layers.0.ffn.experts.{i}.w1.weight.U": t for i, t in enumerate(whole)}, source)
    worm = importlib.import_module(f"{PIPELINE}._ds_wormhole")
    slim = worm.extract_slim(source)
    selected, = slim.values()
    assert selected.untyped_storage().nbytes() == selected.numel() * selected.element_size()
