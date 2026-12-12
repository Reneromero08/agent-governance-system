"""Independent CPU references for MERA layer transport and coverage."""
import importlib
import json
from pathlib import Path

import pytest


torch = pytest.importorskip("torch")
LAB = Path(__file__).resolve().parents[3]
PIPE = "EIGEN_HOLO.holo.weights.pipeline.02_wormhole"
MERA = "CAT_CAS.4_holographic.33_mera_compression"
WT = "mlp.down_proj.weight"
I = torch.eye(2)
Q = torch.tensor([[0., -1.], [1., 0.]])


@pytest.fixture(autouse=True)
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(LAB))


def module(name, package=PIPE):
    return importlib.import_module(f"{package}.{name}")


def teacher(matrices):
    return {f"model.language_model.layers.{i}.{WT}.{field}": value.half()
            for i, u in matrices.items() for field, value in (("U", u), ("SVh", I))}


def encode(matrices, **options):
    writer = module("7_modular_compress")
    return writer.compress_holo_modular(teacher(matrices), {"llm": writer.MODULES["llm"]}, **options)


def session_for(worm):
    graph = module("9_catalytic_graph_loader")
    session = graph.CatalyticSession(graph.graph_from_tensors("llm", worm))
    session.borrow("llm")
    return session


@pytest.mark.parametrize("case", ["chain", "skip", "lora", "anchors", "residual"])
def test_same_layers_through_every_reader(case, tmp_path, monkeypatch):
    expected = {0: I, 1: Q, 2: -I}
    if case == "chain":
        encoded, _ = encode(expected)
    elif case == "skip":
        expected = {0: I, 1: Q, 2: Q, 3: Q, 4: -I}
        encoded, _ = encode(expected)
        assert f"{WT}.L3.skip" in encoded
    elif case == "lora":
        encoded, stats = encode(expected, lora_rank=1)
        for i in (1, 2):
            a, b = (encoded[f"{WT}.L{i}.R_{key}"].float() for key in "AB")
            expected[i] = expected[i-1] @ (a @ b)
        # The decoded score must reflect rank truncation, even for perfect local rotations.
        assert stats["groups"][WT]["fid_quant"] < 0.95
    elif case == "anchors":
        z = torch.zeros_like(I)
        expected = {2: torch.cat([I, z]), 4: torch.cat([z, I]), 7: torch.cat([z, Q])}
        encoded, _ = encode(expected, d_f_blocks=4)
        assert f"{WT}.L4.U" in encoded and f"{WT}.L7.R" in encoded
    else:
        # A residual applied at L1 must propagate into L2, even in reverse key order.
        encoded = {f"{WT}.L2.R": Q, f"{WT}.L1.res_max": torch.tensor(0.5),
                   f"{WT}.L1.res_idx": torch.tensor([3, 0, 0, 3], dtype=torch.int8),
                   f"{WT}.L1.R": Q, f"{WT}.L0.U": I, f"{WT}.SVh": I.half()}
        expected[1] = Q + torch.tensor([[.5, -.5], [-.5, .5]])
        expected[2] = expected[1] @ Q

    path = tmp_path / "qwen_27b_llm_cavity_wormhole.holo"
    torch.save(encoded, path)
    original = path.read_bytes()
    full, _, layers, _ = module("6_wormhole_decoder", MERA).decode_wormhole_holo(path)
    assert layers[WT] == set(expected)
    modular = module("8_modular_decoder").load_modules(["llm"], tmp_path)
    torch.testing.assert_close(full, teacher(expected))
    torch.testing.assert_close(modular, full)
    old = module("_wormhole_loader").load_wormhole_holo(path)[0]
    gguf = module("25_gguf_patcher")
    groups, _ = gguf.load_wormhole(path)
    patcher = module("13_patch_model")
    assert module("13_patch_model", MERA).WormholeLinear is patcher.WormholeLinear
    patch_groups, svh = patcher.parse_wormhole(path)
    assert patcher.map_wt_to_hf(WT, None) == ("language_model", "layers", "mlp.down_proj")
    mtp = importlib.import_module("EIGEN_HOLO.holo.pipeline.03_wormhole.mtp_infer")
    mtp_groups, mtp_svh = mtp.parse_wormhole(path)
    bridge = module("23_wormhole_cassette_bridge")
    monkeypatch.setattr(bridge, "WormholeCassetteAdapter", lambda **kw: None)
    project, _, _, _ = bridge.wire_full_system(path)
    memory = module("12_memory_hierarchy")
    loader = memory.MemoryAwareLoader()
    loader.load_module("llm", path)
    forward = memory.SaturatedForward(loader)
    session = session_for(encoded)
    try:
        outputs = dict(forward.forward_chain(I, "llm", WT, 0, max(expected)))
        assert outputs.keys() == expected.keys()
        for i in reversed(expected):
            u = expected[i]
            torch.testing.assert_close(session.reconstruct(WT, i), u)
            torch.testing.assert_close(session.forward_linear(I, WT, i), u.T)
            torch.testing.assert_close(outputs[i], u.T)
            torch.testing.assert_close(forward.forward_layer(I, "llm", WT, i), u.T)
            torch.testing.assert_close(old[f"{WT}.U.L{i}"], u.half())
            torch.testing.assert_close(gguf.reconstruct_U(groups, WT, i), u)
            torch.testing.assert_close(project(I, WT, i, False)[0], u.T)
            linear = patcher.WormholeLinear.from_wormhole_rotations(WT, i, patch_groups, svh)
            torch.testing.assert_close(linear.U, u.bfloat16())
            mtp_linear = mtp.MTPWormholeLinear.from_wormhole(WT, i, mtp_groups, mtp_svh)
            torch.testing.assert_close(mtp_linear(I.bfloat16()), u.T.bfloat16())
        assert session.reconstruct(WT, 6) is None
        assert forward.tier_report()["catalytic"] and not loader.tape.borrowed
    finally:
        session.close()
    assert path.read_bytes() == original


def test_calibration_reports_loss_and_checks_post_merge(tmp_path, capsys):
    matrices = {0: I, 1: Q, 2: -I}
    source, student, output = (tmp_path / key for key in ("source", "student", "calibrated"))
    torch.save(teacher(matrices), source)
    encoded, stats = encode(matrices, lora_rank=1)
    torch.save(encoded, student)
    calibration = module("15_temporal_calibration", MERA)
    info = calibration.compute_calibration(source, student)[WT]
    assert info["n"] == info["expected"] == 3
    assert info["complete"] and info["scores"].keys() == matrices.keys()
    assert info["mean"] == pytest.approx(stats["groups"][WT]["fid_quant"])
    assert info["mean"] < 0.95
    calibration.calibrate_and_merge(source, student, output)
    assert capsys.readouterr().out.count("Calibration coverage: 3/3") == 3
    result = torch.load(output, weights_only=True)
    assert result.keys() == encoded.keys()
    assert not torch.equal(result[f"{WT}.SVh"], encoded[f"{WT}.SVh"])


@pytest.mark.parametrize("missing", ["student", "teacher", "whole_type", "shape"])
def test_no_partial_score_or_merge(missing, tmp_path):
    matrices = {0: I, 1: Q, 2: -I}
    source, student, output = (tmp_path / key for key in ("source", "student", "output"))
    original = teacher(matrices)
    if missing == "student":
        matrices.pop(2)
    elif missing == "teacher":
        original.pop(f"model.language_model.layers.2.{WT}.U")
    elif missing == "whole_type":
        original["model.language_model.layers.1.extra.U"] = I
    else:
        original[f"model.language_model.layers.2.{WT}.U"] = torch.ones(1, 4)
    torch.save(original, source)
    torch.save(encode(matrices)[0], student)
    calibration = module("15_temporal_calibration")
    report = calibration.compute_calibration(source, student)
    info = report["extra" if missing == "whole_type" else WT]
    assert not info["complete"] and info["mean"] is None
    assert info["missing_student"] or info["missing_teacher"] or info["invalid"]
    output.write_bytes(b"unchanged")
    with pytest.raises(ValueError, match="Incomplete calibration coverage"):
        calibration.calibrate_and_merge(source, student, output)
    assert output.read_bytes() == b"unchanged"


@pytest.mark.parametrize("bad", [
    {"L1.R": torch.ones(2, 3)}, {"L1.R_A": Q, "L1.R_B": torch.ones(3, 2)},
    {"L1.U": I.flatten()}, {"L1.R": Q, "L1.res_max": float("nan"), "L1.res_idx": I.int()},
    {"L1.R_A": I}, {"L1.R_B": I}, {"L1.U": I, "L1.R": Q},
    {"L1.R": Q, "L1.res_idx": I}, {"L1.R": Q, "L1.skip": torch.tensor(1)},
    {"L1.R": Q, "L1.res_max": torch.tensor(.5), "L1.res_idx": torch.full((2, 2), -1)},
])
def test_malformed_records_fail_explicitly(bad):
    worm = {f"{WT}.{key}": val for key, val in bad.items()}
    worm[f"{WT}.L0.U"] = I
    with pytest.raises(ValueError):
        module("_wormhole_loader")._decode_groups(worm)


def test_tuned_random_access_and_streaming_share_gradients_and_residuals(tmp_path):
    worm = {f"{WT}.L0.U": I, f"{WT}.L1.R": Q, f"{WT}.L2.skip": torch.tensor(1),
            f"{WT}.L3.R_A": I, f"{WT}.L3.R_B": Q, f"{WT}.SVh": I,
            f"{WT}.L1.res_idx": torch.full((2, 2), 3), f"{WT}.L1.res_max": torch.tensor(.5)}
    session = session_for(worm)
    try:
        tuner = module("11_tuneable_wormhole").TuneableWormhole(session, "llm", lora_rank=2)
        tw = tuner._tw(WT)
        with torch.no_grad():
            tw.svh_gamma.zero_()
            tw.dR.copy_(I * .25)
        first = I @ (Q + I * .25) + .25
        final = first @ (Q + I * .25)
        assert tuner.forward_linear(I, WT, 4) is None
        stream = dict(tuner.forward_layerwise(I, WT, start_layer=2))
        torch.testing.assert_close(stream[2], first.T)
        torch.testing.assert_close(stream[3], final.T)
        actual = tuner.forward_linear(I, WT, 3)
        torch.testing.assert_close(actual, final.T)
        actual.sum().backward()
        assert tw.dR.grad is not None and tw.res_gate.grad[1].abs().sum() > 0
        path = tmp_path / "merged"
        tuner.merge_to_wormhole(path)
        decoded = module("6_wormhole_decoder").decode_wormhole_holo(path)[0]
        torch.testing.assert_close(decoded[f"model.language_model.layers.3.{WT}.U"], final.half())
        memory = module("12_memory_hierarchy")
        loader = memory.MemoryAwareLoader()
        loader.cache.update({f"llm:{key}": (val, "RAM") for key, val in worm.items()})
        torch.testing.assert_close(memory.SaturatedForward(loader, tuner).forward_layer(I, "llm", WT, 3), actual)
        temporal = module("17_pan_temporal_wormhole").PanTemporalWormhole(session)
        x = I.reshape(1, 2, 2)
        temporal.precompute_tape(x, [WT])
        assert len(temporal.tape) == 4
        temporal.tape.store(WT, 2, x)
        torch.testing.assert_close(temporal.temporal_reroute(x, WT, 3, 2), x @ ((Q + .5) @ Q).T)
    finally:
        session.close()


def test_memory_cache_keys_include_transport_not_only_the_first_anchor():
    demo = importlib.import_module(
        "CAT_CAS.2_substrate_expansion.12_structured_tape_acceleration.eigenmode_caching")
    cache = demo.EigenmodeTapeCache()
    for sign in (1, -1):
        worm = {f"{WT}.L0.U": I, f"{WT}.L1.R": sign*Q, f"{WT}.L2.R": I}
        graph = demo.cgl.graph_from_tensors("llm", worm)
        session = demo.CachedCatalyticSession(graph, cache)
        session.borrow("llm")
        session.reconstruct(WT, 0)
        torch.testing.assert_close(session.reconstruct(WT, 2), sign*Q)
        session.close()
        assert session.reconstruct(WT, 2) is None


def test_meta_loading_preserves_decoded_layers_and_tied_parameters(tmp_path):
    save = pytest.importorskip("safetensors.torch").save_file
    encoded, _ = encode({0: I, 1: Q, 2: Q})
    path = tmp_path / "student"
    torch.save(encoded, path)
    patcher = module("13_patch_model", MERA)
    model = torch.nn.Module()
    with torch.device("meta"):
        model.layers = torch.nn.ModuleList()
        for _ in range(3):
            layer = torch.nn.Module()
            layer.mlp = torch.nn.Module()
            layer.mlp.down_proj = torch.nn.Linear(2, 2, bias=False)
            model.layers.append(layer)
        model.norm = torch.nn.Parameter(torch.empty(2))
        model.tied = model.norm
        model.register_buffer("offset", torch.empty(1))
    model, stats = patcher.patch_model_with_wormhole(model, *patcher.parse_wormhole(path), device="cpu")
    assert stats["patched"] == 3 and stats["skipped"] == 0
    decoded = model.layers[2].mlp.down_proj.U
    shard = "model.safetensors"
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"norm": shard}}))
    with pytest.raises(ValueError, match="offset"):
        patcher.load_remaining(model, tmp_path, "cpu")
    index.write_text(json.dumps({"weight_map": {"norm": shard, "offset": shard}}))
    save({"norm": torch.ones(2), "offset": torch.ones(1)}, tmp_path / shard)
    assert patcher.load_remaining(model, tmp_path, "cpu") == 2
    assert model.tied is model.norm and model.norm.device.type == "cpu"
    assert model.layers[2].mlp.down_proj.U is decoded
    torch.testing.assert_close(decoded, Q.bfloat16())
    torch.testing.assert_close(model.layers[2].mlp.down_proj(I.bfloat16()), Q.T.bfloat16())


def test_correction_tape_compares_all_layers(tmp_path):
    correction = importlib.import_module("EIGEN_HOLO.holo.pipeline.04_calibrate.correction_tape")
    matrices = {0: I, 1: Q, 2: -I, 3: -I}
    torch.save(teacher(matrices), tmp_path / correction.TEACHER_NAME)
    torch.save(encode(matrices)[0], tmp_path / correction.STUDENT_NAME)
    correction.build_correction_tape(tmp_path, emit_receipt=False)
    tape = torch.load(tmp_path / correction.OUT_NAME, weights_only=True)
    assert len(tape) == 4 and all(item["s"] == 0 for item in tape.values())
    torch.save(encode({0: I})[0], tmp_path / "partial")
    with pytest.raises(ValueError, match="coverage"):
        correction.build_correction_tape(tmp_path, student_name="partial", out_name="blocked")
    assert not (tmp_path / "blocked").exists()


def test_tiny_qwen_v2_matches_dense_logits(tmp_path):
    """Build a fresh three-layer model offline. Exercise real rotary buffers and a shard."""
    hf = pytest.importorskip("transformers")
    save = pytest.importorskip("safetensors.torch").save_file
    config = hf.Qwen2Config(vocab_size=64, hidden_size=16, num_attention_heads=2,
                            num_key_value_heads=2, num_hidden_layers=3, intermediate_size=32)
    config.save_pretrained(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        dense = hf.AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).eval()
    u = torch.eye(16, 2)
    svh = torch.eye(2, 32)
    worm = {f"{WT}.L0.U": u, f"{WT}.L1.R": Q, f"{WT}.L2.R": Q, f"{WT}.SVh": svh}
    path = tmp_path / "test.holo"
    torch.save(worm, path)
    for i, target in enumerate((u, u @ Q, -u)):
        dense.model.layers[i].mlp.down_proj.weight.data.copy_(target @ svh)
    save({k: v.contiguous() for k, v in dense.state_dict().items() if not k.endswith(WT)},
         tmp_path / "model.safetensors")
    v2 = module("_wormhole_v2_patcher", MERA)
    patched, stats = v2.load_v2(path, tmp_path, "cpu")
    assert stats["patched"] == 3
    assert all(not t.is_meta for t in (*patched.parameters(), *patched.buffers()))
    assert patched.model.layers[0].mlp.down_proj.SVh is patched.model.layers[2].mlp.down_proj.SVh
    ids = torch.tensor([[2, 16, 30, 21]])
    with torch.no_grad():
        torch.testing.assert_close(patched(ids).logits, dense(ids).logits, atol=0, rtol=0)


def test_rank_one_correction_applies_singular_value_once(tmp_path):
    correction = importlib.import_module("EIGEN_HOLO.holo.pipeline.04_calibrate.correction_tape")
    target = I.clone()
    target[0, 0] += 4
    torch.save(teacher({0: target}), tmp_path / correction.TEACHER_NAME)
    encoded = encode({0: I})[0]
    torch.save(encoded, tmp_path / correction.STUDENT_NAME)
    correction.build_correction_tape(tmp_path, emit_receipt=False)
    tape = torch.load(tmp_path / correction.OUT_NAME, weights_only=True)
    assert tape[f"{WT}.L0"]["s"] == 4
    model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.down_proj = torch.nn.Linear(2, 2)
    layer.mlp.down_proj.bias.data.fill_(1)
    model.layers = torch.nn.ModuleList([layer])
    groups, svh = module("_wormhole_loader").parse_groups(encoded)
    module("13_patch_model").patch_model_with_wormhole(model, groups, svh, "cpu", corrections=tape)
    torch.testing.assert_close(layer.mlp.down_proj(I.bfloat16()), (target.T + 1).bfloat16())


@pytest.mark.parametrize("writer", ["basic", "modular"])
def test_writers_quantize_in_residual_units(writer):
    z = torch.zeros_like(I)
    u0 = torch.cat([I, z])
    u1 = torch.cat([z, torch.tensor([[.5, .22], [-.22, -.5]])])
    matrices = {0: u0, 1: u1}
    if writer == "basic":
        worm, stats = module("5_wormhole_compressor").compress_holo(teacher(matrices))
    else:
        worm, stats = encode(matrices)
    idx = worm[f"{WT}.L1.res_idx"]
    assert idx[2:].tolist() == [[3, 2], [1, 0]]
    u = module("_wormhole_loader")._decode_groups(worm)[2][WT, 1]
    expected = torch.tensor([[.5, .1665], [-.1665, -.5]])
    torch.testing.assert_close(u[2:], expected)
    assert len(stats["fidelities"][WT]) == 2


def test_perfect_calibration_keeps_projection(tmp_path):
    matrices = {0: I, 1: Q, 2: -I}
    torch.save(teacher(matrices), tmp_path / "teacher")
    torch.save(encode(matrices)[0], tmp_path / "student")
    module("15_temporal_calibration").calibrate_and_merge(
        tmp_path / "teacher", tmp_path / "student", tmp_path / "result")
    result = torch.load(tmp_path / "result", weights_only=True)
    torch.testing.assert_close(result[f"{WT}.SVh"], I.half())


def test_mtp_mapping_requires_complete_layer_sets(tmp_path, monkeypatch):
    mtp = importlib.import_module("EIGEN_HOLO.holo.pipeline.03_wormhole.mtp_correction")
    for key in ("CATALYTIC", "MTP", "OUT"):
        monkeypatch.setattr(mtp, key, tmp_path / key)
    matrices = {0: I, 1: Q, 2: -I, 3: -I}
    torch.save(teacher(matrices), mtp.CATALYTIC)
    worm = {k.replace(WT, "ffn_down.weight"): v for k, v in encode(matrices)[0].items()}
    torch.save(worm, mtp.MTP)
    mtp.main()
    tape = torch.load(mtp.OUT, weights_only=True)
    assert len(tape) == 4 and all(item["s"] == 0 for item in tape.values())
    original = mtp.OUT.read_bytes()
    worm.pop("ffn_down.weight.L2.R")
    torch.save(worm, mtp.MTP)
    with pytest.raises(ValueError, match="missing student.*2"):
        mtp.main()
    assert mtp.OUT.read_bytes() == original
