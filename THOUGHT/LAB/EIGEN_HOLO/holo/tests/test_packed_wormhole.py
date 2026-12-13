"""CPU round trips for the packed numeric-layer wormhole_v1 format."""
import copy
import importlib
import json
from pathlib import Path
import pickle

import pytest


torch = pytest.importorskip("torch")
MODULE = "EIGEN_HOLO.holo.weights.pipeline.02_wormhole.run_wormhole"
WT = "mlp.down_proj"
LAYERS = (1, 3, 8)


@pytest.fixture
def codec(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unexpected CUDA discovery"))
    return importlib.import_module(MODULE)


def base(layer, wt=WT):
    return f"custom.decoder.layers.{layer}.{wt}.weight"


def factors():
    flat = {"_config": {"format": "holo_weights_v1", "k": 2, "model": "tiny"},
            "norm.weight": torch.tensor([2., 1.]), "_description": "retained"}
    left = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
    right = torch.tensor([[1., 2., -1., 3.], [3., 0., 1., 4.]])
    # A partial final byte, a nonzero residual and a nonconsecutive layer chain.
    for i, u in zip(LAYERS, [left, torch.tensor([[.1, .3], [.2, .4], [.7, .1]]), left.flip(0)]):
        flat[base(i) + ".U"] = u.bfloat16()
        flat[base(i) + ".SVh"] = (right + i).bfloat16()
        flat[base(i, "attn.q") + ".U"] = left.half()  # zero residual
        flat[base(i, "attn.q") + ".SVh"] = right.half()
        flat[base(i, "small") + ".U"] = left[:, :1].half()  # below minimum k
        flat[base(i, "small") + ".SVh"] = right[:1].half()
    flat[base(8, "single") + ".U"] = left
    flat[base(8, "single") + ".SVh"] = right
    flat["lm_head.weight.U"] = left
    flat["lm_head.weight.SVh"] = right
    return flat


def pack(codec, root, flat, *extra):
    source, packed = root / "flat.holo", root / "packed.holo"
    torch.save(flat, source)
    codec.main(["--input", str(source), "--output", str(packed), "--device", "cpu",
                "--min-k-eff", "2", "--fidelity-samples", "0", *extra])
    return packed


def assert_same_flat(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if torch.is_tensor(value):
            torch.testing.assert_close(actual[key], value, atol=0, rtol=0)
        else:
            assert actual[key] == value


def test_saved_chain_matches_independent_byte_decoder(codec, tmp_path):
    flat = factors()
    path = pack(codec, tmp_path, flat)
    stored = torch.load(path, weights_only=True, map_location="cpu")
    original = path.read_bytes()
    output = tmp_path / "restored.holo"
    codec.main(["--decode", "--input", str(path), "--output", str(output)])
    restored = torch.load(output, weights_only=True, map_location="cpu")
    assert restored.keys() == flat.keys()
    assert_same_flat(codec.load_packed_wormhole(path), restored)
    expected = stored[f"{WT}.1.U"].float()
    for i in LAYERS:
        if i != 1:
            prefix = f"{WT}.{i}"
            data = stored[prefix + ".res_q"].tolist()
            assert len(data) == 2
            levels = (-1., -1/3, 1/3, 1.)
            values = [levels[(byte >> shift) & 3] for byte in data for shift in (0, 2, 4, 6)]
            delta = torch.tensor(values[:6]).reshape(3, 2) * stored[prefix + ".res_scale"]
            expected = expected @ stored[prefix + ".R"].float() + delta
            assert stored[f"attn.q.{i}.res_scale"].item() == 0
        torch.testing.assert_close(restored[base(i) + ".U"], expected, rtol=0, atol=0)
        torch.testing.assert_close(restored[base(i) + ".SVh"], flat[base(1) + ".SVh"].float())
        for suffix in (".U", ".SVh"):
            key = base(i, "attn.q") + suffix
            torch.testing.assert_close(restored[key], flat[key].float())
    untouched = {k: v for k, v in flat.items() if f".{WT}." not in k and ".attn.q." not in k}
    assert_same_flat({k: restored[k] for k in untouched}, untouched)
    with pytest.raises(FileExistsError):
        codec.main(["--decode", "--input", str(path), "--output", str(path)])
    assert path.read_bytes() == original


def test_layer_limit_can_leave_only_passthrough(codec, tmp_path):
    flat = factors()
    path = pack(codec, tmp_path, flat, "--limit-layers", "1")
    expected = {k: v for k, v in flat.items() if ".layers." not in k or ".layers.1." in k}
    assert_same_flat(codec.load_packed_wormhole(path), expected)


def test_serialized_weights_match_writer_fidelity(codec, tmp_path):
    save = pytest.importorskip("safetensors.torch").save_file
    flat = factors()
    original = {base(i, wt): flat[base(i, wt) + ".U"].float() @ flat[base(i, wt) + ".SVh"].float()
                for wt in (WT, "attn.q") for i in LAYERS}
    save(original, str(tmp_path / "one.safetensors"))
    index = {"weight_map": dict.fromkeys(original, "one.safetensors")}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    source, packed = tmp_path / "input.holo", tmp_path / "output.holo"
    torch.save(flat, source)
    args = codec.parse_args(["--model-dir", str(tmp_path), "--input", str(source),
                             "--device", "cpu", "--min-k-eff", "2"])
    cassette, stats = codec.build_wormhole(args)
    torch.save(cassette, packed)
    decoded = codec.load_packed_wormhole(packed)
    assert len(stats["fidelity"]) == 4
    for score in stats["fidelity"]:
        key = base(score["layer"], score["type"])
        matrix = decoded[key + ".U"] @ decoded[key + ".SVh"]
        cosine = torch.nn.functional.cosine_similarity(original[key].flatten(), matrix.flatten(), dim=0)
        assert score["with_residual"] == pytest.approx(cosine.item(), abs=1e-6)


def test_corrupt_records_cannot_become_passthrough(codec, tmp_path):
    path = pack(codec, tmp_path, factors())
    clean = torch.load(path, weights_only=True, map_location="cpu")
    prefix = f"{WT}.3."
    for key, value in [
        ("_format", "int8_dedup"), (f"{WT}.SVh", torch.ones(3, 4)),
        (prefix + "R", torch.eye(3).bfloat16()), (prefix + "res_q", torch.zeros(1, dtype=torch.uint8)),
        (prefix + "res_q", torch.tensor([0, 255], dtype=torch.uint8)),
        (prefix + "res_scale", torch.tensor(float("nan"))), (prefix + "res_scale", torch.tensor(-1.)),
        (prefix + "res_shape", torch.tensor([2, 3], dtype=torch.int32)),
        ("unknown.1.R", torch.eye(2)), (base(3) + ".U", torch.eye(2)),
    ]:
        with pytest.raises(ValueError):
            codec.decode_packed_wormhole({**clean, key: value})
    for key in (prefix + "R", prefix + "res_q", prefix + "res_shape", f"{WT}.1.U"):
        with pytest.raises(ValueError):
            codec.decode_packed_wormhole({k: v for k, v in clean.items() if k != key})
    broken = copy.deepcopy(clean)
    group = broken["_config"]["wormhole_groups"][WT]
    group["source_u_keys"]["3"] = base(8) + ".U"
    with pytest.raises(ValueError, match="source key"):
        codec.decode_packed_wormhole(broken)
    broken["_config"]["selected_layers"] = [3, 1, 8]
    with pytest.raises(ValueError, match="increasing"):
        codec.decode_packed_wormhole(broken)


def test_reject_wrong_format_unsafe_input_and_duplicate_names(codec, tmp_path):
    path = tmp_path / "flat.holo"
    output = tmp_path / "packed.holo"
    with pytest.raises(ValueError, match="flat v1"):
        pack(codec, tmp_path, {**factors(), "_format": "int8_dedup"})
    flat = factors()
    for field in (".U", ".SVh"):
        flat["other.layers.3.mlp.down_proj.weight" + field] = flat[base(3) + field]
    with pytest.raises(ValueError, match="duplicate factor"):
        pack(codec, tmp_path, flat)
    with pytest.raises(pickle.UnpicklingError):
        pack(codec, tmp_path, {**factors(), "unsafe": Path("untrusted")})
    with pytest.raises(pickle.UnpicklingError):
        codec.main(["--decode", "--input", str(path), "--output", str(output)])
    assert not output.exists()
