"""Offline end-to-end checks for Eigen Buddy's HOLO adapters."""

from pathlib import Path
import sys

import pytest


ADAPTER = Path(__file__).resolve().parents[1] / "weights/pipeline/03_adapter"
sys.path.insert(0, str(ADAPTER))
try:
    import run_eigen
    import compress_and_finetune as workflow
finally:
    sys.path.remove(str(ADAPTER))


@pytest.fixture
def tiny_model(tmp_path):
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    tokens = pytest.importorskip("tokenizers")
    vocab = {word: i for i, word in enumerate(
        ["<pad>", "<unk>", "<eos>", "hello", "world", "the", "a", "class", "to", "is"]
        + [f"word{i}" for i in range(118)])}
    backend = tokens.Tokenizer(tokens.models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = tokens.pre_tokenizers.Whitespace()
    tokenizer = hf.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>",
                                            pad_token="<pad>", eos_token="<eos>")
    config = hf.GPT2Config(n_embd=12, n_positions=32, n_layer=1, n_head=2,
                           vocab_size=len(vocab), bos_token_id=2, eos_token_id=2, pad_token_id=0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        model = hf.GPT2LMHeadModel(config).eval()
        # The tied embedding has one dominant direction. Preserve smaller
        # random directions so the test exercises lossy reconstruction.
        with torch.no_grad():
            model.transformer.wte.weight.add_(torch.linspace(-1, 1, len(vocab))[:, None]
                                              * torch.randn(1, config.n_embd))
    source = tmp_path / "local"
    model.save_pretrained(source)
    tokenizer.save_pretrained(source)
    return source, model


def test_cli_rebuilds_and_generates_from_archive(tiny_model, tmp_path, capsys):
    import torch

    source, original = tiny_model
    out = tmp_path / "output"
    run_eigen.main(["analyze", str(source), "--samples", "8"])
    run_eigen.main(["compress", str(source), "--output", str(out)])
    saved = run_eigen.EigenLLM.load(out / "model.eigen")
    assert saved.compressed_weights["transformer.wte.weight"]["compressed"]
    model, tokenizer = run_eigen.load_model(out)
    assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()
    for name, value in model.named_parameters():
        torch.testing.assert_close(value, torch.from_numpy(saved.get_weight(name)))
    ids = tokenizer("hello world", return_tensors="pt", return_token_type_ids=False)
    with torch.no_grad():
        reference = original(**ids).logits
        logits = model(**ids).logits
        generated = model.generate(**ids, do_sample=False, max_new_tokens=3)
    assert torch.isfinite(logits).all()
    assert 0 < (logits - reference).norm() / reference.norm() < .1
    assert generated.shape[-1] > ids["input_ids"].shape[-1]
    capsys.readouterr()
    run_eigen.main(["generate", str(out), "hello world", "--max-new-tokens", "3"])
    assert capsys.readouterr().out.strip() == tokenizer.decode(generated[0], skip_special_tokens=True)
    with pytest.raises(FileExistsError):
        run_eigen.compress_model(source, out)


def test_training_preparation_produces_loadable_dense_checkpoint(tiny_model, tmp_path):
    import torch
    from transformers import AutoModelForCausalLM

    source, _ = tiny_model
    out = tmp_path / "prep"
    workflow.main(["--model", str(source), "--output", str(out)])
    dense = AutoModelForCausalLM.from_pretrained(out / "reconstructed", local_files_only=True)
    restored, _ = run_eigen.load_model(out / "eigen")
    for name, value in dense.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name])
    assert not (out / "adapter").exists()


def test_canon_path_and_archived_text_boundary(tmp_path):
    assert workflow._REPO / "THOUGHT/LAB" == Path(__file__).resolve().parents[3]
    (tmp_path / "active.md").write_text("active")
    (tmp_path / "archive").mkdir()
    (tmp_path / "archive" / "old.md").write_text("old")
    assert [r["source"] for r in workflow.canon_records(tmp_path)] == ["active.md"]


def test_missing_config_cannot_masquerade_as_a_model(tmp_path):
    pytest.importorskip("transformers")
    with pytest.raises(ValueError, match="config.json"):
        run_eigen.load_model(tmp_path)


def _profiler():
    pytest.importorskip("torch")
    sys.path.insert(0, str(ADAPTER))
    try:
        import activation_compress
        return activation_compress
    finally:
        sys.path.remove(str(ADAPTER))


def test_per_layer_width_tracks_target_and_measured_sample_sizes():
    import numpy as np

    profile = _profiler()
    basis = np.diag([5., 2., 1.])
    data = {"wide": np.vstack([basis, -basis]), "one": np.array([[1.], [-1.]])}
    low = profile.ActivationCompressor(.80)
    high = profile.ActivationCompressor(.99)
    result = low.fit(data)
    high.fit(data)
    assert low.k_per_layer == {"wide": 1, "one": 1}
    assert high.k_per_layer == {"wide": 3, "one": 1}
    assert result.total_compression == (6 * 3 + 2) / (6 + 2)
    assert result.layers[0].k_95_variance == 2
    assert result.layers[0].k_99_variance == 3
    assert result.layers[0].selected_k == 1
    for name, x in data.items():
        np.testing.assert_allclose(high.decompress(high.compress(x, name), name), x, atol=1e-10)
    high.fit({"one": data["one"]})
    assert set(high.projections) == {"one"}
    with pytest.raises(ValueError, match="No activations"):
        high.fit({})


def test_collector_cleans_up_hooks_on_failure():
    torch = pytest.importorskip("torch")
    profile = _profiler()
    model = torch.nn.Module()
    model.fc = torch.nn.Linear(2, 3)
    def fail(*args, **kwargs):
        raise ValueError("broken tokenization")
    with pytest.raises(ValueError, match="broken tokenization"):
        profile.collect_activations(model, fail, ["a"])
    assert model.training and not model.fc._forward_hooks
