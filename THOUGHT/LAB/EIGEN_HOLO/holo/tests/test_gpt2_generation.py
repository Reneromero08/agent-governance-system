"""Check the compact K/V cache against dense GPT-2, including actual greedy decoding."""
from contextlib import contextmanager
from importlib import import_module
import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


class Tokens:
    eos_token_id = 0

    def __call__(self, text, **kwargs):
        return {"input_ids": torch.tensor([[1 + ord(c) % 30 for c in text]])}


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    runner = import_module("EIGEN_HOLO.holo.weights.pipeline.05_validate.phase.gpt2_generation")
    config = transformers.GPT2Config(
        n_embd=12, n_head=3, n_layer=2, n_positions=48, vocab_size=32,
        bos_token_id=0, pad_token_id=0, eos_token_id=0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(141)
        model = transformers.GPT2LMHeadModel(config).eval().requires_grad_(False)
    tokens = Tokens()
    data = runner.phase.collect_qkv_all_layers(model, tokens, ["train here", "another input"])
    layers = runner.fit_layers(data, config.n_head, 3)
    return runner, model, tokens, layers


@contextmanager
def dense_reference(model, codecs):
    """Independently patch full-width K/V before attention. Never use the compact cache."""
    def hook_for(projectors, adapters):
        def hook(module, inputs, output):
            q, k, v = output.chunk(3, dim=-1)
            result = [q]
            for i, x in enumerate((k, v)):
                p = projectors[i]
                code = (x - p.mean) @ p.proj.T
                decoded = code @ p.proj + p.mean
                result.append(decoded if adapters is None else adapters[i](code, decoded))
            return torch.cat(result, -1)
        return hook

    handles = []
    try:
        for block, pair in zip(model.transformer.h, codecs, strict=True):
            if pair is not None:
                handles.append(block.attn.c_attn.register_forward_hook(hook_for(*pair)))
        yield
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("weight", [None, 0., .001])
def test_cache_matches_dense_reference_on_all_layers(experiment, weight):
    runner, model, tokenizer, layers = experiment
    codecs = runner.codecs_for(layers, 3, weight=weight, epochs=2)
    ids = tokenizer("check this")["input_ids"]
    original = model(ids, use_cache=False).logits
    cache = runner.ProjectedCache(model.config, codecs)
    states = []
    for chunk in (ids[:, :4], ids[:, 4:7], ids[:, 7:]):
        states.append(model(chunk, past_key_values=cache, use_cache=True).logits)
    logits = torch.cat(states, 1)
    assert not torch.allclose(logits, original)
    assert runner.cache_bytes_per_position(cache, model.config, *ids.shape) == 2 * 2 * 3 * 4
    assert all(layer.keys.shape == (1, 1, ids.size(1), 3) for layer in cache.layers)
    options = dict(max_new_tokens=5, do_sample=False, pad_token_id=0, attention_mask=torch.ones_like(ids))
    compressed = model.generate(ids, past_key_values=runner.ProjectedCache(model.config, codecs), **options)
    with dense_reference(model, codecs):
        target = model(ids, use_cache=False).logits
        torch.testing.assert_close(logits, target, atol=1e-6, rtol=1e-5)
        assert torch.equal(compressed, model.generate(ids, use_cache=False, **options))
    torch.testing.assert_close(model(ids, use_cache=False).logits, original, rtol=0, atol=0)


@pytest.mark.parametrize("kept", [0, 1])
def test_hybrid_cache_equal_budgets_and_greedy_parity(experiment, kept):
    runner, model, tokenizer, layers = experiment
    codecs = runner.codecs_for(layers, 3, weight=0., epochs=1)
    full_cost = runner.codec_bytes(codecs)
    codecs[kept] = None
    assert runner.codec_bytes(codecs) * 2 == full_cost
    rows, size = runner.evaluate(model, tokenizer, ["test"], codecs, steps=5)
    assert size == 2 * (12 + 3) * 4
    ids = tokenizer("test")["input_ids"]
    with dense_reference(model, codecs):
        expected = model.generate(ids, use_cache=False, max_new_tokens=5, do_sample=False,
                                  attention_mask=torch.ones_like(ids), pad_token_id=0)
    assert rows[0]["generated"] == expected[0, ids.size(1):].tolist()


def test_matching_first_tokens_can_hide_loops(experiment):
    runner = experiment[0]
    def row(ids):
        return dict(top=[2], nll=1., correct=0, generated=ids)

    control = [row([5, 4, 2]), row([5, 2, 4]), row([0])]
    actual = [row([5, 5, 5]), row([5, 5, 5]), row([0])]
    metrics = runner.summarize(actual, control)
    assert metrics["first_match"] == 3
    assert metrics["exact_match"] == 1
    assert metrics["distinct_continuations"] == 2
    assert metrics["single_token_loops"] == {"5": 2}


def test_held_out_target_alignment_padding_and_cache_isolation(experiment):
    runner, model, tok, layers = experiment
    texts = ["longer example", "tiny", "different"]
    codecs = runner.codecs_for(layers, 3, weight=.001, epochs=1)
    for pair in (None, codecs):
        rows, size = runner.evaluate(model, tok, texts, pair, batch_size=3, steps=4)
        single, size_single = runner.evaluate(model, tok, texts, pair, batch_size=1, steps=4)
        assert size == size_single == (192 if pair is None else 48)
        for text, row, separate in zip(texts, rows, single, strict=True):
            assert len(row["top"]) == len(text) - 1
            assert row["nll"] == pytest.approx(separate["nll"], rel=1e-6)
            for name in ("top", "generated", "correct"):
                assert row[name] == separate[name]
            if pair is None:
                ids = tok(text)["input_ids"]
                reference = model(ids, labels=ids, use_cache=False)
                assert row["nll"] / (len(text) - 1) == pytest.approx(reference.loss.item(), rel=1e-6)
        metrics = runner.summarize(rows, rows)
        assert metrics["exact_match"] == metrics["first_match"] == len(texts)
        assert metrics["tokens"] == sum(len(t) - 1 for t in texts)
        assert metrics["perplexity"] == pytest.approx(math.exp(sum(r["nll"] for r in rows) / metrics["tokens"]))


def test_fit_replays_existing_local_training(experiment):
    runner, model, tok, layers = experiment
    phase = runner.phase
    a = runner.codecs_for(layers, 3, weight=0., seed=19, epochs=2)
    b = runner.codecs_for(layers, 3, weight=.001, seed=19, epochs=2)
    assert not torch.equal(a[1][1][0].W1, b[1][1][0].W1)
    qkv = phase.collect_qkv_all_layers(model, tok, ["train here", "another input", "different"])[1]
    prepared = phase.prepare(qkv[:2], [], qkv[2:], 3, 3)
    scores = phase.train_adapter(prepared, 3, 64, 2, .001, 19)
    projectors, adapters = b[1]
    q, target, codes = phase.encode_rows(projectors, qkv[2:], 3)[0]
    actual = phase.predict(adapters, q, codes, 3)
    assert phase.compute_cosine_sim(target, actual) == scores[0][1]
    assert phase.phase_loss(actual, target, 3).item() == scores[0][2]


def test_reject_missing_or_incomplete_cache_and_bad_prompts(experiment):
    runner, model, tokenizer, layers = experiment
    with pytest.raises(ValueError, match="every layer"):
        runner.ProjectedCache(model.config, [])
    cache = runner.ProjectedCache(model.config, runner.codecs_for(layers, 3))
    with pytest.raises(ValueError, match="cache"):
        runner.cache_bytes_per_position(cache, model.config, 1, 3)
    with pytest.raises(ValueError, match="two tokens"):
        runner.evaluate(model, tokenizer, ["x"], None)
    with pytest.raises(ValueError, match="context"):
        runner.evaluate(model, tokenizer, ["prompt"], None, steps=45)


def test_driver_paired_scores_and_exclusive_output(experiment, tmp_path, monkeypatch):
    runner, model, tok, _ = experiment
    phase = runner.phase
    monkeypatch.setattr(phase.sweep, "_local_gpt2", lambda: tmp_path)
    monkeypatch.setattr(phase, "load_gpt2", lambda device: (model, tok))
    monkeypatch.setattr(phase, "split_prompts", lambda corpus: (
        ["train here", "another input"], [], ["one", "two"] if corpus else ["initial"]))
    path = tmp_path / "fresh.json"
    result = runner.run(output=path, ranks=[3], seeds=[19], steps=3, epochs=1, details=True)
    assert result == json.loads(path.read_text())
    assert result["prompts"] == ["initial", "one", "two"]
    assert set(result["runs"]) == {"original", "k3_pca", "k3_mse_19", "k3_phase_19"}
    assert result["runs"]["original"]["corpus"]["tokens"] == 4
    assert result["runs"]["k3_phase_19"]["initial"]["tokens"] == 6
    assert result["runs"]["k3_phase_19"]["extra_codec_bytes"] > result["runs"]["k3_pca"]["extra_codec_bytes"]
    assert "lower_nll_than_mse" in result["runs"]["k3_phase_19"]["corpus"]
    hybrid = runner.run(output=tmp_path / "halves.json", ranks=[3], seeds=[19],
                        steps=3, epochs=1, halves=True)
    assert set(hybrid["runs"]) == {"original", "k3_mse_19_early", "k3_mse_19_late"}
    assert hybrid["runs"]["original"] == {k: v for k, v in result["runs"]["original"].items()
                                          if k != "rows"}
    monkeypatch.setattr(phase, "load_gpt2", lambda *_: pytest.fail("unnecessary load"))
    with pytest.raises(FileExistsError):
        runner.run(output=path)
    assert result == json.loads(path.read_text())
