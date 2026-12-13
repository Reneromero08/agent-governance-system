"""Exercise the shared Eigen Buddy and HOLO codec without downloading models."""

from pathlib import Path
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lib.eigen_compress import (ActivationCompressor, EigenCompressor, EigenLLM,
                                EigenProjector, SpectrumConfig, verify_compression_safe)


def test_spectrum_handles_scalar_features_and_small_amplitudes():
    x = np.array([[0.], [1.], [3.]])
    config = SpectrumConfig.from_embeddings(x)
    assert config.geometric_dimension == 1
    np.testing.assert_allclose(config.eigenvalues, [np.var(x, ddof=1)])
    np.testing.assert_allclose(SpectrumConfig.from_embeddings(x * 1e-9).effective_rank, 1)


@pytest.mark.parametrize("x", [np.ones((3, 4)), np.ones((1, 2)), np.ones(3),
                               np.empty((0, 1)), [[1, 2], [2, np.nan]]])
def test_degenerate_calibration_fails_clearly(x):
    with pytest.raises(ValueError):
        SpectrumConfig.from_embeddings(x)


def test_batched_cross_attention_uses_correct_axis_and_weight_key():
    rng = np.random.default_rng(28)
    x = np.arange(24, dtype=float).reshape(6, 4)
    codec = EigenCompressor.from_embeddings(x)
    codec.compress_layer("block.q_proj.weight", x)
    p = codec.projectors["block.q_proj.weight"]
    assert p.projection_matrix.flags.owndata
    act = ActivationCompressor(None, None, p, codec.config)
    llm = EigenLLM(codec, {})
    q, k, v = [rng.normal(size=(2, 3, n, 4)) for n in [3, 5, 5]]
    expected = []
    full = []
    for i in np.ndindex(2, 3):
        for projector, output in ((p, expected), (None, full)):
            a, b, c = [projector.project(t[i]) if projector else t[i] for t in (q, k, v)]
            score = a @ b.T / np.sqrt(a.shape[1])
            prob = np.exp(score - score.max(1, keepdims=True))
            result = (prob / prob.sum(1, keepdims=True)) @ c
            output.append(projector.reconstruct(result) if projector else result)
    np.testing.assert_allclose(llm.forward_attention(q, k, v, "other"), np.reshape(full, q.shape))
    np.testing.assert_allclose(llm.forward_attention(q, k, v, "block"), np.reshape(expected, q.shape))
    np.testing.assert_allclose(act.compressed_attention(q, k, v), np.reshape(expected, q.shape))
    assert act.decompress_hidden(act.compress_hidden(q)).shape == q.shape


def test_score_storage_does_not_shrink_with_projection_width():
    x = np.arange(32, dtype=np.float32).reshape(4, 8)
    cfg = SpectrumConfig.from_embeddings(x)
    p = EigenProjector(cfg).fit(x)
    act = ActivationCompressor(None, None, p, cfg)
    m = act.memory_estimate(16, batch_size=2)
    scores = 2 * 16 * 16 * 4
    assert m["score_mb"] * 2**20 == scores
    assert m["standard_attention_mb"] * 2**20 == scores + 3 * 2 * 16 * 8 * 4
    assert m["compressed_attention_mb"] * 2**20 == scores + 3 * 2 * 16 * 1 * 4
    assert m["projection_overhead_mb"] * 2**20 == p.projection_matrix.nbytes + p.mean.nbytes
    assert act.memory_estimate(1024)["attention_reduction"] < m["attention_reduction"]
    with pytest.raises(NotImplementedError):
        act.generate("test", use_compression=True)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_archive_preserves_dense_and_factorized_parameters_and_buffers(tmp_path, dtype):
    torch = pytest.importorskip("torch")
    def make():
        layer = torch.nn.Linear(16, 32, dtype=getattr(torch, dtype))
        layer.register_buffer("step", torch.tensor(18))
        layer.register_buffer("temporary", torch.tensor(2), persistent=False)
        layer.register_parameter("tiny_weight", torch.nn.Parameter(torch.ones(2, 2)))
        return layer

    source = make()
    with torch.no_grad():
        source.weight.copy_(torch.arange(32).reshape(-1, 1) * torch.ones(1, 16))
    compressor = EigenCompressor.from_model(source)
    weights = compressor.compress_model(source)
    assert weights["weight"]["compressed"]
    assert not weights["tiny_weight"]["compressed"]
    assert set(weights) == {"weight", "tiny_weight", "bias", "step"}
    path = tmp_path / "model.eigen"
    compressor.save(weights, path)
    with np.load(path, allow_pickle=False) as archive:
        payload = sum(archive[key].nbytes for key in archive.files if key != "metadata")
    loaded = EigenLLM.load(path)
    stats = loaded.memory_usage()
    assert stats["compressed_mb"] * 2**20 == payload
    assert stats["original_mb"] * 2**20 == sum(p.nbytes for p in source.state_dict().values())
    assert stats["projector_bytes"] > 0
    target = make()
    target.step.zero_()
    loaded.restore_into(target)
    for key, value in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[key], value, atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError, match="different tensors"):
        loaded.restore_into(torch.nn.Linear(16, 32))


def test_calibration_handles_causal_outputs_masks_and_training_mode():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))

        def forward(self, input_ids, attention_mask, output_hidden_states):
            assert not self.training and output_hidden_states
            return SimpleNamespace(hidden_states=(input_ids.float().unsqueeze(-1),))

    def tokenize(t, **kwargs):
        return {"input_ids": torch.tensor([[int(t), 150]]), "attention_mask": torch.tensor([[1, 0]])}
    model = Model()
    result = ActivationCompressor.from_model(model, tokenize, ["1", "3", "5"])
    assert model.training
    np.testing.assert_allclose(result.projector.mean, [3.])
    with pytest.raises(ValueError, match="target_variance"):
        ActivationCompressor.from_model(model, tokenize, ["1", "2"], target_variance=0)


def test_variance_screen_honors_threshold():
    torch = pytest.importorskip("torch")
    layer = torch.nn.Linear(3, 6)
    with torch.no_grad():
        base = torch.diag(torch.tensor([5., 1., 1.]))
        layer.weight.copy_(torch.cat([base, -base]))
    assert verify_compression_safe(layer, .9)["safe_to_compress"]
    assert not verify_compression_safe(layer, .999)["safe_to_compress"]


def test_legacy_weights_require_explicit_trust(tmp_path):
    path = tmp_path / "old.eigen"
    cfg = SpectrumConfig.from_embeddings(np.arange(4).reshape(4, 1))
    path.write_bytes(pickle.dumps(dict(config=vars(cfg), projectors={}, weights={})))
    with pytest.raises(ValueError, match="trusted_legacy"):
        EigenLLM.load(path)
    assert EigenLLM.load(path, trusted_legacy=True).compressor.effective_rank == 1
