"""Spectral projections shared by Eigen Buddy and HOLO.

The participation ratio describes the sample. Only a reconstruction test can
measure the effect on a particular task. The .eigen archive stores NumPy arrays
and JSON metadata. It does not contain a model architecture or tokenizer.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .handshake import compute_cumulative_variance, compute_effective_rank


def _matrix(values):
    x = np.asarray(values)
    if x.ndim != 2 or not all(x.shape) or x.dtype.kind not in "fiu":
        raise ValueError("Expected a nonempty real matrix of shape (samples, features)")
    if not np.isfinite(x).all():
        raise ValueError("Expected finite samples")
    return x.astype(np.result_type(x.dtype, np.float32), copy=False)


@dataclass
class SpectrumConfig:
    """Sample variance and the chosen projection width."""

    effective_rank: float
    geometric_dimension: int
    cumulative_variance: np.ndarray
    eigenvalues: np.ndarray
    compression_ratio: float

    @classmethod
    def from_embeddings(cls, embeddings: np.ndarray) -> "SpectrumConfig":
        x = _matrix(embeddings).astype(np.float64, copy=False)
        if len(x) < 2:
            raise ValueError("Need at least two samples to measure variance")
        # Singular values avoid building a feature-by-feature covariance
        # matrix for short, wide activation samples. This also handles width 1.
        s = np.linalg.svd(x - x.mean(axis=0), compute_uv=False)
        keep = s > s[0] * max(x.shape) * np.finfo(s.dtype).eps
        if not keep.any() or not np.any(x != x[0]):
            raise ValueError("Cannot fit a projection to zero-variance samples")
        eigenvalues = s[keep] ** 2 / (len(x) - 1)
        normalized = eigenvalues / eigenvalues[0]
        df = compute_effective_rank(normalized)
        k = min(len(eigenvalues), max(1, int(np.ceil(df))))
        return cls(df, k, compute_cumulative_variance(normalized), eigenvalues, x.shape[1] / k)

    def to_qgt_config(self) -> dict:
        """Build qgt_lib configuration fields from the selected width."""
        return {
            "geometric_dimension": self.geometric_dimension,
            "compression_ratio": self.compression_ratio,
            "target_compression_ratio": self.compression_ratio,
            "use_topological_protection": True,
            "use_holographic_encoding": True,
            "holographic_dimension": max(8, self.geometric_dimension // 2),
            "use_compression": True,
        }

    def width_for_variance(self, target):
        """Smallest retained width meeting target, bounded by numerical rank."""
        if not 0 < target <= 1:
            raise ValueError("Variance target must be in (0, 1]")
        cv = self.cumulative_variance
        return min(len(cv), int(np.searchsorted(cv, target)) + 1)


class EigenProjector:
    """Project the final dimension onto a fitted orthonormal basis."""

    def __init__(self, config: SpectrumConfig):
        self.config = config
        self.projection_matrix = self.mean = self.singular_values = None

    def fit(self, weights: np.ndarray) -> "EigenProjector":
        x = _matrix(weights)
        mean = x.mean(axis=0)
        _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
        k = self.config.geometric_dimension
        if k < 1:
            raise ValueError("Projection width must be positive")
        self.mean = mean
        # A slice alone would keep the full SVD allocation alive.
        self.projection_matrix = vt[:k].T.copy()
        self.singular_values = s[:k].copy()
        return self

    def project(self, weights):
        if self.projection_matrix is None:
            raise ValueError("Must call fit() first")
        if weights.shape[-1] != self.mean.size:
            raise ValueError("Input width differs from fitted projector")
        return (weights - self.mean) @ self.projection_matrix

    def reconstruct(self, compressed):
        if self.projection_matrix is None:
            raise ValueError("Must call fit() first")
        return compressed @ self.projection_matrix.T + self.mean

    def reconstruction_error(self, weights):
        restored = self.reconstruct(self.project(weights))
        norm = np.linalg.norm(weights)
        return float(np.linalg.norm(weights - restored) / norm) if norm else 0.0

    @property
    def nbytes(self):
        return self.projection_matrix.nbytes + self.mean.nbytes + self.singular_values.nbytes


def _numpy(tensor):
    x = tensor.detach().cpu()
    # NumPy has no native bfloat16 type.
    return x.float().numpy() if str(x.dtype) == "torch.bfloat16" else x.numpy()


def _state(model):
    """Capture tied parameters once and include persistent model buffers."""
    yield from model.named_parameters()
    if hasattr(model, "named_buffers"):
        keys = model.state_dict().keys()
        for name, tensor in model.named_buffers():
            if name in keys:
                yield name, tensor


class EigenCompressor:
    """Fit a width on sampled rows, then fit each layer's own basis."""

    def __init__(self, config: SpectrumConfig):
        self.config = config
        self.projectors = {}

    @classmethod
    def from_embeddings(cls, embeddings):
        return cls(SpectrumConfig.from_embeddings(embeddings))

    @classmethod
    def from_model(cls, model, seed: int = 0):
        groups = {}
        for name, param in model.named_parameters():
            if "weight" in name and param.dim() >= 2 and param.numel():
                groups.setdefault(param.shape[-1], []).append(param)
        if not groups:
            raise ValueError("No weight matrices found in model")

        def rows(width):
            return sum(p.numel() // width for p in groups[width])

        width = max(groups, key=rows)
        total = rows(width)
        # Sample before transferring to NumPy. Never stack all model weights.
        ids = np.random.default_rng(seed).choice(total, min(total, 10000), replace=False)
        ids.sort()
        sample = []
        start = 0
        for param in groups[width]:
            end = start + param.numel() // width
            local = ids[(ids >= start) & (ids < end)] - start
            if local.size:
                sample.append(_numpy(param.detach().reshape(-1, width)[local.tolist()]))
            start = end
        return cls.from_embeddings(np.concatenate(sample))

    @property
    def effective_rank(self):
        return self.config.effective_rank

    @property
    def compression_ratio(self):
        """Sample width divided by projection width, before basis overhead."""
        return self.config.compression_ratio

    def compress_layer(self, name, weights, fit=True):
        if fit or name not in self.projectors:
            self.projectors[name] = EigenProjector(self.config).fit(weights)
        return self.projectors[name].project(weights)

    def compress_model(self, model):
        """Keep a layer dense when storing its basis would increase payload size."""
        compressed = {}
        self.projectors.clear()
        for name, param in _state(model):
            x = _numpy(param)
            data = x
            size = param.numel() * param.element_size()
            if "weight" in name and x.ndim >= 2 and x.size and x.dtype.kind == "f":
                matrix = x.reshape(-1, x.shape[-1])
                rows, cols = matrix.shape
                k = min(rows, cols, self.config.geometric_dimension)
                # Projected rows, basis, mean and singular values use the SVD dtype.
                cost = (rows*k + cols*k + cols + k) * np.result_type(x, np.float32).itemsize
                if cost < size:
                    data = self.compress_layer(name, matrix)
            compressed[name] = dict(data=data if data is not x else x.copy(),
                                    original_shape=x.shape, original_bytes=size,
                                    compressed=name in self.projectors, dtype=x.dtype.str)
        return compressed

    def save(self, compressed, path):
        """Write a data-only .eigen archive, retaining the full spectrum."""
        arrays = {"eigenvalues": self.config.eigenvalues,
                  "cumulative_variance": self.config.cumulative_variance}
        layers = {}
        for i, (name, record) in enumerate(compressed.items()):
            layers[name] = {k: v for k, v in record.items() if k != "data"}
            arrays[f"w{i}"] = record["data"]
            if record["compressed"]:
                proj = self.projectors[name]
                arrays[f"basis{i}"] = proj.projection_matrix
                arrays[f"mean{i}"] = proj.mean
                arrays[f"sv{i}"] = proj.singular_values
        meta = dict(version=1, layers=layers, effective_rank=self.effective_rank,
                    geometric_dimension=self.config.geometric_dimension,
                    compression_ratio=self.compression_ratio)
        with Path(path).open("wb") as stream:
            np.savez(stream, metadata=json.dumps(meta), **arrays)

    @classmethod
    def load(cls, path, *, trusted_legacy=False):
        """Legacy pickle can execute code. Opt in only for trusted local archives."""
        import zipfile

        if not zipfile.is_zipfile(path):
            if not trusted_legacy:
                raise ValueError("Expected a .eigen archive. Legacy pickle requires trusted_legacy=True")
            import pickle
            with Path(path).open("rb") as stream:
                old = pickle.load(stream)
            cfg = old["config"]
            cfg["eigenvalues"] = np.asarray(cfg["eigenvalues"])
            cfg["cumulative_variance"] = np.asarray(cfg["cumulative_variance"])
            compressor = cls(SpectrumConfig(**cfg))
            for name, state in old["projectors"].items():
                proj = EigenProjector(compressor.config)
                proj.projection_matrix = state["projection_matrix"]
                proj.mean = state["mean"]
                proj.singular_values = state["singular_values"]
                compressor.projectors[name] = proj
            return compressor, old["weights"]

        with np.load(path, allow_pickle=False) as arrays:
            meta = json.loads(arrays["metadata"].item())
            if meta.pop("version") != 1:
                raise ValueError("Unknown .eigen archive version")
            layers = meta.pop("layers")
            cfg = SpectrumConfig(**meta, eigenvalues=arrays["eigenvalues"],
                                 cumulative_variance=arrays["cumulative_variance"])
            compressor = cls(cfg)
            for i, (name, layer) in enumerate(layers.items()):
                layer["original_shape"] = tuple(layer["original_shape"])
                layer["data"] = arrays[f"w{i}"]
                if layer["compressed"]:
                    proj = EigenProjector(cfg)
                    proj.projection_matrix = arrays[f"basis{i}"]
                    proj.mean = arrays[f"mean{i}"]
                    proj.singular_values = arrays[f"sv{i}"]
                    compressor.projectors[name] = proj
            return compressor, layers


def _attention(query, key, value, projector=None):
    """Unmasked scaled dot product over the last two axes, including batches."""
    if projector is not None:
        query, key, value = (projector.project(x) for x in (query, key, value))
    scores = query @ key.swapaxes(-1, -2)
    scores = scores / float(np.sqrt(query.shape[-1]))
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    out = weights @ value
    return projector.reconstruct(out) if projector is not None else out


class EigenLLM:
    """Inspect compressed layers or reconstruct into a matching dense model."""

    def __init__(self, compressor, compressed_weights, tokenizer=None):
        self.compressor = compressor
        self.compressed_weights = compressed_weights
        self.tokenizer = tokenizer

    @classmethod
    def load(cls, path, tokenizer=None, *, trusted_legacy=False):
        compressor, weights = EigenCompressor.load(path, trusted_legacy=trusted_legacy)
        return cls(compressor, weights, tokenizer)

    def get_weight(self, name):
        layer = self.compressed_weights[name]
        data = layer["data"]
        if layer["compressed"]:
            data = self.compressor.projectors[name].reconstruct(data)
            data = data.reshape(layer["original_shape"]).astype(layer.get("dtype", data.dtype), copy=False)
        return data

    def restore_into(self, model):
        """Rebuild a dense PyTorch model one tensor at a time, preserving ties."""
        import torch

        target = dict(_state(model))
        diff = target.keys() ^ self.compressed_weights.keys()
        if diff:
            raise ValueError(f"Model and archive have different tensors: {sorted(diff)[:5]}")
        for name, param in target.items():
            if tuple(param.shape) != tuple(self.compressed_weights[name]["original_shape"]):
                raise ValueError(f"Model shape mismatch for {name}")
        with torch.no_grad():
            for name, param in target.items():
                param.copy_(torch.from_numpy(self.get_weight(name)))
        return model

    def memory_usage(self):
        """Array payload including all fitted projectors and spectrum arrays."""
        layers = self.compressed_weights
        original = sum(w.get("original_bytes", int(np.prod(w["original_shape"])) * w["data"].itemsize)
                       for w in layers.values())
        projectors = sum(self.compressor.projectors[name].nbytes
                         for name, w in layers.items() if w["compressed"])
        cfg = self.compressor.config
        size = (sum(w["data"].nbytes for w in layers.values()) + projectors
                + cfg.eigenvalues.nbytes + cfg.cumulative_variance.nbytes)
        return dict(compressed_mb=size / 2**20, original_mb=original / 2**20,
                    compression_ratio=original / size if size else 0.0,
                    projector_bytes=projectors, effective_rank=cfg.effective_rank)

    def forward_attention(self, query, key, value, layer_name):
        projectors = self.compressor.projectors
        projector = projectors.get(f"{layer_name}.q_proj.weight") or projectors.get(f"{layer_name}.q_proj")
        return _attention(query, key, value, projector)

    def _full_attention(self, q, k, v):
        return _attention(q, k, v)


class ActivationCompressor:
    """Calibrate a projection on mean-pooled model activations."""

    def __init__(self, model, tokenizer, projector, config):
        self.model = model
        self.tokenizer = tokenizer
        self.projector = projector
        self.config = config

    @classmethod
    def from_model(cls, model, tokenizer, calibration_texts=None, n_samples=500,
                   target_variance=0.95, seed=0):
        """Fit a repeatable projection using either a base model or causal LM."""
        import torch

        if not 0 < target_variance <= 1 or n_samples < 2:
            raise ValueError("Need at least two samples and target_variance in (0, 1]")
        if calibration_texts is None:
            import random
            rng = random.Random(seed)
            words = ("the a is are was were be been have has do does will would could "
                     "should may might must shall can computer science data learning model "
                     "system process function method class quantum physics math logic reason "
                     "think know believe understand learn good bad fast slow big small "
                     "happy sad love hate fear hope").split()
            calibration_texts = [" ".join(rng.choices(words, k=rng.randint(4, 12)))
                                 for _ in range(n_samples)]
        texts = calibration_texts[:n_samples]
        if len(texts) < 2:
            raise ValueError("Need at least two calibration texts")

        device = next(model.parameters()).device
        training = model.training
        hidden = []
        try:
            model.eval()
            with torch.no_grad():
                for text in texts:
                    batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
                    inputs = {k: v.to(device) for k, v in batch.items()}
                    outputs = model(**inputs, output_hidden_states=True)
                    state = getattr(outputs, "last_hidden_state", None)
                    if state is None:
                        state = outputs.hidden_states[-1]
                    mask = inputs.get("attention_mask")
                    if mask is None:
                        pooled = state.mean(dim=1)
                    else:
                        valid = mask.unsqueeze(-1)
                        pooled = (state * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
                    hidden.append(_numpy(pooled[0]))
        finally:
            model.train(training)

        activations = np.stack(hidden)
        config = SpectrumConfig.from_embeddings(activations)
        k = config.width_for_variance(target_variance)
        config.geometric_dimension = k
        config.compression_ratio = activations.shape[1] / k
        return cls(model, tokenizer, EigenProjector(config).fit(activations), config)

    @property
    def effective_rank(self):
        return self.config.effective_rank

    @property
    def compression_ratio(self):
        return self.config.compression_ratio

    def compress_hidden(self, hidden_states):
        return self.projector.project(hidden_states)

    def decompress_hidden(self, compressed):
        return self.projector.reconstruct(compressed)

    def compressed_attention(self, query, key, value):
        return _attention(query, key, value, self.projector)

    def memory_estimate(self, seq_length, batch_size=1):
        """Single-head Q, K, V and one dense score array, in MiB.

        Assumes FP32 activations. This is an analytical comparison, excluding
        outputs, softmax temporaries and allocator overhead, not a peak measure.
        """
        if seq_length <= 0 or batch_size <= 0:
            raise ValueError("Sequence length and batch size must be positive")
        width, k = self.projector.projection_matrix.shape
        scores = batch_size * seq_length**2 * 4
        per_feature = 3 * batch_size * seq_length * 4
        standard = scores + per_feature * width
        compressed = scores + per_feature * k
        overhead = self.projector.projection_matrix.nbytes + self.projector.mean.nbytes
        return dict(standard_attention_mb=standard / 2**20, compressed_attention_mb=compressed / 2**20,
                    projection_overhead_mb=overhead / 2**20, score_mb=scores / 2**20,
                    attention_reduction=standard / compressed, k=k, hidden_dim=width,
                    seq_length=seq_length)

    def generate(self, prompt, max_new_tokens=50, use_compression=False):
        """Use the attached dense generator only. Projection is a separate test."""
        import torch

        if use_compression:
            raise NotImplementedError("Activation projection is not integrated into model.generate")
        device = next(self.model.parameters()).device
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model.generate(
                **{k: v.to(device) for k, v in inputs.items()},
                max_new_tokens=max_new_tokens, do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def benchmark(self, seq_lengths=None):
        lengths = [64, 128, 256, 512, 1024, 2048] if seq_lengths is None else seq_lengths
        results = []
        for length in lengths:
            mem = self.memory_estimate(length)
            results.append(dict(seq_length=length, standard_mb=mem["standard_attention_mb"],
                                compressed_mb=mem["compressed_attention_mb"],
                                reduction=mem["attention_reduction"]))
        return dict(k=self.config.geometric_dimension, effective_rank=self.effective_rank,
                    benchmarks=results)


def verify_compression_safe(model, threshold=0.9):
    """Screen for retained sample variance. Semantic quality requires evaluation."""
    if not 0 < threshold <= 1:
        raise ValueError("Variance threshold must be in (0, 1]")
    compressor = EigenCompressor.from_model(model)
    cfg = compressor.config
    retained = float(cfg.cumulative_variance[cfg.geometric_dimension - 1])
    passed = retained >= threshold
    return dict(safe_to_compress=passed, effective_rank=cfg.effective_rank,
                is_trained_like=15 < cfg.effective_rank < 35,
                variance_captured_at_df=retained, compression_ratio=cfg.compression_ratio,
                expected_size_mb=None,
                recommendation=("Variance target met. Check held-out outputs before use."
                                if passed else "Variance below target. Increase the projection width."))
