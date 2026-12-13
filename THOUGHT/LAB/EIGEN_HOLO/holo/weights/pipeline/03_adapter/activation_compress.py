#!/usr/bin/env python3
"""Profile token-level activations with Eigen Buddy's spectral projector."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import torch

_LAB = str(Path(__file__).resolve().parents[5])
sys.path.insert(0, _LAB)
try:
    from EIGEN_HOLO.eigen_buddy._lib.alignment.eigen_compress import EigenProjector, SpectrumConfig
finally:
    sys.path.remove(_LAB)


@dataclass
class ActivationSpectrum:
    """Spectrum analysis for model activations"""
    layer_name: str
    hidden_dim: int
    effective_rank: float
    k_95_variance: int  # k for 95% variance
    k_99_variance: int  # k for 99% variance
    compression_ratio_95: float
    compression_ratio_99: float
    top_eigenvalues: List[float]  # Top 20
    cumulative_variance: List[float]  # First 50
    selected_k: int = 0


@dataclass
class ModelActivationProfile:
    """Full activation profile for a model"""
    model_name: str
    hidden_dim: int
    num_layers: int
    samples_analyzed: int
    layers: List[ActivationSpectrum]
    mean_df: float
    median_df: float
    recommended_k: int  # Median selected width
    total_compression: float
    target_variance: float = 0.95


class ActivationCollector:
    """Collect activations from model forward passes"""

    def __init__(self, model, layers_to_collect: List[str] = None):
        self.model = model
        self.activations = {}
        self.hooks = []

        # Default: collect from all transformer layers
        if layers_to_collect is None:
            layers_to_collect = self._find_hidden_layers()

        self._register_hooks(layers_to_collect)

    def _find_hidden_layers(self) -> List[str]:
        """Find hidden state layers in the model"""
        layers = []
        for name, module in self.model.named_modules():
            # Common patterns for hidden state outputs
            if any(pattern in name for pattern in ['mlp', 'fc', 'dense', 'attention.output']):
                if hasattr(module, 'weight'):
                    layers.append(name)
        return layers[:10]  # Limit to first 10 for speed

    def _register_hooks(self, layer_names: List[str]):
        """Register forward hooks to collect activations"""
        for name, module in self.model.named_modules():
            if name in layer_names:
                hook = module.register_forward_hook(
                    lambda m, inp, out, n=name: self._save_activation(n, out)
                )
                self.hooks.append(hook)

    def _save_activation(self, name: str, output):
        """Save activation tensor"""
        if isinstance(output, tuple):
            output = output[0]
        if isinstance(output, torch.Tensor):
            # Store as numpy, flattened across batch and sequence
            act = output.detach().float().cpu().numpy()
            if act.ndim == 3:  # (batch, seq, hidden)
                act = act.reshape(-1, act.shape[-1])
            if name not in self.activations:
                self.activations[name] = []
            self.activations[name].append(act)

    def clear(self):
        """Clear collected activations"""
        self.activations = {}

    def remove_hooks(self):
        """Remove all hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def get_stacked(self) -> Dict[str, np.ndarray]:
        """Get stacked activations per layer"""
        return {
            name: np.vstack(acts)
            for name, acts in self.activations.items()
            if acts
        }


class ActivationCompressor:
    """Fit each captured layer at its own width for a shared variance target."""

    def __init__(self, target_variance: float = 0.95):
        if not 0 < target_variance <= 1:
            raise ValueError("Variance target must be in (0, 1]")
        self.target_variance = target_variance
        self.projectors = {}
        self.k_per_layer = {}

    @property
    def projections(self):
        return {name: p.projection_matrix.T for name, p in self.projectors.items()}

    @property
    def means(self):
        return {name: p.mean for name, p in self.projectors.items()}

    def _report(self, config, width, name):
        k95 = config.width_for_variance(.95)
        k99 = config.width_for_variance(.99)
        return ActivationSpectrum(
            layer_name=name, hidden_dim=width, effective_rank=config.effective_rank,
            k_95_variance=k95, k_99_variance=k99, compression_ratio_95=width / k95,
            compression_ratio_99=width / k99, top_eigenvalues=config.eigenvalues[:20].tolist(),
            cumulative_variance=config.cumulative_variance[:50].tolist(),
            selected_k=config.width_for_variance(self.target_variance))

    def analyze_spectrum(self, activations: np.ndarray, name: str) -> ActivationSpectrum:
        return self._report(SpectrumConfig.from_embeddings(activations), activations.shape[1], name)

    def fit(self, activations: Dict[str, np.ndarray]) -> ModelActivationProfile:
        if not activations:
            raise ValueError("No activations captured. Check the model's layer names.")
        layers, projectors, widths = [], {}, {}
        original = projected = 0
        for name, acts in activations.items():
            cfg = SpectrumConfig.from_embeddings(acts)
            n, width = acts.shape
            layers.append(self._report(cfg, width, name))
            k = layers[-1].selected_k
            cfg.geometric_dimension = widths[name] = k
            cfg.compression_ratio = width / k
            projectors[name] = EigenProjector(cfg).fit(acts)
            original += n * width
            projected += n * k
        self.projectors, self.k_per_layer = projectors, widths
        ranks = [layer.effective_rank for layer in layers]
        return ModelActivationProfile(
            model_name="unknown", hidden_dim=layers[0].hidden_dim, num_layers=len(layers),
            samples_analyzed=len(next(iter(activations.values()))), layers=layers,
            mean_df=float(np.mean(ranks)), median_df=float(np.median(ranks)),
            recommended_k=int(np.median(list(widths.values()))),
            total_compression=original / projected, target_variance=self.target_variance)

    def compress(self, activation, layer_name):
        projector = self.projectors.get(layer_name)
        return projector.project(activation) if projector else activation

    def decompress(self, compressed, layer_name):
        projector = self.projectors.get(layer_name)
        return projector.reconstruct(compressed) if projector else compressed


def collect_activations(model, tokenizer, texts: List[str]) -> Dict[str, np.ndarray]:
    """Restore training state and detach hooks even after a failed calibration."""
    collector = ActivationCollector(model)
    training = model.training
    try:
        model.eval()
        device = next(model.parameters()).device
        with torch.no_grad():
            for text in texts:
                inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
                model(**{key: val.to(device) for key, val in inputs.items()})
        return collector.get_stacked()
    finally:
        collector.remove_hooks()
        model.train(training)


def generate_sample_texts() -> List[str]:
    """Generate diverse sample texts for activation collection"""
    return [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning models process information through layers of computation.",
        "In quantum mechanics, particles can exist in superposition states.",
        "The economic implications of artificial intelligence are profound.",
        "Poetry speaks to the soul in ways that prose cannot achieve.",
        "Mathematical proofs require rigorous logical reasoning.",
        "Climate change affects ecosystems around the world.",
        "The history of computing spans decades of innovation.",
        "Philosophy asks fundamental questions about existence and knowledge.",
        "Music theory explains the structure of harmonic progressions.",
        "Neural networks learn representations from data patterns.",
        "The universe contains billions of galaxies, each with billions of stars.",
        "Programming languages provide abstractions for computation.",
        "Art movements reflect the cultural values of their time.",
        "Scientific experiments test hypotheses through controlled observation.",
    ]


def benchmark_memory(profile):
    """Compare FP32 feature arrays. MLP outputs cannot measure KV-cache storage."""
    print("Activation widths at the requested variance target")
    for layer in profile.layers:
        print(f"{layer.layer_name}  input {layer.hidden_dim}  selected {layer.selected_k}  "
              f"95% {layer.k_95_variance}  99% {layer.k_99_variance}")
    print(f"Projected feature ratio at {profile.target_variance:.1%} variance "
          f"{profile.total_compression:.2f}x, excluding bases")


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt2", help="Local directory or Hugging Face ID")
    parser.add_argument("--variance", type=float, default=0.95)
    parser.add_argument("--benchmark", action="store_true", help="Compare activation widths")
    parser.add_argument("--output", type=Path, help="Write a new JSON profile")
    args = parser.parse_args()
    compressor = ActivationCompressor(args.variance)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    profile = compressor.fit(collect_activations(model, tokenizer, generate_sample_texts()))
    profile.model_name = args.model
    print(f"{profile.model_name}  {profile.num_layers} layers  mean rank {profile.mean_df:.2f}")
    print(f"Median selected width {profile.recommended_k} at {profile.target_variance:.1%}")
    if args.benchmark:
        benchmark_memory(profile)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(asdict(profile), stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
