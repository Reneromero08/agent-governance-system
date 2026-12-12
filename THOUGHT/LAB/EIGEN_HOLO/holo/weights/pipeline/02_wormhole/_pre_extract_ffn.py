"""Reconstruct shared DeepSeek FFN projections from one expert shard at a time."""
import argparse
from importlib import import_module
from pathlib import Path
import sys

_lab = str(Path(__file__).resolve().parents[5])
sys.path.insert(0, _lab)
try:
    _weights = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._deepseek_weights")
finally:
    sys.path.remove(_lab)


def __getattr__(name):
    if name == "OUT":
        return _weights.model_dir() / "ds_shared_ffn.holo"
    return _weights.legacy_setting(name)


def extract_ffn(model_dir, output, *, layers=None):
    root, output = Path(model_dir), Path(output)
    _weights.check_outputs(output)
    shards = root / "experts_shards"
    manifest = shards / "manifest.holo"
    if layers is None:
        layers = _weights.load(manifest)["num_layers"] if manifest.is_file() else 43
    if layers < 1:
        raise ValueError("Expected at least one layer")
    svh = _weights.load_shared_svh(root, "cpu")
    ffn = {}
    for layer in range(layers):
        shard = _weights.load(shards / f"experts_layer_{layer:02d}.holo")
        for name in ("w1", "w2", "w3"):
            key = f"layers.{layer}.ffn.shared_experts.{name}.weight"
            default = f"layers.ffn.shared_experts.{name}.weight"
            ref = shard.get("_svh_ref", {}).get(key + ".U", default).replace(".weight.weight", ".weight")
            left = shard[key + ".U"].float() * shard.get(key + ".scale", 1.0)
            ffn[key] = (left @ svh[ref]).half()
        del shard
    _weights.save_new(ffn, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Store containing experts_shards (THOUGHT_MODELS_DIR)")
    parser.add_argument("--layers", type=int, help="Layer count (defaults to manifest, otherwise 43)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = _weights.model_dir(args.model_dir)
    extract_ffn(root, args.output or root / "ds_shared_ffn.holo", layers=args.layers)


if __name__ == "__main__":
    main()
