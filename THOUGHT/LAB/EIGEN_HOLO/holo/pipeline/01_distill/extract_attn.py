"""Export original attention tensors as FP32 for inspection, without factoring."""
import argparse
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, _lab)
try:
    _weights = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._deepseek_weights")
finally:
    sys.path.remove(_lab)


def extract_attn(source_dir, output):
    source, output = Path(source_dir), Path(output)
    _weights.check_outputs(output)
    mapping = _weights.index(source)["weight_map"]
    tensors = {
        key: _weights.read_tensor(source, mapping[key], key).float()
        for key in sorted(mapping)
        if "attn." in key and key.endswith(".weight")
    }
    if not tensors:
        raise ValueError(f"No attention weights found in {source}")
    _weights.save_new(tensors, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Local model store (THOUGHT_MODELS_DIR)")
    parser.add_argument("--source-dir", type=Path, help="Directory containing model.safetensors.index.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = _weights.model_dir(args.model_dir)
    extract_attn(_weights.source_dir(args.source_dir, root), args.output or root / "ds_attn_original.pt")


if __name__ == "__main__":
    main()
