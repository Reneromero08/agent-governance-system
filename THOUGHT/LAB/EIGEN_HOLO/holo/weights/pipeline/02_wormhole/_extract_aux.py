"""Extract embeddings, output head and norms from a local DeepSeek checkpoint."""
import argparse
from importlib import import_module
from pathlib import Path
import re
import sys


_lab = str(Path(__file__).resolve().parents[5])
sys.path.insert(0, _lab)
try:
    _weights = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._deepseek_weights")
finally:
    sys.path.remove(_lab)


_NORM = re.compile(r"layers\.\d+\.(?:attn_norm|ffn_norm|attn\.q_norm|attn\.kv_norm)\.weight")


def __getattr__(name):
    if name == "MODEL_DIR":
        return str(_weights.source_dir())
    if name == "OUT":
        return str(_weights.model_dir() / "ds_aux_weights.holo")
    if name == "idx":
        return _weights.index(_weights.source_dir())
    raise AttributeError(name)


def load(key, *, source_dir=None, index=None):
    source = _weights.source_dir(source_dir)
    if index is None:
        index = _weights.index(source)
    return _weights.read_tensor(source, index["weight_map"][key], key).float()


def extract_aux(source_dir, output):
    source, output = Path(source_dir), Path(output)
    _weights.check_outputs(output)
    index = _weights.index(source)
    keys = ["embed.weight", "head.weight"]
    keys.extend(k for k in index["weight_map"] if k == "norm.weight" or _NORM.fullmatch(k))
    tensors = {k: load(k, source_dir=source, index=index) for k in keys}
    _weights.save_new(tensors, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Local model store (THOUGHT_MODELS_DIR)")
    parser.add_argument("--source-dir", type=Path, help="Directory containing model.safetensors.index.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = _weights.model_dir(args.model_dir)
    extract_aux(_weights.source_dir(args.source_dir, root), args.output or root / "ds_aux_weights.holo")


if __name__ == "__main__":
    main()
