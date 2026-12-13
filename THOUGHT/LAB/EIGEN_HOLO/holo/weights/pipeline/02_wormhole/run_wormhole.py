"""Pack flat v1 Qwen factors or decode a packed wormhole_v1 cassette.

For every repeated decoder weight type, the first U factor is retained as an
anchor.  Later U factors are represented by a k_eff x k_eff transport matrix
and a genuinely packed 2-bit residual.  The first layer's SVh is retained once
as the shared right factor for that type.

The fidelity report reconstructs weights against the original safetensors
checkpoint, not merely against the source .holo factors.  Full-row fidelity is
the default; --fidelity-rows provides a deterministic sampled-row mode for
quick smoke tests.

Use --decode --input PACKED --output NEW_FLAT to reconstruct on CPU without
the checkpoint. MERA .L<number> records use a separate codec.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_LAB_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(_LAB_ROOT))
try:
    from _lib import env_paths
    from EIGEN_HOLO.holo.weights.lib import distillation
finally:
    sys.path.remove(str(_LAB_ROOT))

HOLO_ROOT = env_paths.lab_root() / "EIGEN_HOLO" / "holo" / "weights"
LAB_ROOT = env_paths.lab_root()
DEFAULT_INPUT = distillation.flat_qwen_input()
DEFAULT_OUTPUT = distillation.output_dir("run_wormhole") / "qwen_27b_wormhole.holo"
DEFAULT_MODEL = env_paths.qwen_27b_dir()

LAYER_FACTOR_RE = re.compile(
    r"^(?P<prefix>.+\.layers\.)(?P<layer>\d+)\."
    r"(?P<weight_type>.+)\.weight\.(?P<factor>U|SVh)$"
)
ANY_LAYER_RE = re.compile(r"(?:^|\.)layers\.(?P<layer>\d+)(?:\.|$)")
QUANT_LEVELS = (-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0)
PACKING = "four_2bit_codes_per_uint8_lsb_first"
QUANTIZATION = {
    "bits": 2,
    "levels": list(QUANT_LEVELS),
    "scale": "per_tensor_absmax",
    "packed": True,
}


def tensor_nbytes(value: Any) -> int:
    return value.numel() * value.element_size() if isinstance(value, torch.Tensor) else 0


def human_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    value = float(size)
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        value /= 1024.0
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
    raise AssertionError("unreachable")


def parse_factor_key(key: str) -> tuple[int, str, str] | None:
    match = LAYER_FACTOR_RE.match(key)
    if match is None:
        return None
    return (
        int(match.group("layer")),
        match.group("weight_type"),
        match.group("factor"),
    )


def pack_2bit(codes: torch.Tensor) -> torch.Tensor:
    """Pack four integer codes in [0, 3] into each uint8."""
    flat = codes.reshape(-1).to(device="cpu", dtype=torch.uint8).contiguous()
    pad = (-flat.numel()) % 4
    if pad:
        flat = F.pad(flat, (0, pad), value=0)
    grouped = flat.view(-1, 4)
    packed = (
        grouped[:, 0]
        | (grouped[:, 1] << 2)
        | (grouped[:, 2] << 4)
        | (grouped[:, 3] << 6)
    )
    return packed.contiguous()


def unpack_2bit(packed: torch.Tensor, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Unpack a packed residual index tensor for validation or decoding."""
    packed = packed.to(device=device, dtype=torch.uint8)
    codes = torch.stack(
        (
            packed & 0x03,
            (packed >> 2) & 0x03,
            (packed >> 4) & 0x03,
            (packed >> 6) & 0x03,
        ),
        dim=1,
    ).reshape(-1)
    return codes[: math.prod(shape)].reshape(shape)


def quantize_residual_2bit(
    residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return packed codes, scalar scale, and the dequantized residual."""
    scale = residual.abs().amax().float()
    scale_value = float(scale.item())
    if not math.isfinite(scale_value):
        raise ValueError("non-finite residual scale")

    if scale_value == 0.0:
        codes = torch.zeros_like(residual, dtype=torch.uint8)
        dequantized = torch.zeros_like(residual)
    else:
        normalized = (residual / scale).clamp_(-1.0, 1.0).contiguous()
        boundaries = torch.tensor((-2.0 / 3.0, 0.0, 2.0 / 3.0), device=residual.device)
        codes = torch.bucketize(normalized, boundaries).to(torch.uint8)
        levels = torch.tensor(QUANT_LEVELS, dtype=residual.dtype, device=residual.device)
        dequantized = levels[codes.long()] * scale.to(residual.dtype)

    packed = pack_2bit(codes)
    return packed, scale.cpu(), dequantized


def select_fidelity_layers(layers: list[int], count: int) -> set[int]:
    candidates = layers[1:]
    if count <= 0 or not candidates:
        return set()
    if count >= len(candidates):
        return set(candidates)
    positions = torch.linspace(0, len(candidates) - 1, steps=count).round().to(torch.int64)
    return {candidates[int(position)] for position in positions}


class OriginalWeights:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        index_path = model_dir / "model.safetensors.index.json"
        with index_path.open("r", encoding="utf-8") as handle:
            self.weight_map = json.load(handle)["weight_map"]

    def load(self, key: str) -> torch.Tensor:
        from safetensors import safe_open

        shard = self.weight_map.get(key)
        if shard is None:
            raise KeyError(f"original tensor is absent from index: {key}")
        with safe_open(self.model_dir / shard, framework="pt", device="cpu") as handle:
            return handle.get_tensor(key)


@torch.inference_mode()
def weight_cosine(
    original: torch.Tensor,
    u: torch.Tensor,
    svh: torch.Tensor,
    device: torch.device,
    row_chunk: int,
    fidelity_rows: int,
) -> float:
    """Cosine(original, U @ SVh) without materializing the full product."""
    if original.ndim != 2:
        raise ValueError(f"fidelity expects a matrix, got {tuple(original.shape)}")
    expected = (u.shape[0], svh.shape[1])
    if tuple(original.shape) != expected:
        raise ValueError(f"shape mismatch: original={tuple(original.shape)} reconstructed={expected}")

    if 0 < fidelity_rows < original.shape[0]:
        rows = torch.linspace(0, original.shape[0] - 1, fidelity_rows).round().long()
        rows = torch.unique(rows, sorted=True)
        original = original.index_select(0, rows)
        u = u.index_select(0, rows.to(u.device))

    svh_device = svh.to(device=device, dtype=torch.float32)
    dot = torch.zeros((), dtype=torch.float64, device=device)
    original_sq = torch.zeros((), dtype=torch.float64, device=device)
    reconstructed_sq = torch.zeros((), dtype=torch.float64, device=device)

    for start in range(0, original.shape[0], row_chunk):
        end = min(start + row_chunk, original.shape[0])
        target = original[start:end].to(device=device, dtype=torch.float32)
        reconstructed = u[start:end].to(device=device, dtype=torch.float32) @ svh_device
        dot += (target * reconstructed).sum(dtype=torch.float64)
        original_sq += target.square().sum(dtype=torch.float64)
        reconstructed_sq += reconstructed.square().sum(dtype=torch.float64)

    denominator = torch.sqrt(original_sq * reconstructed_sq).clamp_min_(1e-30)
    return float((dot / denominator).item())


def source_weight_key(input_u_key: str) -> str:
    if not input_u_key.endswith(".U"):
        raise ValueError(input_u_key)
    return input_u_key[:-2]


def _check_flat_factors(flat: dict[str, Any]) -> set[int]:
    """Reject mixed codecs and incomplete pairs before grouping or returning data."""
    layers = set()
    for key, value in flat.items():
        if not isinstance(key, str):
            raise ValueError("expected string tensor names")
        if key.endswith((".R", ".R_A", ".R_B", ".res_idx", ".res_max", ".res_q",
                         ".res_shape", ".res_scale", ".skip")) or re.search(r"\.L?\d+\.U$", key):
            raise ValueError(f"unexpected transport record in flat factors: {key}")
        if not key.endswith((".U", ".SVh")):
            continue
        base = key.rsplit(".", 1)[0]
        if key.endswith(".SVh"):
            if base + ".U" not in flat:
                raise ValueError(f"missing U for {key}")
            continue
        right = flat.get(base + ".SVh")
        if (not all(isinstance(t, torch.Tensor) and t.is_floating_point() and
                    t.layout == torch.strided and t.ndim == 2 and t.numel() > 0
                    for t in (value, right)) or value.shape[1] != right.shape[0]):
            raise ValueError(f"invalid U/SVh pair for {base}")
        if parsed := parse_factor_key(key):
            layers.add(parsed[0])
    return layers


def _layer_list(value: Any, name: str) -> list[int]:
    if (not isinstance(value, list) or any(type(i) is not int or i < 0 for i in value)
            or value != sorted(set(value))):
        raise ValueError(f"expected increasing nonnegative layer IDs in {name}")
    return value


def _read_packed(cassette: dict[str, Any], *, expand: bool) -> dict[str, Any]:
    """Consume precisely the declared records. Validation can skip expanding the chain."""
    if not isinstance(cassette, dict) or cassette.get("_format") != "wormhole_v1":
        raise ValueError("expected a packed wormhole_v1 cassette")
    config = cassette.get("_config")
    if (not isinstance(config, dict) or config.get("format") != "wormhole_v1"
            or config.get("quantization") != QUANTIZATION
            or type(cassette.get("_k")) is not int or cassette["_k"] < 0
            or cassette["_k"] != config.get("k")
            or not isinstance(config.get("wormhole_groups"), dict)):
        raise ValueError("invalid wormhole_v1 metadata or quantization")
    selected = set(_layer_list(config.get("selected_layers"), "selected_layers"))
    remaining = cassette.copy()
    for key in ("_format", "_k", "_config"):
        remaining.pop(key)
    flat = {}
    covered = set()

    def take(key, shape=None, dtype=None):
        value = remaining.pop(key, None)
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.layout != torch.strided or (shape is not None and value.shape != shape)
                or (dtype is not None and value.dtype != dtype)):
            raise ValueError(f"missing or invalid tensor {key}")
        if dtype is None and (value.ndim != 2 or not value.numel() or not value.is_floating_point()):
            raise ValueError(f"invalid factor {key}")
        if value.is_floating_point() and not torch.isfinite(value.float()).all():
            raise ValueError(f"non-finite tensor {key}")
        return value

    for wt, meta in config["wormhole_groups"].items():
        if not isinstance(wt, str) or not wt or not isinstance(meta, dict):
            raise ValueError("invalid wormhole group")
        layers = _layer_list(meta.get("layers"), wt)
        names = meta.get("source_u_keys")
        if (len(layers) < 2 or meta.get("first_layer") != layers[0]
                or not isinstance(names, dict) or names.keys() != set(map(str, layers))
                or meta.get("residual_packing") != PACKING):
            raise ValueError(f"inconsistent layer metadata for {wt}")
        covered.update(layers)
        anchor = take(f"{wt}.{layers[0]}.U")
        shared = take(f"{wt}.SVh")
        shape = tuple(anchor.shape)
        rank = shape[1]
        if (shared.shape[0] != rank or meta.get("k_eff") != rank
                or meta.get("u_shape") != list(shape) or meta.get("residual_shape") != list(shape)
                or meta.get("svh_shape") != list(shared.shape)):
            raise ValueError(f"inconsistent factor dimensions for {wt}")
        if expand:
            current, right = anchor.float(), shared.float()
        for layer in layers:
            source = names[str(layer)]
            if not isinstance(source, str) or parse_factor_key(source) != (layer, wt, "U"):
                raise ValueError(f"invalid source key for {wt} layer {layer}")
            svh = source_weight_key(source) + ".SVh"
            if source in cassette or svh in cassette:
                raise ValueError(f"duplicate stored and decoded factors for {source}")
            if layer != layers[0]:
                prefix = f"{wt}.{layer}"
                rotation = take(prefix + ".R", (rank, rank), torch.bfloat16)
                size = take(prefix + ".res_shape", (2,), torch.int32)
                packed = take(prefix + ".res_q", ((anchor.numel() + 3) // 4,), torch.uint8)
                scale = take(prefix + ".res_scale", (), torch.float32)
                if tuple(size.tolist()) != shape or scale.item() < 0:
                    raise ValueError(f"invalid residual shape or scale for {prefix}")
                tail = anchor.numel() % 4
                if tail and packed[-1].item() >> (2 * tail):
                    raise ValueError(f"nonzero padding in {prefix}.res_q")
                if expand:
                    codes = unpack_2bit(packed, shape, anchor.device)
                    # Follow the preceding decoded layer, including all earlier residuals.
                    current = current @ rotation.float() + current.new_tensor(QUANT_LEVELS)[codes.long()] * scale
                    if not torch.isfinite(current).all():
                        raise ValueError(f"non-finite reconstruction for {source}")
            if expand:
                flat[source], flat[svh] = current, right

    if covered | _check_flat_factors(remaining) != selected:
        raise ValueError("selected layer inventory differs from packed and passthrough records")
    flat.update(remaining)
    flat["_config"] = {key: value for key, value in config.items()
                       if key not in {"wormhole_groups", "quantization", "selected_layers",
                                      "source_holo", "source_model", "limit_layers"}}
    flat["_config"]["format"] = "holo_weights_v1"
    return flat


def decode_packed_wormhole(cassette: dict[str, Any]) -> dict[str, Any]:
    """Restore flat source names with FP32 decoded factors and untouched passthrough data."""
    return _read_packed(cassette, expand=True)


def load_packed_wormhole(path: str | Path) -> dict[str, Any]:
    """Read a local packed file on CPU. Source paths in metadata are never opened."""
    return decode_packed_wormhole(torch.load(path, map_location="cpu", weights_only=True, mmap=True))


def copy_passthrough_group(
    output: dict[str, Any],
    entries: dict[int, dict[str, tuple[str, torch.Tensor]]],
) -> None:
    for layer_entries in entries.values():
        for key, tensor in layer_entries.values():
            output[key] = tensor


def validate_group(
    entries: dict[int, dict[str, tuple[str, torch.Tensor]]],
    minimum_k: int,
) -> tuple[bool, str]:
    if len(entries) < 2:
        return False, "fewer than two layers"
    if any("U" not in factors or "SVh" not in factors for factors in entries.values()):
        return False, "missing U/SVh pair"

    u_shapes = {tuple(factors["U"][1].shape) for factors in entries.values()}
    svh_shapes = {tuple(factors["SVh"][1].shape) for factors in entries.values()}
    if len(u_shapes) != 1 or len(svh_shapes) != 1:
        return False, f"non-uniform factor shapes U={sorted(u_shapes)} SVh={sorted(svh_shapes)}"

    u_shape = next(iter(u_shapes))
    svh_shape = next(iter(svh_shapes))
    if len(u_shape) != 2 or len(svh_shape) != 2 or u_shape[1] != svh_shape[0]:
        return False, f"invalid factor shapes U={u_shape} SVh={svh_shape}"
    if u_shape[1] < minimum_k:
        return False, f"k_eff={u_shape[1]} below minimum {minimum_k}"
    return True, ""


def choose_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable")
        return torch.device("cuda")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def build_wormhole(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    input_path = Path(args.input)
    model_dir = Path(args.model_dir)
    device = choose_device(args.device)

    print(f"Input:       {input_path} ({human_bytes(input_path.stat().st_size)})")
    print(f"Model:       {model_dir}")
    print(f"Device:      {device}")
    print("Loading flat v1 .holo ...", flush=True)
    holo = torch.load(input_path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(holo, dict):
        raise TypeError("input .holo must contain a dictionary")
    source_config = holo.get("_config", {})
    if (not isinstance(source_config, dict)
            or source_config.get("format") not in (None, "holo_weights_v1")
            or holo.get("_format") not in (None, "holo_weights_v1")):
        raise ValueError("expected flat v1 input factors")
    discovered_layers = _check_flat_factors(holo)
    if not discovered_layers:
        raise ValueError("no flat decoder layer factors found")

    groups: dict[str, dict[int, dict[str, tuple[str, torch.Tensor]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for key, value in holo.items():
        parsed = parse_factor_key(key)
        if parsed is None or not isinstance(value, torch.Tensor):
            continue
        layer, weight_type, factor = parsed
        if factor in groups[weight_type][layer]:
            raise ValueError(f"duplicate factor for {weight_type} layer {layer}: {key}")
        groups[weight_type][layer][factor] = (key, value)

    selected_layers = sorted(discovered_layers)
    if args.limit_layers > 0:
        selected_layers = selected_layers[: args.limit_layers]
    selected_layer_set = set(selected_layers)
    print(
        f"Selected layers: {len(selected_layers)}/{len(discovered_layers)}"
        + (f" {selected_layers}" if args.limit_layers else "")
    )

    output: dict[str, Any] = {}
    consumed_keys: set[str] = set()
    original_reader = OriginalWeights(model_dir) if args.fidelity_samples > 0 else None
    source_k = int(source_config.get("k", 0))

    stats: dict[str, Any] = {
        "groups_compressed": 0,
        "groups_skipped": 0,
        "rotations": 0,
        "residual_values": 0,
        "residual_packed_bytes": 0,
        "fidelity": [],
        "group_meta": {},
        "device": str(device),
    }

    for weight_type in sorted(groups):
        entries = {
            layer: groups[weight_type][layer]
            for layer in sorted(groups[weight_type])
            if layer in selected_layer_set
        }
        if not entries:
            continue

        for factors in entries.values():
            consumed_keys.update(key for key, _ in factors.values())

        valid, reason = validate_group(entries, args.min_k_eff)
        if not valid:
            print(f"[{weight_type}] SKIP: {reason}", flush=True)
            copy_passthrough_group(output, entries)
            stats["groups_skipped"] += 1
            continue

        layers = sorted(entries)
        first_layer = layers[0]
        first_u = entries[first_layer]["U"][1]
        shared_svh = entries[first_layer]["SVh"][1]
        m, k_eff = first_u.shape
        sample_layers = select_fidelity_layers(layers, args.fidelity_samples)

        print(
            f"[{weight_type}] layers={len(layers)} U={tuple(first_u.shape)} "
            f"SVh={tuple(shared_svh.shape)} k_eff={k_eff}",
            flush=True,
        )

        output[f"{weight_type}.{first_layer}.U"] = first_u
        output[f"{weight_type}.SVh"] = shared_svh

        prev_actual = first_u.to(device=device, dtype=torch.float32)
        prev_decoded = prev_actual.clone()
        shared_svh_device = shared_svh.to(device=device, dtype=torch.float32)

        type_meta = {
            "layers": layers,
            "first_layer": first_layer,
            "u_shape": [m, k_eff],
            "svh_shape": list(shared_svh.shape),
            "k_eff": k_eff,
            "residual_shape": [m, k_eff],
            "residual_packing": PACKING,
            "source_u_keys": {str(layer): entries[layer]["U"][0] for layer in layers},
        }

        for position, layer in enumerate(layers[1:], start=2):
            curr = entries[layer]["U"][1].to(device=device, dtype=torch.float32)

            # R follows the requested actual-to-actual layer transport.  The
            # residual is formed against the stored BF16 R so decoding matches.
            rotation = prev_actual.transpose(0, 1) @ curr
            rotation_stored = rotation.to(torch.bfloat16).cpu()
            rotation_device = rotation_stored.to(device=device, dtype=torch.float32)
            actual_base = prev_actual @ rotation_device
            residual = curr - actual_base
            packed, scale, residual_dequantized = quantize_residual_2bit(residual)

            key_prefix = f"{weight_type}.{layer}"
            output[f"{key_prefix}.R"] = rotation_stored
            output[f"{key_prefix}.res_q"] = packed
            output[f"{key_prefix}.res_scale"] = scale
            output[f"{key_prefix}.res_shape"] = torch.tensor(
                (m, k_eff), dtype=torch.int32
            )

            decoded_without = prev_decoded @ rotation_device
            decoded_with = decoded_without + residual_dequantized

            stats["rotations"] += 1
            stats["residual_values"] += residual.numel()
            stats["residual_packed_bytes"] += packed.numel()

            if layer in sample_layers and original_reader is not None:
                original_key = source_weight_key(entries[layer]["U"][0])
                original = original_reader.load(original_key)
                fid_without = weight_cosine(
                    original,
                    decoded_without,
                    shared_svh_device,
                    device,
                    args.fidelity_row_chunk,
                    args.fidelity_rows,
                )
                fid_with = weight_cosine(
                    original,
                    decoded_with,
                    shared_svh_device,
                    device,
                    args.fidelity_row_chunk,
                    args.fidelity_rows,
                )
                sampling = (
                    f"sampled_rows={min(args.fidelity_rows, original.shape[0])}"
                    if args.fidelity_rows > 0
                    else "all_rows"
                )
                print(
                    f"  L{layer}: cosine original vs shared-SVh reconstruction "
                    f"without_res={fid_without:.6f} with_res={fid_with:.6f} "
                    f"({sampling})",
                    flush=True,
                )
                stats["fidelity"].append(
                    {
                        "type": weight_type,
                        "layer": layer,
                        "without_residual": fid_without,
                        "with_residual": fid_with,
                        "rows": min(args.fidelity_rows, original.shape[0])
                        if args.fidelity_rows > 0
                        else original.shape[0],
                    }
                )
                del original

            prev_actual = curr
            prev_decoded = decoded_with
            del rotation, actual_base, residual, decoded_without

            if position == len(layers) or position % args.progress_every == 0:
                print(f"  progress {position}/{len(layers)} layers", flush=True)

        stats["group_meta"][weight_type] = type_meta
        stats["groups_compressed"] += 1
        del prev_actual, prev_decoded, shared_svh_device
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    # Preserve 1D tensors, global factors, and other metadata.  Under a limited
    # smoke test, omit unselected decoder-layer tensors rather than copying the
    # rest of the model into the test cassette.
    for key, value in holo.items():
        if key == "_config" or key in consumed_keys:
            continue
        layer_match = ANY_LAYER_RE.search(key)
        if args.limit_layers > 0 and layer_match is not None:
            if int(layer_match.group("layer")) not in selected_layer_set:
                continue
        if key in output:
            raise ValueError(f"passthrough key collides with packed record: {key}")
        output[key] = value

    input_config = dict(source_config) if isinstance(source_config, dict) else {}
    input_config.update(
        {
            "format": "wormhole_v1",
            "source_holo": str(input_path),
            "source_model": str(model_dir),
            "k": source_k,
            "limit_layers": args.limit_layers,
            "selected_layers": selected_layers,
            "quantization": dict(QUANTIZATION, levels=list(QUANT_LEVELS)),
            "wormhole_groups": stats["group_meta"],
        }
    )
    output["_format"] = "wormhole_v1"
    output["_k"] = source_k
    output["_config"] = input_config
    return output, stats


def validate_output(output: dict[str, Any], stats: dict[str, Any]) -> None:
    _read_packed(output, expand=False)
    if sum(key.endswith(".res_q") for key in output) != stats["rotations"]:
        raise ValueError("one packed residual is required per rotation")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode", action="store_true", help="Expand a packed cassette into flat v1 factors")
    parser.add_argument("--input")
    parser.add_argument("--output", help="New file. Existing files are never overwritten.")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    parser.add_argument(
        "--limit-layers",
        type=int,
        default=0,
        help="smoke test: process only the first N discovered decoder layer IDs",
    )
    parser.add_argument(
        "--min-k-eff",
        type=int,
        default=4,
        help="pass through groups whose effective SVD rank is smaller than this",
    )
    parser.add_argument(
        "--fidelity-samples",
        type=int,
        default=3,
        help="number of non-anchor layers sampled per compressed type (0 disables)",
    )
    parser.add_argument(
        "--fidelity-rows",
        type=int,
        default=0,
        help="deterministically sample this many matrix rows; 0 computes full fidelity",
    )
    parser.add_argument("--fidelity-row-chunk", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--progress-every", type=int, default=8)
    args = parser.parse_args(argv)
    if args.decode and not (args.input and args.output):
        parser.error("--decode requires --input and --output")
    args.input = args.input or str(DEFAULT_INPUT)
    args.output = args.output or str(DEFAULT_OUTPUT)
    for name in (
        "limit_layers",
        "fidelity_samples",
        "fidelity_rows",
    ):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    if args.min_k_eff < 1 or args.fidelity_row_chunk < 1 or args.progress_every < 1:
        parser.error("minimum rank and chunk/progress sizes must be positive")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_file():
        raise FileNotFoundError(f"input .holo not found: {input_path}")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(output_path)
    if args.decode:
        flat = load_packed_wormhole(input_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("xb") as stream:
            torch.save(flat, stream)
        print(f"Decoded flat v1 factors to {output_path}")
        return
    if args.fidelity_samples and not (Path(args.model_dir) / "model.safetensors.index.json").is_file():
        raise FileNotFoundError(f"original model index not found under: {args.model_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    output, stats = build_wormhole(args)
    validate_output(output, stats)

    logical_bytes = sum(tensor_nbytes(value) for value in output.values())
    print(f"Saving:      {output_path}", flush=True)
    with output_path.open("xb") as stream:
        torch.save(output, stream)

    input_size = input_path.stat().st_size
    output_size = output_path.stat().st_size
    elapsed = time.perf_counter() - started
    print("\nWORMHOLE COMPLETE")
    print(
        f"  groups: {stats['groups_compressed']} compressed, "
        f"{stats['groups_skipped']} passed through"
    )
    print(f"  rotations/residuals: {stats['rotations']}")
    print(
        f"  residual packing: {stats['residual_values']:,} 2-bit values -> "
        f"{human_bytes(stats['residual_packed_bytes'])}"
    )
    print(f"  input file:  {human_bytes(input_size)}")
    print(f"  output file: {human_bytes(output_size)}")
    print(f"  output tensor payload: {human_bytes(logical_bytes)}")
    print(f"  file ratio: {input_size / max(output_size, 1):.2f}x")
    print(f"  elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
