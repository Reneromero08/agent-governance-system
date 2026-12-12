"""Shared reader for MERA .L<number> wormhole cassettes."""
import math
import os
import re
from collections import defaultdict

import torch

if __package__:
    from . import _paths
else:
    import _paths


_FIELD = re.compile(r"(.+)\.L(\d+)\.(U|R|R_A|R_B|skip|res_idx|res_max)")
_MAPS = {"U": "anchors", "R": "rots", "R_A": "rots_A", "R_B": "rots_B"}


def parse_groups(worm):
    """Index stored tensors by explicit layer ID without expanding rotations."""
    groups = defaultdict(lambda: dict(anchors={}, rots={}, rots_A={}, rots_B={}, skips=set(), res={}))
    svh = {}
    for key, value in worm.items():
        match = _FIELD.fullmatch(key)
        if not match:
            if key.endswith(".SVh"):
                svh[key[:-4]] = value
            continue
        wt, index, field = match.groups()
        layer = int(index)
        group = groups[wt]
        if field in _MAPS:
            group[_MAPS[field]][layer] = value
        elif field == "skip":
            group["skips"].add(layer)
        else:
            group["res"].setdefault(layer, {})[field[4:]] = value

    for wt, g in groups.items():
        anchors, rotations = g["anchors"], g["rots"].keys()
        low_rank = g["rots_A"].keys()
        if low_rank != g["rots_B"].keys():
            raise ValueError(f"{wt}: incomplete R_A/R_B pair at {sorted(low_rank ^ g['rots_B'].keys())}")
        transitions = rotations | low_rank
        if rotations & low_rank or anchors.keys() & transitions or g["skips"] & (anchors.keys() | transitions):
            raise ValueError(f"{wt}: conflicting layer encodings")
        if not anchors or min(anchors) != min(anchors.keys() | transitions | g["skips"]):
            raise ValueError(f"{wt}: missing anchor before first transition")
        for layer in layer_ids(g):
            if layer in anchors:
                anchor = anchors[layer]
                if anchor.ndim != 2:
                    raise ValueError(f"{wt}.L{layer}: expected a matrix anchor")
                rank = anchor.shape[1]
            elif layer in rotations and g["rots"][layer].shape != (rank, rank):
                raise ValueError(f"{wt}.L{layer}: expected a {rank} x {rank} rotation")
            elif layer in low_rank:
                a, b = g["rots_A"][layer], g["rots_B"][layer]
                if a.ndim != 2 or a.shape[0] != rank or b.shape != (a.shape[1], rank):
                    raise ValueError(f"{wt}.L{layer}: incompatible low-rank rotation factors")
        for layer, residual in g["res"].items():
            if layer not in transitions or residual.keys() != {"idx", "max"}:
                raise ValueError(f"{wt}.L{layer}: orphan or incomplete residual")
        # The original session and patcher APIs expose these two fields.
        g["first_l"] = min(anchors)
        g["first_U"] = anchors[g["first_l"]]
    return dict(groups), svh


def layer_ids(group):
    """Return only encoded layers, including skips and later anchors."""
    anchors = group.get("anchors") or {group["first_l"]: group["first_U"]}
    return sorted(anchors.keys() | group["rots"].keys() | group.get("rots_A", {}).keys()
                  | group.get("skips", set()))


def rotation(group, layer):
    if layer in group["rots"]:
        return group["rots"][layer].float()
    return group["rots_A"][layer].float() @ group["rots_B"][layer].float()


def quantize_residual(residual):
    """Store the closest two-bit level in the same units as the residual."""
    scale = residual.abs().max()
    levels = residual.new_tensor([-1.0, -0.333, 0.333, 1.0]) * scale
    return (residual.unsqueeze(-1) - levels).abs().argmin(-1).to(torch.uint8), scale


def _residual(record, current):
    # Both matrix indices and older flattened 2-bit codes are used on disk.
    idx = record["idx"]
    if idx.shape != current.shape and not (idx.ndim == 1 and idx.numel() == current.numel()):
        raise ValueError(f"Residual shape {tuple(idx.shape)} does not match {tuple(current.shape)}")
    if idx.is_floating_point() or idx.is_complex() or (idx.numel() and (idx.min() < 0 or idx.max() > 3)):
        raise ValueError("Residual indices must be integer codes in [0, 3]")
    scale = float(record["max"])
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("Residual scale must be finite and nonnegative")
    # The flattened DeepSeek variant used exact thirds. Matrix codes used 0.333.
    inner = 1.0 / 3 if idx.ndim == 1 else 0.333
    levels = current.new_tensor([-1.0, -inner, inner, 1.0]) * scale
    return levels[idx.reshape(current.shape).to(device=current.device, dtype=torch.long)]


def iter_layers(group, *, start=None, end=None, tune=None, residuals=True):
    """Stream the requested interval from its nearest preceding anchor.

    Writers store R relative to the preceding layer. Each update therefore
    starts from the preceding reconstruction, including its residual.
    """
    anchors = group.get("anchors") or {group["first_l"]: group["first_U"]}
    first = min(anchors)
    if start is not None:
        first = max((i for i in anchors if i <= start), default=first)
    skips = group.get("skips", set())
    delta = tune.get_dR() if tune is not None else None
    for layer in layer_ids(group):
        if layer < first:
            continue
        if end is not None and layer > end:
            break
        if layer in anchors:
            current = anchors[layer].float()
        elif layer not in skips:
            matrix = rotation(group, layer)
            if delta is not None:
                matrix = matrix + delta
            current = current @ matrix
            if residuals and layer in group["res"]:
                diff = _residual(group["res"][layer], current)
                if tune is not None:
                    diff = diff * tune.get_res_gate(layer)
                current = current + diff
        if start is None or layer >= start:
            yield layer, current


def reconstruct(group, layer, *, tune=None):
    """Random access with the same semantics as streaming. Gaps return None."""
    return next((u for _, u in iter_layers(group, start=layer, end=layer, tune=tune)), None)


def record_fidelity(stats, original, encoded):
    """Measure what a reader actually recovers, including lossy stored factors."""
    groups, _ = parse_groups(encoded)
    for wt, tensors in original.items():
        if wt not in groups or set(layer_ids(groups[wt])) != tensors.keys():
            raise ValueError(f"{wt}: compressed layer inventory differs from input")
        scores = []
        for layer, matrix in iter_layers(groups[wt]):
            target = tensors[layer].float()
            score = torch.nn.functional.cosine_similarity(target.flatten(), matrix.flatten(), dim=0)
            scores.append(score.item())
        stats["fidelities"][wt] = scores
        if wt in stats["groups"]:
            stats["groups"][wt]["fid_quant"] = sum(scores) / len(scores)


def teacher_layers(teacher, prefix="model.language_model.layers"):
    """Build an independent layer inventory from the uncompressed teacher."""
    pattern = re.compile(re.escape(prefix) + r"\.(\d+)\.(.+)\.U")
    by_type = defaultdict(dict)
    for key, value in teacher.items():
        if match := pattern.fullmatch(key):
            by_type[match[2]][int(match[1])] = value
    return dict(by_type)


def projection_error(target_u, target_svh, u, svh):
    """Squared Frobenius errors via small Gram matrices, without expanding W."""
    factors = (target_u, target_svh, u, svh)
    if not all(torch.is_tensor(x) and x.ndim == 2 and x.numel() for x in factors):
        raise ValueError("Missing or invalid projection factor")
    if (target_u.shape[1] != target_svh.shape[0] or u.shape[1] != svh.shape[0]
            or target_u.shape[0] != u.shape[0] or target_svh.shape[1] != svh.shape[1]):
        raise ValueError("Incompatible projection factors")
    a, b, c, d = (x.double() for x in factors)

    def inner(left, right, other_left, other_right):
        return ((left.T @ other_left) * (right @ other_right.T)).sum().item()

    target = inner(a, b, a, b)
    actual = inner(c, d, c, d)
    error = target + actual - 2 * inner(a, b, c, d)
    if not all(math.isfinite(v) for v in (target, actual, error)):
        raise ValueError("Nonfinite projection")
    return dict(target_sq=max(target, 0.), actual_sq=max(actual, 0.), error_sq=max(error, 0.))


def projection_summary(report):
    """Aggregate by squared weight norm. Preserve IDs of lost projections."""
    require_complete(report)
    target = error = 0.
    collapsed = []
    for wt, info in report.items():
        for layer, item in info["weights"].items():
            target += item["target_sq"]
            error += item["error_sq"]
            if item["target_sq"] > 0 and item["actual_sq"] == 0:
                collapsed.append(f"{wt}.L{layer}")
    return dict(relative_error=math.sqrt(error / target) if target else None,
                error_sq=error, target_sq=target, collapsed=collapsed,
                count=sum(info["n"] for info in report.values()))


def compare_layers(teacher, groups, prefix="model.language_model.layers", *, shared=None):
    """Report both sides of the match. Never score an incomplete type as complete."""
    expected = teacher_layers(teacher, prefix)
    if not expected:
        raise ValueError(f"No teacher layers found under {prefix}")
    report = {}
    for wt in sorted(expected.keys() | groups.keys()):
        targets = expected.get(wt, {})
        present = set(layer_ids(groups[wt])) if wt in groups else set()
        missing_student = sorted(targets.keys() - present)
        missing_teacher = sorted(present - targets.keys())
        scores, invalid, weights = {}, [], {}
        if wt in groups:
            for layer, u in iter_layers(groups[wt]):
                if layer not in targets:
                    continue
                target = targets[layer].float()
                if target.shape != u.shape:
                    invalid.append(layer)
                    continue
                if shared is not None:
                    try:
                        weights[layer] = projection_error(
                            target, teacher.get(f"{prefix}.{layer}.{wt}.SVh"), u, shared.get(wt))
                    except ValueError:
                        invalid.append(layer)
                        continue
                score = torch.nn.functional.cosine_similarity(target.flatten(), u.flatten(), dim=0)
                if torch.isfinite(score):
                    scores[layer] = score.item()
                else:
                    invalid.append(layer)
        complete = bool(scores) and not (missing_student or missing_teacher or invalid)
        values = torch.tensor(list(scores.values()), dtype=torch.float64)
        report[wt] = {
            "n": len(scores), "expected": len(targets), "complete": complete,
            "missing_student": missing_student, "missing_teacher": missing_teacher,
            "invalid": invalid, "scores": scores, "weights": weights,
            "mean": values.mean().item() if complete else None,
            "std": values.std(correction=0).item() if complete else None,
            "min": values.min().item() if complete else None,
        }
    return report


def require_complete(report):
    failures = []
    for wt, info in report.items():
        if not info.get("complete") or not info.get("n") or info["n"] != info.get("expected"):
            failures.append(
                f"{wt} ({info.get('n', 0)}/{info.get('expected', '?')}, "
                f"missing student {info.get('missing_student', [])}, "
                f"missing teacher {info.get('missing_teacher', [])}, invalid {info.get('invalid', [])})"
            )
    if failures or not report:
        raise ValueError("Incomplete calibration coverage: " + ", ".join(failures or ["no layers"]))


def _decode_groups(worm):
    """Compatibility interface for the two state-dictionary decoders."""
    groups, svh = parse_groups(worm)
    layers, matrices = {}, {}
    for wt, group in groups.items():
        layers[wt] = set(layer_ids(group))
        for layer, matrix in iter_layers(group):
            matrices[wt, layer] = matrix
    return groups, layers, matrices, {wt: svh[wt] for wt in groups if wt in svh}


_VISION = "model.visual.blocks."
_LANGUAGE = "model.language_model.layers."


def _qualified_type(wt, module=None):
    """New visual groups carry their namespace. Older ones need module context."""
    if wt.startswith((_VISION, _LANGUAGE, "model.visual.merger.")):
        return wt
    if wt.startswith("merger."):
        return "model.visual." + wt
    if module == "visual" or (module in (None, "full") and wt.startswith(
            ("attn.", "mlp.fc1.", "mlp.fc2.", "mlp.linear_fc1.", "mlp.linear_fc2."))):
        return _VISION + wt
    return _LANGUAGE + wt


def _target(name):
    """Map a model module name to a typed group and a numerical layer ID."""
    parts = name.split(".")
    for i, tag in enumerate(parts[:-1]):
        if tag in ("layers", "blocks") and parts[i + 1].isdigit():
            wt = ".".join(parts[i + 2:]) + ".weight"
            return (_VISION + wt if tag == "blocks" else wt), int(parts[i + 1])
    return None


def _factor_name(wt, layer, module=None):
    qualified = _qualified_type(wt, module)
    for prefix in (_VISION, _LANGUAGE):
        if qualified.startswith(prefix):
            return f"{prefix}{layer}.{qualified[len(prefix):]}"
    return qualified


def _decode_state(worm, module=None, *, dtype=torch.float16):
    """Expand each group in its own namespace, including passthrough tensors."""
    groups, layers, matrices, shared = _decode_groups(worm)
    output = {key: val for key, val in worm.items()
              if ".L" not in key and not (key.endswith(".SVh") and key[:-4] in shared)}
    for (wt, layer), matrix in matrices.items():
        base = _factor_name(wt, layer, module)
        if base + ".U" in output or base + ".SVh" in output:
            raise ValueError(f"Duplicate decoded layer {base}")
        output[base + ".U"] = matrix.to(dtype=dtype)
        if wt in shared:
            output[base + ".SVh"] = shared[wt]
    return output, groups, layers, shared


def load_wormhole_holo(wormhole_path, catalytic_path=None):
    """Keep the legacy wt.U.Ln result layout and optional catalytic SVh."""
    wh = torch.load(wormhole_path, weights_only=False, map_location="cpu")
    groups, shared = parse_groups(wh)
    svh_keys = {wt: shared[wt].float() for wt in groups if wt in shared}
    if catalytic_path and os.path.exists(catalytic_path):
        cat = torch.load(catalytic_path, weights_only=False, map_location="cpu")
        for key, val in cat.items():
            if key.endswith(".SVh"):
                for wt in groups:
                    if key.startswith(wt) or key.endswith(f".{wt}.SVh"):
                        svh_keys.setdefault(wt, val.float())
                        break
    result = {f"{wt}.U.L{layer}": u.half()
              for wt, group in groups.items() for layer, u in iter_layers(group)}
    result.update({f"{wt}.SVh": svh.half() for wt, svh in svh_keys.items()})
    print(f"  Reconstructed: {len(result)} entries")
    return result, svh_keys


def main():
    wormhole = str(_paths.WORMHOLE_27B)
    catalytic = str(_paths.CATALYTIC_27B)
    rec, svh = load_wormhole_holo(wormhole, catalytic)


if __name__ == "__main__":
    main()
