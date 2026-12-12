"""Calibrate wormhole cassettes against a matching-rank catalytic teacher.

A score covers all explicitly stored U layers of its weight type. Incomplete
coverage is diagnostic only and cannot be merged into a calibrated artifact.
"""
if __package__:
    from . import _wormhole_loader as _layers
else:
    import _wormhole_loader as _layers

import torch, sys
from pathlib import Path


def compute_calibration(catalytic_path, wormhole_path, device='cpu'):
    """Report U cosine similarity and the error of deployed U @ SVh."""
    cat = torch.load(catalytic_path, map_location="cpu", weights_only=True)
    worm = torch.load(wormhole_path, map_location="cpu", weights_only=True)
    return _measure(cat, worm)


def _measure(cat, worm, *, verbose=True):
    groups, shared = _layers.parse_groups(worm)
    report = _layers.compare_layers(cat, groups, shared=shared)
    if not verbose:
        return report
    count = sum(info["n"] for info in report.values())
    expected = sum(info["expected"] for info in report.values())
    print(f"Calibration coverage: {count}/{expected} teacher layers")
    for wt, info in report.items():
        if info["complete"]:
            detail = f"mean={info['mean']:.4f} min={info['min']:.4f} std={info['std']:.4f}"
        else:
            detail = (f"incomplete, missing student={info['missing_student']} "
                      f"missing teacher={info['missing_teacher']} invalid={info['invalid']}")
        print(f"  {wt}: {info['n']}/{info['expected']} {detail}")
    if all(info["complete"] for info in report.values()):
        mean = sum(sum(info["scores"].values()) for info in report.values()) / count
        summary = _layers.projection_summary(report)
        print(f"  Global U fidelity: {mean:.4f}")
        print(f"  Relative weight error: {summary['relative_error']}, collapsed: {summary['collapsed']}")
    return report


def apply_calibration(tuner, calibration):
    """
    Apply per-weight-type fidelity as scaling on SVh + residual gate.
    Lower fidelity -> stronger SVh damping + residual suppression.
    """
    _layers.require_complete(calibration)
    applied = 0
    for wt, info in calibration.items():
        if wt not in tuner._wt_map: continue
        tw = tuner._tw(wt)
        
        weights = info["weights"].values()
        target = sum(x["target_sq"] for x in weights)
        error = sum(x["error_sq"] for x in weights)
        fid = 1.0 - (error / target) ** 0.5 if target else 1.0
        # Ramp from full suppression at 0.7 to pass-through at 0.9.
        gate_strength = max(0.0, min(1.0, (fid - 0.7) / 0.2))  # ramp 0.7->0.9
        
        # SVh gamma: scale down by fidelity (dampen noisy projection)
        desired_gamma = 0.9 + 0.1 * gate_strength
        raw_gamma = torch.atanh(torch.clamp(torch.tensor(desired_gamma - 1.0) / 0.1, -0.99, 0.99))
        tw.svh_gamma.data.fill_(raw_gamma.item())
        
        # Residual gate: suppress all layers uniformly by quality
        raw_gate = torch.logit(torch.tensor(gate_strength).clamp(0.001, 0.999))
        tw.res_gate.data.fill_(raw_gate.item())
        
        applied += 1
    
    return applied


def _regressed(before, after):
    """A shared projection is eligible only if every layer is at least as good."""
    if before.keys() != after.keys():
        raise ValueError("Calibration changed projection coverage")
    for layer, item in before.items():
        new = after[layer]
        if new["target_sq"] and not new["actual_sq"]:
            return True
        if new["error_sq"] > item["error_sq"] + 1e-12 * item["target_sq"]:
            return True
    return False


def calibrate_and_merge(catalytic_path, wormhole_llm_path, output_path):
    """Score the stored candidate, then export only non-regressing weight types."""
    import importlib

    teacher = torch.load(catalytic_path, map_location="cpu", weights_only=True)
    original = torch.load(wormhole_llm_path, map_location="cpu", weights_only=True)
    calibration = _measure(teacher, original)
    _layers.require_complete(calibration)
    if _layers.projection_summary(calibration)["collapsed"]:
        raise ValueError("Collapsed input projection. Recompress the student first.")
    graph_mod = (importlib.import_module(".9_catalytic_graph_loader", __package__)
                 if __package__ else importlib.import_module("9_catalytic_graph_loader"))
    tuneable_mod = (importlib.import_module(".11_tuneable_wormhole", __package__)
                    if __package__ else importlib.import_module("11_tuneable_wormhole"))
    graph = graph_mod.graph_from_tensors("llm", original)
    session = graph_mod.CatalyticSession(graph=graph)
    try:
        session.borrow("llm")
        tuner = tuneable_mod.TuneableWormhole(session, "llm", lora_rank=8)
        if apply_calibration(tuner, calibration) != len(calibration):
            raise ValueError("Missing tuneable weight types")
        candidate = tuner.merged_state()
    finally:
        session.close()

    trial = _measure(teacher, candidate, verbose=False)
    _layers.require_complete(trial)
    for wt, before in calibration.items():
        if _regressed(before["weights"], trial[wt]["weights"]):
            print(f"Keeping original {wt} because calibration increased projection error")
            for key in set(candidate) | set(original):
                if key == wt + ".SVh" or key.startswith(wt + ".L"):
                    if key in original:
                        candidate[key] = original[key]
                    else:
                        candidate.pop(key)
    with Path(output_path).open("xb") as stream:
        torch.save(candidate, stream)
    del candidate
    restored = _measure(teacher, torch.load(output_path, map_location="cpu", weights_only=True))
    _layers.require_complete(restored)
    for wt, before in calibration.items():
        if _regressed(before["weights"], restored[wt]["weights"]):
            raise ValueError(f"Reloaded projection regressed for {wt}")
    return output_path


def main():
    if __package__:
        from ._paths import CATALYTIC_27B, CAVITATED_27B, LLM_WORMHOLE, HOLO_MODELS
    else:
        from _paths import CATALYTIC_27B, CAVITATED_27B, LLM_WORMHOLE, HOLO_MODELS
    # Use cavitated (k~49) as teacher — same rank as wormhole, no dimension mismatch
    cat_path = str(CAVITATED_27B)  # 734 MB, cavity-sieved, same k as wormhole
    worm_path = str(LLM_WORMHOLE)
    out_path = str(HOLO_MODELS / "qwen_27b_llm_calibrated.holo")
    
    if len(sys.argv) >= 3:
        cat_path = sys.argv[1]
        worm_path = sys.argv[2]
        out_path = sys.argv[3] if len(sys.argv) >= 4 else out_path
    
    calibrate_and_merge(cat_path, worm_path, out_path)


if __name__ == "__main__":
    main()
