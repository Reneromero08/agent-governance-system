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
    """Measure U cosine fidelity only after accounting for every teacher layer."""
    cat = torch.load(catalytic_path, map_location="cpu", weights_only=True)
    worm = torch.load(wormhole_path, map_location="cpu", weights_only=True)
    groups, _ = _layers.parse_groups(worm)
    report = _layers.compare_layers(cat, groups)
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
        print(f"  Global U fidelity: {mean:.4f}")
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
        
        fid = info['mean']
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


def calibrate_and_merge(catalytic_path, wormhole_llm_path, output_path):
    """
    Full pipeline: compute calibration, apply to tuneable, merge into wormhole.
    Returns calibrated wormhole file.
    """
    import importlib
    
    calibration = compute_calibration(catalytic_path, wormhole_llm_path)
    
    _layers.require_complete(calibration)

    # Load wormhole into tuneable session
    graph_mod = (importlib.import_module(".9_catalytic_graph_loader", __package__)
                 if __package__ else importlib.import_module("9_catalytic_graph_loader"))
    tuneable_mod = (importlib.import_module(".11_tuneable_wormhole", __package__)
                    if __package__ else importlib.import_module("11_tuneable_wormhole"))
    
    print(f"\nLoading wormhole into catalytic session...")
    graph = graph_mod.load_graph({"llm": wormhole_llm_path})
    session = graph_mod.CatalyticSession(graph=graph)
    try:
        session.borrow("llm")
        tuner = tuneable_mod.TuneableWormhole(session, "llm", lora_rank=8)
        if apply_calibration(tuner, calibration) != len(calibration):
            raise ValueError("Missing tuneable weight types")
        tuner.merge_to_wormhole(output_path)
    finally:
        session.close()

    print("Post-merge verification")
    _layers.require_complete(compute_calibration(catalytic_path, output_path))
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
