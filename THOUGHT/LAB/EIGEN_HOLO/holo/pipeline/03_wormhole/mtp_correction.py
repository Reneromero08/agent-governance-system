"""MTP Wormhole Correction Tape — K=128 student vs K=256 catalytic teacher."""
import os
import torch, math
import importlib
import sys
from pathlib import Path

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
_MODELS_OVERRIDE = os.environ.get("THOUGHT_MODELS_DIR")
HOLO = (
    Path(_MODELS_OVERRIDE)
    if _MODELS_OVERRIDE
    else REPO / "THOUGHT/LAB/EIGEN_HOLO/holo/_models"
)
_TRUTH = (
    Path(_MODELS_OVERRIDE)
    if _MODELS_OVERRIDE
    else REPO / "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/cybernetic_truth"
)
CATALYTIC = _TRUTH / "qwen_27b_catalytic_k256.holo"
MTP = HOLO / "qwen_27b_mtp_wormhole_k128.holo"
OUT = HOLO / "qwen_27b_mtp_correction_tape.pt"

# Qwen 3.5 -> Qwen 2.5 weight name mapping
NAME_MAP = {
    'mlp.down_proj': 'ffn_down',
    'mlp.gate_proj': 'ffn_gate', 
    'mlp.up_proj':   'ffn_up',
    'self_attn.q_proj': 'attn_q',
    'self_attn.k_proj': 'attn_k',
    'self_attn.v_proj': 'attn_v',
    'self_attn.o_proj': 'attn_output',
    'linear_attn.in_proj_qkv': 'attn_qkv',
    'linear_attn.out_proj':   'ssm_out',
    'linear_attn.in_proj_a':  'ssm_alpha',
    'linear_attn.in_proj_b':  'ssm_beta',
    'linear_attn.in_proj_z':  'attn_gate',
    'linear_attn.conv1d.weight': 'ssm_conv1d',
}

def full_weight(u, svh):
    """Accept canonical k x input and legacy transposed SVh."""
    svh = svh.float()
    if svh.shape[0] != u.shape[1]:
        svh = svh.T
    return u @ svh


def main():
    lab = str(Path(__file__).resolve().parents[4])
    sys.path.insert(0, lab)
    try:
        layers = importlib.import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._wormhole_loader")
    finally:
        sys.path.remove(lab)
    print(f'Loading teacher: {CATALYTIC}')
    teacher = torch.load(CATALYTIC, map_location='cpu', weights_only=True)
    print(f'Loading student: {MTP}')
    student = torch.load(MTP, map_location='cpu', weights_only=True)
    print(f'  Teacher: {len(teacher)} keys')
    print(f'  Student: {len(student)} keys')

    s_groups, s_svh = layers.parse_groups(student)

    expected = layers.teacher_layers(teacher)
    mapped = {}
    for wt, targets in expected.items():
        tag = NAME_MAP.get(wt.removesuffix(".weight"), wt.removesuffix(".weight"))
        match = next((key for key in (wt, f"{tag}.weight", tag) if key in s_groups), None)
        if match is None:
            raise ValueError(f"Incomplete MTP correction coverage: missing student {wt} {sorted(targets)}")
        if match in mapped:
            raise ValueError(f"Ambiguous MTP mapping for {match}")
        mapped[match] = (wt, targets)
    if not mapped or s_groups.keys() != mapped.keys():
        raise ValueError(f"Incomplete MTP correction coverage: missing teacher for {sorted(s_groups.keys()-mapped.keys())}")

    tape = {}
    for wt_25, g in sorted(s_groups.items()):
        wt, targets = mapped[wt_25]
        present = set(layers.layer_ids(g))
        if present != targets.keys():
            raise ValueError(f"Incomplete MTP correction coverage for {wt_25}: "
                             f"missing student {sorted(targets.keys()-present)}, "
                             f"missing teacher {sorted(present-targets.keys())}")
        s_svh_mat = s_svh.get(wt_25, s_svh.get(wt_25.removesuffix(".weight")))
        for l, s_U in layers.iter_layers(g):
            t_svh = teacher.get(f"model.language_model.layers.{l}.{wt}.SVh")
            if t_svh is None or s_svh_mat is None:
                raise ValueError(f"Missing SVh for {wt_25}.L{l}")
            # Ranks can differ. Both products must recover the same dimensions.
            W_t = full_weight(targets[l].float(), t_svh)
            W_s = full_weight(s_U, s_svh_mat)
            if W_t.shape != W_s.shape:
                raise ValueError(f"Correction shape mismatch for {wt_25}.L{l}: {W_t.shape} vs {W_s.shape}")
            u, s, vh = torch.linalg.svd(W_t - W_s, full_matrices=False)
            scale = math.sqrt(s[0].item())
            tape[f"{wt_25}.L{l}"] = {
                "u": (u[:, 0] * scale).half(), "v": (vh[0, :] * scale).half(), "s": s[0].item()
            }

    total_entries = len(tape)
    count = sum(map(len, expected.values()))
    print(f"MTP correction coverage: {total_entries}/{count} teacher layers")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tape, OUT)
    print(f"  Mapped: {len(mapped)} weight types")
    print(f'  Tape entries: {total_entries} layers')
    print(f'  File: {OUT} ({Path(OUT).stat().st_size/1024:.0f} KB)')

    # Show signal strength
    svals = [v['s'] for v in tape.values()]
    if svals:
        print(f'  Signal: min={min(svals):.2f} max={max(svals):.2f} mean={sum(svals)/len(svals):.2f}')
        print(f'  Strong signal (>1.0): {sum(1 for s in svals if s>1.0)}/{len(svals)} layers')


if __name__ == "__main__":
    main()
