"""MTP Wormhole Correction Tape — K=128 student vs K=256 catalytic teacher."""
import argparse
import hashlib
import importlib
import math
from pathlib import Path
import sys

import torch

lab = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, lab)
try:
    paths = importlib.import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._paths")
    layers = importlib.import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._wormhole_loader")
finally:
    sys.path.remove(lab)

CATALYTIC = paths.CATALYTIC_27B
MTP = paths.MTP_WORMHOLE
OUT = paths.HOLO_MODELS / "qwen_27b_mtp_correction_tape.pt"

GGUF_TO_HF = {
    'ffn_gate.weight':     ('mlp', 'gate_proj'),
    'ffn_up.weight':       ('mlp', 'up_proj'),
    'ffn_down.weight':     ('mlp', 'down_proj'),
    'attn_qkv.weight':     ('linear_attn', 'in_proj_qkv'),
    'attn_gate.weight':    ('linear_attn', 'in_proj_z'),
    'ssm_alpha.weight':    ('linear_attn', 'in_proj_a'),
    'ssm_beta.weight':     ('linear_attn', 'in_proj_b'),
    'ssm_out.weight':      ('linear_attn', 'out_proj'),
    'attn_q.weight':       ('self_attn', 'q_proj'),
    'attn_k.weight':       ('self_attn', 'k_proj'),
    'attn_v.weight':       ('self_attn', 'v_proj'),
    'attn_output.weight':  ('self_attn', 'o_proj'),
    'nextn.eh_proj.weight': ('nextn', 'eh_proj'),
}
NAME_MAP = {".".join(path): key for key, path in GGUF_TO_HF.items()}


def full_weight(u, svh):
    """Accept canonical k x input and legacy transposed SVh."""
    svh = svh.float()
    if svh.shape[0] != u.shape[1]:
        svh = svh.T
    return u @ svh


def _rank_one(t_u, t_svh, s_u, s_svh):
    """Factor the difference through a small core for large low-rank weights."""
    def orient(u, svh):
        if svh.shape[0] != u.shape[1]:
            svh = svh.T
        if svh.shape[0] != u.shape[1]:
            raise ValueError("Incompatible MTP factors")
        return svh.float()

    t_svh, s_svh = orient(t_u, t_svh), orient(s_u, s_svh)
    if t_u.shape[0] != s_u.shape[0] or t_svh.shape[1] != s_svh.shape[1]:
        raise ValueError("MTP correction shape mismatch")
    rank = t_u.shape[1] + s_u.shape[1]
    if rank < min(t_u.shape[0], t_svh.shape[1]):
        # delta = [T, -S] @ [T_svh; S_svh]. Keep the two orthogonal bases
        # outside the SVD, so the largest decomposed matrix is rank by rank.
        q_left, left = torch.linalg.qr(torch.cat((t_u, -s_u), dim=1).double())
        q_right, right = torch.linalg.qr(torch.cat((t_svh, s_svh)).T.double())
        a, values, b = torch.linalg.svd(left @ right.T, full_matrices=False)
        u, v = q_left @ a[:, 0], q_right @ b[0]
    else:
        delta = full_weight(t_u, t_svh) - full_weight(s_u, s_svh)
        a, values, b = torch.linalg.svd(delta, full_matrices=False)
        u, v = a[:, 0], b[0]
    scale = math.sqrt(values[0].item())
    left, right = (u * scale).half(), (v * scale).half()
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError("Unrepresentable MTP correction")
    return {"u": left, "v": right, "s": values[0].item()}


def build_tape(teacher_path, student_path, output_path):
    """Bind full-weight rank-one updates to the exact compressed input."""
    teacher = torch.load(teacher_path, map_location="cpu", weights_only=True)
    with Path(student_path).open("rb") as stream:
        student_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        student = torch.load(stream, map_location="cpu", weights_only=True)
    s_groups, s_svh = layers.parse_groups(student)

    expected = layers.teacher_layers(teacher)
    mapped = {}
    for wt, targets in expected.items():
        tag = NAME_MAP.get(wt.removesuffix(".weight"), wt).removesuffix(".weight")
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
            tape[f"{wt_25}.L{l}"] = {
                "space": "weight", "student_sha256": student_sha,
                **_rank_one(targets[l].float(), t_svh, s_U, s_svh_mat),
            }

    total_entries = len(tape)
    count = sum(map(len, expected.values()))
    print(f"MTP correction coverage: {total_entries}/{count} teacher layers")
    with Path(output_path).open("xb") as stream:
        torch.save(tape, stream)
    return tape


def main(argv=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=CATALYTIC)
    parser.add_argument("--mtp", type=Path, default=MTP)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args(argv)
    build_tape(args.teacher, args.mtp, args.output)


if __name__ == "__main__":
    main(sys.argv[1:])
