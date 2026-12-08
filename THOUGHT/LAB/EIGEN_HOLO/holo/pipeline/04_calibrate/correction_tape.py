"""Hayden-Preskill Correction Tape — 5-step fix chain for gibberish.

1. ANALYTIC: dR = U_anchor^T @ U_teacher - R_base       (instant, optimal)
2. CORRECTION TAPE: per-layer teacher-student delta      (weight-level)
3. RANK-1 COMPRESS: SVD -> dominant phase vector          (2 KB per layer)
4. SAVE TAPE: compressed correction to disk              (~10 MB total)
5. AT INFERENCE: WormholeLinear += decompress_correction  (unscramble noise)

The gibberish is Hawking radiation from the wormhole. The correction tape
recovers the thrown-in diary — Exp 32's Hayden-Preskill protocol.

Torch is imported lazily inside :func:`build_correction_tape`, so importing
this module is safe on CPU-only Pythons.  Every run emits a canonical
``holo_weights`` receipt (student hash -> tape hash, ``pure_catalytic=False``)
next to the tape file.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

__all__ = [
    "CAT",
    "OUT_NAME",
    "STUDENT_NAME",
    "TEACHER_NAME",
    "build_correction_tape",
    "receipt_path_for",
    "resolve_holo_dir",
]

TEACHER_NAME = "qwen_27b_cavitated.holo"
STUDENT_NAME = "qwen_27b_llm_cavity_wormhole.holo"
OUT_NAME = "qwen_27b_correction_tape.pt"
CAT = "model.language_model.layers"

_PATTERN = re.compile(r"(.+)\.L(\d+)\.(.+)")
_holo_receipt_mod = None


def _holo_receipt_module():
    """Load ``weights/lib/holo_receipt.py`` without relying on sys.path."""
    global _holo_receipt_mod
    if _holo_receipt_mod is not None:
        return _holo_receipt_mod
    path = Path(__file__).resolve().parents[2] / "weights" / "lib" / "holo_receipt.py"
    cached = sys.modules.get("holo_receipt")
    if cached is not None and Path(getattr(cached, "__file__", "") or "").resolve() == path:
        _holo_receipt_mod = cached
        return cached
    spec = importlib.util.spec_from_file_location("holo_receipt", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load holo_receipt from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("holo_receipt", module)
    spec.loader.exec_module(module)
    _holo_receipt_mod = module
    return module


def resolve_holo_dir(holo_dir=None) -> Path:
    """Resolve the model directory: explicit arg > ``HOLO_MODELS_DIR`` > repo."""
    if holo_dir is not None:
        return Path(holo_dir)
    env_dir = os.environ.get("HOLO_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[2] / "_models"


def receipt_path_for(out_path) -> Path:
    out_path = Path(out_path)
    return out_path.with_name(f"{out_path.stem}_receipt.json")


def _atomic_write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def build_correction_tape(
    holo_dir=None,
    teacher_name=TEACHER_NAME,
    student_name=STUDENT_NAME,
    out_name=OUT_NAME,
    emit_receipt=True,
):
    """Build the rank-1 correction tape and return its holo_weights receipt."""
    import torch

    holo = resolve_holo_dir(holo_dir)
    teacher_path = holo / teacher_name
    student_path = holo / student_name
    out_path = holo / out_name

    print('Loading .holo files...')
    teacher = torch.load(teacher_path, map_location='cpu', weights_only=True)
    student = torch.load(student_path, map_location='cpu', weights_only=True)
    print(f'  Teacher: {len(teacher)} keys')
    print(f'  Student: {len(student)} keys')

    # Parse student wormhole
    s_groups = defaultdict(lambda: dict(first_U=None, first_l=-1, rots={}, res={}))

    for key, val in student.items():
        m = _PATTERN.match(key)
        if not m: continue
        wt, ls, field = m.groups()
        l = int(ls)
        g = s_groups[wt]
        if field == 'U': g['first_U'] = val; g['first_l'] = l
        elif field == 'R': g['rots'][l] = val
        elif field == 'res_idx': g['res'].setdefault(l, {})['idx'] = val
        elif field == 'res_max':
            if l in g['res']: g['res'][l]['max'] = val

    tape = {}
    total_entries = 0

    for wt, g in sorted(s_groups.items()):
        all_layers = sorted(set([g['first_l']] + list(g['rots'].keys())))

        for l in all_layers:
            # STEP 1: Get teacher U for this layer
            t_key = f'{CAT}.{l}.{wt}.U'
            if t_key not in teacher: continue
            t_U = teacher[t_key].float()

            # Get student U (reconstructed from rotations)
            if l == g['first_l']:
                s_U = g['first_U'].float()
            elif l in g['rots']:
                anchor = g['first_U'].float()
                R = g['rots'][l].float()
                s_U = anchor @ R
                if l in g['res'] and g['res'][l].get('idx') is not None:
                    rd = g['res'][l]
                    mval = rd.get('max', torch.tensor(1e-6)).item()
                    levels = torch.tensor([-1.0, -0.333, 0.333, 1.0]) * max(abs(mval), 1e-6)
                    s_U = s_U + levels[rd['idx'].long()]
            else: continue

            # STEP 2: Correction tape = teacher_U - student_U  (U-level)
            # This is the Hayden-Preskill diary — what the wormhole lost
            delta_U = t_U - s_U  # (out_dim, k)

            # STEP 3: Rank-1 compression via SVD dominant component
            U_d, S_d, Vh_d = torch.linalg.svd(delta_U.float(), full_matrices=False)
            # Keep only the dominant singular vector (rank-1 approximation)
            u1 = U_d[:, 0] * math.sqrt(S_d[0].item())  # (out_dim,) dominant left vector
            v1 = Vh_d[0, :] * math.sqrt(S_d[0].item()) # (k,) dominant right vector

            # Store compressed correction: only 2 vectors per layer
            tape[f'{wt}.L{l}'] = {
                'u': u1.half(),  # (out_dim,) ~ out_dim * 2 bytes
                'v': v1.half(),  # (k,) ~ k * 2 bytes
                's': S_d[0].item(),  # scalar
            }
            total_entries += 1

    torch.save(tape, out_path)
    entries = len(tape)
    total_size = os.path.getsize(out_path)
    total_params = sum(v['u'].numel() + v['v'].numel() for v in tape.values())

    print(f'\n=== CORRECTION TAPE ===')
    print(f'  Entries: {entries} layers')
    print(f'  Total params: {total_params:,}')
    print(f'  File size: {total_size/1024:.0f} KB')
    if entries:
        print(f'  Per-layer: ~{total_params/entries:.0f} params ({total_params*2/entries:.0f} bytes)')
    print(f'  Saved: {out_path}')

    # Show a few entries
    for key in sorted(tape.keys())[:3]:
        v = tape[key]
        print(f'  {key}: u={list(v["u"].shape)}, v={list(v["v"].shape)}, s={v["s"]:.4f}')

    holo_receipt = _holo_receipt_module()
    student_sha = holo_receipt.hash_weight_dict(student)
    tape_sha = holo_receipt.hash_weight_dict(tape)
    receipt = holo_receipt.build_holo_receipt(
        operation='build_correction_tape',
        pre_sha256=student_sha,
        post_sha256=tape_sha,
        pure_catalytic=False,
        metadata={
            'teacher': teacher_name,
            'student': student_name,
            'out': Path(out_path).name,
            'holo_dir': str(holo),
            'entries': entries,
            'total_params': int(total_params),
            'file_size_bytes': int(total_size),
            'rank': 1,
        },
    )
    errors = holo_receipt.verify_holo_receipt(receipt)
    if errors:
        raise RuntimeError('Correction tape receipt verification failed: ' + '; '.join(errors))

    if emit_receipt:
        receipt_file = receipt_path_for(out_path)
        _atomic_write_json(receipt_file, receipt)
        print(f'  Receipt: {receipt_file} ({receipt["receipt_hash"][:12]}...)')

    return receipt


if __name__ == '__main__':
    cli_dir = sys.argv[1] if len(sys.argv) > 1 else None
    build_correction_tape(holo_dir=cli_dir)
