#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: C-Wall 2 (Multitape TM / Williams H*b/T < 1 barrier)
CORE_TARGET: Audit S_5 normal quotients, crossing-sequence entropy saturation, and reversible uncomputation
BRANCH_STATUS: OPEN
attack_2_algebraic_compression.py - Mechanism (ii): Algebraic State Compression,
Subgroup Quotienting, Crossing-Sequence Entropy, and Reversible Group Uncomputation
on balanced_s5_pingpong (exact core_wall2_harness.py S_5 machine).
"""
from __future__ import annotations

import json
import random
import subprocess
import tempfile
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

WORK_DIR = Path(__file__).resolve().parent
def _load_harness():
    import importlib.util
    hpath = Path(__file__).resolve().parents[2] / "moonshot_core" / "core_wall2_harness.py"
    spec = importlib.util.spec_from_file_location("_cwall2_harness_mod", str(hpath))
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Cannot load {hpath}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

H = _load_harness()

def sha256_state(parts: Tuple[Any, ...]) -> str:
    h = hashlib.sha256()
    h.update(repr(parts).encode("utf-8"))
    return h.hexdigest()[:16]

S5 = H.S5


def build_exact_inverses() -> Tuple[Dict[Tuple[int, int], Tuple[int, int]], Dict[Tuple[int, int], Tuple[int, int]]]:
    inv_lr: Dict[Tuple[int, int], Tuple[int, int]] = {}
    inv_rl: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for q in range(120):
        for b in (0, 1):
            qn, ob = S5.step_lr(q, b)
            inv_lr[(qn, ob)] = (q, b)
            qn2, ob2 = S5.step_rl(q, b)
            inv_rl[(qn2, ob2)] = (q, b)
    assert len(inv_lr) == 240 and len(inv_rl) == 240
    return inv_lr, inv_rl


def run_reversible_uncompute_audit() -> List[Dict[str, Any]]:
    inv_lr, inv_rl = build_exact_inverses()
    rng = random.Random(20261207)
    rows = []
    for w in (8, 16, 32, 64, 128):
        init = tuple(rng.randint(0, 1) for _ in range(w))
        _ = [rng.randint(0, 1) for _ in range(w)]
        q_end, tape_end = H.oracle_balanced_s5_pingpong(init, w)

        def uncompute(q_start: int, tape_start: Tuple[int, ...], t_sweeps: int) -> Tuple[int, Tuple[int, ...]]:
            tape = list(tape_start)
            q = q_start
            for r in range(t_sweeps - 1, -1, -1):
                if r % 2 == 0:
                    for c in range(w - 1, -1, -1):
                        q, tape[c] = inv_lr[(q, tape[c])]
                else:
                    for c in range(w):
                        q, tape[c] = inv_rl[(q, tape[c])]
            return q, tuple(tape)

        q_rec, tape_rec = uncompute(q_end, tape_end, w)
        exact_restore = (q_rec == S5.id_elem and tape_rec == init)
        assert exact_restore, f"Uncompute failed at w={w}!"

        bad_end = list(tape_end)
        bad_end[w // 2] ^= 1
        q_bad, tape_bad = uncompute(q_end, tuple(bad_end), w)
        neg_caught = (q_bad != S5.id_elem or tape_bad != init)
        assert neg_caught, f"Negative control not caught at w={w}!"

        rows.append({
            "w": w, "T": w * w,
            "init_sha": sha256_state((S5.id_elem, init)),
            "end_sha": sha256_state((q_end, tape_end)),
            "restored_sha": sha256_state((q_rec, tape_rec)),
            "exact_restore": exact_restore,
            "corrupt_1bit_caught": neg_caught,
        })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    src = WORK_DIR / "s5_block_compress_audit.c"
    exe = WORK_DIR / "s5_block_compress_audit"
    subprocess.run(
        ["gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe), "-lm"],
        check=True,
    )
    proc = subprocess.run([str(exe)], text=True, capture_output=True, check=True)
    c_res = json.loads(proc.stdout)
    rev_res = run_reversible_uncompute_audit()
    out = {
        "c_audit": c_res,
        "reversible_uncompute": rev_res,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    out_path = WORK_DIR / "attack_2_algebraic_compression_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Attack 2 re-verified and saved to {out_path} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
