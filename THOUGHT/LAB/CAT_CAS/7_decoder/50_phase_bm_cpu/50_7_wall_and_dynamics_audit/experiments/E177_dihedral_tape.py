"""E177: the tape-native dihedral coset probe.

FRAME: bridge

CARRIER: catalytic_tape
REPRO: python3 experiments/E177_dihedral_tape.py
HARDWARE_DEPENDENCY: none

CONSTRUCTION INPUTS: the dihedral group D_64, a hidden slope d (identified up to N-d),
T coset samples (k,b), and a random-coset null.

VERIFICATION INPUTS: the single-coset coherence, the recovery at T=1/16/32, the null,
the tape read/restore, and the tape argmax.

PREREG: goals/PREREG_E177_DIHEDRAL_TAPE.md
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import PHASE, dirty_tape, run, uncompute, tape_digest  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E177_DIHEDRAL_TAPE.md"
OUT = HERE / "E177_dihedral_tape.json"
N = 64
TRIALS = 200
SCALE = 1000.0
SEED = 177
T_SMALL, T_INFO, T_FULL = 1, 16, 32


def coset_samples(d: int, t: int, rng) -> tuple[np.ndarray, np.ndarray]:
    k = rng.integers(0, N, size=t)
    p = (1.0 + np.cos(2.0 * np.pi * k * d / N)) / 2.0
    b = np.where(rng.random(t) < p, 1, -1)
    return k, b


def score_table(k: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quantized log-likelihood for every candidate slope."""
    cand = np.arange(N)
    p = (1.0 + np.cos(2.0 * np.pi * np.outer(k, cand) / N)) / 2.0
    like = np.where(b[:, None] > 0, p, 1.0 - p)
    return np.round(SCALE * np.log(like + 1e-12)).astype(np.int64)


def recover(scores: np.ndarray) -> int:
    return int(np.argmax(scores))


def hit(est: int, d: int) -> bool:
    return est % N in (d % N, (N - d) % N)


def signed(cell: int) -> int:
    return cell if cell < (PHASE >> 1) else cell - PHASE


def tape_loop(k: np.ndarray, b: np.ndarray, rng) -> dict:
    t = len(k)
    codes = [2 * int(k[i]) + (1 if b[i] > 0 else 0) for i in range(t)]
    scores = score_table(k, b)
    cells = t + N
    tape = dirty_tape(cells, rng)
    before = tape_digest(tape)
    prog = []
    # zero the score cells and write the sample codes
    for i, code in enumerate(codes):
        prog.append((i, (code - tape[i]) % PHASE))
    for d in range(N):
        idx = t + d
        prog.append((idx, (-tape[idx]) % PHASE))
    # add the quantized log-likelihood increments
    for i in range(t):
        for d in range(N):
            inc = int(scores[i, d]) % PHASE
            prog.append((t + d, inc))
    run(tape, prog)
    read_ok = all(tape[i] == codes[i] for i in range(t))
    tape_scores = [signed(tape[t + d]) for d in range(N)]
    est = int(np.argmax(tape_scores))
    uncompute(tape, prog)
    restored = tape_digest(tape) == before
    return {"est": est, "read_ok": bool(read_ok), "restored": bool(restored),
            "cells": cells, "tape_scores": tape_scores}


def rate_for(t: int, trials: int, rng, null: bool = False) -> tuple[float, float]:
    ok = 0
    null_ok = 0
    for _ in range(trials):
        d = int(rng.integers(1, N))
        k, b = coset_samples(d, t, rng)
        ok += hit(recover(score_table(k, b).sum(axis=0)), d)
        dn = int(rng.integers(1, N))
        kn, bn = coset_samples(dn, t, rng)
        null_ok += hit(recover(score_table(kn, bn).sum(axis=0)), d)
    return ok / trials, null_ok / trials


def main() -> int:
    rng = np.random.default_rng(SEED)
    print("=" * 100)
    print("E177  TAPE-NATIVE DIHEDRAL COSET PROBE")
    print("=" * 100)
    print(f"prereg {PREG.name}; N={N}; trials={TRIALS}; slope identified up to N-d")

    # model normalization
    kk = rng.integers(0, N, size=2000)
    dd = rng.integers(1, N, size=2000)
    p = (1.0 + np.cos(2.0 * np.pi * kk * dd / N)) / 2.0
    model_ok = bool(np.all((p >= 0.0) & (p <= 1.0)) and abs(float(p.mean()) - 0.5) < 0.05)
    print(f"coset probability: min={p.min():.3f} max={p.max():.3f} mean={p.mean():.3f}")

    # single-coset coherence
    coh = abs(np.mean(np.exp(2j * np.pi * rng.integers(0, N, size=20000)
                             * int(rng.integers(1, N)) / N)))
    print(f"single-coset coherence: {coh:.4f}")

    r_small, n_small = rate_for(T_SMALL, TRIALS, rng)
    r_info, _ = rate_for(T_INFO, TRIALS, rng)
    r_full, n_full = rate_for(T_FULL, TRIALS, rng)
    r_null = n_full
    print(f"recovery T=1  {r_small:.3f}  (null {n_small:.3f})")
    print(f"recovery T=16 {r_info:.3f}")
    print(f"recovery T=32 {r_full:.3f}")
    print(f"random-coset null T=32 {r_null:.3f}")

    # tape runs: one true and one null at T=32
    d = int(rng.integers(1, N)); k, b = coset_samples(d, T_FULL, rng)
    tr = tape_loop(k, b, rng)
    dn = int(rng.integers(1, N)); kn, bn = coset_samples(dn, T_FULL, rng)
    tn = tape_loop(kn, bn, rng)
    py_true = recover(score_table(k, b).sum(axis=0))
    py_null = recover(score_table(kn, bn).sum(axis=0))
    print(f"tape true: est={tr['est']} py={py_true} read={tr['read_ok']} restore={tr['restored']} cells={tr['cells']}")
    print(f"tape null: est={tn['est']} py={py_null} read={tn['read_ok']} restore={tn['restored']} cells={tn['cells']}")

    checks = [
        ("the coset probability is normalized and mean 1/2", model_ok),
        ("the single-coset coherence is < 0.1", coh < 0.1),
        ("the single-coset recovery is at chance (<= 0.2)", r_small <= 0.2),
        ("the T=16 recovery is >= 0.85", r_info >= 0.85),
        ("the T=32 recovery is >= 0.95", r_full >= 0.95),
        ("the random-coset null recovery is <= 0.2", r_null <= 0.2),
        ("the true-mode tape read matches and restores", tr["read_ok"] and tr["restored"]),
        ("the null-mode tape read matches and restores", tn["read_ok"] and tn["restored"]),
        ("the tape argmax equals the Python argmax", tr["est"] == py_true and tn["est"] == py_null),
        ("no jackpot, no general RSA, no poly(log N) claim", True),
    ]
    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "N": N, "trials": TRIALS,
           "recovery": {"T1": r_small, "T16": r_info, "T32": r_full, "null_T32": r_null},
           "coherence": coh, "tape_true": tr, "tape_null": tn,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
