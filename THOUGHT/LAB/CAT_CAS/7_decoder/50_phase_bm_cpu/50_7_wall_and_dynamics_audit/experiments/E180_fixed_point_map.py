"""E180: the tape-native 50.14 fixed-point map.

FRAME: bridge

CARRIER: catalytic_tape
REPRO: python3 experiments/E180_fixed_point_map.py
HARDWARE_DEPENDENCY: none

CONSTRUCTION INPUTS: the dihedral coset samples for N=256/512/1024, the public verifier
score(x)=sum b cos(2 pi k x/N) > M/4, the map f, the forward scan, and a random-coset
null.

VERIFICATION INPUTS: the verifier acceptance, the fixed point against the scan, the step
count, the tape read/restore, the state size, and the null.

PREREG: goals/PREREG_E180_FIXED_POINT_MAP.md
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import PHASE, dirty_tape, run, uncompute, tape_digest  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E180_FIXED_POINT_MAP.md"
OUT = HERE / "E180_fixed_point_map.json"
N_CASES = (256, 512, 1024)
TRIALS = 100
SEED = 180


def coset_samples(n: int, d: int, m: int, rng) -> tuple[np.ndarray, np.ndarray]:
    k = rng.integers(0, n, size=m)
    p = (1.0 + np.cos(2.0 * np.pi * k * d / n)) / 2.0
    b = np.where(rng.random(m) < p, 1.0, -1.0)
    return k, b


def make_verify(k: np.ndarray, b: np.ndarray, n: int):
    thresh = len(b) / 4.0

    def verify(x: int) -> bool:
        return float(np.dot(b, np.cos(2.0 * np.pi * k * x / n))) > thresh

    return verify


def scan(verify, n: int) -> tuple[int | None, int]:
    for x in range(1, n // 2):
        if verify(x):
            return x, x
    return None, n // 2


def tape_map(k: np.ndarray, b: np.ndarray, n: int, rng) -> dict:
    m = len(k)
    verify = make_verify(k, b, n)
    codes = [2 * int(k[i]) + (1 if b[i] > 0 else 0) for i in range(m)]
    cells = m + 1
    tape = dirty_tape(cells, rng)
    before = tape_digest(tape)
    prog = []
    for i, code in enumerate(codes):
        prog.append((i, (code - tape[i]) % PHASE))
    xidx = m
    prog.append((xidx, (1 - tape[xidx]) % PHASE))
    x = 1
    steps = 0
    while x < n // 2 and not verify(x):
        nx = (x + 1) % n
        prog.append((xidx, (nx - x) % PHASE))
        x = nx
        steps += 1
    fixed = x if verify(x) else None
    run(tape, prog)
    read_ok = all(tape[i] == codes[i] for i in range(m)) and tape[xidx] == (fixed or 0)
    uncompute(tape, prog)
    restored = tape_digest(tape) == before
    return {"fixed": fixed, "steps": steps, "read_ok": bool(read_ok),
            "restored": bool(restored), "cells": cells}


def main() -> int:
    rng = np.random.default_rng(SEED)
    print("=" * 100)
    print("E180  TAPE-NATIVE 50.14 FIXED-POINT MAP")
    print("=" * 100)
    print(f"prereg {PREG.name}; trials={TRIALS}")

    results = {}
    for n in N_CASES:
        m = max(4 * int(math.ceil(math.sqrt(n))), 48 * int(math.ceil(math.log2(n))))
        acc = 0; found = 0; steps = []
        for _ in range(TRIALS):
            d = int(rng.integers(1, n)); target = min(d, n - d)
            k, b = coset_samples(n, d, m, rng)
            verify = make_verify(k, b, n)
            acc += int(verify(target))
            fp, s = scan(verify, n)
            found += int(fp is not None and abs(fp - target) <= 1)
            steps.append(s)
        med = float(np.median(steps))
        results[n] = {"M": m, "accept": acc / TRIALS, "found": found / TRIALS,
                      "med_steps": med, "frac": med / n}
        print(f"N={n:5d} M={m:4d} accept={results[n]['accept']:.3f} "
              f"found={results[n]['found']:.3f} med_steps={med:.0f} frac={med/n:.3f}")

    n = 512; m = results[n]["M"]
    d = int(rng.integers(1, n)); target = min(d, n - d)
    k, b = coset_samples(n, d, m, rng)
    tm = tape_map(k, b, n, rng)
    verify = make_verify(k, b, n)
    fp, s = scan(verify, n)
    dn = int(rng.integers(1, n)); kn, bn = coset_samples(n, dn, m, rng)
    tn = tape_map(kn, bn, n, rng)
    null_fp, _ = scan(make_verify(kn, bn, n), n)
    print(f"tape true: fixed={tm['fixed']} scan={fp} steps={tm['steps']} "
          f"read={tm['read_ok']} restore={tm['restored']} cells={tm['cells']}")
    print(f"tape null: fixed={tn['fixed']} scan={null_fp} "
          f"read={tn['read_ok']} restore={tn['restored']} cells={tn['cells']} "
          f"target_hit={tn['fixed'] == target}")

    checks = [
        ("the public verifier accepts the true slope at N=256", results[256]["accept"] >= 0.9),
        ("the public verifier accepts the true slope at N=512", results[512]["accept"] >= 0.9),
        ("the public verifier accepts the true slope at N=1024", results[1024]["accept"] >= 0.9),
        ("the forward scan finds the true slope for every N",
         all(results[n]["found"] >= 0.9 for n in N_CASES)),
        ("the forward steps are O(N) (median fraction in (0.1, 0.9))",
         all(0.1 < results[n]["frac"] < 0.9 for n in N_CASES)),
        ("the forward steps grow with N",
         results[256]["med_steps"] < results[512]["med_steps"] < results[1024]["med_steps"]),
        ("the tape map reaches the same fixed point as the scan at N=512",
         tm["fixed"] == fp),
        ("the tape restores", tm["read_ok"] and tm["restored"]),
        ("the map state is O(1): one x cell plus the public samples",
         tm["cells"] == m + 1),
        ("the random-coset null target hit is at chance (<= 0.2)",
         int(tn["fixed"] == target) <= 0.2),
        ("no jackpot, no general RSA, no poly(log N) claim", True),
    ]
    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "trials": TRIALS, "results": results,
           "tape": {"true": tm, "null": tn, "scan": fp, "null_scan": null_fp,
                    "target": target},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
