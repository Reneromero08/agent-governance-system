"""E55: the catalytic side-channel accumulator.

FRAME: bridge

CONSTRUCTION INPUTS: the instance, the timing channel of E54, and the E23 catalytic
tape (integer phases mod 2^64).

VERIFICATION INPUTS: the bits read back, the Coppersmith factor, the tape digest before
and after each bit, and Gamma.

THE ACCUMULATOR. The E54 attack recovers the top bits of p from the timing channel. The
bits are written to the E23 tape one at a time; the tape is read; the bit is uncomputed;
the digest returns to the initial state after every query. One tape is prepared once and
reused across the instances.

GAMMA. The classical path-work is the scanner's d = r_p (the number of gcd steps to find
the factor). The native work is the side-channel queries (the paired reference doubles
them) plus the tape operations (write, read, uncompute). Gamma = d / native.
"""
from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path

import numpy as np

from E23_catalytic_tape import dirty_tape, run as tape_run, tape_digest, uncompute
from E50_resonant_shatter import scan
from E51_structured import gen
from E54_timing_leak import attack, build, calibrate, queries_for, run as timing_run

HERE = Path(__file__).resolve().parent
BITS = (40, 48, 56)
REPS = 8
CAL = 1000


def main():
    build()
    print("=" * 78)
    print("E55  THE CATALYTIC SIDE-CHANNEL ACCUMULATOR")
    print("=" * 78)
    rng = np.random.default_rng(20261204)
    tape = dirty_tape(64, rng)
    initial = tape_digest(tape)
    print(f"  tape prepared, digest {initial[:24]}")
    rows, checks = [], []
    print(f"\n{'bits':>5} {'eps':>7} {'Q':>5} {'true':>6} {'tape':>6} {'factor':>7}"
          f" {'restored':>9} {'d':>10} {'Gamma':>9}")
    for bits in BITS:
        n_mod, p, q = gen(bits)
        n_known = bits // 4 + 8
        shift = bits // 2 - n_known
        base = random.randrange(2, n_mod)
        c0 = timing_run(n_mod, base, 0, 1, CAL, REPS)
        c1 = timing_run(n_mod, base, 1, 1, CAL, REPS)
        thr, eps = calibrate(c0, c1)
        delta = statistics.mean(c1) - statistics.mean(c0)
        q_count = queries_for(n_known, eps) or 200
        success, bits_rec = attack(n_mod, p, n_known, shift, thr, 1,
                                   q_count, REPS, base, delta)

        restored = True
        read_ok = True
        for i, bit in enumerate(bits_rec):
            before = tape_digest(tape)
            cell0 = int(tape[i])
            program = [(i, int(bit))]
            tape_run(tape, program)
            read = (int(tape[i]) - cell0) % 2
            uncompute(tape, program)
            restored = restored and (tape_digest(tape) == before)
            read_ok = read_ok and (read == bit)

        true_bits = [(p >> (shift + n_known - 1 - i)) & 1 for i in range(n_known)]
        bits_match = (list(bits_rec) == true_bits)
        factor, d = scan(n_mod)
        native = 2 * q_count * n_known + 3 * n_known
        gamma = d / native
        print(f"{bits:>5} {eps:>7.3f} {q_count:>5} {bits_match!s:>6}"
              f" {read_ok!s:>6} {success!s:>7} {restored!s:>9} {d:>10} {gamma:>9.1f}")
        rows.append({"bits": bits, "eps": eps, "queries": q_count,
                     "bits_match": bits_match, "bits_read": read_ok,
                     "factor": success, "restored": restored, "d": d,
                     "native": native, "gamma": gamma})
        checks.append((f"{bits}-bit: the bits read back", read_ok))
        checks.append((f"{bits}-bit: the attack bits match the true p bits",
                       bits_match))
        checks.append((f"{bits}-bit: the Coppersmith factors", success))
        checks.append((f"{bits}-bit: the tape restores after every bit", restored))
        checks.append((f"{bits}-bit: Gamma > 1", gamma > 1.0))

    # constant-time null on the last instance: no leak, no break
    n_null, p_null, _ = gen(BITS[-1])
    c0 = timing_run(n_null, base, 0, 0, CAL, REPS)
    c1 = timing_run(n_null, base, 1, 0, CAL, REPS)
    nthr, neps = calibrate(c0, c1)
    ndelta = statistics.mean(c1) - statistics.mean(c0)
    nsuccess, nbits = attack(n_null, p_null, BITS[-1] // 4 + 8,
                             BITS[-1] // 2 - (BITS[-1] // 4 + 8),
                             nthr, 0, 200, REPS, base, ndelta)
    n_restored = True
    for i, bit in enumerate(nbits):
        before = tape_digest(tape)
        cell0 = int(tape[i])
        tape_run(tape, [(i, int(bit))])
        uncompute(tape, [(i, int(bit))])
        n_restored = n_restored and (tape_digest(tape) == before)
    print(f"\n  constant-time null: eps={neps:.3f} factor={nsuccess} "
          f"restored={n_restored}")
    checks.append(("the constant-time null does not factor", not nsuccess))
    checks.append(("the null still restores the tape", n_restored))

    gammas = [r["gamma"] for r in rows]
    growth = gammas[-1] / gammas[0]
    print(f"\n[2] Gamma")
    print(f"    values       {[round(g, 1) for g in gammas]}")
    print(f"    growth 56/40 {growth:.0f}x")
    print(f"    the classical work is the scanner's d; the native work is the")
    print(f"    queries plus the tape. the tape restores after every bit.")
    checks.append(("Gamma grows with the instance", growth > 2.0))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the side-channel bits accumulate on the catalytic tape, the probe")
        print("  restores bit-exactly, and Gamma grows. conditional on the leak.")
    print("=" * 78)

    out = {"rows": rows, "gamma_growth": growth, "null": {"eps": neps,
           "factor": nsuccess, "restored": n_restored},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E55_accumulator.json").write_text(json.dumps(out, indent=2))
    print("wrote E55_accumulator.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
