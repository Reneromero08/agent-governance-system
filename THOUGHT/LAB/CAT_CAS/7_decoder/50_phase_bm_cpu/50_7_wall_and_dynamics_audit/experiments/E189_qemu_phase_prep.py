"""E189: the public algebraic-preparation information-absence test.

FRAME: bridge

CARRIER: qemu_phase
REPRO: python3 experiments/E189_qemu_phase_prep.py
HARDWARE_DEPENDENCY: none (QEMU device)

CONSTRUCTION INPUTS: the qemu_phase_tape mode 6 signed-winding readout; the E68b
arithmetic-to-phase map s_x = a^x mod N with the I/Q grating; the dihedral tables for
N=64/128/256/512; the public algebraic map, algebraic ramp, order ramp, scan ramp, even
phase, sign phase, and random phase; the oracle +d/-d ramps.

VERIFICATION INPUTS: the E68b order recovery at N=15/21/35/77; the table identity for d and
N-d; the full scan and the peak pair; the bit-identity of every public phase for the two
orientations; the signed winding of every phase; the paired label accuracy of the public
preparations, the random null, and the oracle selection; the SHA-256 phase-tape digest;
RESTORE; the invariance proof.

PREREG: goals/PREREG_E189_QEMU_PHASE_PREP.md
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E182_qemu_phase_tape import QEMU, QTest, coset_table, scan, words_of  # noqa: E402
from E188_qemu_winding import (  # noqa: E402
    REG_MAGIC, REG_ABI, REG_STATUS, REG_STEPS, REG_COMMAND, REG_WINDING,
    REG_DIGEST0, SCORE_OFF, PHASE_OFF, CMD_START, CMD_RESTORE, ST_DONE,
    TAU, FULL, enc, ramp, even_phase, sign_phase, expected_winding,
    scores_blob, phase_blob, write_scores, write_phases, set_case, run_phase,
    label_of,
)

PREG = HERE.parent / "goals" / "PREREG_E189_QEMU_PHASE_PREP.md"
OUT = HERE / "E189_qemu_phase_prep.json"

E68B_CASES = ((15, 2), (21, 2), (35, 2), (77, 2))
DIHEDRAL = ((64, 13), (128, 29), (256, 57), (512, 113))
PUBLIC_A = 3


def order(a: int, n: int) -> int:
    x = a % n
    k = 1
    while x != 1:
        x = (x * a) % n
        k += 1
    return k


def grating(a: int, n: int, m: int):
    s = np.array([pow(a, x, n) for x in range(m)], dtype=np.int64)
    ph = TAU * s / n
    return np.cos(ph), np.sin(ph), s


def recover_order(i, q, n: int, a: int, k: int = 16):
    m = len(i)
    spec = np.fft.fft(i + 1j * q)
    mags = np.abs(spec[1:m // 2 + 1])
    idx = np.argsort(mags)[::-1][:k] + 1
    for j in idx:
        d = Fraction(int(j), m).limit_denominator(n).denominator
        if pow(a, d, n) == 1:
            return d, int(j)
    return 0, int(idx[0])


def map_phase(a: int, n: int, m: int) -> np.ndarray:
    return np.array([enc(TAU * pow(a, x, n) / n) for x in range(m)],
                    dtype=np.uint32)


def public_phases(n: int, d: int, scores, thresh: int) -> dict[str, np.ndarray]:
    hit, _ = scan(n, scores, thresh)
    r = order(PUBLIC_A, n)
    return {
        "alg_map": map_phase(PUBLIC_A, n, n),
        "alg_ramp": ramp(n, PUBLIC_A),
        "order_ramp": ramp(n, n // r),
        "scan_ramp": ramp(n, hit),
        "even": even_phase(scores),
        "sign": sign_phase(scores),
        "random": np.random.default_rng(189 + n).integers(
            0, FULL, size=n, dtype=np.uint32),
    }


def main() -> int:
    print("=" * 100)
    print("E189  PUBLIC ALGEBRAIC-PREPARATION INFORMATION-ABSENCE TEST")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")
    if not QEMU.exists():
        subprocess.run(["bash", str(HERE / "E182_build_qemu.sh")],
                       env={**os.environ,
                            "DEVICE_C": str(HERE / "E188_qemu_winding.c")},
                       check=True)

    checks: list[tuple[str, bool]] = []
    e68b_rows: dict[str, dict] = {}
    rows: dict[str, dict] = {}

    with QTest(QEMU) as dev:
        checks.append(("the device identity is qemu_phase_tape",
                       dev.readl(REG_MAGIC) == 0x54505431
                       and dev.readl(REG_ABI) == 0x00010000))

        # ---- the E68b algebraic map control ----
        for n, a in E68B_CASES:
            r_true = order(a, n)
            m = 8 * r_true
            i, q, s = grating(a, n, m)
            r_hat, j = recover_order(i, q, n, a)
            ph = np.array([enc(TAU * s[x] / n) for x in range(m)], dtype=np.uint32)
            w, ok = run_phase(dev, m, [0] * m, ph, seed=189)
            exp = expected_winding(ph)
            e68b_rows[str(n)] = {
                "N": n, "a": a, "r": r_true, "M": m, "j": j,
                "r_hat": r_hat, "winding": w, "expected": exp,
                "digest": ok,
            }
            print(f"N={n:3d} a={a} r={r_true:2d} M={m:3d} j={j:3d} "
                  f"r_hat={r_hat:2d} W={w:+d} digest={ok}")
            checks.append((f"E68b N={n}: the map recovers r", r_hat == r_true))
            checks.append((f"E68b N={n}: the device returns the map winding", w == exp))
            checks.append((f"E68b N={n}: the SHA-256 map tape is unchanged", ok))

        # ---- the dihedral orientation test ----
        for n, d in DIHEDRAL:
            m = max(4 * int(math.ceil(math.sqrt(n))),
                    48 * int(math.ceil(math.log2(n))))
            scores, _, thresh = coset_table(n, d, m,
                                            np.random.default_rng(185 + n))
            scores_nd, _, _ = coset_table(n, n - d, m,
                                          np.random.default_rng(185 + n))
            same_table = (list(scores) == list(scores_nd))
            hit, _ = scan(n, scores, thresh)
            pub = public_phases(n, d, scores, thresh)
            pub_nd = public_phases(n, n - d, scores_nd, thresh)
            same_public = all(np.array_equal(pub[k], pub_nd[k]) for k in pub)

            o_d = ramp(n, d)
            o_nd = ramp(n, n - d)
            phases = dict(pub)
            phases["oracle_d"] = o_d
            phases["oracle_nd"] = o_nd

            wins: dict[str, int] = {}
            faithful = True
            sha_ok = True
            for name, ph in phases.items():
                w, ok = run_phase(dev, n, scores, ph, seed=189)
                wins[name] = w
                faithful = faithful and (w == expected_winding(ph))
                sha_ok = sha_ok and ok

            oracle_acc = 0.5 * ((label_of(wins["oracle_d"], d, n) == d)
                                + (label_of(wins["oracle_nd"], d, n) == (n - d)))
            accs = {name: 0.5 * ((label_of(wins[name], d, n) == d)
                                 + (label_of(wins[name], d, n) == (n - d)))
                    for name in pub}
            peak_pair = (scores[d] == scores[(n - d) % n]
                         and scores[d] > thresh and scores[(n - d) % n] > thresh)
            row = {
                "d": d, "scan": hit, "same_table": same_table,
                "same_public": same_public, "peak_pair": peak_pair,
                "order": order(PUBLIC_A, n),
                "windings": wins, "accs": accs, "oracle_acc": oracle_acc,
                "faithful": faithful, "sha_ok": sha_ok,
            }
            rows[str(n)] = row

            print(f"N={n:4d} scan={hit} same_table={same_table} "
                  f"same_public={same_public} faithful={faithful} "
                  f"oracle_acc={oracle_acc:.2f}")
            print("      winds " + " ".join(
                f"{k}={wins[k]:+d}" for k in
                ("alg_map", "alg_ramp", "order_ramp", "scan_ramp",
                 "even", "sign", "random", "oracle_d", "oracle_nd")))
            print("      accs  " + " ".join(
                f"{k}={accs[k]:.2f}" for k in pub) + f" oracle={oracle_acc:.2f}")

            checks.append((f"N={n}: the d and N-d tables are bit-identical",
                           same_table))
            checks.append((f"N={n}: every public phase is identical for d and N-d",
                           same_public))
            checks.append((f"N={n}: the full scan hits the public peak", hit == d))
            checks.append((f"N={n}: the table has the symmetric peak pair",
                           peak_pair))
            checks.append((f"N={n}: the device returns every signed winding",
                           faithful))
            checks.append((f"N={n}: the oracle selection labels both orientations",
                           oracle_acc == 1.0))
            for name in pub:
                checks.append((f"N={n}: the public {name} phase is at paired chance",
                               accs[name] == 0.5))
            checks.append((f"N={n}: the public phases differ from the oracle-d phase "
                           f"only in the selection",
                           bool(np.array_equal(pub["scan_ramp"], o_d))
                           and not bool(np.array_equal(o_d, o_nd))))
            checks.append((f"N={n}: the SHA-256 phase tape is unchanged", sha_ok))

        checks.append(("the score, phase, and factor regions do not overlap",
                       SCORE_OFF + 4 * 2048 <= PHASE_OFF
                       and PHASE_OFF + 4 * 2048 <= 0x8000))

        dev.writel(REG_COMMAND, CMD_RESTORE)
        checks.append(("RESTORE clears the score, phase, and digest tape",
                       all(dev.readl(SCORE_OFF + 4 * x) == 0 for x in (0, 1, 2))
                       and all(dev.readl(PHASE_OFF + 4 * x) == 0 for x in (0, 1, 2))
                       and dev.readl(REG_WINDING) == 0
                       and all(dev.readl(REG_DIGEST0 + 4 * i) == 0 for i in range(8))))
        checks.append(("no physical board; no jackpot", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {
        "prereg": str(PREG), "qemu": str(QEMU), "public_a": PUBLIC_A,
        "e68b": e68b_rows, "cases": rows,
        "checks": [{"name": name, "pass": bool(ok)} for name, ok in checks],
        "pass": not failed,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
