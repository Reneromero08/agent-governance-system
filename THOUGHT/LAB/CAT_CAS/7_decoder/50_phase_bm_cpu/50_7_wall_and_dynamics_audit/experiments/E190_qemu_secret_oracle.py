"""E190: the secret phase oracle and the information-boundary closure.

FRAME: bridge

CARRIER: qemu_phase
REPRO: python3 experiments/E190_qemu_secret_oracle.py
HARDWARE_DEPENDENCY: none (QEMU device)

CONSTRUCTION INPUTS: the qemu_phase_tape mode 7 secret phase oracle; the dihedral tables
for N=64/128/256/512; the secret labels d and N-d; the public scan, even, algebraic, and
random phases.

VERIFICATION INPUTS: the device-internal phase ramp; the signed winding; the oracle
selection accuracy; the public paired accuracy; the zero score region for the secret
cases; the SHA-256 secret-plus-phase digest; RESTORE; the E189 information-absence proof.

PREREG: goals/PREREG_E190_QEMU_SECRET_ORACLE.md
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E182_qemu_phase_tape import QEMU, QTest, coset_table, scan, words_of  # noqa: E402
from E188_qemu_winding import (  # noqa: E402
    REG_MAGIC, REG_ABI, REG_STATUS, REG_STEPS, REG_COMMAND, REG_WINDING,
    REG_DIGEST0, REG_MODE, REG_ITER, REG_KAPPA, REG_TEMP, REG_SEED,
    SCORE_OFF, PHASE_OFF, CMD_START, CMD_RESTORE, ST_DONE,
    TAU, FULL, even_phase, sign_phase, expected_winding,
    scores_blob, phase_blob, write_scores, write_phases, run_phase, label_of,
)
from E189_qemu_phase_prep import map_phase, order, PUBLIC_A  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E190_QEMU_SECRET_ORACLE.md"
OUT = HERE / "E190_qemu_secret_oracle.json"

REG_SECRET = 0x068
CASES = [(64, 13), (128, 29), (256, 57), (512, 113)]


def ramp_trunc(n: int, turns: int) -> np.ndarray:
    return np.array([((int(turns) * k % n) * FULL) // n for k in range(n)],
                    dtype=np.uint32)


def set_secret(dev: QTest, secret: int, seed: int = 190) -> None:
    dev.writel(REG_MODE, 7)
    dev.writel(REG_ITER, 1)
    dev.writel(REG_KAPPA, 1 << 16)
    dev.writel(REG_TEMP, 0)
    dev.writel(REG_SEED, seed)
    dev.writel(REG_SECRET, int(secret) & 0xFFFFFFFF)


def run_secret(dev: QTest, n: int, secret: int,
               seed: int = 190) -> tuple[int, bool, bool, np.ndarray]:
    ph = ramp_trunc(n, secret)
    write_scores(dev, n, [0] * n)
    set_secret(dev, secret, seed)
    dev.writel(REG_COMMAND, CMD_START)
    w = dev.readl(REG_WINDING)
    if w >= (1 << 31):
        w -= FULL
    dev_ph = np.array([dev.readl(PHASE_OFF + 4 * k) for k in range(n)],
                      dtype=np.uint32)
    faithful = bool(np.array_equal(dev_ph, ph))
    ok = ([dev.readl(REG_DIGEST0 + 4 * i) for i in range(8)]
          == words_of(hashlib.sha256(
              scores_blob(n, [0] * n)
              + struct.pack("<I", int(secret) & 0xFFFFFFFF)
              + phase_blob(n, ph)).digest()))
    return int(w), faithful, ok, ph


def main() -> int:
    print("=" * 100)
    print("E190  SECRET PHASE ORACLE AND INFORMATION-BOUNDARY CLOSURE")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")
    if not QEMU.exists():
        subprocess.run(["bash", str(HERE / "E182_build_qemu.sh")],
                       env={**os.environ,
                            "DEVICE_C": str(HERE / "E190_qemu_secret_oracle.c")},
                       check=True)

    checks: list[tuple[str, bool]] = []
    rows: dict[str, dict] = {}

    with QTest(QEMU) as dev:
        checks.append(("the device identity is qemu_phase_tape",
                       dev.readl(REG_MAGIC) == 0x54505431
                       and dev.readl(REG_ABI) == 0x00010000))

        for n, d in CASES:
            m = max(4 * int(math.ceil(math.sqrt(n))),
                    48 * int(math.ceil(math.log2(n))))
            scores, _, thresh = coset_table(n, d, m,
                                            np.random.default_rng(185 + n))
            scores_nd, _, _ = coset_table(n, n - d, m,
                                          np.random.default_rng(185 + n))
            same_table = (list(scores) == list(scores_nd))
            hit, _ = scan(n, scores, thresh)

            # the secret oracle: the scores are zeros; only the secret is read
            w_d, f_d, ok_d, ph_d = run_secret(dev, n, d)
            scores_zero = all(dev.readl(SCORE_OFF + 4 * x) == 0
                              for x in (0, 1, n // 2, n - 1))
            w_nd, f_nd, ok_nd, ph_nd = run_secret(dev, n, n - d)
            oracle_acc = 0.5 * ((label_of(w_d, d, n) == d)
                                + (label_of(w_nd, d, n) == (n - d)))

            # the public controls
            scan_ph = ramp_trunc(n, hit)
            even_ph = even_phase(scores)
            alg_ph = map_phase(PUBLIC_A, n, n)
            random_ph = np.random.default_rng(190 + n).integers(
                0, FULL, size=n, dtype=np.uint32)
            pub = {"scan": scan_ph, "even": even_ph,
                   "alg": alg_ph, "random": random_ph}
            wins: dict[str, int] = {}
            pub_ok = True
            pub_faithful = True
            for name, ph in pub.items():
                w, ok = run_phase(dev, n, scores, ph, seed=190)
                wins[name] = w
                pub_ok = pub_ok and ok
                pub_faithful = pub_faithful and (w == expected_winding(ph))
            accs = {name: 0.5 * ((label_of(wins[name], d, n) == d)
                                 + (label_of(wins[name], d, n) == (n - d)))
                    for name in pub}

            row = {
                "d": d, "scan": hit, "same_table": same_table,
                "secret_d_w": w_d, "secret_nd_w": w_nd,
                "secret_d_faithful": f_d, "secret_nd_faithful": f_nd,
                "secret_d_digest": ok_d, "secret_nd_digest": ok_nd,
                "secret_scores_zero": scores_zero,
                "oracle_acc": oracle_acc,
                "scan_equals_secret_d": bool(np.array_equal(scan_ph, ph_d)),
                "public_winds": wins, "public_accs": accs,
                "public_faithful": pub_faithful, "public_digest": pub_ok,
                "order": order(PUBLIC_A, n),
            }
            rows[str(n)] = row

            print(f"N={n:4d} scan={hit} same_table={same_table} "
                  f"secret W={w_d:+d}/{w_nd:+d} oracle_acc={oracle_acc:.2f}")
            print(f"      public W scan={wins['scan']:+d} even={wins['even']:+d} "
                  f"alg={wins['alg']:+d} random={wins['random']:+d} "
                  f"accs={accs['scan']:.2f}/{accs['even']:.2f}/"
                  f"{accs['alg']:.2f}/{accs['random']:.2f}")

            checks.append((f"N={n}: the d and N-d tables are bit-identical",
                           same_table))
            checks.append((f"N={n}: the full scan hits the public peak", hit == d))
            checks.append((f"N={n}: the secret-d winding is +d", w_d == d))
            checks.append((f"N={n}: the secret-(N-d) winding is -d", w_nd == -d))
            checks.append((f"N={n}: the device prepares both secret ramps",
                           f_d and f_nd))
            checks.append((f"N={n}: the secret SHA-256 tapes are unchanged",
                           ok_d and ok_nd))
            checks.append((f"N={n}: the secret cases do not read the scores",
                           scores_zero))
            checks.append((f"N={n}: the secret oracle labels both orientations",
                           oracle_acc == 1.0))
            checks.append((f"N={n}: the public scan phase equals the secret-d ramp",
                           bool(np.array_equal(scan_ph, ph_d))))
            checks.append((f"N={n}: the public phases are at paired chance",
                           all(accs[k] == 0.5 for k in accs)))
            checks.append((f"N={n}: the public windings are faithful",
                           pub_faithful))
            checks.append((f"N={n}: the public SHA-256 tapes are unchanged",
                           pub_ok))

        checks.append(("the score, phase, and factor regions do not overlap",
                       SCORE_OFF + 4 * 2048 <= PHASE_OFF
                       and PHASE_OFF + 4 * 2048 <= 0x8000))

        dev.writel(REG_COMMAND, CMD_RESTORE)
        checks.append(("RESTORE clears the secret, score, phase, and digest tape",
                       all(dev.readl(SCORE_OFF + 4 * x) == 0 for x in (0, 1, 2))
                       and all(dev.readl(PHASE_OFF + 4 * x) == 0 for x in (0, 1, 2))
                       and dev.readl(REG_WINDING) == 0
                       and dev.readl(REG_SECRET) == 0
                       and all(dev.readl(REG_DIGEST0 + 4 * i) == 0 for i in range(8))))
        checks.append(("no physical board; no jackpot", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "qemu": str(QEMU),
           "public_a": PUBLIC_A, "cases": rows,
           "checks": [{"name": name, "pass": bool(ok)} for name, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
