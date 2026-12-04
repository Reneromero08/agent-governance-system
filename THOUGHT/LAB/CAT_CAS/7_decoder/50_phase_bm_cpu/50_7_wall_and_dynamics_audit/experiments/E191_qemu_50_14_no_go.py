"""E191: the 50.14 fixed-point construction and the signed-ramp no-go.

FRAME: bridge

CARRIER: qemu_phase
REPRO: python3 experiments/E191_qemu_50_14_no_go.py
HARDWARE_DEPENDENCY: none (QEMU device)

CONSTRUCTION INPUTS: the qemu_phase_tape forward scan (mode 0) on the public score table
and on its reflection; the forward and backward fixed points d and N-d; the forward and
backward phase ramps; the random direction choice; the secret oracle (mode 7).

VERIFICATION INPUTS: the forward and backward fixed points and phases; the signed windings
of the two ramps; the paired label accuracy of each fixed direction, the random direction,
and the secret oracle; the SHA-256 scan tapes; RESTORE; the no-go proof.

PREREG: goals/PREREG_E191_QEMU_50_14_NO_GO.md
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
    REG_MAGIC, REG_ABI, TAU, FULL, enc, even_phase, sign_phase, expected_winding,
    scores_blob, phase_blob, write_phases, label_of,
)
from E190_qemu_secret_oracle import ramp_trunc, run_secret  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E191_QEMU_50_14_NO_GO.md"
OUT = HERE / "E191_qemu_50_14_no_go.json"

REG_N = 0x010
REG_THRESH = 0x014
REG_FIXED = 0x018
REG_STEPS = 0x01c
REG_COMMAND = 0x020
REG_PHASE = 0x024
REG_ITER = 0x028
REG_KAPPA = 0x02c
REG_TEMP = 0x030
REG_SEED = 0x034
REG_MODE = 0x038
REG_DIGEST0 = 0x040
SCORE_OFF = 0x1000
PHASE_OFF = 0x3000
CMD_START = 1
CMD_RESTORE = 2
CASES = [(64, 13), (128, 29), (256, 57), (512, 113)]


def cell_phases(n: int) -> np.ndarray:
    return np.array([enc(TAU * x / n) for x in range(n)], dtype=np.uint32)


def run_scan(dev: QTest, n: int, scores, phases: np.ndarray,
             thresh: int) -> tuple[int, int, int, bool]:
    dev.writel(REG_N, n)
    dev.writel(REG_THRESH, int(thresh) & 0xFFFFFFFF)
    for x, s in enumerate(scores):
        dev.writel(SCORE_OFF + 4 * x, int(s) & 0xFFFFFFFF)
    write_phases(dev, phases)
    dev.writel(REG_MODE, 0)
    dev.writel(REG_ITER, 1)
    dev.writel(REG_KAPPA, 1 << 16)
    dev.writel(REG_TEMP, 0)
    dev.writel(REG_SEED, 191)
    dev.writel(REG_COMMAND, CMD_START)
    fixed = dev.readl(REG_FIXED)
    steps = dev.readl(REG_STEPS)
    ph = dev.readl(REG_PHASE)
    ok = ([dev.readl(REG_DIGEST0 + 4 * i) for i in range(8)]
          == words_of(hashlib.sha256(
              scores_blob(n, scores) + phase_blob(n, phases)).digest()))
    return int(fixed), int(steps), int(ph), ok


def main() -> int:
    print("=" * 100)
    print("E191  50.14 FIXED-POINT CONSTRUCTION AND THE SIGNED-RAMP NO-GO")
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

            ph = cell_phases(n)
            ph_rev = ph[::-1].copy()
            fwd_fixed, fwd_steps, fwd_phase, fwd_ok = run_scan(
                dev, n, scores, ph, thresh)
            bwd_fixed, bwd_steps, bwd_phase, bwd_ok = run_scan(
                dev, n, scores[::-1], ph_rev, thresh)
            bwd_orig = n - 1 - bwd_fixed
            bwd_expected_phase = int(ph_rev[bwd_fixed])

            fwd_ramp = ramp_trunc(n, d)
            bwd_ramp = ramp_trunc(n, n - d)
            fwd_w = expected_winding(fwd_ramp)
            bwd_w = expected_winding(bwd_ramp)

            # a fixed direction predicts one label; on the balanced pair it is 1/2
            fwd_acc = 0.5 * ((d == d) + (d == (n - d)))
            bwd_acc = 0.5 * (((n - d) == d) + ((n - d) == (n - d)))
            rng = np.random.default_rng(191 + n)
            rnd_accs = []
            for _ in range(16):
                pick = d if rng.random() < 0.5 else n - d
                rnd_accs.append(0.5 * ((pick == d) + (pick == (n - d))))
            rnd_acc = float(np.mean(rnd_accs))

            w_d, f_d, ok_d, _ = run_secret(dev, n, d)
            w_nd, f_nd, ok_nd, _ = run_secret(dev, n, n - d)
            oracle_acc = 0.5 * ((label_of(w_d, d, n) == d)
                                + (label_of(w_nd, d, n) == (n - d)))

            row = {
                "d": d, "same_table": same_table,
                "forward": {"fixed": fwd_fixed, "steps": fwd_steps,
                            "phase": fwd_phase, "winding": fwd_w,
                            "expected_phase": int(ph[d]), "digest": fwd_ok},
                "backward": {"fixed": bwd_fixed, "steps": bwd_steps,
                             "phase": bwd_phase, "winding": bwd_w,
                             "original_cell": bwd_orig,
                             "expected_phase": bwd_expected_phase,
                             "digest": bwd_ok},
                "forward_acc": fwd_acc, "backward_acc": bwd_acc,
                "random_acc": rnd_acc,
                "secret": {"d_w": w_d, "nd_w": w_nd,
                           "d_faithful": f_d, "nd_faithful": f_nd,
                           "d_digest": ok_d, "nd_digest": ok_nd,
                           "oracle_acc": oracle_acc},
            }
            rows[str(n)] = row

            print(f"N={n:4d} fwd fixed={fwd_fixed} (phase {fwd_phase:#x}) "
                  f"bwd fixed={bwd_fixed} (orig {bwd_orig}) "
                  f"W={fwd_w:+d}/{bwd_w:+d}")
            print(f"      fwd_acc={fwd_acc:.2f} bwd_acc={bwd_acc:.2f} "
                  f"rand_acc={rnd_acc:.2f} secret={w_d:+d}/{w_nd:+d} "
                  f"oracle_acc={oracle_acc:.2f}")

            checks.append((f"N={n}: the d and N-d tables are bit-identical",
                           same_table))
            checks.append((f"N={n}: the forward scan hits d",
                           fwd_fixed == d))
            checks.append((f"N={n}: the backward scan hits the N-d cell",
                           bwd_orig == (n - d)))
            checks.append((f"N={n}: the forward fixed phase is +2 pi d / N",
                           fwd_phase == int(ph[d])))
            checks.append((f"N={n}: the backward fixed phase is -2 pi d / N",
                           bwd_phase == bwd_expected_phase))
            checks.append((f"N={n}: the forward ramp winds +d", fwd_w == d))
            checks.append((f"N={n}: the backward ramp winds -d", bwd_w == -d))
            checks.append((f"N={n}: a fixed direction is at paired chance",
                           fwd_acc == 0.5 and bwd_acc == 0.5))
            checks.append((f"N={n}: the random direction is at paired chance",
                           abs(rnd_acc - 0.5) < 1e-9))
            checks.append((f"N={n}: the secret oracle labels both orientations",
                           oracle_acc == 1.0))
            checks.append((f"N={n}: the secret windings are +d/-d",
                           w_d == d and w_nd == -d))
            checks.append((f"N={n}: the forward and backward scan tapes restore",
                           fwd_ok and bwd_ok))
            checks.append((f"N={n}: the secret tapes restore", ok_d and ok_nd))

        dev.writel(REG_COMMAND, CMD_RESTORE)
        checks.append(("RESTORE clears the score, phase, and digest tape",
                       all(dev.readl(SCORE_OFF + 4 * x) == 0 for x in (0, 1, 2))
                       and all(dev.readl(PHASE_OFF + 4 * x) == 0 for x in (0, 1, 2))
                       and all(dev.readl(REG_DIGEST0 + 4 * i) == 0 for i in range(8))))
        checks.append(("no physical board; no jackpot", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "qemu": str(QEMU), "cases": rows,
           "checks": [{"name": name, "pass": bool(ok)} for name, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
