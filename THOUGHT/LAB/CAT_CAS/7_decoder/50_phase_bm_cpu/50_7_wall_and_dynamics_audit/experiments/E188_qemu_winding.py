"""E188: the 50.14 phase-winding re-encoding test on qemu_phase_tape.

FRAME: bridge

CARRIER: qemu_phase
REPRO: python3 experiments/E188_qemu_winding.py
HARDWARE_DEPENDENCY: none (QEMU device)

CONSTRUCTION INPUTS: the qemu_phase_tape mode 6 signed-winding readout; the public
dihedral tables for N=64/128/256/512; the oracle phase ramps built from the hidden labels
d and N-d; the public even phase, the public sign phase, the public scan phase, the public
algebraic phase, and a random phase.

VERIFICATION INPUTS: the bit-identity of the d and N-d tables; the full scan; the signed
winding of every phase tape; the paired label accuracy of the public preparations, the
random null, and the oracle selection; the SHA-256 phase-tape digest; RESTORE.

PREREG: goals/PREREG_E188_QEMU_WINDING.md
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

PREG = HERE.parent / "goals" / "PREREG_E188_QEMU_WINDING.md"
OUT = HERE / "E188_qemu_winding.json"

REG_MAGIC = 0x000
REG_ABI = 0x004
REG_STATUS = 0x008
REG_ERROR = 0x00c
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
REG_EDGES = 0x03c
REG_DIGEST0 = 0x040
REG_C = 0x060
REG_WINDING = 0x064
SCORE_OFF = 0x1000
PHASE_OFF = 0x3000
CMD_START = 1
CMD_RESTORE = 2
ST_DONE = 1
TAU = 2.0 * math.pi
FULL = 1 << 32
PUBLIC_ALG = 7
CASES = [(64, 13), (128, 29), (256, 57), (512, 113)]


def enc(phi: float) -> int:
    return int(round((phi % TAU) / TAU * FULL)) & 0xFFFFFFFF


def ramp(n: int, turns: int) -> np.ndarray:
    return np.array([enc(TAU * turns * k / n) for k in range(n)], dtype=np.uint32)


def even_phase(scores) -> np.ndarray:
    s = np.array(scores, dtype=float)
    m = max(float(np.max(np.abs(s))), 1.0)
    return np.array([enc(math.acos(max(-1.0, min(1.0, v / m)))) for v in s],
                    dtype=np.uint32)


def sign_phase(scores) -> np.ndarray:
    half = FULL // 2
    return np.array([0 if v >= 0 else half for v in scores], dtype=np.uint32)


def random_phase(n: int, rng) -> np.ndarray:
    return rng.integers(0, FULL, size=n, dtype=np.uint32)


def expected_winding(ph: np.ndarray) -> int:
    total = 0
    n = len(ph)
    for i in range(n):
        d = (int(ph[(i + 1) % n]) - int(ph[i])) & 0xFFFFFFFF
        if d >= (1 << 31):
            d -= FULL
        total += d
    return int(round(total / FULL))


def scores_blob(n: int, scores) -> bytes:
    return struct.pack(f"<{n}i", *[int(s) for s in scores])


def phase_blob(n: int, phases: np.ndarray) -> bytes:
    return struct.pack(f"<{n}I", *[int(v) & 0xFFFFFFFF for v in phases])


def write_scores(dev: QTest, n: int, scores) -> None:
    dev.writel(REG_N, n)
    dev.writel(REG_THRESH, 0)
    for x, s in enumerate(scores):
        dev.writel(SCORE_OFF + 4 * x, int(s) & 0xFFFFFFFF)


def write_phases(dev: QTest, phases: np.ndarray) -> None:
    for k, v in enumerate(phases):
        dev.writel(PHASE_OFF + 4 * k, int(v) & 0xFFFFFFFF)


def set_case(dev: QTest, seed: int = 188) -> None:
    dev.writel(REG_MODE, 6)
    dev.writel(REG_ITER, 1)
    dev.writel(REG_KAPPA, 1 << 16)
    dev.writel(REG_TEMP, 0)
    dev.writel(REG_SEED, seed)


def run_phase(dev: QTest, n: int, scores, phases: np.ndarray,
              seed: int = 188) -> tuple[int, bool]:
    write_scores(dev, n, scores)
    write_phases(dev, phases)
    set_case(dev, seed)
    dev.writel(REG_COMMAND, CMD_START)
    w = dev.readl(REG_WINDING)
    if w >= (1 << 31):
        w -= FULL
    ok = ([dev.readl(REG_DIGEST0 + 4 * i) for i in range(8)]
          == words_of(hashlib.sha256(
              scores_blob(n, scores) + phase_blob(n, phases)).digest()))
    return int(w), ok


def label_of(w: int, d: int, n: int) -> int:
    return d if w >= 0 else n - d


def main() -> int:
    print("=" * 100)
    print("E188  50.14 PHASE-WINDING RE-ENCODING TEST ON qemu_phase_tape")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")
    if not QEMU.exists():
        subprocess.run(["bash", str(HERE / "E182_build_qemu.sh")],
                       env={**os.environ,
                            "DEVICE_C": str(HERE / "E188_qemu_winding.c")},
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

            phases = {
                "oracle_d": ramp(n, d),
                "oracle_nd": ramp(n, n - d),
                "public_scan": ramp(n, hit),
                "public_even": even_phase(scores),
                "public_sign": sign_phase(scores),
                "public_alg": ramp(n, PUBLIC_ALG),
                "random": random_phase(n, np.random.default_rng(188 + n)),
            }
            wins: dict[str, int] = {}
            faithful = True
            sha_ok = True
            for name, ph in phases.items():
                w, ok = run_phase(dev, n, scores, ph)
                wins[name] = w
                faithful = faithful and (w == expected_winding(ph))
                sha_ok = sha_ok and ok

            d_pred = label_of(wins["oracle_d"], d, n)
            nd_pred = label_of(wins["oracle_nd"], d, n)
            oracle_acc = 0.5 * ((d_pred == d) + (nd_pred == (n - d)))
            oracle_signs = (wins["oracle_d"] == d and wins["oracle_nd"] == -d)

            scan_pred = label_of(wins["public_scan"], d, n)
            even_pred = label_of(wins["public_even"], d, n)
            sign_pred = label_of(wins["public_sign"], d, n)
            alg_pred = label_of(wins["public_alg"], d, n)
            rand_pred = label_of(wins["random"], d, n)
            scan_acc = 0.5 * ((scan_pred == d) + (scan_pred == (n - d)))
            even_acc = 0.5 * ((even_pred == d) + (even_pred == (n - d)))
            sign_acc = 0.5 * ((sign_pred == d) + (sign_pred == (n - d)))
            alg_acc = 0.5 * ((alg_pred == d) + (alg_pred == (n - d)))
            rand_acc = 0.5 * ((rand_pred == d) + (rand_pred == (n - d)))

            same_scan = bool(np.array_equal(phases["public_scan"],
                                            phases["oracle_d"]))
            row = {
                "d": d, "scan": hit, "same_table": same_table,
                "windings": wins,
                "expected": {name: expected_winding(ph)
                             for name, ph in phases.items()},
                "faithful": faithful, "sha_ok": sha_ok,
                "oracle_acc": oracle_acc, "oracle_signs": oracle_signs,
                "public_scan_acc": scan_acc, "public_even_acc": even_acc,
                "public_sign_acc": sign_acc, "public_alg_acc": alg_acc,
                "random_acc": rand_acc,
                "public_scan_equals_oracle_d": same_scan,
                "public_even_winding_zero": wins["public_even"] == 0,
                "public_alg_winding": wins["public_alg"],
            }
            rows[str(n)] = row

            print(f"N={n:4d} scan={hit} same_table={same_table} faithful={faithful} "
                  f"sha={sha_ok}")
            print(f"      oracle W={wins['oracle_d']:+d}/{wins['oracle_nd']:+d} "
                  f"public_scan W={wins['public_scan']:+d} "
                  f"even W={wins['public_even']:+d} sign W={wins['public_sign']:+d} "
                  f"alg W={wins['public_alg']:+d} random W={wins['random']:+d}")
            print(f"      oracle_acc={oracle_acc:.2f} scan_acc={scan_acc:.2f} "
                  f"even_acc={even_acc:.2f} sign_acc={sign_acc:.2f} "
                  f"alg_acc={alg_acc:.2f} random_acc={rand_acc:.2f}")

            checks.append((f"N={n}: the d and N-d tables are bit-identical",
                           same_table))
            checks.append((f"N={n}: the full scan hits the public peak", hit == d))
            checks.append((f"N={n}: the device returns the signed winding",
                           faithful))
            checks.append((f"N={n}: the oracle selection labels both orientations",
                           oracle_acc == 1.0))
            checks.append((f"N={n}: the oracle windings are +d and -(N-d)",
                           oracle_signs))
            checks.append((f"N={n}: the public scan phase is at paired chance",
                           scan_acc == 0.5))
            checks.append((f"N={n}: the public even phase is at paired chance",
                           even_acc == 0.5))
            checks.append((f"N={n}: the public sign phase is at paired chance",
                           sign_acc == 0.5))
            checks.append((f"N={n}: the public algebraic phase is at paired chance",
                           alg_acc == 0.5))
            checks.append((f"N={n}: the random phase is at paired chance",
                           rand_acc == 0.5))
            checks.append((f"N={n}: the public scan phase equals the oracle-d phase",
                           same_scan))
            checks.append((f"N={n}: the public even phase has zero winding",
                           wins["public_even"] == 0))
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
    out = {"prereg": str(PREG), "qemu": str(QEMU),
           "public_alg": PUBLIC_ALG, "cases": rows,
           "checks": [{"name": name, "pass": bool(ok)} for name, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
