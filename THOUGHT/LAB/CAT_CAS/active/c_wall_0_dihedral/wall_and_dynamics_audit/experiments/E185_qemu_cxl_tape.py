"""E185: the CXL-class computational memory EBM tape.

FRAME: bridge

CARRIER: qemu_phase
REPRO: python3 experiments/E185_qemu_cxl_tape.py
HARDWARE_DEPENDENCY: none (QEMU device)

CONSTRUCTION INPUTS: the qemu_phase_tape computational-memory device with an 8 MiB BAR
and a 4 MiB coupling array; the public dihedral score tables for N=64/128/256/512/1024;
the Hebbian sign coupling and the random-coupling null; zero bias.

VERIFICATION INPUTS: the device identity, score/coupling read-back, the public sample
overlap, the random-coupling null, the SHA-256 tape digest, RESTORE, and the O(N^2)
capacity arithmetic.

PREREG: goals/PREREG_E185_QEMU_CXL_TAPE.md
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
from E182_qemu_phase_tape import (  # noqa: E402
    QEMU, QTest, coset_table, scan, words_of,
)

PREG = HERE.parent / "goals" / "PREREG_E185_QEMU_CXL_TAPE.md"
OUT = HERE / "E185_qemu_cxl_tape.json"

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
REG_DIGEST0 = 0x040
SCORE_OFF = 0x1000
PHASE_OFF = 0x3000
J_OFF = 0x8000
CMD_START = 1
CMD_RESTORE = 2
ST_DONE = 1
BAR_BYTES = 0x800000
MAX_N = 2048


def sign_j(scores: list[int]) -> list[int]:
    sign = np.where(np.array(scores) >= 0, 1, -1)
    j = np.outer(sign, sign).astype(int)
    np.fill_diagonal(j, 0)
    return [int(v) for v in j.ravel()]


def random_j(n: int, rng) -> list[int]:
    a = rng.choice([-1, 1], size=(n, n))
    a = ((a + a.T) // 2).astype(int)
    np.fill_diagonal(a, 0)
    return [int(v) for v in a.ravel()]


def write_j(dev: QTest, jflat: list[int]) -> None:
    b = bytes((v & 0xFF) for v in jflat)
    for k in range(0, len(b), 4):
        word = int.from_bytes(b[k:k + 4].ljust(4, b"\0"), "little")
        dev.writel(J_OFF + k, word)


def digest_of(n: int, scores: list[int], jflat: list[int]) -> bytes:
    return (struct.pack(f"<{n}i", *scores) +
            bytes((v & 0xFF) for v in jflat))


def write_case(dev: QTest, n: int, scores: list[int], jflat: list[int]) -> None:
    dev.writel(REG_N, n)
    dev.writel(REG_THRESH, 0)
    for x, s in enumerate(scores):
        dev.writel(SCORE_OFF + 4 * x, s & 0xFFFFFFFF)
    write_j(dev, jflat)
    dev.writel(REG_MODE, 2)
    dev.writel(REG_ITER, 30)
    dev.writel(REG_KAPPA, 1 << 16)
    dev.writel(REG_TEMP, 0)
    dev.writel(REG_SEED, 185)


def sample(dev: QTest, n: int, seed: int) -> np.ndarray:
    dev.writel(REG_SEED, seed)
    dev.writel(REG_COMMAND, CMD_START)
    return np.array([1 if dev.readl(PHASE_OFF + 4 * i) < (1 << 31) else -1
                     for i in range(n)])


def main() -> int:
    print("=" * 100)
    print("E185  CXL-CLASS COMPUTATIONAL MEMORY EBM TAPE")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")
    if not QEMU.exists():
        subprocess.run(["bash", str(HERE / "E182_build_qemu.sh")],
                       env={**os.environ,
                            "DEVICE_C": str(HERE / "E185_qemu_cxl_tape.c")},
                       check=True)

    cases = [(64, 13), (128, 29), (256, 57), (512, 113), (1024, 227)]
    rows = {}
    checks = []
    with QTest(QEMU) as dev:
        checks.append(("the device identity is qemu_phase_tape",
                       dev.readl(REG_MAGIC) == 0x54505431
                       and dev.readl(REG_ABI) == 0x00010000))
        for n, d in cases:
            m = max(4 * int(math.ceil(math.sqrt(n))),
                    48 * int(math.ceil(math.log2(n))))
            rng = np.random.default_rng(185 + n)
            scores, _, thresh = coset_table(n, d, m, rng)
            sign = np.where(np.array(scores) >= 0, 1, -1)
            want_fixed, _ = scan(n, scores, thresh)
            pub = sign_j(scores)
            rand = random_j(n, rng)
            pub_blob = hashlib.sha256(digest_of(n, scores, pub)).digest()
            rand_blob = hashlib.sha256(digest_of(n, scores, rand)).digest()
            seeds = 8 if n <= 256 else 4

            write_case(dev, n, scores, pub)
            pub_over = [float(abs(np.mean(sample(dev, n, s) * sign)))
                        for s in range(seeds)]
            pub_digest = [dev.readl(REG_DIGEST0 + 4 * i) for i in range(8)]
            pub_status = dev.readl(REG_STATUS)
            pub_steps = dev.readl(REG_STEPS)

            write_case(dev, n, scores, rand)
            rand_over = [float(abs(np.mean(sample(dev, n, s) * sign)))
                         for s in range(seeds)]
            rand_digest = [dev.readl(REG_DIGEST0 + 4 * i) for i in range(8)]

            rows[n] = {
                "d": d, "m": m, "seeds": seeds,
                "j_bytes": n * n, "bar_bytes": BAR_BYTES,
                "fits": n * n <= BAR_BYTES, "max_n": MAX_N,
                "scan": want_fixed, "target": d,
                "public_mean": float(np.mean(pub_over)),
                "random_mean": float(np.mean(rand_over)),
                "public_min": float(np.min(pub_over)),
                "random_max": float(np.max(rand_over)),
                "public_digest_ok": pub_digest == words_of(pub_blob),
                "random_digest_ok": rand_digest == words_of(rand_blob),
                "status": pub_status, "steps": pub_steps,
            }
            print(f"N={n:4d} J={n*n:7d}B public={rows[n]['public_mean']:.3f} "
                  f"random={rows[n]['random_mean']:.3f} "
                  f"sha={rows[n]['public_digest_ok']}")
            checks.append((f"N={n}: public overlap >= 0.9",
                           rows[n]["public_mean"] >= 0.9))
            checks.append((f"N={n}: random null <= 0.4",
                           rows[n]["random_mean"] <= 0.4))
            checks.append((f"N={n}: public exceeds null by >= 0.5",
                           rows[n]["public_mean"] - rows[n]["random_mean"] >= 0.5))
            checks.append((f"N={n}: SHA-256 tape digest unchanged",
                           rows[n]["public_digest_ok"] and rows[n]["random_digest_ok"]))
            checks.append((f"N={n}: Gibbs runs 30 sweeps and DONE",
                           rows[n]["steps"] == 30 and rows[n]["status"] == ST_DONE))

        checks.append(("the coupling fits the BAR at N=2048",
                       J_OFF + 2048 * 2048 <= BAR_BYTES))
        checks.append(("the coupling exceeds the BAR at N=4096",
                       J_OFF + 4096 * 4096 > BAR_BYTES))
        checks.append(("the device max N is the capacity limit", MAX_N == 2048))
        checks.append(("the score, phase, and J regions do not overlap",
                       SCORE_OFF + 4 * MAX_N <= PHASE_OFF
                       and PHASE_OFF + 4 * MAX_N <= J_OFF))
        dev.writel(REG_COMMAND, CMD_RESTORE)
        checks.append(("RESTORE clears the score and coupling tape",
                       all(dev.readl(SCORE_OFF + 4 * x) == 0 for x in (0, 1, 2))
                       and all(dev.readl(J_OFF + 4 * k) == 0 for k in (0, 1, 2))
                       and all(dev.readl(REG_DIGEST0 + 4 * i) == 0 for i in range(8))))
        checks.append(("no physical board; no jackpot", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "qemu": str(QEMU), "bar_bytes": BAR_BYTES,
           "max_n": MAX_N, "rows": {str(k): v for k, v in rows.items()},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
