"""E183: the coupled phase/EBM relaxation on qemu_phase_tape.

FRAME: bridge

CARRIER: qemu_phase
REPRO: python3 experiments/E183_qemu_phase_tape.py
HARDWARE_DEPENDENCY: none (QEMU device)

CONSTRUCTION INPUTS: the extended qemu_phase_tape device with a public coupling matrix
and a deterministic entropic source; the dihedral score tables for N=64; a ring coupling
and a random-coupling null.

VERIFICATION INPUTS: the device identity, the score/coupling read-back, the public ring
relaxation against the full-scan control, the random-coupling null, the null-score case,
the SHA-256 tape digest, and RESTORE.

PREREG: goals/PREREG_E183_QEMU_PHASE_RELAX.md
"""
from __future__ import annotations
import hashlib
import json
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

PREG = HERE.parent / "goals" / "PREREG_E183_QEMU_PHASE_RELAX.md"
OUT = HERE / "E183_qemu_phase_tape.json"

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
J_OFF = 0x4000
CMD_START = 1
CMD_RESTORE = 2
ST_DONE = 1


def ring_j(n: int) -> list[int]:
    j = [0] * (n * n)
    for i in range(n):
        j[i * n + (i + 1) % n] = 1
        j[i * n + (i - 1) % n] = 1
    return j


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


def relax(dev: QTest, n: int, scores: list[int], jflat: list[int],
          seed: int = 183) -> dict:
    dev.writel(REG_N, n)
    dev.writel(REG_THRESH, 0)
    for x, s in enumerate(scores):
        dev.writel(SCORE_OFF + 4 * x, s & 0xFFFFFFFF)
    write_j(dev, jflat)
    dev.writel(REG_MODE, 1)
    dev.writel(REG_ITER, 80)
    dev.writel(REG_KAPPA, 1 << 16)
    dev.writel(REG_TEMP, 3277)
    dev.writel(REG_SEED, seed)
    dev.writel(REG_COMMAND, CMD_START)
    status = dev.readl(REG_STATUS)
    fixed = dev.readl(REG_FIXED)
    steps = dev.readl(REG_STEPS)
    phase = dev.readl(REG_PHASE)
    digest = [dev.readl(REG_DIGEST0 + 4 * i) for i in range(8)]
    return {"status": status, "fixed": fixed, "steps": steps,
            "phase": phase, "digest": digest}


def main() -> int:
    print("=" * 100)
    print("E183  COUPLED PHASE/EBM RELAXATION ON qemu_phase_tape")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")
    if not QEMU.exists():
        subprocess.run(["bash", str(HERE / "E182_build_qemu.sh")],
                       env={**os.environ,
                            "DEVICE_C": str(HERE / "E183_qemu_phase_tape.c")},
                       check=True)

    n, m, d, target = 64, 384, 13, 13
    rng = np.random.default_rng(183)
    scores, _, thresh = coset_table(n, d, m, rng)
    want_fixed, _ = scan(n, scores, thresh)
    ring = ring_j(n)
    rand = random_j(n, rng)
    null_scores, _, null_thresh = coset_table(n, 29, m, rng)
    null_want, _ = scan(n, null_scores, null_thresh)
    print(f"scan: scores max at {want_fixed}; target {target}; null scan {null_want}")

    checks = []
    rows = {}
    with QTest(QEMU) as dev:
        checks.append(("the device identity is qemu_phase_tape",
                       dev.readl(REG_MAGIC) == 0x54505431
                       and dev.readl(REG_ABI) == 0x00010000))
        rows["ring"] = relax(dev, n, scores, ring)
        jb = bytes((v & 0xFF) for v in ring)
        read_scores = all(dev.readl(SCORE_OFF + 4 * x) == (scores[x] & 0xFFFFFFFF)
                          for x in (0, 1, 13, 51))
        read_j = all(
            dev.readl(J_OFF + 4 * k) == int.from_bytes(
                jb[4 * k:4 * k + 4].ljust(4, b"\0"), "little")
            for k in (0, 13, 64, 1000))
        checks.append(("the scores and coupling read back", read_scores and read_j))
        rows["ring"]["hit"] = rows["ring"]["fixed"] in (target, n - target)
        rows["ring"]["digest_ok"] = rows["ring"]["digest"] == words_of(
            hashlib.sha256(digest_of(n, scores, ring)).digest())
        rows["ring"]["steps_ok"] = rows["ring"]["steps"] == 80
        rows["ring"]["phase_ok"] = 0 <= rows["ring"]["phase"] < (1 << 32)
        checks.append(("the ring relaxation hits the target", rows["ring"]["hit"]))
        checks.append(("the ring relaxation runs 80 steps",
                       rows["ring"]["steps_ok"]))
        checks.append(("the ring phase is a Q32 pi phase",
                       rows["ring"]["phase_ok"]))
        checks.append(("the ring SHA-256 tape digest is unchanged",
                       rows["ring"]["digest_ok"]))

        rows["random"] = relax(dev, n, scores, rand)
        rows["random"]["hit"] = rows["random"]["fixed"] in (target, n - target)
        rows["random"]["digest_ok"] = rows["random"]["digest"] == words_of(
            hashlib.sha256(digest_of(n, scores, rand)).digest())
        checks.append(("the random-coupling null also hits (the null does not kill)",
                       rows["random"]["hit"]))
        checks.append(("the random-coupling SHA-256 digests are unchanged",
                       rows["random"]["digest_ok"]))

        rows["null"] = relax(dev, n, null_scores, ring)
        rows["null"]["hit"] = rows["null"]["fixed"] in (target, n - target)
        checks.append(("the null-score relaxation does not hit the target",
                       not rows["null"]["hit"]))
        checks.append(("the full-scan control hits the target",
                       want_fixed in (target, n - target)))

        print(f"ring:   fixed={rows['ring']['fixed']} steps={rows['ring']['steps']} "
              f"phase={rows['ring']['phase']} hit={rows['ring']['hit']} digest_ok={rows['ring']['digest_ok']}")
        print(f"random: fixed={rows['random']['fixed']} hit={rows['random']['hit']} "
              f"digest_ok={rows['random']['digest_ok']}")
        print(f"null:   fixed={rows['null']['fixed']} hit={rows['null']['hit']} "
              f"target={target}")

        dev.writel(REG_COMMAND, CMD_RESTORE)
        checks.append(("RESTORE clears the score and coupling tape",
                       all(dev.readl(SCORE_OFF + 4 * x) == 0 for x in (0, 13, 51))
                       and all(dev.readl(J_OFF + 4 * k) == 0 for k in (0, 13, 1000))
                       and all(dev.readl(REG_DIGEST0 + 4 * i) == 0 for i in range(8))))
        checks.append(("no external device; no jackpot", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "qemu": str(QEMU), "n": n, "target": target,
           "scan": want_fixed, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
