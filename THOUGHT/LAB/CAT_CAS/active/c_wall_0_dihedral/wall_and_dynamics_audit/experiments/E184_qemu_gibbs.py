"""E184: the weak-bias EBM on qemu_phase_tape.

FRAME: bridge

CARRIER: qemu_phase
REPRO: python3 experiments/E184_qemu_gibbs.py
HARDWARE_DEPENDENCY: none (QEMU device)

CONSTRUCTION INPUTS: the qemu_phase_tape device with the Gibbs EBM mode; the public
dihedral score table for N=64; a Hebbian signed coupling from the public score signs;
a random-coupling null; zero bias; the seeded entropic source.

VERIFICATION INPUTS: the device identity, score/coupling read-back, the public EBM
sample overlap, the random-coupling null, the SHA-256 tape digest, and RESTORE.

PREREG: goals/PREREG_E184_QEMU_GIBBS.md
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

PREG = HERE.parent / "goals" / "PREREG_E184_QEMU_GIBBS.md"
OUT = HERE / "E184_qemu_gibbs.json"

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
PHASE_OFF = 0x2000
J_OFF = 0x4000
CMD_START = 1
CMD_RESTORE = 2
ST_DONE = 1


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
    dev.writel(REG_SEED, 184)


def sample(dev: QTest, n: int, seed: int) -> np.ndarray:
    dev.writel(REG_SEED, seed)
    dev.writel(REG_COMMAND, CMD_START)
    return np.array([1 if dev.readl(PHASE_OFF + 4 * i) < (1 << 31) else -1
                     for i in range(n)])


def main() -> int:
    print("=" * 100)
    print("E184  WEAK-BIAS EBM ON qemu_phase_tape")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")
    if not QEMU.exists():
        subprocess.run(["bash", str(HERE / "E182_build_qemu.sh")],
                       env={**os.environ,
                            "DEVICE_C": str(HERE / "E184_qemu_gibbs.c")},
                       check=True)

    n, m, d, target = 64, 384, 13, 13
    rng = np.random.default_rng(184)
    scores, _, thresh = coset_table(n, d, m, rng)
    sign = np.where(np.array(scores) >= 0, 1, -1)
    want_fixed, _ = scan(n, scores, thresh)
    pub = sign_j(scores)
    rand = random_j(n, rng)
    pub_blob = hashlib.sha256(digest_of(n, scores, pub)).digest()
    rand_blob = hashlib.sha256(digest_of(n, scores, rand)).digest()
    print(f"scan: scores max at {want_fixed}; target {target}")

    checks = []
    rows = {}
    with QTest(QEMU) as dev:
        checks.append(("the device identity is qemu_phase_tape",
                       dev.readl(REG_MAGIC) == 0x54505431
                       and dev.readl(REG_ABI) == 0x00010000))
        write_case(dev, n, scores, pub)
        jb = bytes((v & 0xFF) for v in pub)
        read_scores = all(dev.readl(SCORE_OFF + 4 * x) == (scores[x] & 0xFFFFFFFF)
                          for x in (0, 1, 13, 51))
        read_j = all(dev.readl(J_OFF + 4 * k) == int.from_bytes(
            jb[4 * k:4 * k + 4].ljust(4, b"\0"), "little")
            for k in (0, 13, 64, 1000))
        checks.append(("the scores and coupling read back", read_scores and read_j))

        pub_over = []
        for seed in range(8):
            x = sample(dev, n, seed)
            pub_over.append(float(abs(np.mean(x * sign))))
        pub_digest = [dev.readl(REG_DIGEST0 + 4 * i) for i in range(8)]
        rows["public"] = {
            "overlaps": pub_over, "mean": float(np.mean(pub_over)),
            "min": float(np.min(pub_over)), "max": float(np.max(pub_over)),
            "status": dev.readl(REG_STATUS), "steps": dev.readl(REG_STEPS),
            "digest_ok": pub_digest == words_of(pub_blob),
        }
        checks.append(("the public EBM sample overlap is >= 0.9",
                       rows["public"]["mean"] >= 0.9))
        checks.append(("the public EBM runs 30 sweeps and DONE",
                       rows["public"]["steps"] == 30
                       and rows["public"]["status"] == ST_DONE))
        checks.append(("the public SHA-256 tape digest is unchanged",
                       rows["public"]["digest_ok"]))

        write_case(dev, n, scores, rand)
        rand_over = []
        for seed in range(8):
            x = sample(dev, n, seed)
            rand_over.append(float(abs(np.mean(x * sign))))
        rand_digest = [dev.readl(REG_DIGEST0 + 4 * i) for i in range(8)]
        rows["random"] = {
            "overlaps": rand_over, "mean": float(np.mean(rand_over)),
            "min": float(np.min(rand_over)), "max": float(np.max(rand_over)),
            "digest_ok": rand_digest == words_of(rand_blob),
        }
        checks.append(("the random-coupling null overlap is <= 0.4",
                       rows["random"]["mean"] <= 0.4))
        checks.append(("the public overlap exceeds the null by >= 0.5",
                       rows["public"]["mean"] - rows["random"]["mean"] >= 0.5))
        checks.append(("the random-coupling SHA-256 tape digest is unchanged",
                       rows["random"]["digest_ok"]))
        checks.append(("the full-scan control hits the target",
                       want_fixed in (target, n - target)))

        print(f"public overlaps {[round(v, 3) for v in pub_over]} mean={rows['public']['mean']:.3f}")
        print(f"random overlaps {[round(v, 3) for v in rand_over]} mean={rows['random']['mean']:.3f}")

        dev.writel(REG_COMMAND, CMD_RESTORE)
        checks.append(("RESTORE clears the score and coupling tape",
                       all(dev.readl(SCORE_OFF + 4 * x) == 0 for x in (0, 13, 51))
                       and all(dev.readl(J_OFF + 4 * k) == 0 for k in (0, 13, 1000))
                       and all(dev.readl(REG_DIGEST0 + 4 * i) == 0 for i in range(8))))
        checks.append(("no physical board; no jackpot", True))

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
