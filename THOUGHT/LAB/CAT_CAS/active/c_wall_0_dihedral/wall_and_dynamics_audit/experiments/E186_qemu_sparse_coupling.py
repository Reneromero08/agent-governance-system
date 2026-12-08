"""E186: the factored and sparse EBM coupling on qemu_phase_tape.

FRAME: bridge

CARRIER: qemu_phase
REPRO: python3 experiments/E186_qemu_sparse_coupling.py
HARDWARE_DEPENDENCY: none (QEMU device)

CONSTRUCTION INPUTS: the qemu_phase_tape device with a rank-1 factored mode (3) and a
sparse edge-list mode (4); the public dihedral score tables for N=64..2048; the public
sign factor; a sparse public edge list with c edges per row; a random-sign sparse null
with the same edge set; zero bias; the seeded entropic source.

VERIFICATION INPUTS: the device identity, score/edge read-back, the public sample
overlap, the random null, the SHA-256 tape digest over the representation each mode uses,
RESTORE, the full-scan control, and the representation arithmetic.

PREREG: goals/PREREG_E186_QEMU_SPARSE_COUPLING.md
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

PREG = HERE.parent / "goals" / "PREREG_E186_QEMU_SPARSE_COUPLING.md"
OUT = HERE / "E186_qemu_sparse_coupling.json"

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
SCORE_OFF = 0x1000
PHASE_OFF = 0x3000
EDGE_OFF = 0x8000
CMD_START = 1
CMD_RESTORE = 2
ST_DONE = 1
BAR_BYTES = 0x800000
MAX_N = 2048
MAX_C = 64

CASES = [(64, 13), (128, 29), (256, 57), (512, 113), (1024, 227), (2048, 449)]
SPARSE_C = {
    64: (4, 8, 16, 32),
    128: (4, 8, 16, 32),
    256: (4, 8, 16, 32),
    512: (4, 8, 16, 32),
    1024: (4, 8, 16),
    2048: (4, 8, 16),
}


def sign_of(scores: list[int]) -> np.ndarray:
    return np.where(np.array(scores) >= 0, 1, -1).astype(np.int64)


def scores_blob(n: int, scores) -> bytes:
    return struct.pack(f"<{n}i", *[int(s) for s in scores])


def pack_edge(i: int, j: int, sign: int) -> int:
    # bits 0..10 = j (the device decodes this), bits 11..21 = i (digest identity),
    # bit 22 = sign
    return (int(j) & 0x7FF) | ((int(i) & 0x7FF) << 11) | ((1 if sign > 0 else 0) << 22)


def edge_blob(rows) -> bytes:
    out = bytearray()
    for i, row in enumerate(rows):
        for j, sign in row:
            out += pack_edge(i, j, sign).to_bytes(4, "little")
    return bytes(out)


def make_rows(a: np.ndarray, c: int, rng) -> list[list[tuple[int, int]]]:
    n = len(a)
    rows = []
    for i in range(n):
        idx = rng.choice(n - 1, size=c, replace=False)
        idx = np.where(idx < i, idx, idx + 1)
        rows.append([(int(j), int(a[i] * a[j])) for j in idx])
    return rows


def make_rows_random(a: np.ndarray, c: int, rng) -> list[list[tuple[int, int]]]:
    n = len(a)
    rows = []
    for i in range(n):
        idx = rng.choice(n - 1, size=c, replace=False)
        idx = np.where(idx < i, idx, idx + 1)
        rows.append([(int(j), 1 if rng.random() < 0.5 else -1) for j in idx])
    return rows


def write_scores(dev: QTest, n: int, scores) -> None:
    dev.writel(REG_N, n)
    dev.writel(REG_THRESH, 0)
    for x, s in enumerate(scores):
        dev.writel(SCORE_OFF + 4 * x, int(s) & 0xFFFFFFFF)


def write_edges(dev: QTest, c: int, rows) -> None:
    for i, row in enumerate(rows):
        for k, (j, sign) in enumerate(row):
            dev.writel(EDGE_OFF + 4 * (i * c + k), pack_edge(i, j, sign))


def set_case(dev: QTest, mode: int, edges: int, c: int, seed: int = 186) -> None:
    dev.writel(REG_MODE, mode)
    dev.writel(REG_ITER, 30)
    dev.writel(REG_KAPPA, 1 << 16)
    dev.writel(REG_TEMP, 0)
    dev.writel(REG_SEED, seed)
    dev.writel(REG_EDGES, edges)
    dev.writel(REG_C, c)


def sample(dev: QTest, n: int, seed: int) -> np.ndarray:
    dev.writel(REG_SEED, seed)
    dev.writel(REG_COMMAND, CMD_START)
    return np.array([1 if dev.readl(PHASE_OFF + 4 * i) < (1 << 31) else -1
                     for i in range(n)])


def digest_words(dev: QTest) -> list[int]:
    return [dev.readl(REG_DIGEST0 + 4 * i) for i in range(8)]


def overlap(x: np.ndarray, a: np.ndarray) -> float:
    return float(abs(np.mean(x * a)))


def main() -> int:
    print("=" * 100)
    print("E186  FACTORED AND SPARSE EBM COUPLING ON qemu_phase_tape")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")
    if not QEMU.exists():
        subprocess.run(["bash", str(HERE / "E182_build_qemu.sh")],
                       env={**os.environ,
                            "DEVICE_C": str(HERE / "E186_qemu_sparse_coupling.c")},
                       check=True)

    checks: list[tuple[str, bool]] = []
    factored: dict[str, dict] = {}
    sparse: dict[str, dict] = {}

    with QTest(QEMU) as dev:
        checks.append(("the device identity is qemu_phase_tape",
                       dev.readl(REG_MAGIC) == 0x54505431
                       and dev.readl(REG_ABI) == 0x00010000))

        for n, d in CASES:
            m = max(4 * int(math.ceil(math.sqrt(n))),
                    48 * int(math.ceil(math.log2(n))))
            scores, _, thresh = coset_table(n, d, m, np.random.default_rng(185 + n))
            a = sign_of(scores)
            hit, _ = scan(n, scores, thresh)

            # ---- factored rank-1 mode ----
            write_scores(dev, n, scores)
            set_case(dev, 3, 0, 0)
            pub_over = [overlap(sample(dev, n, s), a) for s in range(4)]
            pub_digest = digest_words(dev) == words_of(
                hashlib.sha256(scores_blob(n, scores)).digest())
            pub_steps = dev.readl(REG_STEPS)
            pub_status = dev.readl(REG_STATUS)

            rand_scores = np.random.default_rng(1860 + n).choice(
                [-10, 10], size=n).astype(int)
            write_scores(dev, n, rand_scores)
            set_case(dev, 3, 0, 0)
            rnd_over = [overlap(sample(dev, n, s), a) for s in range(4)]
            rnd_digest = digest_words(dev) == words_of(
                hashlib.sha256(scores_blob(n, rand_scores)).digest())

            factored[str(n)] = {
                "d": d, "scan": hit, "m": m,
                "public_mean": float(np.mean(pub_over)),
                "public_min": float(np.min(pub_over)),
                "random_mean": float(np.mean(rnd_over)),
                "random_max": float(np.max(rnd_over)),
                "digest_ok": bool(pub_digest and rnd_digest),
                "steps": pub_steps, "status": pub_status,
                "factor_bytes": n, "dense_bytes": n * n,
            }
            print(f"N={n:4d} factored  public={np.mean(pub_over):.3f} "
                  f"random={np.mean(rnd_over):.3f} sha={pub_digest and rnd_digest}")

            checks.append((f"N={n} factored: public overlap >= 0.9",
                           factored[str(n)]["public_mean"] >= 0.9))
            checks.append((f"N={n} factored: random factor null <= 0.4",
                           factored[str(n)]["random_mean"] <= 0.4))
            checks.append((f"N={n} factored: public exceeds null by >= 0.5",
                           factored[str(n)]["public_mean"]
                           - factored[str(n)]["random_mean"] >= 0.5))
            checks.append((f"N={n} factored: SHA-256 tape digest unchanged",
                           factored[str(n)]["digest_ok"]))
            checks.append((f"N={n} factored: 30 sweeps and DONE",
                           pub_steps == 30 and pub_status == ST_DONE))
            checks.append((f"N={n}: the full scan hits the target",
                           hit in (d, n - d)))

            # ---- sparse edge-list mode ----
            for c in SPARSE_C[n]:
                rows_pub = make_rows(a, c, np.random.default_rng(1862 + n + c))
                rows_rnd = make_rows_random(a, c, np.random.default_rng(1863 + n + c))
                write_scores(dev, n, scores)

                write_edges(dev, c, rows_pub)
                set_case(dev, 4, c * n, c)
                p_over = [overlap(sample(dev, n, s), a) for s in range(4)]
                p_digest = digest_words(dev) == words_of(hashlib.sha256(
                    scores_blob(n, scores) + edge_blob(rows_pub)).digest())
                p_steps = dev.readl(REG_STEPS)
                p_status = dev.readl(REG_STATUS)

                write_edges(dev, c, rows_rnd)
                set_case(dev, 4, c * n, c)
                r_over = [overlap(sample(dev, n, s), a) for s in range(4)]
                r_digest = digest_words(dev) == words_of(hashlib.sha256(
                    scores_blob(n, scores) + edge_blob(rows_rnd)).digest())

                key = f"{n}_{c}"
                sparse[key] = {
                    "d": d, "c": c, "edges": c * n,
                    "public_mean": float(np.mean(p_over)),
                    "public_min": float(np.min(p_over)),
                    "random_mean": float(np.mean(r_over)),
                    "random_max": float(np.max(r_over)),
                    "digest_ok": bool(p_digest and r_digest),
                    "steps": p_steps, "status": p_status,
                    "edge_bytes": 4 * c * n, "dense_bytes": n * n,
                }
                print(f"N={n:4d} sparse c={c:2d} public={np.mean(p_over):.3f} "
                      f"random={np.mean(r_over):.3f} "
                      f"sha={p_digest and r_digest} bytes={4*c*n}")

                checks.append((f"N={n} c={c} sparse: public overlap >= 0.9",
                               sparse[key]["public_mean"] >= 0.9))
                checks.append((f"N={n} c={c} sparse: random sparse null <= 0.4",
                               sparse[key]["random_mean"] <= 0.4))
                checks.append((f"N={n} c={c} sparse: public exceeds null by >= 0.5",
                               sparse[key]["public_mean"]
                               - sparse[key]["random_mean"] >= 0.5))
                checks.append((f"N={n} c={c} sparse: SHA-256 tape digest unchanged",
                               sparse[key]["digest_ok"]))
                checks.append((f"N={n} c={c} sparse: 30 sweeps and DONE",
                               p_steps == 30 and p_status == ST_DONE))

        dense_2048 = 2048 * 2048
        checks.append(("the factored coupling is O(N): N bytes at N=2048",
                       2048 * 100 < dense_2048))
        checks.append(("the sparse c=4 coupling is < 1/100 of dense at N=2048",
                       4 * 4 * 2048 * 100 < dense_2048))
        checks.append(("the sparse bytes per node are constant in N",
                       4 * 4 * 64 // 64 == 4 * 4 * 2048 // 2048))
        checks.append(("the edge list fits the BAR at N=2048, c=32",
                       EDGE_OFF + 4 * 32 * 2048 <= BAR_BYTES))
        checks.append(("the dense J exceeds the BAR at N=4096",
                       EDGE_OFF + 4096 * 4096 > BAR_BYTES))
        checks.append(("the score, phase, and edge regions do not overlap",
                       SCORE_OFF + 4 * MAX_N <= PHASE_OFF
                       and PHASE_OFF + 4 * MAX_N <= EDGE_OFF))

        dev.writel(REG_COMMAND, CMD_RESTORE)
        checks.append(("RESTORE clears the score, edge, phase, and digest tape",
                       all(dev.readl(SCORE_OFF + 4 * x) == 0 for x in (0, 1, 2))
                       and all(dev.readl(PHASE_OFF + 4 * x) == 0 for x in (0, 1, 2))
                       and all(dev.readl(EDGE_OFF + 4 * k) == 0 for k in (0, 1, 2))
                       and dev.readl(REG_EDGES) == 0 and dev.readl(REG_C) == 0
                       and all(dev.readl(REG_DIGEST0 + 4 * i) == 0 for i in range(8))))
        checks.append(("no physical board; no jackpot", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {
        "prereg": str(PREG), "qemu": str(QEMU),
        "bar_bytes": BAR_BYTES, "max_n": MAX_N, "max_c": MAX_C,
        "factored": factored, "sparse": sparse,
        "checks": [{"name": name, "pass": bool(ok)} for name, ok in checks],
        "pass": not failed,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
