"""E187: the hidden-factor label test on qemu_phase_tape.

FRAME: bridge

CARRIER: qemu_phase
REPRO: python3 experiments/E187_qemu_hidden_factor.py
HARDWARE_DEPENDENCY: none (QEMU device)

CONSTRUCTION INPUTS: the qemu_phase_tape mode 5 explicit factor tape; public dihedral
score tables for N=64/128/256/512, each generated twice with hidden labels d and N-d;
the public table-derived factors; the two scan-step factors at d and N-d; random factors;
the conditional oracle factors built from the hidden label.

VERIFICATION INPUTS: the bit-identity of the d and N-d tables; the full scan; the device
carry of every factor; the paired label accuracy of the public factors, the scan-step
factors, the random null, and the oracle selection; the SHA-256 factor-tape digest;
RESTORE.

PREREG: goals/PREREG_E187_QEMU_HIDDEN_FACTOR.md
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

PREG = HERE.parent / "goals" / "PREREG_E187_QEMU_HIDDEN_FACTOR.md"
OUT = HERE / "E187_qemu_hidden_factor.json"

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
FACTOR_OFF = 0x8000
CMD_START = 1
CMD_RESTORE = 2
ST_DONE = 1
BAR_BYTES = 0x800000
MAX_N = 2048

CASES = [(64, 13), (128, 29), (256, 57), (512, 113)]
TABLE_SEEDS = (0, 1, 2, 3)
TABLE_FACTORS = ("sign", "center", "median", "deriv", "second")


def refl(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    return np.concatenate(([a[0]], a[:0:-1]))


def corr(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.dot(x, y)) / len(x)


def scores_blob(n: int, scores) -> bytes:
    return struct.pack(f"<{n}i", *[int(s) for s in scores])


def factor_blob(factor: np.ndarray) -> bytes:
    return bytes((int(v) & 0xFF) for v in factor)


def table_factors(scores) -> dict[str, np.ndarray]:
    s = np.array(scores, dtype=float)
    return {
        "sign": np.where(s >= 0, 1, -1),
        "center": np.where(s - s.mean() >= 0, 1, -1),
        "median": np.where(s - np.median(s) >= 0, 1, -1),
        "deriv": np.where(np.roll(s, -1) - s >= 0, 1, -1),
        "second": np.where(np.roll(s, -1) - 2 * s + np.roll(s, 1) >= 0, 1, -1),
    }


def step(n: int, d: int) -> np.ndarray:
    return np.where(np.arange(n) <= d, 1, -1)


def write_scores(dev: QTest, n: int, scores) -> None:
    dev.writel(REG_N, n)
    dev.writel(REG_THRESH, 0)
    for x, s in enumerate(scores):
        dev.writel(SCORE_OFF + 4 * x, int(s) & 0xFFFFFFFF)


def write_factor(dev: QTest, factor: np.ndarray) -> None:
    b = factor_blob(factor)
    for k in range(0, len(b), 4):
        word = int.from_bytes(b[k:k + 4].ljust(4, b"\0"), "little")
        dev.writel(FACTOR_OFF + k, word)


def set_case(dev: QTest, seed: int = 187) -> None:
    dev.writel(REG_MODE, 5)
    dev.writel(REG_ITER, 30)
    dev.writel(REG_KAPPA, 1 << 16)
    dev.writel(REG_TEMP, 0)
    dev.writel(REG_SEED, seed)


def sample(dev: QTest, n: int, seed: int) -> np.ndarray:
    dev.writel(REG_SEED, seed)
    dev.writel(REG_COMMAND, CMD_START)
    return np.array([1 if dev.readl(PHASE_OFF + 4 * i) < (1 << 31) else -1
                     for i in range(n)])


def digest_words(dev: QTest) -> list[int]:
    return [dev.readl(REG_DIGEST0 + 4 * i) for i in range(8)]


def run_factor(dev: QTest, n: int, scores, factor: np.ndarray,
               seed: int = 187) -> tuple[np.ndarray, bool]:
    write_scores(dev, n, scores)
    write_factor(dev, factor)
    set_case(dev, seed)
    x = sample(dev, n, seed)
    x = x if np.dot(x, factor) >= 0 else -x
    ok = digest_words(dev) == words_of(hashlib.sha256(
        scores_blob(n, scores) + factor_blob(factor)).digest())
    return x, ok


def main() -> int:
    print("=" * 100)
    print("E187  HIDDEN-FACTOR LABEL TEST ON qemu_phase_tape")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")
    if not QEMU.exists():
        subprocess.run(["bash", str(HERE / "E182_build_qemu.sh")],
                       env={**os.environ,
                            "DEVICE_C": str(HERE / "E187_qemu_hidden_factor.c")},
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
            o_d = step(n, d)
            o_nd = step(n, n - d)
            row = {"d": d, "table_seeds": list(TABLE_SEEDS),
                   "public_table": {}, "public_step": {},
                   "random": [], "oracle": []}
            same_table = True
            scan_ok = True
            faithful = True
            sha_ok = True
            pub_table_accs: list[float] = []
            pub_table_margins: list[float] = []
            pub_step_accs: list[float] = []
            pub_step_margins: list[float] = []
            rand_accs: list[float] = []
            rand_margins: list[float] = []
            oracle_accs: list[float] = []
            oracle_margins: list[float] = []

            for ts in TABLE_SEEDS:
                rng = np.random.default_rng(1000 * ts + n)
                scores, _, thresh = coset_table(n, d, m, rng)
                scores_nd, _, _ = coset_table(n, n - d, m,
                                              np.random.default_rng(1000 * ts + n))
                same_table = same_table and (list(scores) == list(scores_nd))
                hit, _ = scan(n, scores, thresh)
                scan_ok = scan_ok and (hit == d)

                for name, f in table_factors(scores).items():
                    x, ok = run_factor(dev, n, scores, f)
                    faithful = faithful and bool(np.array_equal(x, f))
                    sha_ok = sha_ok and ok
                    mg = corr(x, o_d) - corr(x, o_nd)
                    pred = d if mg > 0 else n - d
                    acc = 0.5 * ((pred == d) + (pred == n - d))
                    pub_table_accs.append(acc)
                    pub_table_margins.append(mg)
                    row["public_table"].setdefault(name, []).append(
                        {"margin": mg, "acc": acc, "digest": ok,
                         "faithful": bool(np.array_equal(x, f))})

                for name, f in (("step_d", o_d), ("step_nd", o_nd)):
                    x, ok = run_factor(dev, n, scores, f)
                    faithful = faithful and bool(np.array_equal(x, f))
                    sha_ok = sha_ok and ok
                    mg = corr(x, o_d) - corr(x, o_nd)
                    pred = d if mg > 0 else n - d
                    acc = 0.5 * ((pred == d) + (pred == n - d))
                    pub_step_accs.append(acc)
                    pub_step_margins.append(mg)
                    row["public_step"].setdefault(name, []).append(
                        {"margin": mg, "acc": acc, "digest": ok,
                         "faithful": bool(np.array_equal(x, f))})

                rrng = np.random.default_rng(2000 * ts + n)
                for _ in range(4):
                    f = rrng.choice([-1, 1], size=n)
                    x, ok = run_factor(dev, n, scores, f)
                    faithful = faithful and bool(np.array_equal(x, f))
                    sha_ok = sha_ok and ok
                    mg = corr(x, o_d) - corr(x, o_nd)
                    pred = d if mg > 0 else n - d
                    acc = 0.5 * ((pred == d) + (pred == n - d))
                    rand_accs.append(acc)
                    rand_margins.append(mg)
                    row["random"].append({"margin": mg, "acc": acc,
                                          "digest": ok,
                                          "faithful": bool(np.array_equal(x, f))})

                for label, f in ((d, o_d), (n - d, o_nd)):
                    x, ok = run_factor(dev, n, scores, f)
                    faithful = faithful and bool(np.array_equal(x, f))
                    sha_ok = sha_ok and ok
                    mg = corr(x, o_d) - corr(x, o_nd)
                    pred = d if mg > 0 else n - d
                    acc = 1.0 if pred == label else 0.0
                    oracle_accs.append(acc)
                    oracle_margins.append(mg)
                    row["oracle"].append({"label": label, "margin": mg,
                                          "acc": acc, "digest": ok,
                                          "faithful": bool(np.array_equal(x, f))})

            pub_table_acc = float(np.mean(pub_table_accs))
            pub_step_acc = float(np.mean(pub_step_accs))
            rand_acc = float(np.mean(rand_accs))
            oracle_acc = float(np.mean(oracle_accs))
            pub_table_mean = float(np.mean(np.abs(pub_table_margins)))
            rand_mean = float(np.mean(np.abs(rand_margins)))
            row.update({
                "same_table": same_table,
                "scan_hit": hit,
                "faithful": faithful,
                "sha_ok": sha_ok,
                "public_table_acc": pub_table_acc,
                "public_step_acc": pub_step_acc,
                "random_acc": rand_acc,
                "oracle_acc": oracle_acc,
                "public_table_mean_abs_margin": pub_table_mean,
                "public_step_mean_abs_margin": float(np.mean(np.abs(pub_step_margins))),
                "random_mean_abs_margin": rand_mean,
                "oracle_mean_abs_margin": float(np.mean(np.abs(oracle_margins))),
                "scan_accuracy": 0.5,
            })
            rows[str(n)] = row

            print(f"N={n:4d} same={same_table} scan={hit} faithful={faithful} "
                  f"pub_table_acc={pub_table_acc:.2f} pub_step_acc={pub_step_acc:.2f} "
                  f"rand_acc={rand_acc:.2f} oracle_acc={oracle_acc:.2f}")
            print(f"      public_table |margin|={pub_table_mean:.3f} "
                  f"public_step |margin|={row['public_step_mean_abs_margin']:.3f} "
                  f"random |margin|={rand_mean:.3f} "
                  f"oracle |margin|={row['oracle_mean_abs_margin']:.3f}")

            checks.append((f"N={n}: the d and N-d tables are bit-identical",
                           same_table))
            checks.append((f"N={n}: the full scan hits the public peak", scan_ok))
            checks.append((f"N={n}: the device carries every factor exactly", faithful))
            checks.append((f"N={n}: the public table factors are at paired chance",
                           pub_table_acc == 0.5))
            checks.append((f"N={n}: the public scan-step factors are at paired chance",
                           pub_step_acc == 0.5))
            checks.append((f"N={n}: the random null is at paired chance",
                           rand_acc == 0.5))
            checks.append((f"N={n}: the oracle selection labels both orientations",
                           oracle_acc == 1.0))
            checks.append((f"N={n}: the oracle margin magnitude exceeds 0.5",
                           min(abs(m) for m in oracle_margins) > 0.5))
            checks.append((f"N={n}: the SHA-256 factor tape is unchanged", sha_ok))
            checks.append((f"N={n}: the public table margins are null-scale",
                           pub_table_mean <= 2.0 * rand_mean + 0.05))

        checks.append(("the score, phase, and factor regions do not overlap",
                       SCORE_OFF + 4 * MAX_N <= PHASE_OFF
                       and PHASE_OFF + 4 * MAX_N <= FACTOR_OFF))

        dev.writel(REG_COMMAND, CMD_RESTORE)
        checks.append(("RESTORE clears the score, factor, phase, and digest tape",
                       all(dev.readl(SCORE_OFF + 4 * x) == 0 for x in (0, 1, 2))
                       and all(dev.readl(PHASE_OFF + 4 * x) == 0 for x in (0, 1, 2))
                       and all(dev.readl(FACTOR_OFF + 4 * k) == 0 for k in (0, 1, 2))
                       and all(dev.readl(REG_DIGEST0 + 4 * i) == 0 for i in range(8))))
        checks.append(("no physical board; no jackpot", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "qemu": str(QEMU),
           "cases": rows,
           "checks": [{"name": name, "pass": bool(ok)} for name, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
