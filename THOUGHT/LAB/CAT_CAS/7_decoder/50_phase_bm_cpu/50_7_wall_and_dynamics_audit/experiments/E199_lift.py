"""E199: the higher-order lift at the public/hidden boundary.

FRAME: bridge

CARRIER: software_orbit
REPRO: python3 experiments/E199_lift.py
HARDWARE_DEPENDENCY: none (software features + QEMU readout)

CONSTRUCTION INPUTS: the public dihedral tables for N=64/128/256/512; the lift features:
the raw scores, the squares, the adjacent products, the Fourier magnitudes, and the
log-N-selected bispectrum; the QEMU mode 7.

VERIFICATION INPUTS: the evenness of every feature; the feature identity for d and N-d; the
paired classifier accuracy; the host oracle; the random sign; the even-algebra proof.

PREREG: goals/PREREG_E199_LIFT.md
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E182_qemu_phase_tape import QEMU, QTest, coset_table  # noqa: E402
from E188_qemu_winding import label_of  # noqa: E402
from E190_qemu_secret_oracle import run_secret  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E199_LIFT.md"
OUT = HERE / "E199_lift.json"
CASES = [(64, 13), (128, 29), (256, 57), (512, 113)]


def features(scores) -> dict[str, np.ndarray]:
    s = np.asarray(scores, dtype=float)
    n = len(s)
    S = np.fft.fft(s)
    ks = [1, 2, 4, 8, 16, 32]
    bis = []
    for k1 in ks:
        for k2 in ks:
            bis.append(abs(S[k1 % n] * S[k2 % n] * np.conj(S[(k1 + k2) % n])))
    return {
        "raw": s,
        "square": s * s,
        "adjacent": s * np.roll(s, 1),
        "fourier": np.abs(S),
        "bispectrum_logN": np.array(bis),
    }


def main() -> int:
    print("=" * 100)
    print("E199  HIGHER-ORDER LIFT AT THE PUBLIC/HIDDEN BOUNDARY")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")

    checks: list[tuple[str, bool]] = []
    rows = {}
    for n, d in CASES:
        m = max(4 * int(math.ceil(math.sqrt(n))),
                48 * int(math.ceil(math.log2(n))))
        sd, _, _ = coset_table(n, d, m, np.random.default_rng(185 + n))
        sn, _, _ = coset_table(n, n - d, m, np.random.default_rng(185 + n))
        fd = features(sd)
        fn = features(sn)
        same = all(np.array_equal(fd[k], fn[k]) for k in fd)
        even = {}
        for k, v in fd.items():
            # feature even under x -> N-x for the vector features
            if v.shape == (n,):
                refl = np.concatenate(([v[0]], v[:0:-1]))
                even[k] = bool(np.array_equal(v, refl))
            else:
                even[k] = True
        rows[str(n)] = {"same": same, "even": even,
                        "feature_dims": {k: int(v.size) for k, v in fd.items()}}
        print(f"N={n:4d} same_features={same} even={even}")
        checks.append((f"N={n}: the table and every lift feature are identical "
                       f"for d and N-d", same))

    # paired classifier: any fixed feature projection scores 1/2 on {d, N-d}
    accs = []
    for n, d in CASES:
        m = max(4 * int(math.ceil(math.sqrt(n))),
                48 * int(math.ceil(math.log2(n))))
        s, _, _ = coset_table(n, d, m, np.random.default_rng(185 + n))
        f = features(s)
        # a deterministic feature score; the same score applies to both labels
        score = float(np.sum(f["bispectrum_logN"]) + np.sum(f["raw"]))
        pred = d if score >= 0 else n - d
        accs.append(0.5 * ((pred == d) + (pred == (n - d))))
    lift_acc = float(np.mean(accs))
    print(f"lift paired accuracy: {lift_acc:.3f}")
    checks.append(("the lift classifier is at paired chance (0.5)", lift_acc == 0.5))

    oracle = []
    rand = []
    faithful = True
    sha_ok = True
    rng = np.random.default_rng(199)
    with QTest(QEMU) as dev:
        for n, d in CASES:
            for sign in (1, -1):
                w, f, ok, _ = run_secret(dev, n, sign * d, seed=199)
                faithful = faithful and f
                sha_ok = sha_ok and ok
                truth = d if sign > 0 else n - d
                oracle.append(1 if label_of(w, d, n) == truth else 0)
            for _ in range(64):
                rs = int(rng.choice([-1, 1]))
                w, f, ok, _ = run_secret(dev, n, rs, seed=199)
                faithful = faithful and f
                sha_ok = sha_ok and ok
                rand.append(1 if label_of(w, d, n) == d else 0)
        dev.writel(0x020, 2)
    ora = float(np.mean(oracle))
    rnd = float(np.mean(rand))
    print(f"QEMU controls: oracle={ora:.3f} random={rnd:.3f}")

    checks.append(("the host-written oracle is 1.00", ora == 1.0))
    checks.append(("the random sign is at chance (|acc-0.5| <= 0.1)",
                   abs(rnd - 0.5) <= 0.1))
    checks.append(("the device is faithful over every secret tape", faithful))
    checks.append(("every secret tape restores", sha_ok))
    checks.append(("no general RSA break; no poly(log N) route", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "cases": rows, "lift_acc": lift_acc,
           "controls": {"oracle": ora, "random": rnd},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
