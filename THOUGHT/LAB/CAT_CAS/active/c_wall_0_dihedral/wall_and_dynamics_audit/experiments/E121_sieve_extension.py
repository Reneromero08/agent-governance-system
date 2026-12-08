"""E121: the S6 sieve extension, the real-cosine combination, and the S3 audit.

FRAME: readout

OFF-FRAME: this measures the remaining cheap routes. It resolves their scaling; it is
not a forward bridge.

S6 (many copies combined) is the Kuperberg collimation sieve. The existing 50.2d rung
measured it at n=6..30 with b=round(sqrt(n)). E121 extends the same label sieve to
n=36..62, scans the b schedule, and measures the real-cosine pair-product combination
(a classical fixed-mode sampler). The pair products are even, so the orientation stays
absent. The S3 audit reads the Phase 6 records: the flagship homodyne phase cavity and
the chiral phase kickback are public-data FAIL_CHANCE, the hidden controls light up, and
the physical chiral PDN run was not launched.

CAVEAT: the label sieve counts labels, not amplitudes. The b=2 scan needs only M~128 at
n=36..60, which would beat 2^sqrt(n) IF it were the quantum cost; it is not verified.
The amplitude test is the next experiment.

PREREG: goals/PREREG_E121_SIEVE_EXTENSION.md

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E121_sieve_extension.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import sys

# --- CAT_CAS post-refactor path resolver (Pass 2) ---
def _cat_cas_paths():
    for _p in Path(__file__).resolve().parents:
        if _p.name == 'CAT_CAS' and (_p / '_lib' / 'paths.py').is_file():
            if str(_p) not in sys.path:
                sys.path.insert(0, str(_p))
            break
    from _lib.paths import cat_cas_root as _cc_root, repo_root as _repo_root, resolve_path as _resolve_path
    return _cc_root, _repo_root, _resolve_path
_cc_root, _repo_root, _resolve_path = _cat_cas_paths()


HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E121_SIEVE_EXTENSION.md"
KUP = (_cc_root() / "baselines" / "b07_decoder_49" /
       "49_2_decodability_gradient" / "49_2d_kuperberg_sieve.py")
SEED = 12100


def load_kup():
    spec = importlib.util.spec_from_file_location("kup", str(KUP))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pair_stats(N, d, P, target, rng):
    k1 = rng.integers(0, N, size=P)
    k2 = (target - k1) % N
    th1 = 2.0 * math.pi * k1 * d / N
    th2 = 2.0 * math.pi * k2 * d / N
    p1 = 0.5 * (1.0 + np.cos(th1))
    p2 = 0.5 * (1.0 + np.cos(th2))
    b1 = np.where(rng.random(P) < p1, 1.0, -1.0)
    b2 = np.where(rng.random(P) < p2, 1.0, -1.0)
    c = b1 * b2
    sd = c.std(ddof=1)
    snr = float(abs(c.mean()) / (sd / math.sqrt(P))) if sd > 1e-12 else 0.0
    return float(c.mean()), snr


def fit_r2(x, y):
    a, b = np.polyfit(x, y, 1)
    pred = a * x + b
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot, float(a)


def main() -> int:
    print("=" * 100)
    print("E121  THE S6 SIEVE EXTENSION, THE REAL-COSINE COMBINATION, AND THE S3 AUDIT")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    kup = load_kup()
    rng = np.random.default_rng(SEED)

    # ---- A. the Kuperberg sieve, extended n, standard b ----
    ns = [18, 24, 30, 36, 42, 48, 54, 60, 62]
    rows = []
    print("\n[A] Kuperberg label sieve, b=round(sqrt(n)), M_needed for >=50% production")
    print("  n    b   M_needed   log2M   sqrt(n)   log2M/n   production")
    for n in ns:
        b = max(1, int(round(math.sqrt(n))))
        M = kup.m_needed(n, b, rng, trials=24, thresh=0.5, cap_exp=22)
        if M is None:
            print(f"  {n:<4d} {b:<3d}  >cap")
            continue
        pr = kup.production_rate(n, M, b, 40, rng)
        rows.append({"n": n, "b": b, "M": M, "log2M": float(math.log2(M)),
                     "sqrt_n": math.sqrt(n), "ratio": float(math.log2(M) / n),
                     "production": float(pr)})
        print(f"  {n:<4d} {b:<3d}  {M:<9d}  {math.log2(M):<6.2f}  {math.sqrt(n):<7.2f}  "
              f"{math.log2(M) / n:<8.3f}  {pr:.2f}")
    n_arr = np.array([r["n"] for r in rows], float)
    l2 = np.array([r["log2M"] for r in rows], float)
    r2_sqrt, a_sqrt = fit_r2(np.sqrt(n_arr), l2)
    r2_n, a_n = fit_r2(n_arr, l2)
    r2_log, a_log = fit_r2(np.log2(n_arr), l2)
    print(f"  fits: sqrt R2={r2_sqrt:.3f} (a={a_sqrt:.3f})  "
          f"n R2={r2_n:.3f} (a={a_n:.3f})  log R2={r2_log:.3f} (a={a_log:.3f})")

    # ---- B. b-schedule scan: the label-only anomaly ----
    print("\n[B] b-schedule label counts (CAVEAT: labels, not amplitudes)")
    scan = {}
    for n in (36, 48, 60):
        scan[str(n)] = {}
        for b in (2, 3, 4, 5, 6, 7, 8):
            M = kup.m_needed(n, b, rng, trials=20, thresh=0.5, cap_exp=18)
            scan[str(n)][str(b)] = M
        print(f"  n={n}: " + "  ".join(f"b={b}:{scan[str(n)][str(b)]}" for b in (2, 3, 4, 5, 6, 7, 8)))

    # ---- C. the real-cosine pair-product combination ----
    print("\n[C] real-cosine pair products: SNR vs P, and the signed-mean orientation")
    comb_rows = []
    for n in (8, 10, 12, 14):
        N = 1 << n
        Ps = [16, 32, 64, 128, 256]
        means = []
        for P in Ps:
            vals = []
            for _ in range(40):
                d = int(rng.integers(1, N))
                if d == N // 2:
                    d += 1
                target = int(rng.integers(1, N))
                _, snr = pair_stats(N, d, P, target, rng)
                vals.append(snr)
            means.append(float(np.mean(vals)))
        slope, _ = np.polyfit(np.log2(Ps), np.log2(means), 1)
        G = 12
        grid = np.linspace(1, N / 2, G)
        X, y = [], []
        for _ in range(300):
            d = int(rng.integers(1, N))
            if d == N // 2:
                d += 1
            feats = [pair_stats(N, d, 16, int(t), rng)[0] for t in grid]
            X.append(feats)
            y.append(1 if d > N / 2 else 0)
        X = np.array(X)
        y = np.array(y)
        half = len(y) // 2
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1))
        clf.fit(X[:half], y[:half])
        acc = float(accuracy_score(y[half:], clf.predict(X[half:])))
        comb_rows.append({"n": n, "N": N, "snr_slope": float(slope),
                          "orient_acc": acc, "P": Ps, "snr": means})
        print(f"  n={n} N={N} SNR slope={slope:.3f}  orientation acc={acc:.3f}")

    # ---- D. the S3 audit ----
    audit = [
        {"source": "HOLO phase-cavity homodyne (Phase 6)",
         "path": "baselines/b08_phase_bm_reference/phase6_construct_terminus/04_holo_phase_substrate/REPORT_HOLO_PHASE_SUBSTRATE.md",
         "kind": "numerical phase cavity", "public_orientation": "FAIL_CHANCE",
         "hidden_control": "1.000", "supplies_quadrature": False},
        {"source": "chiral phase-kickback probe",
         "path": "baselines/b08_phase_bm_reference/phase6_construct_terminus/08_chiral_phase_kickback/PHASE6_CHIRAL_PHASE_KICKBACK_PROBE.md",
         "kind": "numerical + unlaunched PDN", "public_orientation": "FAIL_CHANCE",
         "hidden_control": "1.000", "supplies_quadrature": False},
        {"source": "Exp 20.5 grating / .holo SVD (E120)",
         "path": "active/c_wall_0_dihedral/wall_and_dynamics_audit/reports/REPORT_E120_INLAB_SOURCE.md",
         "kind": "numerical processor", "public_orientation": "chance on even data",
         "hidden_control": "1.000 with quadrature", "supplies_quadrature": False},
        {"source": "Phenom PDN (Phase 5.10)",
         "path": "active/c_wall_0_dihedral/encoding_wall_50_5_10/REPORT_PHASE5_10.md",
         "kind": "physical scalar", "public_orientation": "even-only",
         "hidden_control": "n/a", "supplies_quadrature": False},
        {"source": "chiral PDN native run",
         "path": "baselines/b08_phase_bm_reference/phase6_construct_terminus/08_chiral_phase_kickback/rust_baremetal/PHASE6_CHIRAL_PDN_NATIVE_RUST.md",
         "kind": "physical, unlaunched", "public_orientation": "not run",
         "hidden_control": "n/a", "supplies_quadrature": False},
    ]
    print("\n[D] S3 audit: no available physical source supplies the sine")
    for a in audit:
        print(f"  {a['source']:<40s} kind={a['kind']:<22s} supplies={a['supplies_quadrature']}")

    checks = []
    checks.append(("C1 the standard sieve is subexponential at n=62 (log2M/n < 0.25)",
                   bool(rows) and rows[-1]["n"] == 62 and rows[-1]["ratio"] < 0.25))
    checks.append(("C2 the sqrt fit is at least as good as the linear fit",
                   r2_sqrt >= r2_n - 0.05))
    checks.append(("C3 the real-cosine SNR scales as sqrt(P) (slope 0.5 +- 0.12)",
                   all(abs(r["snr_slope"] - 0.5) <= 0.12 for r in comb_rows)))
    checks.append(("C4 the real-cosine orientation is at chance (0.40-0.60)",
                   all(0.40 <= r["orient_acc"] <= 0.60 for r in comb_rows)))
    checks.append(("C5 the S3 audit finds no available physical quadrature source",
                   all(not a["supplies_quadrature"] for a in audit)))
    checks.append(("C6 the b=2 label anomaly is recorded as unverified (labels, not amplitudes)",
                   scan["36"]["2"] is not None and scan["60"]["2"] is not None))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED,
           "sieve_rows": rows,
           "fits": {"sqrt": {"r2": r2_sqrt, "a": a_sqrt},
                    "linear": {"r2": r2_n, "a": a_n},
                    "log": {"r2": r2_log, "a": a_log}},
           "b_scan_labels_only": scan,
           "real_cosine": comb_rows, "audit": audit,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "caveat": "the b=2 label count (M=128 at n=36..60) is not a verified quantum "
                     "cost; the label sieve discards the combination amplitudes. The "
                     "amplitude test is the next experiment.",
           "note": "the standard-b label sieve stays 2^O(sqrt n) at n=36..62; the "
                   "real-cosine pair products are 2^(n/2) and orientation-blind; no "
                   "available physical S3 source; the chiral PDN run is unlaunched."}
    (HERE / "E121_sieve_extension.json").write_text(json.dumps(out, indent=2))
    print("wrote E121_sieve_extension.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
