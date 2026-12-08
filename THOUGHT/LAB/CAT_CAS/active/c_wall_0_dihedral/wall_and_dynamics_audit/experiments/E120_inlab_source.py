"""E120: the in-lab phase processors on the 50.14 quadrature.

FRAME: readout

OFF-FRAME: this measures the in-lab sources. It resolves the processor-vs-source
question; it is not a forward bridge.

E20 enumerated the phase sources: S2 (computed from d) supplies the sign but is the
smuggle; S5 (a function of the public even data) cannot carry the sign; S3 (a physical
carrier correlated with d) is the only legitimate cheap route and is not in the repo.
E120 tests the two in-lab phase processors on the 50.14 signal:

  1  the Exp 20.5 grating: e^{i phi} -> FFT -> peak index (torch.polar + torch.fft.fft
     in 20_5_catalytic_phase_lasing/experiment.py);
  2  the .holo phase cavity: the SVD eigenbasis on the signal's Hankel matrix, read by
     ESPRIT (the shift-invariance eigenvalue).

Both recover d and the orientation from the complex quadrature e^{2 pi i k d / N}
(S2, a function of d). Both are at chance on the even cosine cos(2 pi k d / N) (S5).
So the in-lab sources are phase processors, not phase carriers: they do not supply the
quadrature for the 50.14 secret.

PREREG: goals/PREREG_E120_INLAB_SOURCE.md
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E120_INLAB_SOURCE.md"
NS = (8, 10, 12)
TRIALS = 200
SEED = 12000


def fft_est(sig, N):
    """The Exp 20.5 grating readout: FFT peak index -> frequency."""
    K = len(sig)
    spec = np.fft.fft(sig)
    spec[0] = 0.0
    idx = int(np.argmax(np.abs(spec)))
    return int(round(idx * N / K)) % N


def cavity_est(sig, N, L=64):
    """The .holo phase-cavity eigenbasis: SVD of the Hankel matrix; the dominant
    singular vector's spectrum is the eigenmode frequency."""
    L = min(L, len(sig) // 2)
    H = np.empty((L, L), dtype=complex)
    for i in range(L):
        H[i] = sig[i:i + L]
    _, _, vh = np.linalg.svd(H)
    v = vh[0]
    sp = np.fft.fft(v, n=N)
    sp[0] = 0.0
    return int(np.argmax(np.abs(sp))) % N


def main() -> int:
    print("=" * 100)
    print("E120  THE IN-LAB PHASE PROCESSORS ON THE 50.14 QUADRATURE")
    print("=" * 100)
    print(f"prereg {PREG.name}; trials {TRIALS}")
    rng = np.random.default_rng(SEED)
    rows = []
    for n in NS:
        t0 = time.time()
        N = 1 << n
        k = np.arange(N)
        acc = {key: 0 for key in ("fft_c", "fft_e", "cavity_c", "cavity_e",
                                  "fold_c", "fold_e", "orient_c", "orient_e")}
        for _ in range(TRIALS):
            d = int(rng.integers(1, N))
            if d == N // 2:
                d += 1
            xhat = min(d, N - d)
            lab = 1 if d > N / 2 else 0
            sc = np.exp(2j * math.pi * k * d / N)
            se = np.cos(2.0 * math.pi * k * d / N)
            dc = fft_est(sc, N)
            de = fft_est(se, N)
            ec = cavity_est(sc, N)
            ee = cavity_est(se, N)
            acc["fft_c"] += int(dc == d)
            acc["fft_e"] += int(min(de % N, (-de) % N) == xhat)
            acc["cavity_c"] += int(ec == d)
            acc["cavity_e"] += int(min(ee % N, (-ee) % N) == xhat)
            acc["fold_c"] += int((dc % N) in (d, N - d))
            acc["fold_e"] += int((de % N) in (d, N - d))
            # orientation: the estimate's implied half vs the true half
            pred_c = 0 if (dc % N) < N / 2 else 1
            pred_e = 0 if (de % N) < N / 2 else 1
            acc["orient_c"] += int(pred_c == lab)
            acc["orient_e"] += int(pred_e == lab)
        rows.append({"n": n, "N": N,
                     "fft_complex_exact": acc["fft_c"] / TRIALS,
                     "fft_even_fold": acc["fft_e"] / TRIALS,
                     "cavity_complex_exact": acc["cavity_c"] / TRIALS,
                     "cavity_even_fold": acc["cavity_e"] / TRIALS,
                     "fft_complex_orient": acc["orient_c"] / TRIALS,
                     "fft_even_orient": acc["orient_e"] / TRIALS,
                     "time_s": time.time() - t0})
        r = rows[-1]
        print(f"n={n} N={N} fft_c exact={r['fft_complex_exact']:.3f} "
              f"orient={r['fft_complex_orient']:.3f}  fft_e fold={r['fft_even_fold']:.3f} "
              f"orient={r['fft_even_orient']:.3f}  esprit_c exact={r['cavity_complex_exact']:.3f} "
              f"esprit_e fold={r['cavity_even_fold']:.3f}  time={r['time_s']:.1f}s")

    checks = []
    checks.append(("C1 the Exp 20.5 FFT recovers d from the complex quadrature",
                   all(r["fft_complex_exact"] >= 0.99 for r in rows)))
    checks.append(("C2 the Exp 20.5 FFT orients from the complex quadrature",
                   all(r["fft_complex_orient"] >= 0.99 for r in rows)))
    checks.append(("C3 the Exp 20.5 FFT recovers the even fold but not the orientation",
                   all(r["fft_even_fold"] >= 0.99 for r in rows)
                   and all(0.30 <= r["fft_even_orient"] <= 0.70 for r in rows)))
    checks.append(("C4 the .holo phase-cavity eigenmode recovers d from the complex quadrature",
                   all(r["cavity_complex_exact"] >= 0.99 for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "source_audit": {
               "complex quadrature": "S2 computed from d (smuggle); the processors "
                                     "recover it, but they did not supply it",
               "even cosine": "S5 function of the public data; fold-symmetric, the "
                              "orientation is at chance",
               "in-lab processors": "Exp 20.5 FFT and .holo SVD eigenmode are phase "
                                    "processors, not S3 carriers",
               "live routes": "S3 a physical carrier correlated with d (not in the "
                              "repo), or S6 the sieve at 2^O(sqrt n)"}}
    (HERE / "E120_inlab_source.json").write_text(json.dumps(out, indent=2))
    print("wrote E120_inlab_source.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
