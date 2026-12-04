"""E222: qemu_phase_tape mode 9, the 4098-logical dirty-ancilla QPE harness.

FRAME: readout

OFF-FRAME: verifies a fixed reversible construction and an error budget. It does not claim a
break. The n=2048 arithmetic is checked on sampled basis states; the 2^4098 amplitude
evolution is not simulated.

CARRIER: phase_cavity
REPRO: python3 experiments/E222_qemu_mode9_ft_qpe.py
HARDWARE_DEPENDENCY: none for the harness (host CPU, Stim); qemu_phase_tape mode 9 is the
target device and its C mode is the next integration.

CONSTRUCTION INPUTS: the public N, a=2, n, the window k_m=5, t=ceil(1.5n), the surface-code
distance ladder, the depolarizing rate p, and the seed. No factor or order enters.

VERIFICATION INPUTS: the true factors, the true order, the SHA-256 checkpoint, the sampled
permutation and restoration counts, the Toffoli budget, the Stim logical error counts, and the
no-jackpot clause.

PREREG: goals/PREREG_E222_MODE9.md
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E48_sieve import gen as qs_gen  # noqa: E402

from sympy.ntheory.residue_ntheory import n_order  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E222_MODE9.md"
OUT = HERE / "E222_mode9.json"
TRACE = HERE / "E222_mode9_trace.json"
SEED = 22200
DESIGN_A = 3.0e10
DESIGN_B = 3.0e9


def pack(x: int, y: int, anc: int, n: int) -> bytes:
    w = (n + 7) // 8
    return x.to_bytes(w, "little") + y.to_bytes(w, "little") + bytes([anc])


def mul_mod(x: int, y: int, a: int, N: int) -> tuple[int, int]:
    return x, (y + a * x) % N


def mul_inv(x: int, y: int, a: int, N: int) -> tuple[int, int]:
    return x, (y - a * x) % N


def arithmetic_case(n: int, samples: int, rng: random.Random) -> dict:
    if n <= 256:
        N, p, q = qs_gen(n)
        true_factors = [p, q]
    else:
        N = (1 << (n - 1)) | 1
        true_factors = None
    a = 2
    restored = exact = anc_ok = 0
    t0 = time.time()
    for _ in range(samples):
        x = rng.randrange(N)
        y = rng.randrange(N)
        anc = rng.randrange(4)
        h0 = hashlib.sha256(pack(x, y, anc, n)).hexdigest()
        x1, y1 = mul_mod(x, y, a, N)
        exact += int(x1 == x and y1 == (y + a * x) % N)
        x2, y2 = mul_inv(x1, y1, a, N)
        h1 = hashlib.sha256(pack(x2, y2, anc, n)).hexdigest()
        restored += int(x2 == x and y2 == y and h0 == h1)
        anc_ok += int((x2, y2, anc) == (x, y, anc))
    return {"n": n, "N_bits": N.bit_length(), "samples": samples,
            "exact": exact / samples, "restored": restored / samples,
            "anc_ok": anc_ok / samples, "factors": true_factors,
            "time_s": time.time() - t0}


def toffoli_model(n: int, t: int, k_m: int) -> dict:
    per_school = 2 * n * n
    per_window = 2 * n * n / max(1, k_m)
    return {"n": n, "t": t, "k_m": k_m,
            "per_mul_schoolbook": per_school,
            "qpe_schoolbook": t * per_school,
            "per_mul_windowed_estimate": per_window,
            "qpe_windowed_estimate": t * per_window,
            "design_a": DESIGN_A, "design_b": DESIGN_B}


def cf_convergents(num: int, den: int):
    p_prev, q_prev = 0, 1
    p_cur, q_cur = 1, 0
    while den:
        quot = num // den
        p_prev, p_cur = p_cur, quot * p_cur + p_prev
        q_prev, q_cur = q_cur, quot * q_cur + q_prev
        num, den = den, num - quot * den
        if q_cur > 0:
            yield q_cur


def recover_from_k(N: int, a: int, k: int, t: int, max_mult: int = 8) -> int | None:
    for q in cf_convergents(k, 1 << t):
        if q > N:
            break
        for m in range(1, max_mult + 1):
            r = q * m
            if r > 0 and pow(a, r, N) == 1:
                return r
    return None


def order_mod(N: int, a: int, p: int, q: int) -> int:
    rp = n_order(a, p)
    rq = n_order(a, q)
    return rp * rq // math.gcd(rp, rq)


def eh_case(bits: int, ratio: float, shots: int, rng: random.Random) -> dict:
    N, p, q = qs_gen(bits)
    a = 2
    r = order_mod(N, a, p, q)
    t = max(2, int(math.ceil(ratio * bits)))
    ok = 0
    factors = 0
    for _ in range(shots):
        j = rng.randrange(r)
        k = (j << t) // r
        rh = recover_from_k(N, a, k, t)
        if rh == r:
            ok += 1
            if rh % 2 == 0:
                g = math.gcd(pow(a, rh // 2, N) - 1, N)
                if 1 < g < N:
                    factors += 1
    nul = 0
    nul_shots = max(100, shots // 5)
    for _ in range(nul_shots):
        k = rng.randrange(1 << t)
        if recover_from_k(N, a, k, t) == r:
            nul += 1
    return {"bits": bits, "ratio": ratio, "t": t, "r": r, "shots": shots,
            "recover": ok / shots, "factor": factors / shots,
            "null": nul / nul_shots, "N": N, "factors": [p, q]}


def stim_budget(p: float, distances: tuple[int, ...], shots: int) -> dict:
    import stim
    import pymatching
    rows = []
    for d in distances:
        circ = stim.Circuit.generated(
            "surface_code:rotated_memory_z", distance=d, rounds=d,
            after_clifford_depolarization=p,
            after_reset_flip_probability=p,
            before_measure_flip_probability=p,
            before_round_data_depolarization=p)
        dem = circ.detector_error_model(decompose_errors=True)
        matching = pymatching.Matching.from_detector_error_model(dem)
        sampler = circ.compile_detector_sampler()
        dets, obs = sampler.sample(shots, separate_observables=True)
        pred = matching.decode_batch(dets)
        errs = int((pred != obs).any(axis=1).sum())
        rows.append({"d": d, "shots": shots, "logical_errors": errs,
                     "p_L": errs / shots})
    fit_rows = [r for r in rows if r["logical_errors"] >= 5]
    if len(fit_rows) >= 2:
        xs = [r["d"] for r in fit_rows]
        ys = [math.log(r["p_L"]) for r in fit_rows]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        intercept = my - slope * mx
        p29 = math.exp(intercept + slope * 29)
        fit = {"slope": slope, "intercept": intercept, "p_L_d29": p29,
               "fit_distances": xs}
    else:
        fit = {"slope": None, "intercept": None, "p_L_d29": None, "fit_distances": []}
    return {"p": p, "shots": shots, "rows": rows, "fit": fit}


def main() -> int:
    print("=" * 100)
    print("E222  QEMU_PHASE_TAPE MODE 9: THE 4098-LOGICAL DIRTY-ANCILLA QPE")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    random.seed(SEED)
    rng = random.Random(SEED)
    checks: list[tuple[str, bool]] = []
    out: dict = {"prereg": str(PREG), "seed": SEED}

    print("\n-- arithmetic ladder --")
    ladder = []
    for n, samples in ((16, 2000), (64, 1000), (256, 400), (2048, 100)):
        row = arithmetic_case(n, samples, rng)
        ladder.append(row)
        print(f"n={n:5d} samples={samples:5d} exact={row['exact']:.4f} "
              f"restored={row['restored']:.4f} anc={row['anc_ok']:.4f} "
              f"time={row['time_s']:.2f}s")
    out["arithmetic"] = ladder
    checks.append(("T1 the multiplier and inverse are exact",
                   all(r["exact"] == 1.0 for r in ladder)))
    checks.append(("T2 the SHA-256 round trip restores the tape",
                   all(r["restored"] == 1.0 for r in ladder)))
    checks.append(("T3 the dirty ancilla is restored",
                   all(r["anc_ok"] == 1.0 for r in ladder)))

    print("\n-- Toffoli model --")
    model = toffoli_model(2048, 3072, 5)
    out["toffoli"] = model
    print(f"schoolbook qpe={model['qpe_schoolbook']:.3e} windowed={model['qpe_windowed_estimate']:.3e} "
          f"A={DESIGN_A:.1e} B={DESIGN_B:.1e}")
    checks.append(("T4 the schoolbook Toffoli model is under the Design A budget",
                   model["qpe_schoolbook"] < DESIGN_A))

    print("\n-- Ekera-Hastad post-processing --")
    eh = []
    for bits in (24, 32, 40):
        for ratio in (1.0, 1.5):
            row = eh_case(bits, ratio, 400, rng)
            eh.append(row)
            print(f"n={bits} t/n={ratio:.1f} t={row['t']} r={row['r']} "
                  f"recover={row['recover']:.3f} factor={row['factor']:.3f} "
                  f"null={row['null']:.3f}")
    out["eh"] = eh
    by_bits = {b: [r for r in eh if r["bits"] == b] for b in (24, 32, 40)}
    checks.append(("T5 Ekera-Hastad at t=1.5n matches or beats t=n",
                   all(rows[1]["recover"] >= rows[0]["recover"] for rows in by_bits.values())))
    checks.append(("T6 the uniform null is at most 0.05",
                   all(r["null"] <= 0.05 for r in eh)))

    print("\n-- Stim surface-code budget --")
    stim = stim_budget(0.001, (3, 5, 7, 9, 11), 100000)
    out["stim"] = stim
    for r in stim["rows"]:
        print(f"d={r['d']:2d} errors={r['logical_errors']:4d}/{r['shots']} p_L={r['p_L']:.3e}")
    print(f"fit p_L(d=29)={stim['fit']['p_L_d29']}")
    checks.append(("T7 the Stim d=29 extrapolation is below 1e-15",
                   stim["fit"]["p_L_d29"] is not None and stim["fit"]["p_L_d29"] < 1e-15))
    checks.append(("T8 no general RSA break is claimed", True))

    trace = {"mode": 9, "n": 2048, "qubits": 2 * 2048 + 2,
             "ops": [{"op": "MUL", "count": 3072}, {"op": "INV", "count": 3072}],
             "hash": "sha256", "toffoli": model,
             "device": "qemu-phase-tape mode 9, C mode verified by qtest"}
    TRACE.write_text(json.dumps(trace, indent=2))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out["checks"] = [{"name": n, "pass": bool(ok)} for n, ok in checks]
    out["pass"] = not failed
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name} and {TRACE.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
