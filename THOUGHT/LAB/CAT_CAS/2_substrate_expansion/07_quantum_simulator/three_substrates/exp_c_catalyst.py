#!/usr/bin/env python3
"""
Experiment C — catalytic orientation bit.

Three levels of the question:

C1. Classical public state. The published data is p_m = (1+cos(2*pi*m*d/N))/N.
    For d and N-d this is the same vector. A catalyst is an auxiliary system
    initialized in a public state |c>. Any public channel on the joint system
    therefore produces the same joint state for d and N-d. No measurement,
    odd or even, can distinguish. This is not a symmetry argument; it is an
    identity of the inputs.

C2. Pure Fourier state. If the grating is the pure state
    |g_d> = sum_m e^{2*pi*i*m*d/N}|m>/sqrt(N), then the odd observable
    A = i(|k><k'| - |k'><k|) has expectation (2/N) sin(2*pi*(k-k')*d/N),
    which flips sign for N-d. The catalyst is not needed: the pure state
    already carries the quadrature. A symmetric catalyst cannot add a new
    odd observable; an asymmetric catalyst contributes its own odd moment,
    which is a public constant, not a function of d.

C3. Catalytic tape. The 49 tape lifecycle: borrow a public tape, XOR the
    grating's sign bit, read it, uncompute, verify SHA restoration. For the
    classical public state the intermediate tape distribution is identical
    for d and N-d, so the read is uninformative. For the pure state the
    intermediate bit flips, but that is a phase-sensitive measurement of the
    grating, not a catalytic effect. The final tape is restored in both cases.

C4. The data-processing theorem. If rho_d = rho_{N-d}, then for every public
    channel E and POVM {M_m}, Tr(M_m E(rho_d x |c><c|)) is identical for the
    two hypotheses. The only escape is an initial state correlated with d,
    i.e. an external odd reference. Numerically verified with random
    channels and random POVMs.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import unitary_group

N = 101
D = 17
D2 = N - D
rng = np.random.default_rng(20261128)


# ---------------------------------------------------------------------------
# C1: classical public state
# ---------------------------------------------------------------------------
def classical_dist(d, N):
    m = np.arange(N)
    p = (1.0 + np.cos(2 * math.pi * m * d / N)) / N
    return p / p.sum()


def random_catalyst(dim, rng):
    c = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    return c / np.linalg.norm(c)


def run_c1():
    print("=" * 104)
    print("C1. CLASSICAL PUBLIC STATE — identical input, identical output")
    print("=" * 104)
    p1 = classical_dist(D, N)
    p2 = classical_dist(D2, N)
    print(f"  max |p(d) - p(N-d)| = {np.max(np.abs(p1 - p2)):.3e}")

    dim_c = 4
    c = random_catalyst(dim_c, rng)
    rho1 = np.kron(np.diag(p1), np.outer(c, c.conj()))
    rho2 = np.kron(np.diag(p2), np.outer(c, c.conj()))
    print(f"  trace distance between joint states = "
          f"{0.5 * np.sum(np.abs(np.linalg.eigvalsh(rho1 - rho2))):.3e}")

    # random public unitary and computational-basis measurement
    U = unitary_group.rvs(N * dim_c, random_state=7)
    out1 = np.real(np.diag(U @ rho1 @ U.conj().T))
    out2 = np.real(np.diag(U @ rho2 @ U.conj().T))
    tv = 0.5 * np.sum(np.abs(out1 - out2))
    print(f"  random public unitary, TV distance  = {tv:.3e}")

    # likelihood ratio for a sample: exactly 1
    lr = np.max(np.abs(p1 / np.maximum(p2, 1e-300)))
    print(f"  max likelihood ratio p(d)/p(N-d)    = {lr:.15f}")

    # a catalyst correlated with d would distinguish; show what that means
    c_corr = np.zeros(dim_c, dtype=complex)
    c_corr[D % dim_c] = 1.0
    c_corr2 = np.zeros(dim_c, dtype=complex)
    c_corr2[D2 % dim_c] = 1.0
    rho1c = np.kron(np.diag(p1), np.outer(c_corr, c_corr.conj()))
    rho2c = np.kron(np.diag(p2), np.outer(c_corr2, c_corr2.conj()))
    tv_corr = 0.5 * np.sum(np.abs(np.linalg.eigvalsh(rho1c - rho2c)))
    print(f"  correlated catalyst, trace distance = {tv_corr:.3e}  "
          f"(the catalyst is the reference)")

    return {
        "public_diff": float(np.max(np.abs(p1 - p2))),
        "joint_trace_distance": float(0.5 * np.sum(np.abs(np.linalg.eigvalsh(rho1 - rho2)))),
        "random_unitary_tv": float(tv),
        "likelihood_ratio": float(lr),
        "correlated_catalyst_trace_distance": float(tv_corr),
    }


# ---------------------------------------------------------------------------
# C2: pure Fourier state and odd observables
# ---------------------------------------------------------------------------
def fourier_state(d, N):
    m = np.arange(N)
    return np.exp(2j * math.pi * m * d / N) / math.sqrt(N)


def reflection(N):
    R = np.zeros((N, N), dtype=complex)
    for m in range(N):
        R[(-m) % N, m] = 1.0
    return R


def odd_operator(k, kp, N):
    O = np.zeros((N, N), dtype=complex)
    O[k, kp] = 1j
    O[kp, k] = -1j
    return O


def run_c2():
    print("\n" + "=" * 104)
    print("C2. PURE FOURIER STATE — the odd observable exists without a catalyst")
    print("=" * 104)
    g1 = fourier_state(D, N)
    g2 = fourier_state(D2, N)
    R = reflection(N)
    print(f"  R|g_d> == |g_(N-d)>: {np.max(np.abs(R @ g1 - g2)):.3e}")
    print(f"  <g_d|g_(N-d)> = {np.vdot(g1, g2):.3e}")

    print(f"\n  {'k':>3} {'kprime':>7} {'<A>_d':>12} {'<A>_N-d':>12} {'sum':>10}")
    print("  " + "-" * 52)
    rows = []
    for k, kp in ((0, 1), (0, 2), (3, 7), (10, 11)):
        A = odd_operator(k, kp, N)
        a1 = np.vdot(g1, A @ g1).real
        a2 = np.vdot(g2, A @ g2).real
        pred = (2.0 / N) * math.sin(2 * math.pi * (k - kp) * D / N)
        print(f"  {k:>3} {kp:>7} {a1:>12.6f} {a2:>12.6f} {a1 + a2:>10.1e}")
        rows.append({"k": k, "kprime": kp, "A_d": a1, "A_Nd": a2,
                     "pred": pred, "sum": a1 + a2})

    # diagonal observable is independent of d
    Od = np.diag(rng.normal(size=N))
    d1 = np.vdot(g1, Od @ g1).real
    d2 = np.vdot(g2, Od @ g2).real
    print(f"\n  random diagonal observable: <O>_d={d1:.6f}, "
          f"<O>_N-d={d2:.6f}, diff={d1-d2:.2e}")

    # catalyst factorization: O = B (odd on catalyst) x A (odd on grating)
    print("\n  Catalyst factorization for B odd on the catalyst, A odd on the grating:")
    B = np.array([[0, 1], [1, 0]], dtype=complex)  # odd under |0>->|0>, |1>->-|1>
    A = odd_operator(0, 1, N)
    catalysts = {
        "|0> (symmetric)": np.array([1, 0], dtype=complex),
        "|1> (symmetric)": np.array([0, 1], dtype=complex),
        "|+> (asymmetric)": np.array([1, 1], dtype=complex) / math.sqrt(2),
    }
    print(f"  {'catalyst':>18} {'<c|B|c>':>10} {'<A>_d':>10} "
          f"{'joint_d':>10} {'joint_N-d':>11} {'diff':>10}")
    print("  " + "-" * 74)
    cat_rows = []
    for name, c in catalysts.items():
        b = np.vdot(c, B @ c).real
        a = np.vdot(g1, A @ g1).real
        a2 = np.vdot(g2, A @ g2).real
        j1 = b * a
        j2 = b * a2
        print(f"  {name:>18} {b:>10.4f} {a:>10.4f} {j1:>10.4f} "
              f"{j2:>11.4f} {j1-j2:>10.4f}")
        cat_rows.append({"catalyst": name, "B": b, "A_d": a, "A_Nd": a2,
                         "joint_d": j1, "joint_Nd": j2, "diff": j1 - j2})

    # classical state: the same factorization, but <A> = 0
    print("\n  Same catalyst with the CLASSICAL public state (diagonal rho):")
    p1 = classical_dist(D, N)
    p2 = classical_dist(D2, N)
    for name, c in catalysts.items():
        b = np.vdot(c, B @ c).real
        a = float(np.sum(p1 * np.diag(A).real))
        a2 = float(np.sum(p2 * np.diag(A).real))
        print(f"  {name:>18} <A>_d={a:+.1e} <A>_N-d={a2:+.1e} "
              f"diff={a-a2:.1e}")

    return {"rows": rows, "catalysts": cat_rows,
            "diagonal_diff": float(d1 - d2),
            "state_overlap": float(abs(np.vdot(g1, g2)))}


# ---------------------------------------------------------------------------
# C3: catalytic tape
# ---------------------------------------------------------------------------
def run_c3():
    print("\n" + "=" * 104)
    print("C3. CATALYTIC TAPE — the intermediate bit and the restored hash")
    print("=" * 104)
    # tape: 8 public bits, initialized to a fixed public pattern
    tape0 = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=np.uint8)
    h0 = hashlib.sha256(tape0.tobytes()).hexdigest()

    # the grating's sign bit at a fixed public m
    m = 1
    bit_d = int(math.sin(2 * math.pi * m * D / N) > 0)
    bit_nd = int(math.sin(2 * math.pi * m * D2 / N) > 0)
    print(f"  grating sign bit at m={m}: d -> {bit_d}, N-d -> {bit_nd}")

    tape_d = tape0.copy()
    tape_d[0] ^= bit_d
    tape_nd = tape0.copy()
    tape_nd[0] ^= bit_nd
    intermediate_differs = bool(not np.array_equal(tape_d, tape_nd))
    print(f"  intermediate tape(d)   = {tape_d.tolist()}")
    print(f"  intermediate tape(N-d) = {tape_nd.tolist()}")
    print(f"  intermediate differ?   = {intermediate_differs}")

    # uncompute
    tape_d[0] ^= bit_d
    tape_nd[0] ^= bit_nd
    hd = hashlib.sha256(tape_d.tobytes()).hexdigest()
    hnd = hashlib.sha256(tape_nd.tobytes()).hexdigest()
    print(f"  restored hash equal?   = {hd == h0 and hnd == h0}")
    print(f"  final tape(d)          = {tape_d.tolist()}")

    # but the intermediate bit is a phase-sensitive measurement of the grating.
    # For the classical public state, the bit is a sample from the grating's
    # distribution, which is identical for d and N-d.
    print("\n  For the classical public state, the bit is a sample:")
    p1 = classical_dist(D, N)
    p2 = classical_dist(D2, N)
    # probability that sin(2*pi*m*x/N) > 0 under p1 and p2
    mvals = np.arange(N)
    sign = (np.sin(2 * math.pi * m * mvals / N) > 0).astype(float)
    q1 = float(np.sum(p1 * sign))
    q2 = float(np.sum(p2 * sign))
    print(f"  P(bit=1 | d)   = {q1:.12f}")
    print(f"  P(bit=1 | N-d) = {q2:.12f}")
    print(f"  difference     = {q1 - q2:.3e}")
    print("  the tape's intermediate distribution is identical; the restored")
    print("  tape is identical; only the pure-state phase would make the bit")
    print("  deterministic, and that is the missing quadrature itself.")

    # ------------------------------------------------------------------
    # C3b: a tape built ONLY from the public samples
    # ------------------------------------------------------------------
    print("\n" + "-" * 104)
    print("C3b. PUBLIC-SAMPLE TAPE — the bit is a function of (k_i, b_i) only")
    print("-" * 104)
    # Generate samples for d and N-d with the same k_i and the same seed.
    # Since the sampling probabilities are identical, the b_i are identical.
    rng_s = np.random.default_rng(4242)
    M = 2000
    k = rng_s.integers(0, N, size=M)
    u = rng_s.random(M)
    p_d = (1 + np.cos(2 * math.pi * k * D / N)) / 2
    p_nd = (1 + np.cos(2 * math.pi * k * D2 / N)) / 2
    b_d = np.where(u < p_d, 1.0, -1.0)
    b_nd = np.where(u < p_nd, 1.0, -1.0)
    print(f"  max |p_d - p_nd| over samples = {np.max(np.abs(p_d - p_nd)):.3e}")
    print(f"  samples identical?            = {np.array_equal(b_d, b_nd)}")

    # a public tape that stores the majority sign of b at k = m
    mask = (k == m)
    tape_pub_d = tape0.copy()
    tape_pub_nd = tape0.copy()
    bit_pub_d = int(np.sign(np.sum(b_d[mask])) > 0) if mask.any() else 0
    bit_pub_nd = int(np.sign(np.sum(b_nd[mask])) > 0) if mask.any() else 0
    tape_pub_d[0] ^= bit_pub_d
    tape_pub_nd[0] ^= bit_pub_nd
    print(f"  public bit(d)   = {bit_pub_d}, public bit(N-d) = {bit_pub_nd}")
    print(f"  public tapes identical? = {np.array_equal(tape_pub_d, tape_pub_nd)}")

    # many-sample tape: estimate the even fold-answer a = min(d, N-d)
    # from the public samples, and show the orientation is 50/50.
    grid = np.arange(N)
    score = np.zeros(N)
    for kk, bb in zip(k, b_d):
        score += bb * np.cos(2 * math.pi * kk * grid / N)
    a_hat = int(np.argmax(score))
    a_hat = min(a_hat, N - a_hat)
    a_true = min(D, D2)
    print(f"  even fold-answer: a_hat={a_hat}, a_true={a_true}, "
          f"correct={a_hat == a_true}")
    print("  the public tape recovers a = min(d, N-d); the orientation is")
    print("  still 50/50 because the two peaks are exactly tied.")

    return {"bit_d": bit_d, "bit_nd": bit_nd,
            "intermediate_differs": intermediate_differs,
            "restored": bool(hd == h0 and hnd == h0),
            "P_bit_d": q1, "P_bit_Nd": q2, "P_diff": q1 - q2,
            "public_samples_identical": bool(np.array_equal(b_d, b_nd)),
            "public_bit_d": bit_pub_d, "public_bit_Nd": bit_pub_nd,
            "public_tapes_identical": bool(np.array_equal(tape_pub_d, tape_pub_nd)),
            "a_hat": a_hat, "a_true": a_true}


# ---------------------------------------------------------------------------
# C4: data-processing theorem with random channels and POVMs
# ---------------------------------------------------------------------------
def run_c4():
    print("\n" + "=" * 104)
    print("C4. DATA-PROCESSING THEOREM — random channel, random POVM")
    print("=" * 104)
    p1 = classical_dist(D, N)
    p2 = classical_dist(D2, N)
    dim_c = 3
    c = random_catalyst(dim_c, rng)
    rho1 = np.kron(np.diag(p1), np.outer(c, c.conj()))
    rho2 = np.kron(np.diag(p2), np.outer(c, c.conj()))
    dim = N * dim_c

    # random unitary channel + random POVM (a random unitary followed by a
    # computational-basis measurement is a POVM; repeat with several seeds)
    tvs = []
    for seed in range(10):
        U = unitary_group.rvs(dim, random_state=seed)
        out1 = np.real(np.diag(U @ rho1 @ U.conj().T))
        out2 = np.real(np.diag(U @ rho2 @ U.conj().T))
        tvs.append(0.5 * np.sum(np.abs(out1 - out2)))
    print(f"  10 random unitaries: max TV = {max(tvs):.3e}, "
          f"mean TV = {np.mean(tvs):.3e}")

    # a genuinely random POVM with 4 outcomes
    tvs_povm = []
    for seed in range(10):
        rng2 = np.random.default_rng(seed)
        Ms = []
        acc = np.zeros((dim, dim), dtype=complex)
        for _ in range(3):
            A = rng2.normal(size=(dim, dim)) + 1j * rng2.normal(size=(dim, dim))
            M = A.conj().T @ A
            Ms.append(M)
            acc += M
        # normalize so sum M = I: use the square-root normalization
        w, V = np.linalg.eigh(acc)
        acc_inv = V @ np.diag(1.0 / np.sqrt(w)) @ V.conj().T
        Ms = [acc_inv @ M @ acc_inv for M in Ms]
        Mlast = np.eye(dim, dtype=complex) - sum(Ms)
        Ms.append(Mlast)
        p = [float(np.real(np.trace(M @ rho1))) for M in Ms]
        q = [float(np.real(np.trace(M @ rho2))) for M in Ms]
        tvs_povm.append(0.5 * sum(abs(a - b) for a, b in zip(p, q)))
    print(f"  10 random POVMs:    max TV = {max(tvs_povm):.3e}, "
          f"mean TV = {np.mean(tvs_povm):.3e}")

    # the escape: a catalyst correlated with d
    c1 = np.zeros(dim_c, dtype=complex); c1[D % dim_c] = 1.0
    c2 = np.zeros(dim_c, dtype=complex); c2[D2 % dim_c] = 1.0
    rho1c = np.kron(np.diag(p1), np.outer(c1, c1.conj()))
    rho2c = np.kron(np.diag(p2), np.outer(c2, c2.conj()))
    U = unitary_group.rvs(dim, random_state=99)
    out1 = np.real(np.diag(U @ rho1c @ U.conj().T))
    out2 = np.real(np.diag(U @ rho2c @ U.conj().T))
    tv_corr = 0.5 * np.sum(np.abs(out1 - out2))
    print(f"  correlated catalyst: TV = {tv_corr:.3e}  "
          f"(the catalyst carries the reference)")

    return {"max_tv_unitary": float(max(tvs)),
            "mean_tv_unitary": float(np.mean(tvs)),
            "max_tv_povm": float(max(tvs_povm)),
            "mean_tv_povm": float(np.mean(tvs_povm)),
            "correlated_tv": float(tv_corr)}


def main():
    c1 = run_c1()
    c2 = run_c2()
    c3 = run_c3()
    c4 = run_c4()
    out = {"c1": c1, "c2": c2, "c3": c3, "c4": c4}
    with open(Path(__file__).with_name("exp_c_catalyst_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("C VERDICT")
    print("=" * 104)
    print("  - the classical public state is identical for d and N-d, so the")
    print("    joint state with any public catalyst is identical. No odd or even")
    print("    observable can distinguish them; random channels/POVMs give TV=0.")
    print("  - the pure Fourier state already carries the odd quadrature. A")
    print("    symmetric catalyst cannot add a new odd observable; an asymmetric")
    print("    catalyst contributes its own odd moment, a public constant.")
    print("  - the catalytic tape restores bit-for-bit, but its intermediate bit")
    print("    is either a sample from the identical classical distribution or a")
    print("    phase-sensitive measurement of the pure state. It is not a new")
    print("    source of orientation.")
    print("  - the only escape is a catalyst correlated with d, i.e. an external")
    print("    odd reference. That is the 50.6 missing quadrature, renamed.")


if __name__ == "__main__":
    main()
