"""T1b: map the thermal-time failure across chain length and boundary size.

FRAME: calibration

T1 found D = 1.3-1.4 at n=8, boundary A = 3 sites, for every beta > 0. That is one point.
This sweeps n in {6, 8, 10} and |A| in {1, 2, 3, 4} at beta in {0.5, 1, 2}, t = 1.

D = relative Frobenius discrepancy between the modular flow of rho_A and the physical flow
restricted to the same observable, averaged over 5 random Hermitian observables on A.

The question is whether the failure is generic in this family or depends on the boundary
size. No general claim is made either way; the sweep maps the tested class.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NS = (6, 8, 10)
NAS = (1, 2, 3, 4)
BETAS = (0.5, 1.0, 2.0)
T = 1.0
TRIALS = 5
J, H_FIELD = 1.0, 1.0

SZ = np.array([[1.0, 0.0], [0.0, -1.0]])
SX = np.array([[0.0, 1.0], [1.0, 0.0]])
I2 = np.eye(2)


def kron_list(ops):
    out = np.array([[1.0]])
    for o in ops:
        out = np.kron(out, o)
    return out


def hamiltonian(n):
    dim = 2 ** n
    h = np.zeros((dim, dim))
    for i in range(n - 1):
        ops = [I2] * n
        ops[i] = SZ
        ops[i + 1] = SZ
        h -= J * kron_list(ops)
    for i in range(n):
        ops = [I2] * n
        ops[i] = SX
        h -= H_FIELD * kron_list(ops)
    return h


def partial_trace_b(rho, na, nb):
    dim_a, dim_b = 2 ** na, 2 ** nb
    r = rho.reshape(dim_a, dim_b, dim_a, dim_b)
    return np.einsum("ibjb->ij", r)


def mat_log_herm(m, eps=1e-14):
    w, v = np.linalg.eigh(m)
    w = np.clip(w, eps, None)
    return (v * np.log(w)) @ v.conj().T


def unitary_from_herm(g, t):
    w, v = np.linalg.eigh(g)
    return (v * np.exp(1j * w * t)) @ v.conj().T


def main():
    rng = np.random.default_rng(20261201)
    rows = []
    print(f"{'n':>3} {'beta':>5} {'|A|':>4} {'D':>8} {'sd':>8}")
    for n in NS:
        h = hamiltonian(n)
        evals, evecs = np.linalg.eigh(h)
        for beta in BETAS:
            rho = (evecs * np.exp(-beta * evals)) @ evecs.T
            rho = rho / np.trace(rho)
            for na in NAS:
                rho_a = partial_trace_b(rho, na, n - na)
                rho_a = (rho_a + rho_a.conj().T) / 2
                k_a = -mat_log_herm(rho_a)  # K = -ln rho
                obs = []
                for _ in range(TRIALS):
                    m = rng.normal(size=(2 ** na, 2 ** na))
                    obs.append((m + m.T) / 2)
                ds = []
                for o_a in obs:
                    o_full = np.kron(o_a, np.eye(2 ** (n - na)))
                    a = np.kron(
                        unitary_from_herm(k_a, T) @ o_a
                        @ unitary_from_herm(k_a, T).conj().T,
                        np.eye(2 ** (n - na)))
                    b = (unitary_from_herm(h, beta * T) @ o_full
                         @ unitary_from_herm(h, beta * T).conj().T)
                    denom = np.linalg.norm(o_full)
                    ds.append(np.linalg.norm(a - b) / denom if denom > 0 else 0.0)
                d = float(np.mean(ds))
                sd = float(np.std(ds, ddof=1))
                assert -1e-9 <= d <= 2.0 + 1e-9, f"norm ratio out of range: {d}"
                rows.append({"n": n, "beta": beta, "na": na, "D": d, "sd": sd,
                             "n_observables": TRIALS})
                print(f"{n:>3} {beta:>5.1f} {na:>4} {d:>8.4f} {sd:>8.4f}", flush=True)

    out = {"ns": list(NS), "nas": list(NAS), "betas": list(BETAS), "t": T,
           "trials": TRIALS, "J": J, "h": H_FIELD, "rows": rows}
    (HERE / "T1b_modular_grid.json").write_text(json.dumps(out, indent=2))
    print("\nwrote T1b_modular_grid.json")


if __name__ == "__main__":
    main()
