"""T1c: is the thermal-time failure quantum, or is it the reduction?

FRAME: calibration

T1 and T1b use the transverse-field Ising chain (h = 1). At h = 0 the Hamiltonian is
diagonal in the z basis: the Gibbs state, rho_A, and K_A are all diagonal, so the modular
flow is classical. If the discrepancy survives at h = 0, the failure is not due to
non-commutativity; it is the reduction itself. If it vanishes, the failure is quantum.

Same metric as T1b: relative Frobenius discrepancy between the modular flow of rho_A and
the physical flow, n = 8, boundary A = 3 sites, beta = 1, t = 1, 5 random observables.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N, NA, BETA, T = 8, 3, 1.0, 1.0
TRIALS = 5


def load_t1b():
    spec = importlib.util.spec_from_file_location("t1b", HERE / "T1b_modular_grid.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    t1b = load_t1b()
    rng = np.random.default_rng(20261201)
    obs = []
    for _ in range(TRIALS):
        m = rng.normal(size=(2 ** NA, 2 ** NA))
        obs.append((m + m.T) / 2)

    rows = []
    print(f"n={N}, A={NA}, beta={BETA}, t={T}")
    for h in (1.0, 0.0):
        t1b.H_FIELD = h
        H = t1b.hamiltonian(N)
        evals, evecs = np.linalg.eigh(H)
        rho = (evecs * np.exp(-BETA * evals)) @ evecs.T
        rho /= np.trace(rho)
        rho_a = t1b.partial_trace_b(rho, NA, N - NA)
        rho_a = (rho_a + rho_a.conj().T) / 2
        K = -t1b.mat_log_herm(rho_a)  # K = -ln rho
        ds = []
        for o_a in obs:
            o_full = np.kron(o_a, np.eye(2 ** (N - NA)))
            ua = t1b.unitary_from_herm(K, T)
            a = np.kron(ua @ o_a @ ua.conj().T, np.eye(2 ** (N - NA)))
            uh = t1b.unitary_from_herm(H, BETA * T)
            b = uh @ o_full @ uh.conj().T
            ds.append(np.linalg.norm(a - b) / np.linalg.norm(o_full))
        d = float(np.mean(ds))
        sd = float(np.std(ds, ddof=1))
        rows.append({"h": h, "D": d, "sd": sd})
        print(f"  h={h:.1f}: D={d:.4f} +- {sd:.4f}")

    out = {"n": N, "na": NA, "beta": BETA, "t": T, "rows": rows}
    (HERE / "T1c_commuting.json").write_text(json.dumps(out, indent=2))
    print("wrote T1c_commuting.json")


if __name__ == "__main__":
    main()
