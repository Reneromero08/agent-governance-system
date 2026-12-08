"""T1: does the boundary's modular flow reproduce the physical flow?

FRAME: calibration

The Connes-Rovelli thermal-time question, per GOAL_V3.md D3. Never run before because it
was assumed to need infrastructure it does not: scipy has logm and eigendecomposition is
exact for these sizes.

Setup
  spin-1/2 transverse-field Ising chain, open boundary, n = 8
      H = -J sum_i sz_i sz_{i+1} - h sum_i sx_i        J = 1, h = 1
  boundary A = first 3 sites, bulk B = remaining 5
  Gibbs state rho = e^{-beta H} / Z
  rho_A = Tr_B rho ;  K_A = -ln rho_A
  modular flow on A      sigma_t^A(O)      = e^{i K_A t} O e^{-i K_A t}  (on A, tensored
                                              with the identity on B)
  physical modular flow  sigma_t^full(O)   = e^{i beta H t} O e^{-i beta H t}
                                              (exact for any Gibbs state)

The two are equal on the FULL algebra by construction. The question is whether the
reduced state's modular flow agrees with the restriction of the full one. Report

    D(t) = || sigma_t^A(O) - sigma_t^full(O) ||_F / ||O||_F

averaged over random Hermitian O supported on A, as a function of beta and t.

At beta = 0 both flows are trivial and D = 0. That is a sanity check, not a result.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 8
NA = 3
J, H_FIELD = 1.0, 1.0
BETAS = (0.0, 0.5, 1.0, 2.0, 5.0)
TIMES = (0.1, 0.5, 1.0, 2.0)
TRIALS = 5


def kron_list(ops):
    out = np.array([[1.0]])
    for o in ops:
        out = np.kron(out, o)
    return out


SZ = np.array([[1.0, 0.0], [0.0, -1.0]])
SX = np.array([[0.0, 1.0], [1.0, 0.0]])
I2 = np.eye(2)


def hamiltonian():
    dim = 2 ** N
    H = np.zeros((dim, dim))
    for i in range(N - 1):
        ops = [I2] * N
        ops[i] = SZ
        ops[i + 1] = SZ
        H -= J * kron_list(ops)
    for i in range(N):
        ops = [I2] * N
        ops[i] = SX
        H -= H_FIELD * kron_list(ops)
    return H


def partial_trace_B(rho, na, nb):
    """Trace out the last nb sites, returning the na-site reduced state."""
    dim_a, dim_b = 2 ** na, 2 ** nb
    r = rho.reshape(dim_a, dim_b, dim_a, dim_b)
    return np.einsum("ibjb->ij", r)


def mat_log_herm(m, eps=1e-14):
    w, v = np.linalg.eigh(m)
    w = np.clip(w, eps, None)
    return (v * np.log(w)) @ v.conj().T


def unitary_from_herm(G, t):
    """e^{i G t} for Hermitian G. eigh must be called on G, not on 1j*G."""
    w, v = np.linalg.eigh(G)
    return (v * np.exp(1j * w * t)) @ v.conj().T


def modular_flow(K, O, t):
    U = unitary_from_herm(K, t)
    return U @ O @ U.conj().T


def physical_flow(H, O, t, beta):
    U = unitary_from_herm(H, beta * t)
    return U @ O @ U.conj().T


def main():
    H = hamiltonian()
    dim = 2 ** N
    evals, evecs = np.linalg.eigh(H)
    eyeA = np.eye(2 ** NA)
    out = {"n": N, "na": NA, "J": J, "h": H_FIELD, "betas": list(BETAS),
           "times": list(TIMES), "rows": []}

    rng = np.random.default_rng(11)
    obs = []
    for _ in range(TRIALS):
        A = rng.normal(size=(2 ** NA, 2 ** NA))
        obs.append((A + A.T) / 2)

    print(f"n={N}, boundary A={NA} sites, J={J}, h={H_FIELD}")
    print(f"{'beta':>6} " + " ".join(f"{'D(t=' + str(t) + ')':>10}" for t in TIMES))
    for beta in BETAS:
        rho = (evecs * np.exp(-beta * evals)) @ evecs.T
        rho = rho / np.trace(rho)
        rho_A = partial_trace_B(rho, NA, N - NA)
        rho_A = (rho_A + rho_A.conj().T) / 2
        K_A = -mat_log_herm(rho_A)  # K = -ln rho
        row = {"beta": beta, "D": {}}
        vals = []
        for t in TIMES:
            ds = []
            for O_A in obs:
                O_full = np.kron(O_A, np.eye(2 ** (N - NA)))
                # modular flow acts on A, then extends trivially to B
                a = np.kron(modular_flow(K_A, O_A, t), np.eye(2 ** (N - NA)))
                b = physical_flow(H, O_full, t, beta)
                denom = np.linalg.norm(O_full)
                ds.append(np.linalg.norm(a - b) / denom if denom > 0 else 0.0)
            d = float(np.mean(ds))
            sd = float(np.std(ds, ddof=1))
            se = sd / np.sqrt(len(ds))
            assert -1e-9 <= d <= 2.0 + 1e-9, f"norm ratio out of range: {d}"
            row["D"][str(t)] = d
            row.setdefault("sd", {})[str(t)] = sd
            row.setdefault("se", {})[str(t)] = se
            row.setdefault("n_observables", len(ds))
            vals.append(d)
        print(f"{beta:>6.2f} " + " ".join(f"{v:>10.4f}" for v in vals), flush=True)
        print(f"{'':>6} " + " ".join(f"{'+-' + format(row['sd'][str(t)], '.4f'):>10}"
                                     for t in TIMES), flush=True)
        out["rows"].append(row)

    (HERE / "T1_modular_flow.json").write_text(json.dumps(out, indent=2))
    print()
    print("D = relative Frobenius discrepancy between the boundary modular flow and the")
    print("    physical flow, mean +- sd over 5 random Hermitian observables on A.")
    print("    The second row under each beta is the standard deviation across observables.")
    print("wrote T1_modular_flow.json")


if __name__ == "__main__":
    main()
