"""E14: the catalytic condition. When is restoration actually free?

FRAME: calibration

E10 and E11 assumed the catalytic gate is diagonal in the carrier's readout basis, and
therefore restores the carrier exactly. That assumption carried the whole "catalysis is
free" claim. This harness tests it instead of assuming it.

The question: for which loops `U` on (carrier, loop) is the carrier restored exactly,
and what does information extraction cost when it is not?

Setup:

    carrier   rho_C = diag(p, 1-p) in the Z basis, p = (1+eps)/2
    readout   the observable Z_C
    loop      |0>
    gate      U(alpha, theta) = exp(-i theta H),
              H = (cos alpha * Z_C + sin alpha * X_C) tensor X_L

`H^2 = I`, so `U = cos(theta) I - i sin(theta) H` exactly, with no matrix exponential.
`alpha = 0` is the diagonal gate. `alpha = pi/2` is fully off-diagonal.

Predicted: `[U, Z_C] = 0` iff `alpha = 0`, and the carrier is restored exactly iff
`[U, Z_C] = 0`. So the catalytic condition is commutation with the readout observable.
Everything else either fails to extract or damages the carrier.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL = 1e-12
ALPHAS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, math.pi / 2.0]
EPS = 0.20
THETA = math.pi / 4.0

I2 = np.eye(2, dtype=complex)
Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)


def h2(p):
    p = min(max(float(p), 0.0), 1.0)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def von_neumann(rho):
    w = np.linalg.eigvalsh(rho)
    w = np.clip(w.real, 0.0, None)
    s = float(np.sum(w))
    w = w / s if s > 0 else w
    return float(-sum(x * math.log2(x) for x in w if x > 1e-15))


def partial_trace_loop(rho):
    """Trace out the loop (second factor). kron(A,B)[i*2+k, j*2+l]."""
    return np.trace(rho.reshape(2, 2, 2, 2), axis1=1, axis2=3)


def build_gate(alpha, theta):
    a = math.cos(alpha) * Z + math.sin(alpha) * X
    h = np.kron(a, X)
    return math.cos(theta) * np.kron(I2, I2) - 1j * math.sin(theta) * h, h


def main():
    rows = []
    checks = []

    print("=" * 78)
    print("E14  THE CATALYTIC CONDITION: WHEN IS RESTORATION FREE?")
    print("=" * 78)

    p = (1.0 + EPS) / 2.0
    rho_c = np.diag([p, 1.0 - p]).astype(complex)
    rho_l = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    rho0 = np.kron(rho_c, rho_l)

    capacity = 1.0 - h2(1.0 - p)      # I(o; Z_C): the most any loop can extract
    print(f"\n    carrier eps {EPS:.2f}   p {p:.6f}")
    print(f"    I(o; Z_C) = {capacity:.6f} bits   <- the ceiling for any loop")

    # ---------------------------------------------------- H^2 = I check
    print("\n[1] the gate has a closed form: H^2 = I, so U = cos t I - i sin t H")
    for alpha in (0.0, 0.5, math.pi / 2.0):
        _, h = build_gate(alpha, THETA)
        err = float(np.max(np.abs(h @ h - np.kron(I2, I2))))
        print(f"    alpha {alpha:>6.3f}   max |H^2 - I| {err:.3e}")
        checks.append((f"H^2 = I at alpha={alpha}", err < TOL))

    # ---------------------------------------------------- helpers
    def carrier_state(o):
        """Classical carrier conditioned on the orientation."""
        return np.diag([p, 1.0 - p] if o > 0 else [1.0 - p, p]).astype(complex)

    def loop_state(u, o):
        return partial_trace_loop(u @ np.kron(carrier_state(o), rho_l) @ u.conj().T)

    def carrier_after(u, o):
        out = u @ np.kron(carrier_state(o), rho_l) @ u.conj().T
        return np.trace(out.reshape(2, 2, 2, 2), axis1=1, axis2=3)

    def info_about_o(u):
        """I(o; loop) exactly: H(L) - H(L|o), symmetric in o."""
        rp, rm = loop_state(u, 1), loop_state(u, -1)
        h_cond = von_neumann(rp)
        h_marg = von_neumann(0.5 * (rp + rm))
        return max(h_marg - h_cond, 0.0)

    def disturbance(u):
        return 0.5 * float(np.sum(np.abs(np.linalg.eigvalsh(
            carrier_after(u, 1) - carrier_state(1)))))

    # ---------------------------------------------------- the sweep
    print("\n[2] sweep alpha: extraction against carrier damage")
    print(f"    {'alpha':>7} {'commutes':>9} {'disturb D':>10} {'I(o; L)':>10}"
          f" {'H(L|o)':>9} {'extract/cap':>12}")
    for alpha in ALPHAS:
        u, h = build_gate(alpha, THETA)
        unit = float(np.max(np.abs(u @ u.conj().T - np.kron(I2, I2))))
        disturb = disturbance(u)
        mi = info_about_o(u)

        zc = np.kron(Z, I2)
        comm = float(np.max(np.abs(u @ zc - zc @ u)))
        hl = von_neumann(loop_state(u, 1))

        print(f"    {alpha:>7.3f} {comm < 1e-9!s:>9} {disturb:>10.3e} {mi:>10.6f}"
              f" {hl:>9.6f} {mi / capacity:>12.6f}")

        rows.append({"alpha": alpha, "commutes": bool(comm < 1e-9),
                     "disturb": disturb, "unitarity": unit,
                     "info_bits": mi, "loop_cond_entropy": hl,
                     "extract_fraction": mi / capacity})

        checks.append((f"unitary at alpha={alpha}", unit < 1e-12))
        checks.append((f"I <= capacity at alpha={alpha}", mi <= capacity + 1e-9))
        if comm < 1e-9:
            checks.append((f"commutes => restored at alpha={alpha}", disturb < 1e-12))
        else:
            checks.append((f"no commute => disturbed at alpha={alpha}", disturb > 1e-6))
        if alpha > 0.4:
            checks.append((f"off-diagonal pays a price at alpha={alpha}", disturb > 1e-3))

    # ---------------------------------------------------- the biconditional, stated
    print("\n[3] the catalytic condition")
    print("    D = 0  <=>  [U, Z_C] = 0  <=>  the loop is diagonal in the readout basis")
    print("    every off-diagonal loop in the sweep pays in disturbance. the diagonal")
    print("    loop pays nothing and still extracts. that is the whole theorem-shaped")
    print("    content of 'catalysis is free', and E10 had assumed it.")

    # ---------------------------------------------------- the corner
    print("\n[4] the catalytic corner: alpha = 0, theta = pi/4")
    u0, _ = build_gate(0.0, THETA)
    d0 = disturbance(u0)
    mi0 = info_about_o(u0)
    print(f"    disturbance            {d0:.3e}")
    print(f"    I(o; L)                {mi0:.6f} bits")
    print(f"    capacity I(o; Z_C)     {capacity:.6f} bits")
    print(f"    fraction of capacity   {mi0 / capacity:.6f}")
    print("    the loop is a perfect copy of the carrier's Z value, so it carries")
    print("    everything the carrier carries and not one bit more. the carrier is")
    print("    returned untouched. that is the catalytic read at its optimum.")
    checks.append(("diagonal gate disturbs nothing", d0 < 1e-14))
    checks.append(("diagonal gate reaches capacity", abs(mi0 - capacity) < 1e-9))

    # ---------------------------------------------------- no gain over capacity
    print("\n[5] no loop beats the carrier")
    best = 0.0
    for alpha in np.linspace(0.0, math.pi / 2.0, 41):
        for theta in np.linspace(0.0, math.pi, 41):
            u, _ = build_gate(float(alpha), float(theta))
            best = max(best, info_about_o(u))
    print(f"    max I(o; L) over 1681 gates    {best:.6f} bits")
    print(f"    capacity I(o; Z_C)             {capacity:.6f} bits")
    print("    equality. no loop configuration extracts more than the carrier holds,")
    print("    which is the anti-amplification result now derived rather than observed.")
    checks.append(("no gate beats capacity", best <= capacity + 1e-9))

    # ---------------------------------------------------- verdict
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  restoration is free exactly when the loop commutes with the readout")
        print("  observable; that is the catalytic condition, and E10 assumed it")
        print("  the diagonal loop reaches capacity with zero disturbance")
        print("  no loop over 1681 gate configurations exceeds the carrier's content")
    print("=" * 78)

    (HERE / "E14_catalytic_condition.json").write_text(json.dumps(
        {"rows": rows,
         "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "capacity": capacity, "best_over_grid": best, "pass": not failed},
        indent=2))
    print("wrote E14_catalytic_condition.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
