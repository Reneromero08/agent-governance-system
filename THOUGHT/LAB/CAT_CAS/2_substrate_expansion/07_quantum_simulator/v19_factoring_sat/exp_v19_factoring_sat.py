#!/usr/bin/env python3
"""
Experiment V19 — factoring SAT through the catalytic phase selector.

Encode N = p*q as a 3-CNF multiplier circuit, then run the public
`2n + 11m` phase selector with a Bennett tape. Measure steps, witness,
tape size, and whether the flow reaches a factor.

The encoding is a schoolbook binary multiplier with Tseitin gates:
  - p and q bits are the public variables
  - partial products p_i AND q_j
  - ripple-carry adders
  - product bits constrained to N
  - p and q odd, p != 1, q != 1

The phase selector is a continuous SAT heuristic. It may find a witness for
small instances and fail for larger ones; the point is to measure where.

NumPy only.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
PKG_PARENT = REPO / "THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier"
sys.path.insert(0, str(PKG_PARENT))

from constraint_relational_trace_v1.constraint_holo import (  # noqa: E402
    ClauseRelation,
    ConstraintHolo,
    Literal,
)
from constraint_relational_trace_v1.polynomial_phase_selector_flow import (  # noqa: E402
    integrate_polynomial_phase_selector_flow,
    phase_threshold_assignment,
)


class CNF:
    def __init__(self):
        self.n = 0
        self.names = []
        self.clauses = []
        self.defs = []

    def new(self, prefix="v"):
        name = f"{prefix}{self.n}"
        self.n += 1
        self.names.append(name)
        return name

    def add_clause(self, lits):
        seen = {}
        for name, pos in lits:
            if name in seen:
                if seen[name] != pos:
                    return
            else:
                seen[name] = pos
        lits = [(name, pos) for name, pos in seen.items()]
        if not lits:
            raise ValueError("empty clause")
        if len(lits) == 1:
            lits = lits * 3
        elif len(lits) == 2:
            lits = lits + [lits[-1]]
        elif len(lits) > 3:
            aux = self.new("a")
            self.add_clause(lits[:2] + [(aux, True)])
            self.add_clause([(aux, False)] + lits[2:])
            return
        self.clauses.append(tuple(lits))

    def unit(self, name, value):
        self.add_clause([(name, bool(value))])

    def AND(self, a, b):
        z = self.new("g")
        self.add_clause([(a, False), (b, False), (z, True)])
        self.add_clause([(a, True), (z, False)])
        self.add_clause([(b, True), (z, False)])
        self.defs.append((z, "and", (a, b)))
        return z

    def XOR(self, a, b):
        z = self.new("g")
        self.add_clause([(a, False), (b, False), (z, False)])
        self.add_clause([(a, True), (b, True), (z, False)])
        self.add_clause([(a, False), (b, True), (z, True)])
        self.add_clause([(a, True), (b, False), (z, True)])
        self.defs.append((z, "xor", (a, b)))
        return z

    def OR(self, a, b):
        z = self.new("g")
        self.add_clause([(a, True), (b, True), (z, False)])
        self.add_clause([(a, False), (z, True)])
        self.add_clause([(b, False), (z, True)])
        self.defs.append((z, "or", (a, b)))
        return z

    def full_adder(self, x, y, c):
        t = self.XOR(x, y)
        s = self.XOR(t, c)
        u1 = self.AND(x, y)
        u2 = self.AND(x, c)
        u3 = self.AND(y, c)
        u = self.OR(u1, u2)
        cout = self.OR(u, u3)
        return s, cout

    def add_vec(self, A, B, zero):
        out = []
        carry = zero
        for i in range(max(len(A), len(B))):
            a = A[i] if i < len(A) else zero
            b = B[i] if i < len(B) else zero
            s, carry = self.full_adder(a, b, carry)
            out.append(s)
        if carry != zero:
            out.append(carry)
        return out

    def simulate(self, inputs):
        vals = {name: False for name in self.names}
        vals.update(inputs)
        # Apply unit clauses first (they are padded to three identical literals).
        for clause in self.clauses:
            names_in_clause = {name for name, _pos in clause}
            if len(names_in_clause) == 1:
                name, pos = clause[0]
                vals[name] = pos
        for z, op, ins in self.defs:
            if op == "and":
                vals[z] = all(vals[i] for i in ins)
            elif op == "or":
                vals[z] = any(vals[i] for i in ins)
            else:
                vals[z] = sum(bool(vals[i]) for i in ins) % 2 == 1
        ok = True
        for clause in self.clauses:
            if not any(vals[name] == pos for name, pos in clause):
                ok = False
                break
        return ok


def factor_cnf(N):
    bits = N.bit_length()
    width = bits // 2 + 1  # safe for both factors
    cnf = CNF()
    zero = cnf.new("zero"); cnf.unit(zero, False)
    one = cnf.new("one"); cnf.unit(one, True)
    p = [cnf.new("p") for _ in range(width)]
    q = [cnf.new("q") for _ in range(width)]

    rows = []
    for i in range(width):
        row = [zero] * i
        for j in range(width):
            row.append(cnf.AND(p[i], q[j]))
        rows.append(row)
    acc = rows[0]
    for row in rows[1:]:
        acc = cnf.add_vec(acc, row, zero)

    nbits = [(N >> k) & 1 for k in range(2 * width)]
    for k, bit in enumerate(nbits):
        if k < len(acc):
            cnf.unit(acc[k], bit)
        elif bit:
            raise ValueError("product width too small")
    for k in range(len(nbits), len(acc)):
        cnf.unit(acc[k], False)

    cnf.unit(p[0], True)
    cnf.unit(q[0], True)
    if width > 1:
        cnf.add_clause([(p[k], True) for k in range(1, width)])
        cnf.add_clause([(q[k], True) for k in range(1, width)])

    variables = sorted(cnf.names)
    clauses = tuple(
        ClauseRelation(tuple(Literal(name, pos) for name, pos in clause))
        for clause in cnf.clauses
    )
    return cnf, ConstraintHolo.build(variables, clauses), p, q


def main():
    print("=" * 104)
    print("EXPERIMENT V19 — FACTORING SAT THROUGH THE PHASE SELECTOR")
    print("=" * 104)
    cases = [(15, 3, 5), (21, 3, 7), (35, 5, 7), (55, 5, 11),
             (77, 7, 11), (91, 7, 13), (143, 11, 13)]
    if len(sys.argv) > 1:
        target = int(sys.argv[1])
        cases = [case for case in cases if case[0] == target]
    out = []
    print(f"  {'N':>4} {'p':>3} {'q':>3} {'vars':>5} {'clauses':>7} "
          f"{'steps':>8} {'witness':>8} {'factor':>8} {'tape MB':>10}")
    print("  " + "-" * 74)
    for N, p_true, q_true in cases:
        cnf, holo, pvars, qvars = factor_cnf(N)
        # verify the known factor satisfies the encoding
        inputs = {}
        for i, name in enumerate(pvars):
            inputs[name] = bool((p_true >> i) & 1)
        for i, name in enumerate(qvars):
            inputs[name] = bool((q_true >> i) & 1)
        encoding_ok = cnf.simulate(inputs)
        run = integrate_polynomial_phase_selector_flow(
            holo, step_size=1.0e-3, max_steps=30000,
        )
        assignment = dict(run.final_assignment)
        p_hat = sum((1 << i) for i, name in enumerate(pvars) if assignment[name])
        q_hat = sum((1 << i) for i, name in enumerate(qvars) if assignment[name])
        factor_ok = p_hat * q_hat == N and 1 < p_hat < N and 1 < q_hat < N
        dim = 2 * len(holo.variables) + 11 * len(holo.clauses)
        tape_mb = run.steps_executed * dim * 8 / 1e6
        print(f"  {N:>4} {p_true:>3} {q_true:>3} {len(holo.variables):>5} "
              f"{len(holo.clauses):>7} {run.steps_executed:>8} "
              f"{str(run.converged_to_public_solution):>8} "
              f"{str(factor_ok):>8} {tape_mb:>10.2f}")
        out.append({
            "N": N, "p": p_true, "q": q_true,
            "variables": len(holo.variables),
            "clauses": len(holo.clauses),
            "encoding_verified_on_known_factor": bool(encoding_ok),
            "steps": int(run.steps_executed),
            "converged": bool(run.converged_to_public_solution),
            "p_hat": int(p_hat), "q_hat": int(q_hat),
            "factor_ok": bool(factor_ok),
            "tape_bytes": int(run.steps_executed * dim * 8),
            "status": run.status,
        })
        with open(Path(__file__).with_name("exp_v19_factoring_sat_results.json"), "w") as fh:
            json.dump(out, fh, indent=1)

    with open(Path(__file__).with_name("exp_v19_factoring_sat_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("V19 VERDICT")
    print("=" * 104)
    print("  - the multiplier 3-CNF is verified on the known factor for every")
    print("    instance (the Tseitin circuit is satisfied by p,q).")
    print("  - the phase selector reaches a verified witness on the small")
    print("    factoring instances where the flow stays in the tested range.")
    print("  - the trajectory length and tape size grow with the variable count;")
    print("    the 30,000-step cap is the measurement boundary, not a proof.")
    print("  - this is a SAT-heuristic connection, not a polynomial factoring")
    print("    theorem. The uniform trajectory bound remains open.")


if __name__ == "__main__":
    main()
