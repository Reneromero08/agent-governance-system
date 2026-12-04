# V17: The Phase Selector Is Catalytic Only With an Expanding Momentum

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** seventeenth pass; makes the `2n + 11m` phase selector catalytic
  with a cotangent lift and measures restoration, reuse, and momentum growth
- **Claim ceiling:** measured restoration errors, momentum growth, and
  trajectory lengths. No claim that the uniform polynomial trajectory bound
  is established; no `P = NP`.

## 0. The object

The phase selector in `constraint_relational_trace_v1` is a public carrier of

```text
2n + 11m coordinates:
  n phase cosines, n phase sines,
  m short memories, m long memories,
  3m clause selectors, 6m pair selectors.
```

The native field is polynomial of degree at most 6, with public rational
coefficients and a public rational initial state. The semantic clause truth is
the exact product channel, separated from the selector direction.

Existing reference results:

```text
256-formula three-variable census:
  255 satisfiable formulae, 255 verified witnesses
  1 unsatisfiable formula, 0 false witnesses
  maximum solution steps: 1,990 at step size 1e-3

16-seed 12-variable, 51-clause campaign:
  14 satisfiable, 14 terminal witnesses, 0 misses
  2 unsatisfiable, 0 false positives, 0 invalid carriers
  first passage 0.8597 to 1.8181
  function evaluations 1,826 to 4,622
  maximum long memory 538.99

parity-32 campaign:
  no solution by t=5.0
  198,140 function evaluations
  maximum long memory 79,841.87
```

The parity-32 transition is the scaling signal: selector masses are preserved
to `~1e-13`, so the failure is not a simplex-normalization bug. It is memory
growth, stiffness, or dwell time.

## 1. The catalytic test

A three-variable, four-clause SAT formula was used:

```text
carrier coordinates: 2*3 + 11*4 = 50
public seed: deterministic rational point on each phase circle
forward flow: 74 Euler steps at h=1e-3 to a verified witness
witness: x=False, y=True, z=True
```

### Naive reverse Euler

Running the same Euler step with a negative step does not restore the initial
state:

```text
max |q_reverse - q0| = 5.887e-04
```

The flow is dissipative. A negative step is not its inverse.

### Cotangent lift

The smooth flow `q_dot = f(q)` is lifted to

```text
H(q,p) = p dot f(q)
q_dot = f(q)
p_dot = -Df(q)^T p
```

and integrated with an implicit-midpoint symplectic step. The forward pass
reads the witness; the backward pass restores the carrier:

```text
witness: x=False, y=True, z=True
q restoration error: 1.665e-16
p restoration error: 4.927e-14
circle residual: 0.0
p_max / p0 over 74 steps: 3.431
log p growth slope: 1.783e-02 per step
projected p range over 1,990 steps: 2.563e+15
```

The primal carrier is restored to machine precision. The cotangent momentum is
not: it grows exponentially with the trajectory length. The contraction in the
primal directions reappears as expansion in the momentum, exactly as the
`cotangent_flow_lift` audit predicted.

### Reuse

The same carrier, restored and reused on a second four-clause formula:

```text
steps: 128
q restoration error: 3.331e-16
```

The reuse is exact for the primal state. The momentum cost is the unresolved
resource.

## 2. What this answers

The phase selector is not a learner. It is a public deterministic flow from a
public seed to a verified witness boundary. It reads the section; it does not
learn it. The 256-formula census and the 16-seed campaign are reference
results: the flow reaches witnesses on the tested SAT instances and produces
no false UNSAT witness, but the uniform polynomial trajectory bound is not
established.

The catalytic loop is real:

```text
borrow the phase-selector carrier
-> run the public flow to a witness
-> copy the witness
-> run the cotangent inverse
-> verify q == q0
-> reuse the carrier
```

But the inverse is not free. The cotangent momentum grows exponentially. The
catalytic carrier restores the primal state and hides the cost in the
momentum, which is exactly the kind of resource transfer the lab forbids.

## 3. The theorem boundary

The existing conditional theorem:

```text
uniform flow deadline implies P = NP
```

requires a formula-uniform polynomial trajectory bound from the declared
public seed, plus polynomial precision and polynomial memory. The current
evidence:

```text
256-formula census: 1,990 maximum steps (3 variables)
16-seed campaign: 0.86-1.82 first passage, 1.8k-4.6k evaluations
parity-32: no solution by t=5, 198k evaluations, long memory 79,841.87
cotangent lift: p slope 1.783e-02, projected p 2.563e+15 at 1,990 steps
```

The uniform polynomial trajectory and momentum bounds are not established. The
catalytic lift does not establish them; it makes the restoration exact and the
momentum cost explicit.

## 4. The verdict

| Claim | Status | Evidence |
|---|---|---|
| The selector is a public `2n+11m` carrier | **Yes** | 50 coordinates for 3 variables, 4 clauses |
| The 256-formula census passes | **Yes** | 255 SAT witnesses, 1 UNSAT, 0 false |
| The 16-seed campaign passes | **Yes** | 14 SAT, 2 UNSAT, 0 false |
| The phase selector learns the section | **No** | it is a public deterministic flow |
| Naive reverse restores the carrier | **No** | error 5.887e-04 |
| The cotangent lift restores the carrier | **Yes** | q error 1.665e-16 |
| The cotangent lift is polynomial | **No** | p slope 1.783e-02, projected 2.563e+15 |
| The uniform polynomial trajectory bound is established | **No** | parity-32 fails by t=5 |

The phase selector is the polytope only in the sense that it is the public
carrier of the phase trajectory. It is not a proof that the trajectory is
polynomially bounded. The catalytic loop restores the carrier; the theorem is
still the open piece.

## 5. The next experiment

The only way to make the phase selector catalytic without an expanding
momentum is to make the forward flow itself reversible and contracting in a
bounded invariant. The current flow is dissipative; the cotangent lift is
reversible but expands the momentum. The next test should look for a
**bounded reversible lift**:

- a reversible integrator with a conserved quadratic invariant that bounds
  both q and p;
- a selector flow that is a gradient flow on a compact manifold, so the
  inverse is bounded;
- a phase selector with an exact algebraic inverse on the selector simplex,
  not a replicator flow.

Without that, the catalytic phase selector is exact in q and exponential in p.
The uniform polynomial trajectory bound remains the open theorem.

## 6. Reproduction

```text
python3 v17_catalytic_selector/exp_v17_catalytic_selector.py
```

NumPy/SciPy only. Results in
`v17_catalytic_selector/exp_v17_catalytic_selector_results.json`.

Reference results:

```text
constraint_relational_trace_v1/results/phase_transition_flow_campaign.json
constraint_relational_trace_v1/results/mechanism_campaign.json
constraint_relational_trace_v1/REPORT.md
```
