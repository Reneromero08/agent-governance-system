# Pre-registration: 3-body generalization (2026-11-30, batch 3)

Committed before any chain is run.

## Construction, verified before registration

The 2-body baseline is a cycle with exactly 2 solutions. The 3-body analogue must also have
exactly 2 solutions, so that the two energies share the same minima.

```text
n = 126 variables
constraints   XOR(x_i, x_{i+1}, x_{i+2}) = 0 for i = 0..125 (cyclic), plus
              XOR(x_0, x_1, x_3) = 0 as the rank-lifting constraint
total         127 constraints, each on 3 distinct variables
rank          125      (measured, GF(2))
solutions     2        (measured)
why n = 126   the period-3 recurrence closes the cycle iff 3 | n; at n = 128 the
              cyclic system has rank 128 and 1 solution, so 126 is used
```

Verified by GF(2) elimination before this document was written:

```text
n=126 cyclic alone          126 constraints, rank 124, 4 solutions
n=126 cyclic + (0,1,3)      127 constraints, rank 125, 2 solutions
```

## Correction, same day, before any chain was run

The `E_clause` definition below was wrong as first written. It read "0.5 * min over its 4
falsifying assignments of the max literal defect", which is neither the 2-body definition
nor the violation of a conjunction of clauses. The 2-body `E_clause` **sums over clauses**,
so the correct 3-body analogue sums over the 4 clauses per constraint:

```text
E_clause(v) = sum over the 4 clauses of  0.5 * min over the 3 literal defects
```

Verified at `n = 6` over all 64 corners: 0 at both satisfying corners, minimum `1.000`
elsewhere, a profile identical to `E_triple`.

Recorded here rather than silently edited because this document was committed (`d5c16fb78`)
before the error was found. Two specification errors were caught by the brute-force check
before any chain ran: the `E_triple` sign, and this definition.

## The two energies

```text
E_clause(v)  = sum over the 4 clauses of each of the 127 constraints of
               0.5 * min over the clause's 3 literal defects
E_triple(v)  = sum over the 127 constraints of  (1 + v_a v_b v_c) / 2
```

The sign in `E_triple` is `+`, not `-`. With `v > 0` read as `True`, even parity means an
even number of positives, which is `v_a v_b v_c = -1`, so the energy is minimised when the
product is `-1`. An earlier draft used `-` and was minimised at the **wrong** corners; the
brute-force check at `n = 6` caught it before any chain was run.

Verified at `n = 6` over all 64 corners:

```text
satisfying corners                      2
E_clause at satisfying                  [0.0, 0.0]
E_triple at satisfying                  [0.0, 0.0]
min E_clause over non-satisfying         1.000
min E_triple over non-satisfying         1.000
```

Both energies are exactly zero at every satisfying corner and bounded away from zero
elsewhere, so any difference between the arms is a difference of shape and not of minima.

## Experiment 1: energy ablation

```text
state space   v in [-1, 1]^126, continuous
sampler       systematic-scan single-site Metropolis
chains        200, sweeps 5000, common random numbers across energies
T             {0.05, 0.1, 0.2, 0.4}
arm G         Gaussian proposal, sd 0.3
arm S         sign flip with prob 1/2, else Gaussian sd 0.5
```

### Hypothesis

As at 2-body: `E_triple` and `E_clause` behave the same, and the proposal distribution
determines success.

### Decision rules (identical in form to A and A2)

```text
arm G: both energies fail        -> the sampler is the binding constraint, consistent
                                    with 2-body
arm G: one fails, one succeeds   -> the energy matters for 3-body; report the separation
                                    and revise the 2-body conclusion accordingly
arm S: both energies succeed     -> the update rule is the variable at 3-body too
arm S: neither succeeds          -> the update-rule claim does not generalize; report it
                                    as scoped to 2-body
```

### Falsifier

The proposal ablation shows no effect: both arms behave the same regardless of the
proposal distribution. That narrows the claim to 2-body.

## Experiment 2: coupling structure

```text
n = 126, core L = 78 (3-body cyclic plus the rank-lifting constraint on the core),
48 soft nodes attached by 2-body edges to k distinct core nodes
core: 79 constraints on 78 variables, rank 77, 2 solutions
with soft edges at k=1: 126 variables, rank 125, 2 solutions   (measured)
k in {1, 48}, 20 seeds
```

### Stated in advance

A hypergraph 2-core is not as clean as a cycle core. The 3-body constraints do not form a
cycle in the graph-theoretic sense, the peel order is different, and the "rigid fraction"
analogue is less well defined. **A failure of the coupling effect to transfer is itself the
answer** and will be reported as such rather than as a null.

### Decision rule

```text
p(k=1) > p(k=48) with Fisher p < 0.05   -> transfers; report as replicated at 3-body
no difference                            -> does not transfer; the coupling effect is
                                            reported as specific to 2-body cycle cores
```

## Out of scope

```text
crossing the wall; Lean; arXiv; the QEC closed form; any scaling exponent;
any mechanism claim for the coupling effect
```
