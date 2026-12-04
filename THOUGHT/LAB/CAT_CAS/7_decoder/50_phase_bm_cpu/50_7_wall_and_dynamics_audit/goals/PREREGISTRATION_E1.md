# Pre-registration: E1, the coupling mechanism (2026-11-30)

Committed before any chain or trajectory is run.

## The question

At fixed size, rank, edge count and solution count, a two-solution instance solves `20/20`
when the soft part attaches at one rigid node `k=1` and `5/20` to `1/20` when it attaches
at 48. Replicated at two arities. **The mechanism is not known.**

Two candidates, and they differ in whether edges are required:

```text
H-heterogeneity   a hub manufactures a persistent defect outlier, which gives the
                  argmin a target and lets the rigidity term act. No new edge is needed;
                  any persistent asymmetry in the defect field would do.
H-structure       the extra edges themselves change the constraint graph (more clauses
                  on the hub, different peel order), and the defect asymmetry is a
                  side effect rather than the cause.
```

A local field separates them. It creates a defect outlier on one node and adds **no edge**.

## Design

Object: the bare 128-variable 2-XOR cycle, unchanged. 128 edges, rank 127, exactly 2
solutions. The only modification is a clamp on one coordinate.

```text
arm 0   bare cycle, no modification                       (control)
arm 1   v_0 pinned to +1 at every step                    hard local field
arm 2   v_0 pinned to +0.5                                softer field, same sign
```

Pinning means: after each Euler step, `v_0` is reset to the pinned value before the
projection. Every other coordinate evolves exactly as in the unmodified flow.

Why this is the right control: pinning `v_0` makes the clauses containing node 0
permanently asymmetric -- the clause in which `x_0` is the positive literal has a
satisfied literal at defect 0, and the clause in which it is negative has a violated one
at defect 2. That is a defect outlier with no change to the graph. If the hub's effect is
the defect field, the pin should reproduce some of it; if it is the edges, it should not.

```text
h = 0.002, T = 600, 20 seeds, random init in [-0.01, 0.01]
```

## Prediction

Under H-heterogeneity, `p(arm 1)` exceeds `p(arm 0)` with Fisher `p < 0.05`.
Under H-structure, it does not.

## Falsifiers

```text
arm 1 shows no difference from arm 0    -> H-heterogeneity is false; the coupling effect
                                           is edge-dependent and remains unexplained
arm 1 solves at a comparable rate to k=1 (20/20)  -> heterogeneity is sufficient, and
                                           the hub is one way of supplying it
arm 2 differs from arm 1 by more than sampling noise -> the field magnitude matters and
                                           "any persistent asymmetry" is too strong
```

## Decision rule

```text
arm 1 > arm 0, significant    -> heterogeneity is implicated. Report as a partial
                                 mechanism: it explains part of the hub's effect and
                                 does not exclude an edge contribution.
arm 1 = arm 0                 -> heterogeneity is not sufficient. The coupling effect is
                                 reported as edge-dependent and unexplained, and this is
                                 stated in the negative paper's Limitations.
```

## Out of scope

Any claim that the defect field is the *whole* mechanism. E1 tests sufficiency, not
necessity, and a positive result does not show that the hub works only through
heterogeneity.
