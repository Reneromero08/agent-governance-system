# Batch 3 results: the 3-body generalization

- **Pre-registration:** `PREREGISTRATION_3BODY.md` (committed `d5c16fb78`), with a same-day
  definition correction recorded in that file before any chain ran
- **Construction:** `n = 126`, cyclic 3-body `x_i ^ x_{i+1} ^ x_{i+2} = 0` plus the
  rank-lifting constraint `(0,1,3)`; 127 constraints, GF(2) rank 125, exactly 2 solutions
- **Headline:** the *direction* generalizes (the update rule matters, the energy does not);
  the *magnitude* does not (`0.10 - 0.12` versus `0.74 - 0.84` at 2-body)

## 0. Two specification errors caught before any chain ran

Both were in the harness, not the data, and both were caught by brute-force checks at
`n = 6` over all 64 corners.

```text
1  E_triple sign       used (1 - v_a v_b v_c)/2, which is minimised when the product is
                       +1. With v > 0 read as True, even parity means an even number of
                       positives, i.e. the product is -1. The energy was minimised at the
                       WRONG corners: at n=6 it was 7.0 on both satisfying corners and 0.0
                       at eight non-satisfying ones.
2  E_clause definition the first draft read "0.5 * min over the 4 falsifying assignments
                       of the max literal defect", which is neither the 2-body
                       definition nor the violation of a conjunction. The 2-body
                       E_clause SUMS over clauses, so the 3-body analogue sums over the
                       4 clauses per constraint.
```

After correction, verified at `n = 6` over all 64 corners:

```text
satisfying corners                        2
E_clause at satisfying                    [0.0, 0.0]
E_triple at satisfying                    [0.0, 0.0]
min E_clause over non-satisfying           1.000
min E_triple over non-satisfying           1.000
```

## 1. Energy ablation

200 chains, 5000 sweeps, common random numbers across energies.

### Arm G, Gaussian proposals (`sd = 0.3`)

| energy | T=0.05 | T=0.10 | T=0.20 | T=0.40 |
|---|---|---|---|---|
| clause | 0/200 | 0/200 | 0/200 | 0/200 |
| triple | 0/200 | 0/200 | 1/200 | 0/200 |

### Arm S, sign-flip proposals

| energy | T=0.05 | T=0.10 | T=0.20 | T=0.40 |
|---|---|---|---|---|
| clause | 0/200 | 0/200 | **19/200** | 0/200 |
| triple | 0/200 | 0/200 | **23/200** | 0/200 |

Only `T = 0.2` produces any solves, at either energy. Accept rates in arm S run
`0.27 - 0.44`, against `0.57 - 0.91` in arm G: the Gaussian arm moves freely but never
finds a witness, while the sign-flip arm moves less and occasionally does.

### Tests at the only working temperature, `T = 0.2`

```text
proposal effect, clause    0/200 -> 19/200   Fisher p = 2.4e-06
proposal effect, triple    1/200 -> 23/200   Fisher p = 1.6e-06
energy effect, arm G       0/200 vs  1/200   Fisher p = 1.00
energy effect, arm S      19/200 vs 23/200   Fisher p = 0.63
```

**The update rule matters at 3-body at `p ~ 2e-6`. The energy shows nothing at either
arity.** In direction, the 2-body conclusion holds.

### Magnitude does not transfer

```text
               2-body arm S            3-body arm S        ratio
clause         0.785 - 0.835           0.095               0.11
triple         0.735 - 0.800           0.115               0.14
```

The sign-flip proposal recovers about one eighth of the 2-body success rate at 3-body.
Whatever the update rule supplies, it supplies far less as the arity rises, and the
obstruction is correspondingly harder.

### Decision rule: a deviation

The pre-registered split had three cases: arm G both fail; arm S both succeed; arm S
neither succeeds. The observed arm S outcome (`0.095` and `0.115`) fits neither of the
last two -- it is a large, significant improvement that is nowhere near reliable solving.

Recorded as a deviation rather than rounded to the nearest case. The honest statement is:
**the update-rule claim generalizes in direction and weakens in magnitude**, and the
pre-registered binary was too coarse to express that.

**The falsifier did not fire.** It required no proposal effect at all, and the effect is
`p ~ 2e-6`.

## 2. Coupling structure

`n = 126`, core `L = 78` (79 three-body constraints, rank 77, 2 solutions), 48 soft nodes
attached by 2-body edges to `k` distinct core nodes. Total rank 125, 2 solutions, at both
`k`. Arm S, `T = 0.2`, 50 chains x 20 seeds = 1000 trials per arm.

| k | rank | solves | p | 95% CI |
|---:|---:|---|---:|---|
| 1 | 125 | 266/1000 | **0.266** | [0.239, 0.293] |
| 48 | 125 | 121/1000 | **0.121** | [0.101, 0.141] |

Fisher: **`p = 1.9e-16`**.

**Decision applied: the coupling effect transfers to 3-body.** It is reported as
replicated at a second arity, and the pre-registered caveat that a hypergraph core is less
clean than a cycle is recorded but turned out not to prevent the effect.

Magnitudes are lower than 2-body at both points (`0.27` versus `1.00` at `k=1`; `0.12`
versus `0.25` at `k=48`), but the ordering and the significance are the same. The ratio is
`2.2x` at 3-body against `4x` and `20x` at 2-body.

**Comparability note.** Experiment B used the gradient flow; this test uses the sampler,
because the mixed-arity construction cannot be passed to the flow harness. The comparison
here is therefore *within* arity (`k=1` versus `k=48` at 3-body), which is what the
question needs, and its magnitudes are not directly comparable to B's.

## 3. What this does to the paper's claim

```text
before   "an update rule, not an energy, is the obstruction"   -- one arity
after    the same conclusion holds at a second arity, at p ~ 2e-6, with the
         magnitude of the effect falling by roughly 8x
         the coupling structure also transfers, at p = 1.9e-16
         the falsifier did not fire
```

The claim is not weakened in kind. It is bounded in degree: the update rule is the
variable at both arities, and its leverage shrinks as constraints get denser.

## 4. Reproduction

```text
E_3BODY_energy.py        E_3BODY_energy.json
E_3BODY_coupling.py      E_3BODY_coupling.json   (k=1 arm; k=48 run separately, same harness)
definition check         inline, n=6, all 64 corners, both energies
```
