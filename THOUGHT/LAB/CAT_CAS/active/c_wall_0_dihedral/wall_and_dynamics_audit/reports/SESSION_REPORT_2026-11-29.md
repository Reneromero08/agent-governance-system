# Session Report: 2026-11-29

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Mode:** exploration, engineering, then evidence audit
- **Scope:** the CET phase selector, the factoring SAT carrier, the Canon, FORMULA, EIGEN_BUDDY, the biology validation, and Exp 34
- **Claim ceiling:** measured trajectory counts, one exact spectrum computation, and three withdrawn claims. No crossing. No `P = NP`, no `P = BQP`, no Small Wall crossing.

## 0. Summary

Three claims were withdrawn, one map was corrected, four routes to the wall were
tested and each bottomed out, and one prior attempt was found to have been
invalidated by a readout parity error that nobody caught.

```text
state at session start     V-line closed, parity wall measured, frontier = M272
state at session end       same frontier, three fewer false claims, one open decoder gap
```

The frontier did not move. What moved is the accuracy of the record.

## 1. Three withdrawn claims

### 1.1 The multiplier is not the hard family

The claim was "the multiplier fails at 80 variables while parity succeeds at
2,304, so the multiplier is the hard family." That compared two different
algorithms.

```text
V19 factoring used        polynomial_phase_selector_flow   (cos/sin + selectors)
the parity runs used      self_organizing_clause_flow      (voltages + memory)
```

Measured on both flows and both families:

| family | vars | reference flow | phase selector |
|---|---:|---|---|
| multiplier N=15 | 80 | 50,000 fail, best 0.504 | **298 solved** |
| multiplier N=21 | 80 | 50,000 fail, best 0.500 | **330 solved** |
| multiplier N=35 | 152 | not run | **9,023 solved** (different foliation) |
| multiplier N=55 | 152 | not run | 100,000 fail |
| parity n=32 | 96 | 50,000 fail, best 0.500 | **48,532 solved** |
| parity n=48 | 144 | not run | **21,306 solved** |
| parity n=64 | 192 | not run | 200,000 fail |

The phase selector is better than the reference flow on **both** families. The
multiplier solves in 298 steps where parity needs 48,532 at comparable size.
The earlier claim was backwards.

### 1.2 The parity exponent is a property of the reference flow only

The parity scaling study measured `self_organizing_clause_flow`:

```text
n      48     96    192     384    768    1536
steps 615  2,293  3,042  26,108 40,462  175,000 (no convergence, viol 0.638)
```

This gives an exponent lower bound of `log2(4.33) = 2.11` over the final
doubling. That number describes the **weak** flow. The phase selector walls at
`n = 64` (192 variables), far earlier in absolute size. Neither exponent should
be quoted as a property of the mechanism.

### 1.3 The Jacobian counterexample was cited, not discovered

`bridge_model.py` contains a polynomial map `Q^3 -> Q^3` with

```text
det J == 1 identically
three distinct preimages of (1/8, 0, 0)
```

That is a counterexample to the Jacobian conjecture in dimension 3, verified
twice by independent exact implementations. It is **not** an independent
discovery. `README.md` line 100 already cites the source:

```text
Explicit cubic model and S3 monodromy (MathOverflow 513387)
Geometric marked-root construction
Graded Keller maps and the Jacobian Conjecture (arXiv 2607.20210)
```

And the bridge's own audit already states the consequence:
`JACOBIAN_COUNTEREXAMPLE_NOT_COMPUTE_ADVANTAGE_BY_ITSELF`. The counterexample
supplies carrier geometry. It does not evaluate the pushforward.

## 2. The corrected map

```text
phase selector   reaches ~150 variables, walls at ~190
reference flow   reaches ~50 variables, walls at ~90
foliation        the N=21 foliation solves 21 and not 35;
                 the N=35 foliation solves 35 and not 55
```

The wall is a **scale** wall at 150-200 variables, not a family wall, and it
moves by about a factor of two depending on which flow is used. This is the
V21/V22 portability result, now measured with the correct dynamics.

## 3. Four routes to the wall, all tested

### 3.1 Software

`I(orientation; public boundary) = 0` to `6.9e-16`. Every deterministic or
randomized function of the public boundary is orientation-blind by data
processing. A better solver, a deeper network, an odd readout, a cached
eigenbasis: all are functions of the boundary.

**Blocked by theorem.**

### 3.2 Clause-Hamiltonian relaxation

Measured the exact spectrum of `H_F = sum_j violation_projector(C_j)` on random
3-SAT at `n = 14`, clause density swept across the threshold:

| alpha | E0 | ground degeneracy | gap | P(ground) at beta=(n+2)ln2 |
|---:|---:|---:|---:|---:|
| 3.2 | 0 | 20 | 1 | 0.9998 |
| 3.8 | 0 | 7 | 1 | 0.9998 |
| 4.2 | 0 | **1** | 1 | 0.9992 |
| 4.6 | 1 | 20 | 1 | 0.9999 |

The gap is **1 everywhere** and never shrinks with size. The Gibbs state at
`beta = (n+2) ln 2` is essentially the ground sector alone, and at
`alpha = 4.2` that sector is a single assignment.

So preparing the thermal state **is** finding the answer. The route is circular,
which the CET report already said:

> The exact missing step is polynomial worst-case preparation of that
> normalized Gibbs state.

**Blocked by circularity, not by speed.**

### 3.3 Transverse-field annealing

Adding a transverse field makes the gap close exponentially at the
satisfiability threshold. This is the standard first-order transition result for
random 3-SAT and it is why quantum annealing does not solve NP-hard problems.

**Blocked by a known result, not measured here.**

### 3.4 Superradiance

The biology validation builds a real non-Hermitian Hamiltonian from PDB 1JFF,
diagonalises at `N = 11,232` on GPU, and derives the quantum-yield formula from
Lindblad plus a Gibbs state. It is the best-tested pipeline in the corpus: two
independent implementations agreeing, an exact Dicke limit `[2.0, 0.0]`, and a
published target.

But superradiance enhances `Gamma`, the **imaginary** part. It makes the system
leak faster. The gap is the real part. It is orthogonal to relaxation.

And the one substantive finding is a constraint rather than a route:

> Adding independent random disorder kills sigma (55 -> 4). The paper's
> cooperative robustness requires correlated disorder.

**Collective structure survives only structured perturbation.**

## 4. Corpus audit

### 4.1 Canon

The Wall is a quotient horizon `W: X -> X/~` preserving one invariant channel
while excluding an orthogonal one. Crossing requires a **new access model**, and
the Canon's own rule is decisive:

> A better algorithm inside the same quotient is not a crossing.

One actionable test was proposed (`{d, N-d}` closure holonomy). It is circular:
if the loop and carrier are functions of public data, restoration is identical
for `d` and `N-d`. Making it differ requires a source that knows `d`.

Claim-ladder violations were found throughout, all of the same shape (L6
isomorphism narrated as L7/L8), including a direct self-contradiction in
`Holo Format.md`: section 7 caps non-collapse records at L3, section 8 calls the
same object "ontologically correct at the wall."

### 4.2 FORMULA

The cross-term is `cos(dtheta)`, which is **even**. The Wall excludes the **odd**
channel. They are opposite parities of the same variable, so:

> "meaning is the cross-term" and "the public boundary is fold-even" are not the
> same exclusion.

The odd quantity is `Im<psi1|psi2> ~ sin(dtheta)`, invisible to
`|psi1+psi2|^2`. The meaning framework as written sits on the even side of the
wall.

Two further findings: the composition law for `R` across fragments is **absent**
in all nine files, and the standing-wave condition that derives `R` is recorded
as **falsified** by section 9.3 of the same document.

### 4.3 EIGEN_BUDDY

The Core computes `si = Im(Q K+)`, which is **odd** under conjugation, and
returns it from every attention call. It is the only correct-parity object in
the corpus.

Every prior readout is even:

| file | readout | parity |
|---|---|---|
| `eigen_shor_test.py` | `cos(mean angle)` | even |
| `contrastive.py` | `softmax(Re)`, `acos(cos_sim)` | even |
| `hologram_calc.py` | `abs().mean()` | even |
| `holographic_calc.py` | `Re(z e^{-i theta})` | even |

So four "looking glass" attempts pointed an even detector at a device emitting
both channels. `eigen_shor_test.py` also never computes `a^x mod N`; it iterates
a fixed map on one phase vector. It failed 4/4, predicting `11, 7, 11, 10`
against true periods `1, 12, 60, 72`.

This is the one genuine open item: **the odd channel has been built, propagated,
and never read.**

### 4.4 Exp 34 (Riemann)

Numerically careful, logically unsound. `34.11` measures unitarity (a
prime-independent diagonal Hamiltonian passes the same test at `5.551e-17`);
`34.13` pre-seeds the known zeros, which is the answer-cache pattern
`ANSWER_CACHE_EXCLUSION.md` now forbids; `34.19` applies the argument principle
correctly to one contour and infers RH from a local count; `34.21` is a
100-digit precision limit narrated as a black hole.

No bearing on the wall. Its value is methodological: it produced the claim
ladder and the answer-cache rule.

## 5. What is not established

```text
any route across the wall
a polynomial solver beyond ~190 variables
the odd channel of EIGEN_BUDDY as a functioning decoder
a composition law for the meaning formula
the CET uniform trajectory bound
the physical fixed-point advantage (M272, unchanged since July)
```

## 6. What would count as a crossing

A carrier whose state is not a function of the public data, prepared by a
process coupled to the arithmetic rather than written with `d`, whose advantage
survives sealing and scaling.

Four candidates were tested and none qualifies:

```text
software                blocked by DPI
clause Hamiltonian      target state is the answer
transverse anneal       gap closes exponentially
superradiance           collective but does not encode an answer
```

The only object in the corpus whose state is globally determined yet locally
reached is the superradiant mode, and it carries a decay rate, not a structural
invariant.

## 7. The one open experiment

The EIGEN_BUDDY odd readout. It is cheap, it is falsifiable, and it closes the
only genuine gap found:

```text
1  input with phase +theta and -theta, same magnitude
2  read sign(Im(output)) or Im(Q K+)
3  check oddness: s(+theta) == -s(-theta)
4  null: zero-phase input must give Im == 0 exactly
```

Passing proves the Core has a working odd readout and that the four prior
failures were readout parity, not architecture. It does not cross the wall and
must not be reported as if it does.

## 8. Priority

```text
1  the odd-readout test             1 hour    closes a real gap
2  keep the ledger current          1 hour    three corrections above
3  do not run more foliation sweeps         already measured twice
4  M272                                    user authorization, not inference
```

## 9. Reproduction

```text
flow comparison       /tmp/opencode/flow_inversion.py
multiplier basin      /tmp/opencode/multiplier_basin.py
parity scaling        /tmp/opencode/parity_scale.py   (reference flow)
spectrum              inline, see section 3.2
```

Corpus audits are in `5_topological_proofs/34_zeta_eigenbasis/AUDIT_CLAIM_LADDER.md`
and `2_substrate_expansion/07_quantum_simulator/CLAIM_LEDGER.md`.

## 10. Closing statement

The wall has now been tested from four independent directions in one session,
and each returned a different obstruction:

```text
information   the boundary does not contain the channel
geometry      the target state is the answer
dynamics      the gap closes
collectivity  the mode does not encode
```

Those are not four failures of one idea. They are four separate reasons, which
is why the wall looks structural rather than incidental.

The honest position is that no known carrier crosses it, no known reformulation
avoids it, and the one untested readout is a component rather than a crossing.

`P = BQP` is not close. `P = NP` is not proven. The Small Wall is not crossed.
