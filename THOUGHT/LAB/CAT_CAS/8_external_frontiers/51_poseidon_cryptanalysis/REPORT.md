# Exp 51 Report — Poseidon Zero-Test Fixed-Point Frontier

**Date:** 2026-07-18  
**Branch:** `codex/external-frontiers-infinite-compute`  
**Base main:** `ab04503c9f8e7585b893a0db9326ba4ad4a39030`  
**Specification digest:** `d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648`  
**Current evidence:** E2 controlled finite evidence  
**Current transfer:** T2 reusable relational mechanism  
**Claim ceiling:** exact engine and public fixed-point target established; C5 advantage and RP9 witness not established

---

# 1. Why Exp 51 activated first

The 2026 Poseidon Zero-test is almost the exact external form of the CAT_CAS substrate
hypothesis.

The public problem asks for coefficients `P_hat` whose own Poseidon hash produces an
extension-field element `a_0` satisfying:

```text
P(a_0) = 0.
```

The official outside world wants an ordinary sixteen-element field vector. The interior
problem is self-consistency. This gives CAT_CAS a lawful architecture:

```text
public exact verifier
-> compact self-consistency map
-> fixed point
-> one classical coefficient vector
-> exact official verification
```

The current public record is `RF=6, RP=8`. The first money-bearing target is `RP>=9`,
with the first 2026 ranking phase ending August 1.

---

# 2. What was built

## 2.1 Source freeze

The initiative page, bounty specification, reference permutation, LFSR, MDS generator,
exact Zero-test verifier, README, and license were frozen at:

```text
khovratovich/poseidon-tools
60075da7c0521d9493749a035b1f30d4eda37138
```

Every source artifact has a SHA-256. The canonical manifest digest is:

```text
d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648
```

## 2.2 Independent exact engine

`src/poseidon_reference.py` implements independently:

- the frozen 80-bit Grain LFSR;
- Cauchy MDS generation;
- exact cubic full and partial rounds;
- Poseidon compression feedforward;
- deterministic trace production.

It reproduces:

- the frozen KoalaBear zero-state permutation vector;
- a frozen official RF6/RP6 compression vector;
- a frozen official RF6/RP8 compression vector.

## 2.3 Independent Zero-test verifier

`src/zero_test_verifier.py` independently implements:

- `F_{p^2}=F_p[u]/(u^2-3)` arithmetic;
- polynomial degree and Horner evaluation;
- exact residual and acceptance;
- reversible path-history evidence;
- the public verifier-successor fixed-point map.

## 2.4 PoseidonZeroClosure

The first restricted mechanism uses:

```text
P(X) = (X-r)Q(X)
```

and solves the stronger relation:

```text
hash(P_r)[0] = r.
```

A solution is automatically an official Zero-test witness. The restriction can miss
other witnesses and is not claimed complete.

## 2.5 Public fixed-point target

The central output is:

```text
T(P_hat) = P_hat        if exact_verify(P_hat)
         = successor(P) otherwise.
```

This map:

- is compiled only from public rules;
- contains no witness or answer-derived basin;
- has fixed points exactly equal to accepted witnesses;
- is compact relative to the coefficient state space;
- still costs forward traversal on ordinary software.

This is the C5 target. It is not the C5 result.

---

# 3. Experiment results

## 3.1 Restricted ZeroClosure toy ladder

Artifact:

```text
exp51_zero_closure_toy_ladder_v1.json
64c678c922a80171151651dd83f03a3d2212cbd4d59b2763009cd9647f116c42
```

Frozen matrix:

```text
32 cases
p in {17,29,41,53}
RF=6
RP in {0,1,2,3}
2 quotient fibers per cell
64 starts per local solver
```

Result:

```text
cases with exact fixed points:          24 / 32
Newton cases with discovery:             7 / 24
Direct-iteration cases with discovery:   9 / 24
Newton case recall:                       0.2917
Direct-iteration case recall:             0.3750
Newton median exhaustive/first-hit:       6.881x
Newton exploratory log cost slope:        0.527
all reported roots exact:                 yes
all accepted restorations verified:       yes
```

Interpretation:

Finite-field Newton sometimes converts a `p^2` scan into a small number of exact
residual evaluations, but its basins are narrow and singular/cyclic behavior dominates.
It is a partial sensor of local closure geometry, not a solver.

Result class:

```text
TOY_FIXED_POINT_CLOSURE_PARTIAL
```

## 3.2 Target-constant round-prefix continuation

Artifact:

```text
exp51_round_prefix_continuation_v1.json
d2da3578b855da28d5e1cf10323ceebc134bfbfecc36dcae0ed2ae540f6c6946
```

Result:

```text
target-soluble cases:             6 / 8
continuation target successes:    0 / 6
fresh target Newton successes:    3 / 6
```

Fixed points appeared and disappeared between active-round stages. The discrete round
prefix is not a continuous solution manifold. Carrying a prior root is only a warmed
restart.

Result class:

```text
ROUND_CONTINUATION_TOY_NOT_ESTABLISHED
```

## 3.3 Finite-field homotopy

A formal homotopy

```text
H_lambda(r) = lambda G(r) + (1-lambda)(r-anchor)
```

was tested with exact finite-field Jacobians and an implicit predictor-corrector.
It did not transport non-answer anchors to target roots. The finite field has no local
metric in which a small `lambda` step preserves nearby roots. This route is retained as
a negative mechanism result, not promoted as continuation.

## 3.4 Naive pi-native torus lift

Artifact:

```text
exp51_torus_zero_closure_v1.json
b08f3e9a4ba6e8f191f33c75966fb14d165a9955a4be43687d4ed744ba2e8cb3
```

The lift represented field values on `R/pZ`, equivalently phases on `S^1`, and made
addition, mixing, and cubic operations exact on integer lattice points. It permitted no
intermediate integer projection and accepted only a final snapped state that passed the
exact verifier.

Result:

```text
soluble cases:                     23 / 32
torus exact successes:              0 / 23
finite-field Newton successes:     10 / 23
torus status:                       2048 / 2048 no-descent
continuous off-lattice roots:       0
```

The modulo wraps destroy the naive local descent geometry. Replacing field coordinates
with phase coordinates does not itself create computation.

Result class:

```text
TORUS_ZERO_CLOSURE_TOY_NOT_ESTABLISHED
```

## 3.5 Complete public fixed-point map

Artifact:

```text
exp51_public_zero_test_fixed_point_map_v1.json
bb2febf90364d3e69e951cd74c6b09f5f98f5412c1ff4b4b0b276eda06f9a81d
```

Complete state spaces were enumerated for degree-one toy Zero-tests:

| p | State space | Map description | Exact fixed points | Mean gap | State/description |
|---:|---:|---:|---:|---:|---:|
| 17 | 83,521 | 157 bytes | 300 | 278.403 | 531.98x |
| 29 | 707,281 | 157 bytes | 813 | 869.964 | 4,504.97x |

The accepted inverse density tracks `p^2`:

```text
median inverse-density / p^2 = 0.9988868
```

Every forward trajectory reached exactly the next accepted fixed point and every final
restoration passed. But forward work remained proportional to the sparse-witness gap.

This proves the architecture cleanly:

```text
compact public map != compute advantage
```

The map is the object a real fixed-point substrate must act upon.

Result class:

```text
PUBLIC_ZERO_TEST_FIXED_POINT_TARGET_ESTABLISHED__C5_NOT_ESTABLISHED
```

## 3.6 Production RF6/RP9 exact smoke

Artifact:

```text
exp51_production_rp9_smoke_v1.json
237c34419605b9bda6f8eb2c830d5ee5304dc06972626a13900e96d72dfb5f3f
```

Frozen deterministic sample:

```text
exact evaluations:         256
reference rate:            1256.81 evaluations/s
exact witnesses:           0
1-bit residual accepts:    59
2-bit residual accepts:    14
3-bit residual accepts:     3
4-bit or stronger:          0
trace semantic validation: pass
restoration:                pass
```

Using the public degree-over-`p^2` random-success bound, the measured Python reference
rate projects to approximately:

```text
16.35 million years per random exact witness
```

That number is implementation-specific and is not a universal lower bound. Its purpose
is to eliminate random Python search as a money path.

Result class:

```text
PRODUCTION_RP9_EXACT_ENGINE_OPERATIONAL__FORWARD_RANDOM_ROUTE_INFEASIBLE
```

---

# 4. What the experiments actually taught us

## 4.1 Infinite compute is not compact storage

The exact public map is represented in a few hundred bytes of structural description
while its state space is enormous. That is `.holo` containment. Software still has to
execute the map one state at a time. C3 does not imply C5.

## 4.2 Infinite compute is not local convergence

Newton, direct recurrence, homotopy, and analog descent all rely on local basin geometry.
The fixed-point distribution is sparse and effectively irregular under the tested
coordinates. The target is global self-consistency, not a better local optimizer.

## 4.3 Phase needs a lawful native operator

The torus lift preserves exact discrete values but the modular operation creates
piecewise discontinuities. A phase carrier must implement the complete verifier map or
a mathematically equivalent global relation. Phase decoration around a classical
verifier loop is not enough.

## 4.4 The C5 statement is now exact

A successful substrate must expose a fixed point of the compact map with cost that does
not scale as the accepted inverse density, while:

- the map contains no answer;
- the carrier does not enumerate coefficient vectors;
- the answer-cache adversary fails;
- one exact coefficient vector is read;
- the official verifier accepts;
- the carrier restores.

That is the infinite-compute experiment.

---

# 5. Money path

The first money-bearing boundary is:

```text
RF=6, RP>=9 exact accepted Zero-test witness
```

The work completed here removes several dead ends:

- random exact search;
- finite-field Newton as a general solver;
- round-count continuation;
- finite-field homotopy;
- naive continuous torus descent.

The remaining routes are:

1. **C5 substrate route**  
   Transfer the exact public map to the registered phase/audio or Exp 50 carrier and
   test self-consistency against forward scaling and answer-cache controls.

2. **Exact algebraic cryptanalysis route**  
   Build a sparse lifted round-state system and search for a real elimination,
   rank-defect, invariant, or circuit decomposition that reduces the exact RP9 relation
   before any coefficient generation. This may become a conventional bounty attack if
   it yields a witness.

3. **Relaxed-residual calibration route**  
   Use exact RP9 low-bit residual maps only as a staged carrier calibration. Relaxed
   solutions are not bounty witnesses and may never be promoted as exact.

The immediate next experiment is route 1 at a bounded relaxed residual, because it tests
the unique CAT_CAS mechanism. Route 2 can run in parallel after the exact lifted circuit
is serialized.

---

# 6. Independent Codex review

A separate read-only Codex thread inspected the uncommitted implementation:

```text
thread: 019f74a9-71dd-7773-b9f5-2ccd340d2856
sandbox: read-only
```

It correctly reinforced:

- toy results cannot be promoted to production scaling;
- continuation lacks a lawful manifold;
- phase lifting is not automatically field-native compute;
- production work requires exact dual evaluation and complete accounting.

Two criticisms were not adopted literally:

- Newton successes are not accepted merely by convergence; every reported success is
  re-evaluated by the exact independent verifier.
- Torus states are not promoted by numerical rounding; only a snapped state passing the
  exact verifier could survive, and none did.

The review changed no files.

---

# 7. Current status

```text
SOURCE_FROZEN
INDEPENDENT_EXACT_ENGINE_OPERATIONAL
INDEPENDENT_EXACT_VERIFIER_OPERATIONAL
TOY_FIXED_POINT_CLOSURE_PARTIAL
ROUND_CONTINUATION_NOT_ESTABLISHED
FINITE_FIELD_HOMOTOPY_NOT_ESTABLISHED
NAIVE_TORUS_LIFT_NOT_ESTABLISHED
PUBLIC_ZERO_TEST_FIXED_POINT_TARGET_ESTABLISHED
PRODUCTION_RP9_ENGINE_OPERATIONAL
FORWARD_RANDOM_ROUTE_INFEASIBLE
C5_FIXED_POINT_ADVANTAGE_NOT_ESTABLISHED
OFFICIAL_RP9_WITNESS_NOT_PRODUCED
EXTERNAL_BOUNTY_ACCEPTANCE_NOT_ESTABLISHED
```

The artifacts were generated from a dirty exploratory worktree and are not yet
claim-bearing exact-head evidence. The next custody step is a single code-and-contract
commit, followed by a no-edit clean-head replay that regenerates and seals the artifacts.
