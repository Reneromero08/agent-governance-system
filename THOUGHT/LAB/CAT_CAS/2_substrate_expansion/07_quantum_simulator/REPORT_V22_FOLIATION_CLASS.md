# V22: The Fast Observer Is Not Selectable

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** twenty-third pass; foliation-class prediction on N=55, 77, 91
- **Claim ceiling:** measured feature table and success rates for the tested
  foliation family. No general lower bound; no `P = NP`, no `P = BQP`.

## 0. The question

V21 found a fast foliation at N=21 (`330` steps, witness `(3,7)`) and a slow
one at N=35 (`9,023` steps, witness `(5,7)`). The N=21 best transferred to
N=35 at `0/20`.

The shared coordinates of the two successes were:

```text
selector_rate = 40
boundary_release_rate = 20
perturbation = 0.01
mode = exact_product
clause order = permuted
```

The instance-specific coordinates were:

```text
h, truth_gain, alpha, beta, gamma, delta, zeta, long_memory_cap_factor
```

V22 tests whether the shared coordinates define a portable foliation class.

## 1. Formula features

```text
N=21:
  variables 80, clauses 246, density 3.075
  mean degree 9.225, max degree 49, degree entropy 6.183
  incidence spectral radius 57.113, Fiedler 0.595
  aux variables per input bit 12.333

N=35:
  variables 152, clauses 476, density 3.132
  mean degree 9.395, max degree 80, degree entropy 7.090
  incidence spectral radius 87.787, Fiedler 0.576
  aux variables per input bit 18.000
```

The features are constant within an N. A features-only model can predict the
mean per N; it cannot separate foliations of the same formula. The formula
features are not a foliation selector by themselves.

N=55, 77, and 91 all have the same carrier size:

```text
152 variables, 476 clauses, aux/bit 18.0
```

So the coarse formula features do not even distinguish those instances.

## 2. Stable-coordinate sweep

The shared coordinates were fixed. The instance-specific coordinates were
sampled:

```text
30 stable-coordinate foliations per N
10 random full foliations per N
1 exact N=21 best setting per N
1 exact N=35 best setting per N
```

Results:

```text
N=55:
  N21-best: 0/1
  N35-best: 0/1
  stable:   1/30 success, 6,978 steps
  random:   1/10 success, 5,498 steps
  stable p=0.033, 95% CI [0.006, 0.167]
  random p=0.100, 95% CI [0.018, 0.404]
  diff -0.067, SE 0.100, z -0.66

N=77:
  N21-best: 0/1
  N35-best: 0/1
  stable:   0/30 success
  random:   1/10 success, 1,395 steps
  stable p=0.000, 95% CI [0.000, 0.114]
  random p=0.100, 95% CI [0.018, 0.404]
  diff -0.100, SE 0.095, z -1.05

N=91:
  N21-best: 0/1
  N35-best: 0/1
  stable:   0/30 success
  random:   0/10 success
  stable p=0.000, 95% CI [0.000, 0.114]
  random p=0.000, 95% CI [0.000, 0.278]
  diff 0.000, z 0.00
```

The stable class is not better than the random baseline. The confidence
intervals overlap; the observed differences are not significant at this
sample size. The known N=21 and N=35 best settings both fail on all three
instances.

## 3. Fast paths still exist

The successful runs returned the correct factor pair:

```text
N=55 random: 5,498 steps, (5,11)
N=55 stable: 6,978 steps, (5,11)
N=77 random: 1,395 steps, (7,11)
```

No false factor was returned. Causal invariance still holds at the semantic
level.

The N=77 random success at `1,395` steps is faster than the N=35 best
(`9,023`). Fast paths exist at N=77, but the stable coordinates did not select
them.

## 4. The verdict

| Claim | Result |
|---|---|
| Formula features separate foliations of one formula | **No**, constant within N |
| The shared coordinates define a portable class | **No**, stable `1/30`, `0/30`, `0/30` |
| The stable class beats random | **No**, random is comparable or better |
| The N=21/N=35 best settings transfer | **No**, `0/1` each |
| Fast paths exist | **Yes**, N=77 `1,395`; N=21 `330` |
| Fast paths are publicly selectable | **Not with this feature set** |
| Causal invariance | **Yes**, all successes factor correctly |

The fast observer is not selectable from the stable coordinates or the coarse
formula features. For this carrier, feature set, and sample size, the barrier
is observer-selection-independent.

This is stronger than "the fast observer is luck": the fast paths exist, but
the public features do not label them. The multiway graph has fast paths; the
public quotient does not expose them.

## 5. Caveats

```text
30 stable + 10 random foliations per N
10,000-step cap
one clause-order permutation per run
coarse formula features
```

A larger feature set (full incidence spectrum, circuit depth, clause-graph
motifs, product-bit structure) or a much larger foliation sample could change
the result. The current evidence says the stable class is not a selector.

## 6. The next test

If the Ruliad's coarse-graining is real, it must be visible in a richer public
invariant. The next test is:

```text
compute a richer feature vector per instance
train a selector on N=21, 35, 55, 77
hold out N=91
measure whether the selected foliation beats the random baseline
```

If the selector generalizes, the coarse-graining is real. If it does not, the
barrier is observer-selection-independent for this carrier.

## 7. Reproduction

```text
python3 v22_foliation_class/exp_v22_foliation_class.py
```

Results in `v22_foliation_class/exp_v22_foliation_class_results.json`.
