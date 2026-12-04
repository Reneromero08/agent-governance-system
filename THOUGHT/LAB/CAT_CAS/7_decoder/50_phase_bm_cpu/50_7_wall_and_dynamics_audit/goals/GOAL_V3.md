# Goal v3

Seated 2026-11-30. Supersedes `GOAL_V2.md`, which was met.

## Objective

Complete everything outstanding on the record and scope what cannot be done here: three
documents submission-ready, four experiments, one theory test, one housekeeping pass.

## State at seating

```text
DELIVERABLE_1_METHODS.md    4,506 words, numbered refs, every one cited, critic clean
DELIVERABLE_2_NEGATIVE.md   4,582 words, same
E_TRICHOTOMY.md             1,336 words, same, algebra machine-verified by sympy
                            (word counts include the reference lists)
batches A-E and 3           run and reported against pre-registered decision rules
six checks                  12/27 verified by CHECK_MAPPING.py
toolchain                   sympy 1.14 and scipy 1.18 available; no Lean anywhere
```

## D1 Submission-ready

### 1a Bibliography

All three documents began with **zero citations**, the largest blocker in D1. As of this
pass each carries a numbered reference list, every entry cited in the text at the sentence
it supports, and every DOI verified against Crossref.

```text
methods      reproducibility, pre-registration, publication bias, matched-null
             methodology
negative     continuous relaxation for SAT, stochastic local search, Ising and
             spin-glass machines, Metropolis and Gibbs sampling
trichotomy   Helstrom state discrimination, Chernoff sample complexity, Regev on LWE
             from dihedral cosets, Kuperberg's sieve, data-processing inequality
```

**What was done.** Twenty-two candidates were checked; twenty were accepted with real
DOIs. The two rejections are the AAAI proceedings papers on GSAT and WalkSAT, which
Crossref does not index: they are not cited, no sentence depends on them, and stochastic
local search is not discussed in the negative paper, so nothing was rephrased around an
empty slot. The two topics the plan named but the first pass had left uncovered are now
covered: `continuous relaxation for SAT` by Gu 1994, and `matched nulls` by Lipsitch et al.
2010 on negative controls. Reference counts are 7 (methods), 7 (negative), 6 (trichotomy),
and `check_citations.py` fails if any entry is uncited or any citation unresolved.

**Discipline clause, and why it exists.** Every entry must be verified against a real
source before it is written down. Nothing is included on the strength of recall. Any
citation that cannot be confirmed is dropped and the sentence is rephrased around it.

This clause is here because this is the one item in the whole goal where the work itself
could cause real damage. Twenty-seven plausible-looking references would take an afternoon
to produce, would look authoritative, and would be worse than an empty reference list -- in
the two papers whose entire subject is claims that were not checked. A fabricated
bibliography in a methods paper about falsification would be the most damaging possible
outcome of this session, and it is the easiest to produce by accident.

### 1b Solver baseline

kissat 4.0.4 solves these instances in `0.09 - 0.13 ms`. That figure is measured and lives
in `THE_WALL_report.md` but not in the paper that claims a dynamical obstruction. Add it,
with the sentence that the flow is orders of magnitude slower than a commodity solver.

### 1c Limitations

Rewrite Limitation 1 of the negative paper with the E3 and E4 outcomes.

## D2 Four experiments

Each pre-registered before it runs.

### E1 Coupling mechanism (30 min)

Bare cycle plus a bias on one node, no added edges. Separates defect heterogeneity from
edge structure.

**Falsifier.** No difference from the bare cycle, so the coupling effect is
edge-dependent and remains unexplained.

### E2 Cross-arity dynamics (1 h)

2-body coupling under the **sampler**, matching E3's protocol, so that "the coupling
effect transfers" compares like with like instead of flow against sampler.

**Falsifier.** `k=1` stops beating `k=48` under the sampler at 2-body, so the original
flow result was dynamics-specific.

### E3 4-body arity point (2-3 h)

`4`-XOR cyclic closes when `4 | n`, so `n=128` matches the 2-body size. Three arities turn
a two-point line into a trend.

**Falsifier.** `p` at 4-body indistinguishable from 3-body, so the effect saturates rather
than decays.

### E4 3-body size replication (2 h)

`n=252`, one more size, since 2-body had two sizes and 3-body has one.

**Falsifier.** Reversal of the 3-body ordering.

## D3 T1 Modular flow (2 h)

The Connes-Rovelli question, never run, and not blocked: `scipy.linalg.logm` is available
in `.venv-linux`.

```text
bipartition a small spin chain (n = 8-10) into bulk B and boundary A
Gibbs state at several beta;  rho_A = Tr_B rho;  K_A = -ln rho_A
compare the modular flow e^{i K_A t} . e^{-i K_A t} against the physical flow of the
same observable restricted to A
report the discrepancy as a function of beta
```

**Falsifier.** A large discrepancy at every `beta`, so boundary thermal time fails for this
system. Reported as a clean negative rather than as an absence of result.

This is in the goal because it is the only remaining test that bears on the theory rather
than on the papers, and because it was assumed blocked for many turns on no evidence.

## D4 Housekeeping

```text
4a  E_3BODY_coupling.py must reproduce BOTH k arms in one invocation. The k=48 arm was
    run separately because the first attempt timed out.
4b  A committed test that runs the six checks against the 27-claim table, so the 12/27 is
    produced by the test rather than by a hand-run script.
4c  Give the FORMULA/QEC line a disposition: a one-page retirement note recording why it
    is not being submitted, or a stated plan. It is currently neither submitted nor
    retired.
```

## Done when

```text
all three documents carry verified bibliographies, or the affected sentences are
  rephrased and that is noted
the solver baseline is in the negative paper
E1-E4 each pre-registered before running and reported against their decision rule
  including every falsification
T1 reported with its curve
4a-c complete
Limitations and claim ledgers reflect every new result
critic clean, committed, tree clean, ASCII clean
no claim above its ledger level anywhere
```

## Estimates

```text
bibliography                      1 full day, verified
E1 + E2                           1.5 h
E3 + E4                           4-5 h
T1                                2 h
housekeeping 4a-c                 3 h
write-up and consistency pass     3 h
total                             2-3 days
```

## Explicitly not the goal

```text
crossing the wall
installing Lean
arXiv submission
any scaling exponent
any mechanism claim for the coupling effect that E1 has not measured
any 4-body claim before E3 returns
```

## Blocked on the user, not counted against completion

```text
arXiv submission                     account and endorsement
VRM scope measurement                probe, scope, physical access to the Phenom
Lean formalization                   no toolchain; 5-21 GB and an hour if wanted
external replication                 no second party
```

## Status

| item | state | evidence |
|---|---|---|
| goal document | committed | `GOAL_V3.md`, `58eb8a5b4` |
| 1a bibliography | **done** | 20 of 22 candidates verified against Crossref (2 AAAI papers unindexed, uncited); 7/7/6 numbered references, every one cited in the text; `check_citations.py` passes clean and fails with two citations removed; Gu 1994 covers continuous relaxation and Lipsitch 2010 covers matched nulls |
| 1b solver baseline | **done** | `DELIVERABLE_2_NEGATIVE.md`, kissat 0.09-0.13 ms with the caveat that it is not a head-to-head comparison |
| 1c limitations | **done** | rewritten with E3 and E4; old text no longer present |
| E1 coupling mechanism | **done, mechanism found** | 0/20 -> 20/20 from one clamped coordinate, no added edges; `RESULTS_BATCH4.md` |
| E2 cross-arity dynamics | **done** | 0.974 vs 0.573 under the sampler, Fisher p = 2.1e-117 |
| E3 4-body | **done** | 0.010-0.015; decay 8.6x then 9.5x, geometric not saturating |
| E4 3-body size | **done** | n=252 gives 0.010 vs 0.095 at n=126, about 10x per doubling |
| T1 modular flow | **done, falsifier fired** | D = 0 at beta=0, 1.3-1.4 for every beta>0; boundary thermal time fails |
| 4a harness | **done** | `E_3BODY_coupling.py` has `--k/--seeds/--sweeps` and runs both arms in one invocation |
| 4b six-checks test | **done** | `test_six_checks.py`, exit 0 on the real table and exit 1 on a drifted figure |
| 4c QEC disposition | **done** | `QEC_DISPOSITION.md`, retired from the submission path with reasons |

Goal met: every numbered item is complete and evidenced. The three blocked items (arXiv,
VRM scope, Lean) are user-side and were excluded from completion by the goal text.
