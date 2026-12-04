# Self-administered falsification in a computational research programme: six confound classes, twenty-seven withdrawn claims, and three artefacts caught by matched nulls

**Deliverable 1 of 3. Methods paper.**
Date: 2026-11-30. Status: draft for submission. Every number below is reproducible from
the committed harnesses; file names are given in Appendix A.

---

## Abstract

We report the complete falsification record of a computational research programme that
spent approximately six months testing a family of proposals for substrate computing. The
programme's positive output is one algorithmic negative result and one sample-complexity
trichotomy, both reported elsewhere. Its methodological output is the subject here: a
protocol, adopted partway through, that withdrew twenty-seven of its own claims, and a
taxonomy of six confound classes into which every withdrawal falls.

The taxonomy is the contribution. The six classes are not novel errors -- each is a
standard experimental failure -- but they recurred in a consistent order of discovery, and
each was invisible until a specific check was applied. We give one worked example per
class with the measured numbers that killed the claim, and we report three cases in which
a *matched null* detected an artefact that had survived every other check.

We argue that self-administered falsification is cheaper than external replication for
detecting this class of error, and that its yield is high: in this programme, twenty-seven
of roughly forty claims did not survive. We also report the cost, and the two failure modes
of the protocol itself.

---

## 1. Introduction

### 1.1 Setting

A research programme proposed that certain continuous dynamical systems over constraint
satisfaction instances could serve as computational substrates with an advantage over
conventional search. Over roughly six months it produced approximately forty empirical
claims across factoring, random satisfiability, quantum error correction, cognitive
modelling, and hardware measurement.

Twenty-seven of those claims were subsequently withdrawn by the programme itself. This
paper documents the withdrawal process rather than the claims.

### 1.2 Why this is worth reporting

Reproducibility work usually audits the output of others after publication, and the audits
are not reassuring [1,2]. Estimates of the share of published findings that do not hold are
high [3]. Self-audit during a programme is rarer, and its economics are different: the
auditor and the author share the same incentives, so the value depends entirely on whether
the checks are mechanical. In this programme they were, and the record is committed alongside the
analysis, so a reader can re-run any check and re-kill any claim.

The finding is not that this programme made errors. It is that the errors fell into six
recurring classes, that the classes had a characteristic discovery order, and that a small
number of cheap checks would have caught **twelve of the twenty-seven** at the time --
concentrated in one check, which alone accounts for eight of the twelve (Appendix B).

### 1.3 What is not claimed

We do not claim that the protocol is novel [4], that the confound classes are unknown, or
that self-audit substitutes for external replication. We claim only that the record is complete,
that the classes are empirically distinguished in it, and that the yield is measured.

---

## 2. The protocol

Adopted partway through, after the first half of the programme had produced mainly
artefacts. Six requirements.

### 2.1 Pre-registration with a timestamp

Hypothesis, effect size, sample size with a power figure, falsifier, and decision rule are
committed to version control **before** the run [5]. Decision rules are written as a case split
so that the result is applied mechanically rather than interpreted.

Example, from the energy ablation:

```text
energy A succeeds, energy B fails   -> the energy is the variable
both succeed                        -> the sampler was the constraint
both fail                           -> the sampler is the binding constraint
```

This mattered: in that experiment the observed outcome was "both fail", and the
pre-registered rule required abandoning the claim, which was done.

### 2.2 Fixed variables, free parameters named

When one parameter varies, seeds, horizon, size, clause count, rank, and solution count are
held fixed. Any parameter left free is named in the cell.

### 2.3 Inference discipline

Wilson intervals for proportions; Fisher exact for pairwise comparisons; no reliance on
disjoint confidence intervals. A non-significant result is reported as **undetermined**,
never as "no effect". This distinction alone reversed two conclusions.

### 2.4 Matched nulls

Every claimed signal must survive a null matched on all nuisance parameters [6]. Three
cases where this was decisive are reported in Section 5.

### 2.5 Answer-cache exclusion

Fitting, scoring, and selection may use public data only. A result whose score derives
from the hidden answer is excluded even if the algorithm never reads the answer, because
the *selection* reads it.

### 2.6 Claim ladder

Statements are assigned a level from L0 (assertion) to L8 (ontology). An implementation
check is capped at L4 and is not narrated as a mechanism. This rule caught a class of
inflation in which a correct implementation was described as a physical result.

---

## 3. Six confound classes

Each class is presented with the measured numbers that killed the claim. The classes are
ordered by discovery.

### 3.1 Inert padding

**Symptom.** Reported variable counts three times the effective problem size.

**Cause.** A 2-literal clause was padded to an exact 3-clause with a fresh auxiliary:

```text
(A or B)  encoded as  (A or B or a) and (A or B or not a)
```

The auxiliary is free, so the padding is logically inert.

**Measurement.** Brute-force solution counts over the full variable set:

```text
n=3   9 vars, 12 clauses,  128 solutions = 2^(2n+1)
n=4  12 vars, 16 clauses,  512 solutions = 2^(2n+1)
n=5  15 vars, 20 clauses, 2048 solutions = 2^(2n+1)
n=6  18 vars, 24 clauses, 8192 solutions = 2^(2n+1)
```

**Consequence.** Every "192-variable" cell was a 64-variable problem. The reported
"wall at 150-200 variables" was a wall at 50-67 real variables.

**Check that would have caught it.** Count the rank deficiency: a family with `n` edges and
rank `n-1` has 2 solutions, so `2n` auxiliaries cannot be doing work.

### 3.2 Trap basin at the initial state

**Symptom.** A "wall at small step size" that moved whenever the step size changed.

**Cause.** The shipped initial condition sat inside a narrow trap basin. The basin is not a
symmetry subspace -- the initial vector assigns strictly distinct magnitudes, so its
stabiliser is trivial -- it is a finite-width basin of a non-witness attractor.

**Measurement.** Shipped initial vector plus `eps` times a random unit vector, at fixed
`T = 600`:

```text
eps = 0        fail
eps = 1e-8     fail
eps = 1e-6     fail
eps = 1e-4     fail
eps = 1e-3     solve, 3,492 steps
```

**Consequence.** Basin radius between `1e-4` and `1e-3` in a domain of `[-1,1]`. A
perturbation of one tenth of the initial magnitude removes the trap entirely.

**Check that would have caught it.** Perturb the initial condition by `eps` and sweep
`eps`; if the result flips at some `eps`, the initial condition is a parameter and not a
gauge choice.

### 3.3 Unsatisfiable instances counted as failures

**Symptom.** Timeouts reported as solver failures on instances that had no solution.

**Cause.** The acceptance predicate requires all clauses satisfied, which is impossible on
an unsatisfiable instance. A timeout there is a **correct** result.

**Measurement.** GF(2) rank and consistency for every draw. Of the timeouts reported as
failures, seven of seven were unsatisfiable.

```text
n=16 alpha=0.6  rank 9  consistent? no
n=32 alpha=1.0  rank 31 consistent? no
n=64 alpha=1.0  rank 60 consistent? no
```

**Consequence.** Seven rows carried zero information. The reported "failure rate" included
them.

**Check that would have caught it.** Compute the rank and consistency of every instance
before reporting a timeout. This is now mandatory in the harness.

### 3.4 Truncation near the success horizon

**Symptom.** A step-size effect that reversed when the horizon was expressed in continuous
time.

**Cause.** Two sweeps used different step sizes at fixed step budgets, so the physical
horizons differed by 32 times.

**Measurement.** At `h = 0.002` the run stopped at `T = 240`; success at `h = 0.016`
required `T = 250`. The small-step cells were cut off just below the horizon at which
success occurs.

```text
n=32  h=0.002  T=240.0  fail      h=0.016  T=250.3  solve
n=64  h=0.002  T=240.0  fail      h=0.032  T=274.2  solve
```

**Consequence.** No step count in the record was a work measurement; the count varied by a
factor of 32 at fixed size.

**Check that would have caught it.** Report `T = steps * h` and match `T` across arms, not
step counts.

### 3.5 Prefix-nested seeds

**Symptom.** Twelve "independent" draws that were four.

**Cause.** The instance seed was `1000 + n`, omitting the density parameter. The generator
draws `m = round(alpha * n)` constraints sequentially, so the three densities at a given
`n` produced prefix-nested instances: the `alpha = 0.9` instance contained the
`alpha = 0.6` instance.

**Consequence.** At `n = 16` the `alpha = 0.6` instance was already unsatisfiable, which
forced `0.9` and `1.0` to be unsatisfiable as well. The apparent monotone trend in
difficulty was an artefact of nesting.

**Check that would have caught it.** Include every parameter that determines the draw in
the seed, and assert that two cells at different densities are not prefixes.

### 3.6 Unmodelled coupling parameter

**Symptom.** An inverted-U "size law" that would not replicate.

**Cause.** The construction attached each soft node to a random earlier node. The number of
**distinct rigid nodes** receiving soft edges therefore varied from run to run, uncontrolled.
That number turned out to be the controlling variable.

**Measurement.** At `n = 128`, `L = 80`, 128 edges, rank 127, exactly two solutions, with
only the number `k` of distinct rigid nodes receiving soft edges varying:

```text
k = 1   1.00        k = 16  0.40
k = 2   0.80        k = 32  0.20
k = 4   1.00        k = 48  0.20
k = 8   0.80        k = 0   0.00
```

Fisher exact, `k = 1` versus `k = 48`: `p = 0.0007`. With `k = 0` (a bare cycle) `p = 0`.

**Consequence.** Every earlier "size" sweep was an average over this parameter. The
inverted-U in `L` dissolved once `k` was controlled, and the "collapse at `L >= 96`" is a
statement about a particular attachment topology, not about `L`.

**Check that would have caught it.** Enumerate the free parameters of the construction and
assert that only one varies per cell. In this case the construction had seven.

---

## 4. Twenty-seven withdrawn claims

Each row gives the claim as it was made, the confound class, and the test that killed it.
The classes are those of Section 3; "logic" indicates a claim killed by inspection rather
than by measurement.

| # | claim as stated | class | killed by |
|---|---|---|---|
| 1 | the multiplier is the hard family | logic | compared two flows at different step sizes |
| 2 | parity exponent `n^2.11` | 3.4 | non-nested single runs, incomparable `h` |
| 3 | `N = 35` solved in 9,023 steps | logic | sole success in 100 draws, 1% rate |
| 4 | sealed `0/60` refutes the 1% rate | logic | `P(0/60 \| 0.01) = 0.547` |
| 5 | no foliation transfers | logic | design had 0.27 expected co-solves; no power |
| 6 | size is not the ordering variable | logic | N=35/55/77 all have 152 variables |
| 7 | `gap = 1` is a finding | logic | identity; ground state is degenerate |
| 8 | selection is an answer cache | logic | inside the quotient; uncounted restarts |
| 9 | oddness under conjugation implies an orientation channel | logic | fails at the input layer with complex weights |
| 10 | the state is polynomially representable | logic | polynomial in `N`, exponential in `log N` |
| 11 | the SoS route is publishable | logic | a 1D cycle has a degree-2 refutation |
| 12 | the wall dissolved | logic | it is a theorem about an instrument |
| 13 | flow failures track the 2-core monotonically | 3.6 | inverted U, falsified |
| 14 | clause count was fixed in the core sweep | 3.1 | `c=0` cell had 127 edges, not 128 |
| 15 | any short cycle anchors | 3.6 | `L=2` is a doubled edge, not a cycle |
| 16 | `L=2` falsifies the anchor hypothesis | 3.6 | `p = 0.14`, then `0.40`; underpowered twice |
| 17 | the peak is at `L = 32` | 3.6 | no peak; a plateau whose onset moves |
| 18 | 10/10 across `L` in [3,64] | logic | certain cells are [16,48] only |
| 19 | the threshold moves with `h` | logic | conflated a stable collapse with a moving onset |
| 20 | collapse at a fixed fraction `L/n` | 3.6 | at `L/n = 0.75`: 0.80, 0.20, 0.00 |
| 21 | collapse at an absolute length | 3.6 | `n=256` is 8/8 at `L=128`, 5/8 at `L=96` |
| 22 | tree shape (leaves) controls difficulty | 3.6 | path 20/20, star 20/20 |
| 23 | `L` is the controlling variable | 3.6 | coupling count is; Section 3.6 |
| 24 | the freeze is the clamp | 3.2 | clamp removed, saturation 0.000, still 0/15 |
| 25 | the obstruction is the energy function | 3.2 | matched sampler: both energies fail, then both succeed |
| 26 | Kuramoto lock on the hardware cores | 5.1 | `r_real = r_shuffled` to four decimals |
| 27 | hysteresis in the Kuramoto sweep | 5.2 | sweep initialisation artefact; collapsed |

Of the twenty-seven, fifteen were killed by measurement and twelve by inspection. The
inspection ones are the more embarrassing class: they required no experiment, only reading
the computation.

---

## 5. Three artefacts caught by matched nulls

### 5.1 Hardware phase locking

Cross-core phase concentration measured as the circular mean of counter differences,
reference core 5.

```text
coupling   real_k_mean 0.6806   shuffled_k_mean 0.6806
detune     real_k_mean 0.6372   shuffled_k_mean 0.6372
direct Core3/Core4 concentration   0.075 - 0.093
```

The real and shuffled values agree to four decimal places. Direct pairwise concentration is
0.08, far below any lock threshold. The apparent synchronisation was an artefact of the
reference choice.

### 5.2 Kuramoto hysteresis

A forward and reverse sweep reported `0.95` hysteresis. Both sweeps started from a random
initial phase vector, so the reported width measured initial-condition noise. On making the
reverse sweep start from the forward sweep's final state, the effect collapsed.

### 5.3 Coherence mistaken for truth

A four-fragment "truth" score was calibrated on a language model. The random-output baseline
scored `R_random = 0.52`, above the high threshold `theta_high = 0.40`, so the calibrated
thresholds inverted (`theta_low = 0.46 > theta_high`).

```text
random outputs    higher fragment consensus than factual outputs
factual fragment  I(S:F) = 0.00   -- cannot detect truth on these outputs
```

The fragments scored fluency and self-consistency, which are even functions of the text.
This is the same failure as an intensity readout used to detect a phase: an even statistic
measuring an odd property.

---

## 6. Cost

```text
claims withdrawn              27 of ~40
of which a preamble check would
  have caught at the time      12 (44 percent); one check accounts for 8 of those 12
wall time spent                approximately six months of part-time work
cost of the six checks         each under an hour to implement
residual                      15 claims needed logic, power analysis, or a controlled
                               ablation; a checklist cannot supply those
false withdrawals              0 known; two claims were withdrawn and later restored
                               in weaker form (the coupling regularity, replicated)
```

### 6.1 The protocol's own failure modes

Two, both observed.

**Over-correction.** After the first few withdrawals, several sound claims were doubted
without a test. The remedy was to require that a withdrawal name the test that killed it,
which is why the table in Section 4 has two columns rather than one.

**The unreplicated survivor.** A claim can pass every check and still be a single-cell
result. The coupling regularity was reported at L5 with an explicit "single cell" caveat for
one round, and only later replicated. Pre-registration does not protect against this; the
caveat does.

---

## 7. Discussion

The six classes are ordinary. What is unusual is their persistence within a single
programme and the fact that each was invisible until a specific, cheap check was applied.
Three observations.

**Order matters.** The classes were discovered in the order of Section 3, and each later
class was masked by the earlier ones. Padding made the instances look smaller than
reported; the trap basin made the step size look causal; nesting made the density sweep look
monotone. Until each was removed, the next was not visible.

**Selection is the hard one.** Class 3.5 and class 3.6 are both selection problems: which
instances, which parameters. Neither is a bug in a line of code, and neither is caught by
testing [7]. Both require enumerating the parameters of the generator and asserting that exactly
one varies.

**Matched nulls have the highest yield per hour.** The three artefacts of Section 5 were
each caught by a null that took minutes to construct and would have survived every other
check in the protocol. For claims of the form "this signal is real", a null matched on all
nuisance parameters is the only check that works.

---

## 8. Limitations

```text
1  single programme, single author-team. The taxonomy may be specific to this style of
   work (fast iteration, synthetic data, bespoke metrics).
2  no external replication of the withdrawals. A reader can re-run the harnesses, but
   nobody has.
3  the claim count is approximate: some claims were restated rather than withdrawn.
4  the protocol was adopted partway through, so the first half of the programme is
   under-audited and its surviving claims are weaker than the tabulated ones.
```

---

## 9. The two classifications, and how they relate

Section 4 classifies the twenty-seven claims by confound class (3.1 to 3.6), and
Appendix B classifies the same claims by check (C1 to C6). They are not one column because
they answer different questions -- which mechanism distorted the reading, versus which
check would have caught it at the time -- but the relation between them should be stated,
because a reader will ask why there are two.

```text
class 3.1  inert padding          <->  C1  count the rank deficiency
class 3.2  trap basin             <->  C2  perturb the initial condition
class 3.3  unsatisfiable counted  <->  C3  rank and consistency before calling a timeout
class 3.4  truncation             <->  C4  match T, not step counts
class 3.5  prefix-nested seeds    <->  C5  enumerate the generator's parameters
class 3.6  unmodelled coupling    <->  C5  same check, second mechanism
(no class)                             <->  C6  matched null
```

Two asymmetries are load-bearing.

**C5 carries two mechanisms.** Seeded nesting (3.5) and an uncontrolled construction
parameter (3.6) are distinct errors with the same detection: enumerate every parameter of
the generator and assert that exactly one varies per cell. They are listed as two classes
because they occurred separately and were fixed separately, but one check covers both, and
this is why C5 accounts for eight of the twelve caught claims (Appendix B).

**C6 sits outside the confound taxonomy.** A matched null does not detect a confound; it
detects an artefact -- a signal that is real in the measurement but not in the world. The
three cases in Section 5 are of that kind: a synchronisation measure that survived every
control but the shuffle, a hysteresis width that measured initial-condition noise, and a
truth score that measured fluency. None of them is a confound in the estimator; all three
are artefacts of what the estimator was measuring.

So the taxonomy and the table are two views of one record, and where they differ the
difference is informative rather than an inconsistency.

## Appendix A: reproducibility

Every number in this paper is produced by a committed harness.

```text
padding brute force          reports/ABLATION_A_RESULT.md
trap basin                   reports/ABLATION_RESULT.md section 5.1
UNSAT classification         reports/RESULTS_BCD.md, experiments/expander_xorsat.py
truncation                   ../../2_substrate_expansion/07_quantum_simulator/ANSWERS_TO_QWEN.md section A1
nested seeds                 reports/ABLATION_A_RESULT.md
coupling parameter           reports/RESULTS_BCD.md (B)
energy ablation              experiments/E_A_energy_ablation.json, experiments/E_A2_signflip.json
hardware phase               ../../../FORMULA/v4/... (see PHASE2_KURAMOTO_METRIC.md)
hysteresis                   ../../../FORMULA/v4/phase5/REPORT.md
coherence-as-truth           ../../../FORMULA/v4/ai_alignment_control/GPT2_TRUTH_REPORT.md
```

## Appendix B: the six checks, applied retrospectively

Section 6 claims that a small set of checks would have caught most withdrawals. That
figure was previously asserted as twenty-four of twenty-seven from the author's
classification. It has now been computed from an explicit row-by-row mapping
(`CHECK_MAPPING.py`), and the figure is **12 of 27**.

```text
C1  0      count the rank deficiency; extra variables may be inert
C2  1      perturb the initial condition; if the result flips, it is a parameter
C3  0      compute rank and consistency before calling a timeout a failure
C4  2      report T = steps * h and match T, never step counts
C5  8      enumerate the generator's parameters; assert exactly one varies
C6  1      build a null matched on all nuisance parameters
--  15     none of the six: logic, power, reading, or required an ablation
```

Caught by at least one check: **12 of 27**. Not caught: **15 of 27**.

Three observations that the asserted figure concealed.

**One check carries two thirds of the yield.** C5 alone accounts for 8 of the 12.
That is not a general claim, because this programme's dominant failure mode was
uncontrolled construction parameters, not padding or unsatisfiable instances.

**Two checks caught nothing in this table.** C1 and C3 are documented confound
mechanisms with measured effects -- padding tripled reported variable counts, and
seven of seven timeouts were unsatisfiable -- but neither is the killing test for any
of the 27 claims. Their effects sit inside claims killed by other tests, or were
corrections to individual rows rather than withdrawn claims. The taxonomy of Section 3
is therefore broader than the claim table, and the two should not be read as one list
of six equally productive checks.

**Half the withdrawals needed no check at all.** Fifteen of 27 were logic or reading
errors, or required a controlled ablation rather than a preamble check. This bounds
what a checklist can do: it is worth about 44 percent of the yield here, not 89.

## Table: the mapping, row by row

A reader can audit any row. The assignment is a judgement, stated explicitly so that
disagreement is locatable rather than diffuse.

| # | check | claim as stated | killing test |
|---:|:---:|---|---|
| 1 | C4 | the multiplier is the hard family | compared two flows at different step sizes |
| 2 | C4 | parity exponent n^2.11 | incomparable h; non-nested runs |
| 3 | - | N=35 solved in 9,023 steps | selection: sole success in 100 draws |
| 4 | - | sealed 0/60 refutes the 1% rate | power: P(0/60|0.01)=0.547 |
| 5 | - | no foliation transfers | power: 0.27 expected co-solves |
| 6 | - | size is not the ordering variable | reading: all three have 152 vars |
| 7 | - | gap = 1 is a finding | identity; ground state degenerate |
| 8 | - | selection is an answer cache | label: inside the quotient |
| 9 | - | oddness under conjugation -> orientation | algebra fails at the input layer |
| 10 | - | the state is polynomially representable | N versus log N |
| 11 | - | the SoS route is publishable | 1D cycle has a degree-2 refutation |
| 12 | - | the wall dissolved | conflation of two walls |
| 13 | C5 | 2-core monotonicity | unmodelled coupling; L sweep mixture |
| 14 | C5 | clause count fixed in the core sweep | edge count varied: c=0 had n-1 |
| 15 | C5 | any short cycle anchors | L=2 is a doubled edge, different class |
| 16 | - | L=2 falsifies the anchor hypothesis | power: p=0.14 then 0.40 |
| 17 | C5 | the peak is at L=32 | coarse sampling plus unmodelled coupling |
| 18 | - | 10/10 across L in [3,64] | reading: certain cells are [16,48] |
| 19 | - | the threshold moves with h | conflation of collapse and onset |
| 20 | C5 | collapse at a fixed fraction L/n | unmodelled coupling; also h |
| 21 | C5 | collapse at an absolute length | unmodelled coupling; also h |
| 22 | C5 | tree shape (leaves) controls difficulty | unmodelled attachment parameter |
| 23 | C5 | L is the controlling variable | coupling count was free |
| 24 | - | the freeze is the clamp | required an ablation, not a check |
| 25 | - | the obstruction is the energy function | required a matched control, not a check |
| 26 | C6 | Kuramoto lock on the hardware cores | r_real = r_shuffled to 4 decimals |
| 27 | C2 | hysteresis in the Kuramoto sweep | changed the sweep initial condition |

## The checks, in order of yield for this programme

```text
1  enumerate the generator's parameters; assert exactly one varies per cell   (8)
2  report T = steps * h and match T, never step counts                        (2)
3  perturb the initial condition; if the result flips, it is a parameter      (1)
4  build a null matched on all nuisance parameters                            (1)
5  count the rank deficiency                                                  (0)
6  compute rank and consistency before calling a timeout a failure            (0)
```

## References

1. Open Science Collaboration. Estimating the reproducibility of psychological science. *Science* **349** (2015). doi:10.1126/science.aac4716
2. Baker, Monya. 1,500 scientists lift the lid on reproducibility. *Nature* **533** 452-454. (2016). doi:10.1038/533452a
3. Ioannidis, John P. A. Why Most Published Research Findings Are False. *PLoS Medicine* **2** e124. (2005). doi:10.1371/journal.pmed.0020124
4. Munafo, Marcus R., Nosek, Brian A., Bishop, Dorothy V. M., et al. A manifesto for reproducible science. *Nature Human Behaviour* **1** (2017). doi:10.1038/s41562-016-0021
5. Nosek, Brian A., Ebersole, Charles R., DeHaven, Alexander C., et al. The preregistration revolution. *Proceedings of the National Academy of Sciences* **115** 2600-2606. (2018). doi:10.1073/pnas.1708274114
6. Lipsitch, Marc, Tchetgen Tchetgen, Eric, Cohen, Ted. Negative Controls. *Epidemiology* **21** 383-388. (2010). doi:10.1097/ede.0b013e3181d61eeb
7. Simmons, Joseph P., Nelson, Leif D., Simonsohn, Uri. False-Positive Psychology. *Psychological Science* **22** 1359-1366. (2011). doi:10.1177/0956797611417632

Every entry was verified against Crossref by `verify_references.py`. Across the three
documents 20 of 22 candidates were accepted, and the two rejections are the AAAI
proceedings papers on GSAT and WalkSAT,
which Crossref does not index. Neither is cited and no sentence in this paper depends on
them; stochastic local search is not discussed here. The matched-null requirement of
Section 2.4 is supported by [6], the negative-control literature from epidemiology. Years,
venues, volumes and pages are taken from the Crossref record, so a record year can differ
from a print edition's year.
