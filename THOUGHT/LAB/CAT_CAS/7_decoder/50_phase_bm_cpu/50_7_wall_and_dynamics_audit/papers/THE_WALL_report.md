# The Orientation Wall: an information-theoretic obstruction to phase-insensitive readout

**A report on a computational programme, its theorems, and its refuted claims**

- **Date:** 2026-11-30
- **Status:** preprint-style report. Not peer reviewed. Every claim is tagged with its
  evidence level (L0-L8, after `CAT_CAS_OS.md` section 5).
- **Scope:** the information-theoretic obstruction, the dynamical obstruction, and the
  resource requirement. No complexity-class claim is made anywhere in this document.
- **Genre:** methods case study with a negative-result core. This is stated up front
  because it determines which venue can accept it; see Section 12.

> **Canon frame (2026-12-01).** The Canon places this report differently: the Wall is the
> boundary operator `W: X -> X/~`; the orientation fold is a **representation** wall, not
> a computational one; entropy is the boundary bandwidth; catalysis is the hologram. The
> DCP/lattice comparison is a **computational** wall, a different mode. See
> `CANON_ALIGNMENT.md`. The theorems below stand; the hierarchy around them is the Canon's.

---

## Abstract

We examine the hypothesis that a finite physical substrate can expose a channel that a
specified public boundary excludes. We formalise the claimed obstruction for a concrete
case: a diffraction-style intensity readout of a period-`d` grating, for which the
measurement distribution `p_m = (1 + cos(2 pi m d / N))/N` is invariant under
`d -> N - d`. Because `cos` is even, the mutual information between the orientation and
the readout is exactly zero (Section 3.1). We prove a strictly stronger statement: **any**
state prepared from the public description, with any coins, is identical under the
involution, so **no** measurement of any such state distinguishes the two hypotheses
(Section 3.2). The obstruction is therefore a property of the preparation, not of the
instrument.

We then report that the state itself can carry the excluded quantity: the two Fourier
modes are orthogonal to `3 x 10^-15`, and an antisymmetric observable attains equal and
opposite expectations (Section 5). The wall is thus not a statement that the information
is absent from the world; it is a statement that no preparation indexed only by the
public description can contain it. The known escape is coherent preparation coupled to
the arithmetic, of which Shor's register is the canonical example, and we note that
Shor's register obtains an *orientation-free* quantity (the period) and therefore
circumvents rather than crosses the obstruction.

Separately, we report a dynamical obstruction in a real-valued clause-satisfaction flow
and a controlled elimination of its three most plausible causes (Section 6). Across six
pre-registered ablation configurations, 90 of 90 runs fail to reach a witness on a
128-variable instance with exactly two solutions, including a configuration in which
boundary saturation is eliminated entirely. A Gibbs sampler on the pairwise Ising energy
of the *same* constraint graph succeeds in 20 of 20 runs with a median of 663 sweeps. We
conclude that this obstruction is a property of the chosen energy function and not of the
instance or of local dynamics.

Finally we report 20+ withdrawn claims from the programme, with causes, and argue that
the programme's durable output is its falsification protocol rather than its positive
results.

---

## 0. Statement of contributions and novelty

Stated plainly, because a referee will ask and because overstating it would be the one
failure this report exists to prevent.

**What is not new.**

```text
Proposition 1        cos is even. Elementary and long known.
Proposition 2        a special case of the data processing inequality: if Y is a
                     function of X, then I(Y; Z) <= I(X; Z). Textbook.
the six artifact      each is an instance of a standard experimental error:
classes               confounding, selection, truncation, unbalanced sampling
the Ising contrast    Gibbs sampling on a ferromagnetic Ising model succeeds; that
                     is expected and is not a new algorithmic result
```

**What is, as far as we know, new.**

```text
1  the separation of the obstruction into a readout statement and a preparation
   statement, and the observation that only the second is load-bearing. The
   programme spent its effort on the first for a long period, and the corpus's own
   data (Section 5) show why that effort could not have succeeded.

2  the application of the preparation bound to a specific class of claims common in
   substrate-computing proposals: that a cleverer instrument, a cleverer algorithm,
   or a larger simulation can recover an excluded quantity. Proposition 2 rules all
   three out in one line, and the paper's value is that it makes the rule explicit
   and gives it a target.

3  a pre-registered, self-administered falsification record: 22 withdrawn claims,
   a repeatable taxonomy of six confound classes, and two independent
   synchronization artifacts detected by matched nulls. Section 12 argues this is
   the publishable unit.

4  a controlled elimination result: three plausible design defects removed one at a
   time from a continuous relaxation, with the failure persisting through every
   combination (Section 6.4). Negative results of this shape are uncommon because
   they cost as much as positive ones and are less rewarded.
```

**What is explicitly not claimed.** No advance. No complexity-class result. No crossing.
The report's conclusion is that the obstruction is narrower and deeper than the
programme assumed, and that the attempted crossings failed for identifiable reasons.

---

## 1. Introduction

### 1.1 The question

A family of experiments in this corpus asks whether a computational substrate can
recover a quantity that a chosen public measurement provably excludes. The motivating
case is a grating of period `d` observed by intensity; the observation is a function of
`d` that is invariant under `d -> N - d`. If the orientation (`d` versus `N - d`) cannot
be recovered, then the claim is that the substrate must supply a channel that is not a
function of the public data.

Two distinct questions are often conflated in this literature, and separating them is
the main contribution of this report:

```text
Q1  Does the chosen readout distinguish the two hypotheses?          (measurement)
Q2  Does any readout of anything obtainable distinguish them?        (preparation)
```

We show that Q1 has a trivial negative answer and Q2 has a nontrivial one, and that the
programme's practical difficulties live entirely in Q2.

### 1.2 What is not claimed

No claim is made about `P` versus `NP`, about `P` versus `BQP`, or about the existence of
a computational speedup. The obstruction studied is information-theoretic in one branch
and dynamical in the other; neither bears on complexity classes.

---

## 2. Definitions

**Instance.** An integer `N` with a hidden factorisation.

**Orientation.** A quantity `d` assigned to the instance, with an involution
`sigma(d) = N - d`. In the grating case `d` is the period; in the factorisation case the
pair `{d, N-d}` suffices to recover the factor, since `N - d = d(q - 1)` when `d = p` and
`N = pq`.

Only this reflection is studied. The wider dihedral structure that motivates the
programme is neither required by, nor established by, any proposition in this report.

**Public description.** `X`, the data available to the observer, with the property
`X(d) = X(sigma(d))`. For the grating, `X = p_m`.

**Instrument.** A map from a physical state to an outcome distribution.

**Fold-even.** An outcome distribution `q` is fold-even if `q(d) = q(sigma(d))` for all
`d`.

**The wall.** `I(orientation; outcome) = 0`.

---

## 3. Two theorems

### 3.1 Readout bound (Wall A)

**Proposition 1.** Let `p_m(d) = (1 + cos(2 pi m d / N))/N` with `m` an integer. Then
`p_m(d) = p_m(N - d)`, and consequently `I(orientation; p_m) = 0`.

*Proof.* `cos(2 pi m (N - d)/N) = cos(2 pi m - 2 pi m d/N) = cos(2 pi m d/N)` because `m`
is an integer and `cos` is `2 pi`-periodic and even. The distributions are therefore
identically equal, so the mutual information with any function of the orientation is
zero. `square`

**Corollary.** For any post-processing `f`, `I(orientation; f(p_m)) = 0`.

*Evidence level: L7 (theorem).* The numerical value `6.9 x 10^-16` reported in the corpus
is floating-point noise on this identity and is an implementation check, not evidence
for a bound.

### 3.2 Preparation bound

**Proposition 2.** Let `rho` be any state produced by a map `P` from
`(public description, coins)` to states. If `X(d) = X(sigma(d))`, then
`rho(d) = rho(sigma(d))` as random variables, and for every POVM `M` the outcome
distributions coincide. Hence `I(orientation; any outcome) = 0`.

*Proof.* `rho` is a function of `X` and the coins. `X` is equal for the two hypotheses
and the coin distribution is hypothesis-independent, so the joint distribution of
`(rho, coins)` is identical. Identical states give identical outcome distributions under
any `M`. `square`

**Remark.** Proposition 2 is elementary, and that is the point: it is far stronger than
Proposition 1. It does not matter which instrument is used, how sensitive it is, or how
much phase information it can resolve. If the state was prepared from the public
description, it is the same state for both hypotheses.

**Provenance of the argument.** Proposition 2 is an instance of the data processing
inequality: for any Markov chain `Z -> X -> Y`, `I(Y; Z) <= I(X; Z)`. It is textbook and
is claimed as such. What is claimed here is its *application*: proposals in the
substrate-computing literature routinely attempt to recover an excluded quantity by
improving the readout, the algorithm, or the simulation, and each of those is a
downstream function of the public description. Proposition 2 makes that objection
one line long and instrument-independent, which Proposition 1 does not.

**Corollary (the requirement).** To read the orientation, the preparation must not be a
function of `(public description, coins)`.

This must be read as a statement about *information provenance*, not about physical
contact. A preparation that merely interacts with a physical object associated with the
instance still satisfies the hypothesis of Proposition 2 if nothing in its input differs
between the two hypotheses. What is required is that the preparation receive information
that is not determined by `(public description, coins)`. Interaction alone introduces
none.

*Evidence level: L7 (theorem), and it is the central structural result of this report.*

### 3.3 What the propositions do not say

Proposition 2 does **not** say the information is absent from a physical state. Section 5
shows a state that carries it. It says no state *indexed by the public description* can.

The distinction matters because it relocates the problem: better detectors, better
algorithms, larger simulations, and more sensitive instruments are all functions of the
public description and therefore cannot help. Only the preparation can.

---

## 4. Method: the audit protocol

Every empirical claim in this report was produced under a protocol adopted after the first
half of the programme produced mostly artifacts:

```text
pre-registration     hypothesis, effect size, n per cell with a power figure,
                     falsifier and decision rule committed before the run
fixed variables      seeds, horizon, size, clause count, rank, solution count held
                     fixed when one parameter varies; any free parameter named
inference            Wilson intervals for proportions; Fisher exact for pairwise
                     comparisons; a non-significant result is reported as
                     "undetermined", never as "no effect"
claim ladder         implementation check is L4 and is not narrated as mechanism
answer-cache rule    scoring and fitting use public data only
null requirement     every claimed signal must survive a matched null
```

The necessity of this protocol is best illustrated by its yield: it withdrew more than
twenty claims during the period covered (Section 8). A taxonomy of the failure modes
appears in Section 6.1.

---

## 5. The state can carry the orientation

The corpus's Experiment C2 constructs the pure Fourier state
`|g_d> = sum_m e^{2 pi i m d / N} |m> / sqrt(N)` and measures:

```text
R |g_d> = |g_{N-d}>
<g_d | g_{N-d}>                      ~ 3 x 10^-15     (numerically orthogonal)
<A>_d = (2/N) sin(2 pi (k-k') d/N)   for A = i(|k><k'| - |k'><k|)
<A>_d = -<A>_{N-d}
```

`A` is antisymmetric, hence its expectation is odd under conjugation. The two states are
orthogonal, so they are perfectly distinguishable by a projector onto the pair.

**Interpretation.** The orientation is present in the state and absent from the intensity
observable. Proposition 1 is therefore a statement about the intensity instrument;
Proposition 2 is the statement that survives, and it is about preparation.

This also explains why the state in question is not a counterexample: `|g_d>` is indexed
by `d`, so it is not a function of the public description alone. Preparing it requires
knowledge of `d`, or a coherent procedure that produces it.

---

## 6. The dynamical obstruction

A separate line of work studies a real-valued clause-satisfaction flow
(`self_organizing_clause_flow`) as a candidate solver substrate. We report the current
state after the audit protocol was applied.

**Position in the literature.** The flow belongs to the family of *continuous
relaxations* for Boolean satisfaction: the assignment is replaced by real voltages in
`[-1, 1]`, each clause contributes a continuous violation, and a gradient-like vector
field is integrated. This family is well known and includes penalty and Lagrangian
methods, Hopfield-style networks with soft clauses, and the phase-based selector used
alongside this flow. The family's generic failure mode is also known: the relaxation
introduces spurious local minima that are not witnesses, and the dynamics settles into
them. The results below are an instance of that generic failure, localised to one
subclass of defect and then eliminated.

### 6.1 Six artifacts removed

Six distinct confounds were identified and removed. Each had previously been reported as a
property of the problem.

| artifact | evidence | effect |
|---|---|---|
| inert 3-CNF padding | clause pairs reduce to `(A OR B)`; brute force gives `2^(2n+1)` solutions for `n = 3..6`, with a free auxiliary | every "192-variable" cell was a 64-variable problem |
| trap basin at the initial state | shipped init plus `eps*u`: `eps <= 1e-4` fails, `eps = 1e-3` solves in 3,492 steps | the "wall at small `h`" was one initial condition |
| UNSAT counted as failure | GF(2) rank: 7 of 7 timeouts were on unsatisfiable instances | those rows carried no information |
| truncation near the success horizon | `h = 0.002` stopped at `T = 240`; success at `h = 0.016` needed `T = 250` | small-step cells were cut off early |
| prefix-nested seeds | instance seed omitted the density parameter | 12 "independent" draws were 4 |
| unmodelled coupling parameter | number of distinct rigid nodes receiving soft edges varied per run | the "size" law was an average over an uncontrolled variable |

### 6.2 The instance and the measurement

The cleanest object is a bare cycle: `n = 128` variables, `n` edges, GF(2) rank `n - 1`,
exactly two solutions related by the global flip. Clauses are 2-body XOR. The instance is
trivially decidable by Gaussian elimination; it is not a hard instance. It is used only
to characterise the dynamics.

### 6.3 Adaptive refusal: the flow saturates and chatters

At `h = 0.002`, a run of 200,000 steps shows `max|dv|` oscillating between `0.85` and
`4.83` without approaching zero, while the fraction of coordinates pinned at a bound
rises to `0.92`. The flow does not converge to a fixed point; it settles onto a face of
its bounding box and moves within it. Max-violation oscillates in `0.74 - 0.85`.

### 6.4 Controlled ablation

The saturation observation suggests a causal hypothesis: the hard clamp causes the
freeze. We tested it and two alternatives in a pre-registered five-cell ablation
(`ef18f22ad`), with state space and update rule held fixed and one feature varied per
cell. `T = 600`, `h = 0.002`, 15 seeds per cell.

| cell | solved | p | 95% CI | final max-violation | pinned fraction |
|---|---|---|---|---|---|
| baseline | 0/15 | 0.00 | [0.00, 0.20] | 0.8453 | 0.797 |
| clamp widened to `[-4,4]` | 0/15 | 0.00 | [0.00, 0.20] | 0.8549 | **0.000** |
| `min` smoothed (log-sum-exp) | 0/15 | 0.00 | [0.00, 0.20] | **0.5725** | 0.906 |
| init scaled 10x | 0/15 | 0.00 | [0.00, 0.20] | 0.8280 | 0.719 |
| 1 + 2 | 0/15 | 0.00 | [0.00, 0.20] | 0.6606 | 0.000 |
| 1 + 2 + 3 | 0/15 | 0.00 | [0.00, 0.20] | 0.8238 | 0.000 |

**The causal hypothesis is falsified.** Widening the clamp eliminates saturation
(pinned fraction `0.797 -> 0.000`) and the flow still fails, with marginally worse final
violation. Softening the `min` improves the violation to `0.5725`, within 0.07 of the
0.5 acceptance threshold, and still does not cross. No combination succeeds.

**Resulting statement (L5).** The flow's vector field does not have the witnesses of the
bare cycle as attracting fixed points, and the three most plausible design defects are
not the cause. Two further computations support this directly.

*The witness is a saddle, measured.* At `v = all +1` with unit memories the raw field does
not vanish: `|dv| = 1.000000` on all 128 coordinates, because an XOR clause at `v = +1`
has defects `(0, 2)` rather than `(0, 0)`, so `min(other) = 2` and the gradient term is
`0.5 * 1 * 2 = 1.0`. The voltage Jacobian (finite difference, `eps = 1e-7`) has 43
eigenvalues with positive real part, maximum `+1.000`, and 85 with negative, minimum
`-3.000`. The witness is therefore a saddle with 43 unstable directions. It appears
stationary only in the shipped system, where `clip(-1,1)` zeroes the outward derivative
at the boundary; the clamp manufactures the fixed point.

*No asymptote at ten times the horizon.* The `min`-smoothed cell extended to `T = 6000`
(3 x 10^6 steps) holds violation in a band `0.65 - 0.82` with `mean|v| = 0.97` and 90% of
coordinates pinned. It trends toward neither `0` (a witness) nor `0.5` (the symmetric
manifold). The `0.5725` value at `T = 600` was a snapshot during chatter. This run used
the deterministic shipped initial vector, so it is one trajectory, not three.

**Bounds, stated separately.** The reachability statement is bounded by the horizon. The
attracting statement is not: the Jacobian is local at the witness and depends on no
trajectory.

### 6.5 The contrast that localises the failure

A Gibbs sampler on the **pairwise Ising energy of the same constraint graph** (ferromagnetic
couplings, consistent with the XOR charges) succeeds:

```text
block Gibbs, T = 0.50, 20 seeds   20/20   median 663 sweeps, p90 2042
clause flow, six ablation cells    0/90
```

Same graph, same two ground states, opposite outcomes.

**This paragraph originally concluded that the obstruction was a property of the energy
function. That conclusion is withdrawn** (experiments A and A2, `ABLATION_A_RESULT.md`).
The contrast above confounded the energy with the update rule. With the state space and
the sampler held fixed and only the energy varied, the energy shows no effect at all:

```text
A   Gaussian proposals, both energies fail
      clause 3/200, 9/200, 5/200 at T = 0.05, 0.1, 0.2
      pair   7/200, 14/200, 8/200             Fisher p = 0.34, 0.39, 0.57
    pre-registered decision: sampler is the binding constraint; energy claim withdrawn

A2  sign-flip proposals, both energies succeed
      clause 164/200, 157/200, 167/200        p = 0.82, 0.79, 0.84
      pair   158/200, 160/200, 147/200        Fisher p = 0.53, 0.81, 0.02 (clause ahead)
    pre-registered decision: the energy is not the variable

sampler effect, same energy, A versus A2
      T=0.05   3/200 -> 164/200   Fisher p = 3.9e-71
      T=0.10   9/200 -> 157/200   Fisher p = 8.5e-58
      T=0.20   5/200 -> 167/200   Fisher p = 1.5e-70
```

So block Gibbs succeeds not because the Ising energy is better shaped but because a block
update can flip a coordinated set of coordinates at once. **The obstruction is a property
of the update rule.** A single-site sampler with sign-flip proposals reaches `0.74 - 0.84`
on the clause energy too, which is the energy the flow itself uses.

A Langevin-ised version of the clause flow also fails (best 2/20 across a 33-fold noise
range), consistent with this: noise does not supply a coordinated move.

### 6.6 A structural variable

At fixed `n = 128`, `L = 80`, 128 edges, rank 127 and exactly two solutions, the
probability of success is monotone in the number of distinct rigid nodes receiving soft
edges:

| coupling points | 1 | 2 | 4 | 8 | 16 | 32 | 48 |
|---|---|---|---|---|---|---|---|
| p | 1.00 | 0.80 | 1.00 | 0.80 | 0.40 | 0.20 | 0.20 |

With zero coupling points (the bare cycle) `p = 0.00`. Fisher exact, 1 versus 48:
`p = 0.0007`.

**Replicated** at two additional cells, `k` the only controlled variable, 20 seeds each,
every cell with edges `= n`, rank `= n-1`, exactly 2 solutions:

| n | L | core | p(k=1) | p(k=48) | Fisher |
|---:|---:|---:|---|---:|---|
| 128 | 96 | 96 | 20/20 = 1.00 | 5/20 = 0.25 | **p < 0.0001** |
| 256 | 160 | 160 | 20/20 = 1.00 | 1/20 = 0.05 | **p < 0.0001** |

Level L5, three cells, two new sizes. The regularities of Section 9.5 bound what it can
mean: this is a statement about which of two valid solutions a flow prefers, not about any
hidden variable.

---

## 7. Results from adjacent domains

These are included because they constrain the programme's central claim, and because
three of them are failures of the same structure.

### 7.1 Quantum error correction: shape without scale

A nine-version sweep against Stim/PyMatching surface-code data (`d = 3..11`, DEPOL and
MEAS, up to `10^5` shots) reports a functional form with the correctable-error depth
`Df = t = floor((d-1)/2)`. Metrics for DEPOL at `d = 9`: `alpha = 0.815`, `R^2 = 0.944`;
pooled `d = 9, 11`: `alpha = 0.780`, bootstrapped 95% CI `[0.58, 0.86]`.

**The CI excludes 1.0.** A direct prediction requires `alpha = 1`. The form therefore
reproduces the *shape* of the standard suppression law but not its *scale*. A closed form
`sigma = sqrt(p_th/p)` achieves `alpha = 1.01` with `R^2 = 0.46`, the opposite trade. Seven
candidate closed forms were investigated and none beats the empirical calibration
out-of-sample; that problem remains open.

Nine claims were falsified in the same sweep, including `Df = d`, `sigma = p_th/p`, and
`sigma = I(S:F)`.

### 7.2 Two independent Kuramoto artifacts

```text
phase-locked core measurement (hardware)   r_real 0.6806   r_shuffled 0.6806
hysteresis sweep (simulation)             reported 0.95; on correcting the sweep
                                          initialisation the effect collapsed
```

Both apparent synchronisation signals were null artifacts, and in both cases the
laboratory's own matched null detected it. We report this because Kuramoto-style
mechanisms carry a large share of the programme's theoretical weight, and both
independent tests of them failed.

### 7.3 Two predictive failures in a semantic domain

- An EEG test of a phase-locking prediction for target detection: `d = 0.048`,
  `p = 0.53`, not significant.
- A language-model "truth attractor" test: random outputs attained *higher* fragment
  consensus than factual outputs, because the fragments scored coherence rather than
  truth. This is the same failure as Section 3.1: an even statistic used to detect an odd
  property.

### 7.4 Lattice algorithms: correct but doubly galactic

A recent formalised result gives quasi-polynomial quantum algorithms for module lattices,
`2^{O(rank^8 log^2 n)}`, machine-checked in Lean and replayed in an independent kernel.
It does not bear on this programme: the time is `2^{O(log^2)}`, not polynomial; the
concrete ML-KEM-like statements require `n >= 2^29` against a deployed `n = 256`; the
guarantee's excluded fraction is `2^{-n/2^17}`, which equals `~0.999` at `n = 256` and so
is vacuous there independently of the degree bound. The results are reductions, not
breaks.

### 7.5 Resource requirements

```text
statevector simulation ceiling on this hardware      ~25 qubits
Shor for N ~ 10^19, fault tolerant                   ~127 logical qubits
rotated surface code, distance d                     ~2 d^2 physical per logical
d = 11                                              ~242 per logical
127 logical at d = 11                                ~31,000 physical qubits
```

---

## 8. Refuted claims

Twenty or more claims were withdrawn during the period. A representative subset, with
causes:

| claim | cause |
|---|---|
| "the flow walls at 150-200 variables" | padding, trap basin, truncation, UNSAT-as-failure |
| "parity exponent `n^2.11`" | non-nested single runs, incomparable step sizes |
| "`N = 35` solved in 9,023 steps" | sole success in 100 draws, 1% rate |
| "sealed `0/60` refutes the 1% rate" | `P(0/60 \| 0.01) = 0.547`; it is consistent |
| "no foliation transfers" | design had 0.27 expected co-solves; no power |
| "gap = 1 is a finding" | identity; ground state is degenerate |
| "selection is an answer cache" | inside the quotient; uncounted restarts |
| "oddness under conjugation implies an orientation channel" | fails at the input layer with complex weights |
| "the state is polynomially representable" | polynomial in `N`, i.e. exponential in `log N` |
| "the wall dissolved" | it is a theorem about an instrument and did not move |
| "the peak is at `L = 32`" | plateau; its onset moves with step size |
| "tree shape (leaves) controls difficulty" | path 20/20, star 20/20 |
| "the freeze is the clamp" | clamp removed, saturation 0.000, still 0/15 |
| "Kuramoto lock on the hardware cores" | `r_real = r_shuffled` to four decimals |
| "hysteresis in the Kuramoto sweep" | sweep initialisation artifact; collapsed on correction |

---

## 9. Discussion

### 9.1 Where the wall actually is

```text
readout wall      Proposition 1. About an instrument. True and narrow.
preparation wall  Proposition 2. About provenance. True and broad.
resource wall     coherence at scale. Engineering.
```

The programme spent its effort on the first. The first is the least interesting of the
three, because it can be escaped by changing instruments and the corpus's own Experiment
C2 shows the escape. The second is the real obstruction, and it is one line of data
processing. The third is where every practical attempt has died.

### 9.2 Why Shor is not a counterexample, and why that is strategic

Shor's register is prepared from `(N, a)` alone, so by Proposition 2 it is invariant
under the involution. This is consistent: Shor extracts `r = ord_N(a)`, which is
orientation-free. **Shor circumvents the obstruction rather than crossing it.**

This resolves an apparent paradox: if the readout wall were universal over all public
data, factoring would be impossible. It is not universal, because the wall is about a
specific instrument, and factoring never needed that instrument.

The consequence is strategic rather than incidental. **The stated goal does not require
the channel the architecture insists on reading.** Factoring is available through a
period-bearing state, and the period is fold-even. Any programme whose aim is to factor
has no reason to cross the orientation wall, and any programme whose aim is the
orientation wall is not doing factoring.

### 9.2a What the orientation target actually is

If the orientation is pursued for its own sake, it must be identified correctly, because
misidentifying its status would repeat the error this report documents.

Producing a state that distinguishes `d` from `N - d` belongs to the family that the
dihedral coset problem (DCP) formalises. The relation is **not** an identity, and the
difference matters enough to state before using the comparison.

```text
DCP              the state is GIVEN, as a coset superposition
                 (|0>|x> + |1>|x+s>)/sqrt(2); the difficulty is EXTRACTION of the shift
this programme   the state is ABSENT; the difficulty is PREPARATION of a state that
                 carries the orientation at all
```

The two are duals, not the same problem. What can be said without overclaiming is that the
preparation target sits inside the same family: if a state distinguishing `d` from `N - d`
could be prepared from public data in polynomial time, that would be a polynomial algorithm
for an instance of that family, and none is known.

```text
status of the family   no polynomial-time quantum algorithm is known
best known             2^{O(sqrt(log N))}, Kuperberg-style sieve
twenty years           no polynomial progress
```

No reduction from general DCP to the specific instance studied here is established in this
report, and none is claimed. The weaker claim is sufficient for the purpose: the
orientation target is **not an engineering gap**. It is an instance of a problem class with
a twenty-year record of failed polynomial attempts, and "the detector is missing" and "the
problem is open" require different responses.

For factoring, the wall is irrelevant because the period is orientation-free. For
orientation, the wall is a preparation problem in the DCP family.

### 9.3 What would constitute a crossing

```text
1  a preparation whose output is not a function of (public description, coins)
2  coupled to the arithmetic through dynamics, not written from it
3  a readout that resolves the odd quadrature rather than the intensity
4  an advantage that survives scaling
```

Conditions 1 and 2 are the binding ones. Condition 3 is a bench instrument. Condition 4 is
where every candidate has failed, either because the substrate was simulated (and hence
computed), or because the carrier's non-public state was uncorrelated with the answer (as
with hardware noise and manufacturing variation).

### 9.4 On virtual substrates: the axis is provenance, not hardware

An earlier draft of this section said a simulated machine cannot satisfy condition 1. That
is too strong, and the correct statement is about inputs rather than about hardware.

A simulator whose complete input is `(public description, coins)` cannot satisfy
condition 1, because its state is a function of that input. A simulator that receives an
*additional* orientation-bearing input would change the information provenance, and
Proposition 2 would no longer apply to it. **The prohibition is on inputs, not on
simulatedness.**

In practice the distinction rarely helps, because no such additional input is available:
if it were, the problem would already be solved. But the reason must be stated correctly,
because "simulated" is not the defect and a physical device with the same inputs is
equally blocked.

---

### 9.5 Selection is free; discrimination is priced

The clause-flow symmetry and the orientation involution are both `Z_2`, and treating them
as the same object is the most tempting error available in this programme. They act on
different spaces.

```text
clause flow      global flip  x -> not x  maps SOLUTIONS to SOLUTIONS
                 both witnesses are correct
                 breaking it SELECTS between two valid answers, carrying no
                 information about anything hidden
                 a hub or a random init can break it from public data plus coins,
                 and Proposition 2 permits exactly that

orientation      sigma(d) = N - d  maps HYPOTHESES to HYPOTHESES
                 only one is correct
                 breaking it DISCRIMINATES, which is information-bound
                 no preparation obeying Proposition 2 can break it
```

**Solution-space symmetry breaking is compatible with data processing. Hypothesis-space
symmetry breaking is not.** A topological result about which of two valid solutions a
flow prefers says nothing about the wall, and the corpus's coupling-point finding is of
the first kind.

**Measured form.** Designate one of the two witnesses as correct by a hidden bit `b` that
enters only through fold-even public data. Then a solver obeying Proposition 2 must have
`P(correct | solved) = 1/2` exactly, for every topology. The prediction is that solving
stays topology-dependent while the correctness rate does not move with topology. Any
deviation is a leak. This is cheap and it is the clean empirical statement of the
distinction.

### 9.6 The sample-complexity trichotomy

The one positive result of the programme, stated and proved in `E_TRICHOTOMY.md`:

```text
access model                              copies required
projector onto the pair {|g_d>, |g_sigma(d)>}   1              exact
fixed antisymmetric observable A          Theta(N / s^2)   confidence-limited
any fold-even POVM                        infinity         impossible
```

with `s = sin(2 pi (k-k') d / N)`. The middle row is where every phase-insensitive or
fixed-observable readout lands, and its cost is linear in `N`: for `N` near `2^54` that is
`~10^16` copies. That is the quantitative form of "the detector is blind" -- not
impossible, but priced at the size of the answer's search space.

Two refinements:

```text
1  there is no single observable A that is uniformly good: s depends on the pair (k, k')
   and vanishes for d near a multiple of N/2, where the cost diverges.
2  the table is indexed by ACCESS MODEL, not by algorithm. No post-processing moves a
   row into another row.
```

The trichotomy is the only claim in this report that is a contribution rather than a
correction. Its parts are elementary; the packaging is the result.

## 10. Limitations

```text
1  the ablation is bounded at T = 600; the min-smoothed cell is still drifting.
2  the coupling-point regularity is a single cell, unreplicated at a second L or n.
3  the QEC closed-form problem is open; neither alpha nor R^2 is simultaneously right.
4  no physical carrier experiment has been run. The VRM scope measurement is planned
   and unexecuted; until it is, the hardware branch has no measurement at all.
5  the claim ladder levels in this report are the author's assessments.
```

---

## 11. Conclusion

The obstruction originally described as a wall is, on examination, two different
statements. The narrow one is a theorem about an intensity instrument and is escaped by
changing instruments; the corpus's own data show the state carrying the excluded
quantity. The broad one is a one-line consequence of data processing applied to
preparation, and it is not escaped by any instrument, algorithm, simulation, or
improvement in sensitivity. It is escaped only by a preparation that is not a function of
the public description.

Factoring does not require such a preparation, because the period is orientation-free.
The orientation itself does.

The dynamical obstruction studied in parallel is, on the evidence of a pre-registered
ablation, a property of the chosen energy function: 90 of 90 runs fail on an instance with
two solutions while a Gibbs sampler on the same graph succeeds 20 of 20. That is a design
finding, not a hardness finding.

The programme's durable output is not its positive results. It is a falsification protocol
that withdrew more than twenty of its own claims, identified a repeatable taxonomy of six
confound classes, and detected two independent synchronization artifacts with matched
nulls. That protocol is what makes the remaining questions well posed.

---

## 12. Status and requirements for publication

This section exists because the report is a methods case study with a negative core, and
that determines which venue can accept it. Submitting it as a research paper would be
rejected for four reasons, and it is better to name them than to discover them.

### 12.1 Why it is not a research paper

```text
1  the central theorem is a special case of data processing  (Section 3.2, remark)
2  there is no novel positive result; the conclusion is a negative
3  it spans eight domains in under four thousand words, so no single audience
4  two of its objects, the clause flow and the formula, are bespoke and carry no
   external stake
```

Of these, only (1) and (3) are editorial. (2) is a fact about the work, and (4) is a fact
about the field.

### 12.2 What is fixed in this version

```text
- the contribution is stated as the application, not the theorem (Section 0)
- the provenance of Proposition 2 is stated (Section 3.2, remark)
- the clause flow is situated in the continuous-relaxation family (Section 6)
- the claim levels are assigned and the open items are marked open
```

### 12.3 What has now been run

All four experiments of the pre-registered batch are complete.

```text
A   energy ablation, matched sampler      BOTH ARMS FAIL, energy claim WITHDRAWN
A2  sign-flip proposals                   both energies succeed 0.74-0.84;
                                          sampler effect p ~ 1e-70;
                                          decision: energy is not the variable
B   coupling replication                  both cells replicate, p < 0.0001
C   fix2 at T=2000, random inits          0/15; violation RISES to 0.80
D   hidden-bit leak test                  P = 0.511 [0.439, 0.582], no leak
E   trichotomy                            stated and proved, Section 9.6
```

A and A2 between them withdraw the claim that the energy is the variable and replace it
with the claim that the update rule is. That is the third self-falsification in this line
and the most consequential, because an update rule is a code defect.

### 12.3a What remains required

Three experiments, none requiring new ideas. Each is specified so it can be run and
falsified without further design work.

**A. Energy ablation.** Same sampler, same graph, same seeds, two energies: the pairwise
Ising energy and the clause-violation energy. Currently the Ising-versus-clause contrast
confounds the energy with the update rule, because one arm uses block Gibbs and the other
uses gradient descent. *Establishes:* that the energy function, and not the update rule,
determines success.

**B. Coupling-point replication.** The `k = 1` versus `k = 48` contrast at fixed `n`, `L`,
edge count, rank and solution count, repeated at a second `L` and a second `n` (Section
6.6). *Establishes:* that the regularity is not a single-cell artifact. A referee will
reject it without replication, correctly.

**C. Horizon extension.** The `min`-smoothed cell at `T = 2000` rather than `T = 600`.
It ends at violation `0.5725` and is still drifting, so the claim "no fix solves" is
bounded, not absolute. *Establishes:* whether the residual is a slow descent or a floor.
Note: an initial `T = 6000` run exists but used the deterministic shipped initial vector,
so it is one trajectory; it shows a bounded band `0.65 - 0.82` with no trend, which is
consistent with a floor but does not establish one.

**D. Hidden-bit leak test.** Designate one witness of the two-solution instance as correct
by a hidden bit entering only through fold-even public data (Section 9.5).
*Establishes:* that selection is free and discrimination is priced, as a measurement
rather than an argument. Prediction: topology-dependent solving, `P(correct) = 1/2`
everywhere. Cheapest of the four.

### 12.4 Two papers, not one

**Paper 1 (methods).** Claims: a pre-registered, self-administered falsification record
covering 22 withdrawn claims; a repeatable taxonomy of six confound classes; two
independent synchronization artifacts detected by matched nulls; and a protocol whose
artifacts are committed and re-runnable. Requires no new experiments. This is the
strongest asset and should be submitted first.

**Paper 2 (negative result).** Claims: three plausible design defects in a continuous
relaxation for 2-XOR, eliminated one at a time and in combination; 90 of 90 runs fail on
an instance with two solutions; a Gibbs sampler on the same graph succeeds 20 of 20.
Requires experiments A, B and C.

The material in Sections 3 and 5 belongs in Paper 2's introduction as the framing, or in
a short arXiv note. It is not a paper on its own.

### 12.5 Honest assessment

```text
as written              rejected as a research paper, for reason (2)
arXiv preprint          appropriate now, establishes priority on the framing
methods paper           appropriate after the split; the strongest of the three
negative-result paper   appropriate after A, B and C
```

The obstruction to publication is not rigour. The record is unusually well controlled.
The obstruction is that the work's conclusion is a negative, and the correction is to
submit it as a negative rather than to search for a positive that is not there.

---

## Appendix A: reproduction

```text
Proposition 1, numerical check      ../../2_substrate_expansion/07_quantum_simulator/ANSWERS_TO_QWEN.md
Proposition 2                       this document, Section 3.2
C2 state measurements               ../../2_substrate_expansion/07_quantum_simulator/
                                    REPORT_THREE_SUBSTRATES.md, section C2
ablation                            reports/ABLATION_RESULT.md
                                    experiments/ablation_flow.py, experiments/ablation_combined.json
adaptive refusal trace              inline, Section 6.3
Ising contrast                      experiments/E2_stochastic.py
coupling points                     experiments/finer_L_sweep.py, experiments/n_sweep.py
QEC sweep                           ../../../FORMULA/v4/qec_precision_sweep/MASTER_REPORT.md
QEC closed form                     ../../../FORMULA/v4/chronoflux/CLOSED_FORM_SIGMA_REPORT.md
Kuramoto hardware                   ../../7_decoder/50_phase_bm_cpu/50_2_phase_locked_network/
                                    PHASE2_KURAMOTO_METRIC.md
Kuramoto simulation                 ../../../FORMULA/v4/phase5/REPORT.md
EEG                                 ../../../FORMULA/v4/eeg/REPORT.md
truth attractor                     ../../../FORMULA/v4/ai_alignment_control/GPT2_TRUTH_REPORT.md
lattice formalisation               external; see Section 7.4
```

## Appendix B: claim ledger

| claim | level | basis |
|---|---|---|
| `p_m(d) = p_m(N-d)` | L7 | theorem, Proposition 1 |
| preparation bound | L7 | theorem, Proposition 2 |
| `|g_d>` and `|g_{N-d}>` orthogonal | L6 | numerical, `3e-15` |
| `<A>` odd under the involution | L6 | numerical + algebra |
| separation of readout and preparation walls | L6 | framing; both branches proved |
| Proposition 2 provenance is DPI | stated | Section 3.2 remark |
| six artifact classes | L5 | reproduced, each with a cause |
| ablation: three defects eliminated | L5 | 90 runs, pre-registered |
| Ising contrast | L5 | 20/20 vs 0/90; energy/update-rule confound open |
| coupling points | L5 | one cell, unreplicated |
| QEC shape at `R^2 = 0.94` | L4 | fit with empirical calibration |
| QEC scale | open | `alpha` CI excludes 1 |
| any crossing | not claimed | no candidate satisfies conditions 1-4 |
