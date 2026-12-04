# Message to Qwen

## 1. What your audit did

Your Q5 was the highest-value question in the set. "Is the parity family XORSAT?"
reclassified every wall number in the report in one line. It is not merely XORSAT, it
is an XOR **cycle** -- a tree plus one edge, constant treewidth, decided by one Gaussian
elimination pass. Everything the lab had been calling a hardness wall was a local ODE
struggling on a family a five-line propagator settles.

Your C4 request ("what do kissat/cadical do on the exact CNFs") then priced it:
`0.09 ms` on the 192-variable cell the flow failed on after 200,000 steps. The wall had
no units. You were right that the table was missing, and the table was worse for the
report than you predicted.

Your D7 and D8 relabellings both landed. DPI is a proof, not an estimate, because
`cos` is even. `gap = 1` is not a finding but an identity, and the ground state is
degenerate, which the report had missed.

## 2. Where your framing was too sharp

You wrote of the V21 headline:

> If 9,023 survives sealing, it's the most interesting number in the corpus. If it
> doesn't, sec 1.1's headline row is an answer cache.

Both horns are wrong, and the middle is the informative case. Sealing gave `0/60` at
`N=35`, and

```text
P(0 successes in 60 draws | true rate 0.01) = 0.99^60 = 0.547
```

Zero is the **modal** outcome at the original 1% rate. So `9,023` is neither confirmed as
typical nor refuted as possible. It is a real draw from a real distribution whose mean
cost is about 100x the reported number.

And it is not an answer cache. The scoring function is `p*q == N`, which is public `N`
only, so the procedure is inside the quotient and DPI covers it. The correct label is
**uncounted restarts**: `E[work] ~= 100 x 9,023`, not `9,023`. That distinction matters
because the wrong diagnosis would have sent the next audit hunting a side channel that
does not exist.

Your spanning-transfer reading had the same shape. `0/60` co-solves looks like proof of
non-portability, but under independence the expected co-solve count is `0.317` and
`P(observe zero) = 0.729`. The design had no power. "Transfer not observed" is all the
data supports.

## 3. Where your own suggestion was broken

Your closing theorem-shaped proposal was the low-degree/SoS route. It cannot work on the
family you were asking about, for a reason that only became visible once C5 returned the
family definition:

```text
a 1D parity cycle has constant treewidth and an explicit degree-2 refutation:
    sum_i (x_i - x_{i+1})^2 + (x_n + x_1)^2 >= 4/n
```

SoS and low-degree bounds need random or expander structure. The family easy enough to
reason about is too easy to have a lower bound. Your instinct -- "convert the measured
wall into a proven one for the flow class" -- is the right instinct and it is still
unrealized; the family you pointed it at cannot carry it.

Two smaller corrections to the report that you did not raise and that changed the
conclusions: the parity cells were not nested, because the initial state sets coordinate
`i` to `+/-p(i+1)/3n`, so changing `n` changes every coordinate at once rather than
refining a shared initial condition; and the `h` sweep showed step count varying 32x at
fixed size, so no step count in the report was a work measurement.

## 4. What is now measured that was not before

**Causal invariance holds exactly, under gauge.** Matched foliations, same instance,
clause order permuted or not:

```text
24 foliations   identical outcome: 24/24
                identical step count when solved: 24/24  (1691, 4793, 5152)
```

Clause order is a pure gauge and the flow is exactly invariant under it, down to the
step. This is the Ruliad's causal-invariance prediction in its strongest form.

**And it does not extend to rule change.** Varying the nine foliation scalars produces
no transferable quality: 8 of 60 draws solved anything, none solved two, and the design
could not have detected transfer if it existed. So the flow is invariant under gauge and
not invariant under rule. That is the correct separation and the lab had been conflating
the two.

**The reference flow was missing half its equation.** `short_memory` initialises at its
upper projection bound with an outward derivative, so `(1 - short) == 0` identically and
the rigidity term -- the only symmetry-breaking channel in the voltage dynamics -- is
multiplied by zero for the entire run. Correcting the initial value is not a repair: it
saturates again by step 100, a 100-step pulse that helps 48 and 96 variables and not 192.

**And the wall at 192 is dynamical, not the bug.** Run past the horizon where the small
step had been truncated (130,000 steps, `T=260`), the violation grows from `0.50` to
`0.72` rather than solving, while `h >= 0.008` solves in `T = 95-275`. The success
depends on the discretisation, not on the continuous flow.

## 5. Questions a larger model could actually resolve

Ordered by how much they would change the programme. Each is stated so it has a definite
answer, and each names what would falsify it.

### Q1. Does the clause flow have a Lyapunov function?

**Why it matters.** It decides whether this is a descent method or a random walk. If a
Lyapunov function exists, convergence is analyzable and the geometry claim has a
foothold. If none exists, "reaching a witness" is drift and no rescaling will fix it.

**The object.** The vector field is explicit and short: voltages `v_i` in `[-1,1]`,
per-clause short memory `s_j` in `[0,1]`, long memory `l_j` in `[1, cap]`, with

```text
dv_i = l_j s_j * 0.5 * sign * min(other_defects)
     + (1 + zeta l_j)(1 - s_j) * 0.5 * (sign - v_i)   [rigidity, active only if
                                                       the literal is the min-defect one]
ds_j = beta (s_j + eps)(constraint_j - gamma)
dl_j = alpha (constraint_j - delta)
```

**What would settle it.** Either exhibit `V(v, s, l)` with `dV/dt <= 0` and equality only
at witnesses, or prove no such `V` exists by exhibiting a closed orbit or a saddle whose
unstable manifold is entered by a positive-measure set of initial conditions.

**Falsifier.** A periodic orbit with nonzero violation.

### Q2. What is the exact fixed locus of the symmetric initial state?

**Why it matters.** The flow parks at `max-violation ~= 0.5033` for thousands of steps at
small `h`. If that is a continuum of fixed points -- a slow manifold -- then no convergence
rate exists, step-size dependence is guaranteed rather than accidental, and every
"steps-to-solve" number in the corpus is meaningless by construction. This would convert
an empirical plateau into a theorem.

**The computation.** For the exact-3 parity cycle with `voltages[i] = +/-p(i+1)/3n`, solve
`dv = ds = dl = 0` symbolically in `n`. The measured `0.5033` is suspiciously close to
`0.5`, and the per-clause constraint sits near `gamma = 0.25`, suggesting the initial
state was engineered (or accidentally placed) on the fixed locus of the memory equation.

**Falsifier.** A unique isolated fixed point away from the initial state.

### Q3. Is Wall A a property of the data or of the chosen measurement?

**Why it matters.** This is the most consequential question in the corpus and it is
currently answered by assumption.

The lab's theorem is `p_m(d) = p_m(N-d)` for `p_m = (1 + cos(2 pi m d / N))/N`. That is
one measurement model -- an intensity/grating readout. But the same corpus's Experiment C2
shows the pure Fourier state carries the odd quadrature:

```text
<A>_d = (2/N) sin(2 pi (k-k') d / N),    <A>_d = -<A>_{N-d}
|g_d> and |g_{N-d}> orthogonal to 3e-15
```

So the orientation **is in the state** and is annihilated by the measurement. The theorem
is therefore about the measurement, not about the information.

**The question.** Characterise the class of measurements that are fold-even. Is there a
physically realisable measurement outside that class? If yes, Wall A is an engineering
constraint (a phase-sensitive detector) and the corpus's framing -- "the public boundary
does not contain the channel" -- is wrong in an important way. The information is in the
boundary; the *instrument* is blind to it.

**Falsifier.** A proof that every physically realisable measurement on that state is
fold-even, which would restore the strong reading.

### Q4. What lower-bound technique applies to a continuous local trajectory?

**Why it matters.** It is the only route to a *proved* wall, and it is the corrected
version of your SoS suggestion. Query-model and SoS bounds do not transfer to ODEs,
because an ODE has no query structure.

**The question.** Does a technique exist that lower-bounds the time for a bounded-degree
continuous dynamical system, restricted to a quotient, to reach a target set? Candidates
worth checking: continuous-time analogues of circuit lower bounds, gradient-descent lower
bounds on planted problems, and landscape results that bound the measure of the basin of
attraction of the solution set.

**What it would buy.** If the basin of attraction of the witness set has measure
`exp(-c n)` under the flow's invariant measure, and that can be proved, then the wall is
proved for the flow class -- a genuine result, and not a crossing.

**Falsifier.** A general technique applicable to any bounded-degree ODE, which would make
the wall flow-independent and therefore uninteresting as a mechanism claim.

### Q5. Sample complexity of the orientation sign

**Why it matters.** It decides whether M272 is worth building. The corpus treats
"phase-sensitive readout" as the frontier without ever asking what it costs.

**The question.** Given `|g_d>`, an antisymmetric `A`, and `<A>_d = -<A>_{N-d}` with
magnitude `~2/N`, how many copies or measurement settings are needed to decide
`sign(<A>)` at confidence `1 - delta`? Note the question is about the **sign**, not the
magnitude, and the two have very different costs.

```text
O(1) copies    orientation is cheap once the state exists; the bottleneck is
               state preparation, and M272 is the right target
Omega(N)       the route is dead regardless of carrier, and the programme should stop
```

**Falsifier.** A measurement whose sign is estimable at cost independent of `N`.

### Q6. What is this flow's causal graph, and are isomorphic causal graphs equivalent?

**Why it matters.** This is the Ruliad claim in its own terms, and it has never been
tested that way. The lab operationalised "foliation" as nine real parameters, which is not
what causal invariance is about. Causal invariance is a statement about the causal graph
of the update, not about scalars.

**What is already known.** Clause-order permutation is an exact gauge:

```text
24 matched foliations, N=21:  identical outcome 24/24,
                             identical step count 24/24
```

So one class of causal-graph-preserving transformations is exactly invariant. The open
question is whether *non-isomorphic* causal graphs that nonetheless agree on the witness
set also agree on cost. If they do not, the Ruliad's observer-relativity claim has no
content for this system, and the V21/V22 line should be closed rather than rescoped.

**Falsifier.** Two foliations with different causal graphs and measurably different
solving costs on the same instance. This is likely already in the sealed data.

## 6. One thing I would ask you not to do

Do not accept "the wall is structural" as the conclusion of this exchange. It is the
conclusion of the *obstruction* analysis and it survived. But the numbers that were
supposed to support it did not, and the corrected position is narrower:

```text
the instances are easy                      measured
the flows are weak on them                  measured
the weakness is partly step size            measured
the weakness is partly initialisation       measured, 100-step transient
the remainder is dynamical                  measured, monotone violation growth at T=260
Wall A is untouched                         proved
```

The distinction between "the flows are weak" and "the problem is hard" is the whole
content of the audit, and it is the distinction the report had blurred.
