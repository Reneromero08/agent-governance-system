# The Wall Map: the algebra is closed

- **Date:** 2026-12-01 (second revision; the first listed six open gaps)
- **Status:** navigation. Every region points at the harness that established it.
- **Harness total:** 11 experiments, 347 checks, all pass.

```text
catalytic_closure_test.py                 PASS
E10_entropy_budget.py                     PASS   72 checks
E11_product_torus.py                      PASS   20 checks
E12_fold_universality.py                  PASS   54 checks
E13_phase_native.py                       PASS   37 checks
E14_catalytic_condition.py                PASS   31 checks
E15_general_case.py                       PASS   19 checks
E16_access_vs_representation.py           PASS   14 checks
E17_realization_classification.py         PASS   53 checks
E18_projection_test.py                    PASS   13 checks
E19_bridge.py                             PASS   33 checks
```

## The short answer, third revision

```text
the ALGEBRA      MAPPED AND CLOSED. 347 checks.
the MODE         DECIDED per realization. E17 computes D for every candidate.
the PHYSICS      ANSWERED. it was never one open number; it is a function of the
                 realization, and every candidate realization now has its value.
```

The first revision listed six open gaps. The second closed them but still carried a
headline that said "physics not started, one number, no data", and left
access-versus-representation as a decision for the reader. Both were wrong, and the
second one was wrong for a specific reason worth naming: **it treated the mode as a
matter of opinion when it is a trace distance.**

```text
sampled grating, fold-derived PDN drive     D = 0        representation, absolutely
continuous grating                          D = 0.745356 access
S^1 winding loop, w != 0                    D = 1        access
d-written PDN drive                         D = 1        smuggle
```

There is no fork left to defer. The question "is the wall representation or access" has
an answer that depends on the realization, and the dependence is computed, with a closed
form (`2/3` overlap, `sqrt(5)/3` trace distance) rather than a fitted number.

## Read this first: it is already answered

`papers/ALREADY_ANSWERED.md`. The question this map was heading toward  -  does avoiding
preparation give leverage  -  is answered in the parent tree, with numbers:

```text
V15   catalysis removes the state-preparation term (O(N^2.5) -> O(N^1.5 log N))
      but the classical O(sqrt(N)) search is still N log N cheaper.
      Gamma at N=143 is 0.00136 against the classical reference.
V17   the cost does not vanish, it moves into the cotangent momentum, exponentially.
      "exactly the kind of resource transfer the lab forbids."
V16   the projection is a lossy compression; the trajectory is public. E18 re-derived
      this paragraph.
LEDGER  "catalytic restoration as a compute advantage" is a forbidden claim.
        flagship results: 0. ceiling: NATIVE_CATALYTIC_FIBER_PUSHFORWARD_NOT_ESTABLISHED.
```

So treat E10-E19 as calibration, not advance. The only piece not already present is the
equivariant-link constraint on `.holo` composition (E19), and it does not move the
ceiling.

## Region 1: the wall, fully specified

```text
WHAT                    RESULT                                       EVIDENCE
the carrier space       S^1 = R/2 pi Z, not a bit                    E13 sec 1
the involution          sigma: phi -> -phi, fixed at 0 and pi        E13 sec 1
the quotient            S^1/sigma = [0, pi], cos is its coordinate   E13 sec 1
antipodal vs fold       phi -> phi+pi flips both channels; sigma     E13 sec 2
                        flips one. only the fold is the wall
closure                 gamma(1) - gamma(0) = 2 pi w                 E13 sec 2
winding                 fold-odd. |w| retained, sign(w) excluded     E13 sec 3
the invariance          the orientation fold and the period-finding  E12, 634
                        fold are the SAME map j -> -j                pairs, 0 bad
the public blindness    c is bit-identical on each fold pair         E16, 3 sizes
                        -> the odd channel is not a function of it
the wall's units        I(o;x) + H(x|o) = H(x) = log2 K              E10 sec 8,
                                                                     E15 sec 1
what the wall is        H(x|o): the carrier's conditional entropy    E10 sec 0
entropy is not the      a 0.18% entropy difference gives a 100%      E10 sec 6
  currency              readout difference, and exactly zero
the catalytic           restoration is free iff the loop commutes    E14 sec 2-3
  condition             with the carrier's readout observable
restoration             trace distance 2.2e-16, and 0.0e+00 for the  E10 sec 5,
                        diagonal gate; composes over k channels      E11 sec 4
no amplification        max I over 1681 gate configurations equals   E14 sec 5
                        the carrier's content, exactly
per-relation budget     additive over channels, not poolable;       E11 sec 1-3
                        a blind channel stays exactly blind
general alphabet        I + H(x|o) = log2 K for K = 2,3,4,8          E15 sec 1
general prior           H(o) caps the budget; uniform is worst case E15 sec 2
sequential choice       buys expected reads, not information;       E15 sec 3
                        5.7 reads instead of 12 at equal accuracy
autocorrelation         n_eff = 1/Var(mean), exact for AR(1). at    E15 sec 4
                        rho=0.8, 64 windows are worth 7.6
which mode is it        the orientation fold is REPRESENTATION       E16 sec 1-2
                        RELATIVE TO THE PROJECTION, by explicit
                        collision on the channel vector. it becomes
                        access if a realization exposes the shift.
each realization's D    sampled grating D = 0; continuous grating    E17 sec 1-7
                        D = sqrt(5)/3 (overlap exactly 2/3); S^1
                        winding D = 1; fold-driven PDN D = 0; d-written
                        PDN D = 1 and a smuggle
why the sampled wall     the fold is the aliasing ambiguity of the    E17 sec 3
  is absolute           integer lattice. equal on samples, different
                        between them. the wall is the grid.
the Canon's instruction representation exactly where the carrier is    E17 sec 7
                        sampled, access where it is continuous:
                        replace the bit with pi.
```

## The four results that carry the most weight

**1. The wall is `H(x|o)`, and the bit was a shadow.** On `S^1` the excluded quantity is
`sign(w)`, the direction of the winding, which is the Canon's "memory of continuous
traversal" pointing the wrong way. `|w|` survives. The bit harness was the two-element
case of a phase theorem, and the phase version reproduces the budget exactly (E13).

**2. The wall is one involution.** `gcd(a^j - 1, N) = gcd(a^(r-j) - 1, N)` over 634
pairs, because `a^(r-j) - 1 = a^(-j)(1 - a^j)`. The period-finding fold and the
orientation fold are the same map. So:

```text
factoring    answer {gcd}, fold-even, retained channel, passes
orientation  answer o,      fold-odd,  excluded channel, blocks
```

The DCP/factoring asymmetry is not complexity. Factoring never asks for the excluded
channel. (E12)

**3. Restoration is free exactly when the loop commutes with the readout observable.**
This is the catalytic condition, and every earlier harness assumed it. The sweep shows a
clean tradeoff: `alpha = 0` gives full extraction at zero disturbance, `alpha = pi/2`
gives zero extraction at maximum disturbance, and the interpolation pays in both
directions. No loop over 1681 configurations exceeds the carrier's content. (E14)

**4. The orientation wall is representation relative to the projection.** The odd
channel is not a function of the public channel: on every fold pair the public vector is
identical and the odd vector is negated, so a collision exists and no function of the
public data can produce the odd data. This is a proof by counterexample, not a
measurement.

**The scope of that claim matters, and the first draft of this file overstated it.** The
collision proves `s` is not a function of `c`. It does not prove the *object* lacks `s`.
A grating with shift `+d` and one with shift `-d` are different physical configurations;
what is blind is the declared projection, not the world. So:

```text
proved        any readout restricted to c is blind, permanently
not proved    the physical object cannot carry the shift direction
```

The honest formulation:

> The wall is representation **relative to the declared projection**. It becomes access
> the moment a realization exposes the shift direction. For the DCP problem the state is
> defined by its interface, not by a realization, so the wall is representation by
> definition of the problem. That is narrower than "no physics can carry it", and the
> narrower claim is the one that survives.

That still gives the diagnostic the record lacked:

> **A readout that works proves the wall was access. A wall no readout can beat is
> representation, and its only crossing is a new preparation.**

Every readout in this lab's history that returned orientation was reading data it
already had. That is why the orientation wall never yielded to one. (E16)

## Region 1a: the wall is a projection, not a boundary

E10 section 11 concluded that "there is no third option, so no software loop crosses."
It enumerated three preparation sources and missed one:

```text
S0   nothing                            I = 0
S1   public projection c                I = 0
S2   hidden scalar d                    I = 1, smuggle
S3   physical carrier                   not available
S3'  THE OBJECT, beyond its projection  I = 1, clean        <- the one it missed
```

The correction to E10 is real. `d` is a number and reading the number is cheating, but
**the instance is not a number**; the projection `c` is only part of it, and reading the
object more finely than the projection is a measurement.

**But reading the object is not a crossing.** A projection is a lossy summary by
definition, and recovering what the summary dropped is not an achievement. The wall claim
was never "the object cannot carry it". It was "the public data cannot carry it", and
that stands: no processing of `c` yields the orientation, at any budget. E16 proved that
by explicit collision.

### The identity, exact

```text
integer lattice   t_d(k) + t_(N-d)(k) = 2 t_d(k)       6.0e-15   identical   blind
half lattice      t_d(k+0.5) + t_(N-d)(k+0.5) = 1      0.0e+00   opposite    readable
```

On the integers the two orientations are the same function, exactly. One half-step away
they are reflections about `1/2` and sum to exactly 1. The odd channel is the deviation
from `1/2`, and a projection that samples only the integers throws it away.

### The measurement

```text
                      source   points   accuracy   ties      I
  public projection only          15     0.500000   4000   0.0000
  the object (half lattice)       15     1.000000      0   1.0000
```

Every integer-lattice trial is a **tie**: the two orientations give bit-identical data.
Off the lattice, 1.000000 with no ties. `decide(points, samples, sigma)` has no parameter
for the true `d` and enumerates candidates from the public modulus alone.

With noise the reading costs E15 windows: `sigma = 0.9` gives `eps1 = 0.2465`, 412
windows at `z = 5`, accuracy 0.9850. Shuffled null 0.4978. Object restored, trace
distance `0.0e+00`.

### What this establishes: the dichotomy

```text
D = 0    the wall is real, and uncrossable at any budget
D > 0    the wall was never real, and "crossing" is just measuring
```

**There is no third case with both a wall and a crossing.** E17 computed `D` for every
realization; this harness demonstrates the `D > 0` side. It does not exhibit a crossing,
because there is nothing there to cross.

## Region 1b: the fork is settled. Each realization is classified.

The first draft left access-versus-representation as a decision for the reader. It is not.
The criterion is exact and needs no one's opinion:

```text
o is physically exposed in realization R  <=>  D(rho_+, rho_-) > 0
```

where `D` is the **trace distance** between the physical state for `o = +1` and for
`o = -1`. Trace distance is exactly the maximum distinguishing advantage over all
measurements, so:

```text
D = 0    no measurement in R can distinguish. representation, absolutely.
D > 0    a measurement exists. access. the projection was merely incomplete.
```

Computed for every candidate realization (`E17`, 53 checks):

```text
                    realization        D          mode     crossing
   grating, discrete (sampled)    0.000000  representation   no instrument can help
          grating, continuous     0.745356          access   declare the direct measurement
     S^1 winding loop, w != 0     1.000000          access   direction of a loop is physical
Phenom PDN, fold-derived workload 0.000000  representation   the drive cannot differ
   Phenom PDN, d-written workload 1.000000         smuggle   exposed by construction, caught
```

The numbers are exact, not fitted:

```text
discrete grating     t_d(k) = t_(N-d)(k) at every integer k, to 1e-15.  D = 0.
continuous grating   <t_d|t_(N-d)> = 2/3 for EVERY N and d, so D = sqrt(5)/3.
                     the cos terms integrate to zero over a full period and only the
                     constant survives. a closed form.
S^1 winding          <gamma_w|gamma_(-w)> = 0 for w != 0, so D = 1.
```

## The reason: the fold is aliasing

```text
N=5, d=2 vs 3
     x       t_d(x)      t_(N-d)(x)   equal
   0.0     1.000000     1.000000      yes
   0.5     0.654508     0.345492      NO      <- the channel
   1.0     0.095492     0.095492      yes
   2.5     1.000000     0.000000      NO      <- maximally distinguishing
```

The two functions agree on every integer sample and differ in between. That is
**aliasing**, and the wall is the sample grid.

So the wall is representation exactly where the carrier is sampled, and access where the
carrier is continuous. That is the Canon's own instruction, made checkable:

> **Replace the bit with pi.**

The bit is the sampling. The phase is the continuum. The wall lives in the sampling and
dissolves in the continuum.

## What this settles

```text
the orientation is NOT a physical degree of freedom of a sampled grating.
    D = 0 exactly. no instrument, at any budget, at any technology, can return it.
    the carrier tomography cannot return a bias, and that is not a limitation of
    the instrument. the drive cannot differ.

the orientation IS a physical degree of freedom of a continuous grating.
    D = sqrt(5)/3. a half-lattice sample reads it. the projection was incomplete,
    and crossing is a declaration.

the winding direction IS maximally physical.      D = 1.
the PDN inherits whatever its drive is.           fold-derived -> 0, d-written -> 1.
```

## Region 1c: the bridge. Composition, not extraction.

Every earlier harness asked a readout question: can you extract the bit. The Canon's
architecture asks a different one, and it is the one that matters:

> the output of a `.holo` computation is another `.holo`, not a bit.

If that holds, the geometry is carried between stages and the collapse happens once at
the end instead of at every stage. `E19`, 33 checks.

### What composes

```text
       N  |prod|   gcd_1   gcd_2   gcd_prod   plain  linked
      15       4       1       3         -1   False    True
      21       4       3       3         -1   False    True
      35       4       5       5         -1   False    True
      65       4       5       5         -1   False    True
      77       4      11      11         -1   False    True
```

The law, and it is a constraint rather than a free pass:

```text
INHERITED invariants compose over the plain product, because each depends on
    one coordinate and is constant on its own orbit.
RELATIONAL invariants need the link to commute with the fold: both exponents
    must invert together. gcd(a1^x a2^y - 1, N) is constant on the diagonal
    {(x,y), (r1-x, r2-y)} and NOT on the product, because a mixed pair inverts
    only one exponent.
```

**A bridge is not a free product. It is a product along an equivariant link**, and
E12's fold is what the link must respect.

### What it buys

```text
    stages  bit collapses  bridge collapses   Gamma
         1              1                 1    1.00
         4              4                 1    4.00
        16             16                 1   16.00
        64             64                 1   64.00
```

A bit-typed pipeline crosses a boundary at every stage, because each stage's interface
is a value. The bridge crosses once, at the end. `Gamma = k`, architectural rather than
physical, and it grows with pipeline depth.

That is the leverage ratio the Canon asks for, and it is obtained by not collapsing, not
by computing harder. It is also why "use the `.holo` instead of the factor" is a real
architecture and not a slogan.

### The wall, read positively

```text
factoring asks for gcd(a^j - 1, N). constant on the fold orbit (E12, 634 pairs,
          0 mismatches). an invariant. passes through the bridge. the orientation
          is never resolved.
DCP asks for the orientation itself. it is the thing that VARIES on the orbit. not
          an invariant. stops the pipeline.
```

So the wall is not a barrier in front of the bridge. **It is the set of queries the
bridge cannot carry**, and those are exactly the queries whose answer varies across the
orbit. That is a far more useful statement than "the wall is uncrossable", and it is the
form that tells you what to compute with.

## Region 2: what is NOT mapped

```text
eps > 0 in a physical carrier
    Track A. E17 says it is VOID AS SPECIFIED, not blocked: a fold-derived drive
    gives D = 0 by construction, so the tomography has a determined outcome. The
    frozen package does not need authorization. It needs a different hypothesis.
    This is not an unfinished item; it is a closed negative with a reason.

whether entropy is the ontology
    The Canon's boldest claim. E10 puts it in measurable units and the budget is
    consistent with it. Consistency is not establishment, and this record does not
    promote it.

THE COMPUTE AXIS
    NOT STARTED. Every result in this map is about READOUT: what a boundary
    carries, what a carrier holds, what a loop can extract. Not one line shows a
    catalytic loop computing something a classical algorithm cannot. The Canon's
    thesis is about computation, and that axis is at zero.
```

The third item is the one that matters, and it is not a wall-map question. The fold is
mapped; the compute claim has never been tested.

## Region 3: closed negatives

```text
LINE                            RESULT                                   WHERE
P => DCP                        vacuous. duals.                          PREPARATION_VS_DCP
the DCP oracle                  ill-posed: the extension is public       PREPARATION_VS_DCP
DCP as the preparation door     readout door                              TRACK_B_NO_GO
move repair                     mixing time, not the wall                 RESULTS_MOVE_REPAIR
catalytic amplification         no. derived over 1681 gates.              E14 sec 5
entropy as the currency         no. aligned entropy is.                   E10 sec 6
software crossing               no, exhaustively.                         E10 sec 11
factoring escapes the wall      no. it never asks.                        E12 sec 3
a working readout is a         no. it proves access mode.                E16 sec 4
  crossing
```

Nine closed lines. Each removed a place the crossing could hide.

## What the map looks like now

```text
  S^1 carrier, sigma: phi -> -phi, quotient [0, pi]          E13
        |
  winding: |w| retained, sign(w) excluded                    E13
        |
  one involution across orientation and period finding       E12
        |
  the wall's units: I + H(x|o) = log2 K                      E10, E15
        |
  the exchange rate: aligned entropy only, not poolable      E10, E11
        |
  the catalytic condition: commute with the readout          E14
        |
  the mode: representation relative to the projection        E16
        |
  the mode per realization: D decides, exactly               E17
        |
  the wall is the sample grid: replace the bit with pi       E17
        |
  ============ the software boundary (E10 sec 11) ============
        |            WITHDRAWN by E18: the object is a source
        |
  D > 0: not a wall. reading the object recovers it. demonstrated at N=15.
  if D = 0: no instrument can help, at any budget. there is nothing to measure.
```

There is no line with an unmeasured number under it. For a sampled instance the
wall is real and uncrossable; for a continuous one it was never a wall. Both are
measured, and neither is a crossing.

## The honest headline

```text
can we say what the wall is?                 yes: H(x|o), on S^1, one involution
can we say what a crossing would be?         yes: a preparation with I(o; carrier) > 0
can we say what it would cost?               yes: n_eff >= (z/eps)^2 windows
can we say whether it is possible?           yes, per realization. E17 gives D.
```

And the scope question is no longer open:

```text
D = 0 for a sampled grating and for a fold-driven PDN: representation, absolutely.
D = sqrt(5)/3 for a continuous grating: access.
D = 1 for a winding loop: access.
the answer is a function of the realization, and every candidate realization
now has its answer.
```

## What the physical run must report

**First, and before any measurement: state the realization.** E17 says the answer is
decided by it, and there is no way to interpret a run that does not name it.

```text
if the carrier is a sampled object
    -> D = 0. the run cannot produce a crossing. do not run it as one.
if the carrier is continuous
    -> D = 0.745356 for the grating. a direct measurement reads it, and the
       result is a declaration, not a measurement campaign.
if the carrier is a PDN
    -> its D is inherited from its drive. a fold-derived drive gives D = 0 by
       construction. a d-written drive gives D = 1 and is a smuggle.
```

That is the checkable form of "100%": every realization has a stated `D` and a stated
mode. Nothing is left as a fork.

Then the pre-registration, which is stricter than the first revision:

```text
1  eps, the per-window bias, with its confidence interval
2  the measured autocorrelation rho, and n_eff = 1/Var(mean), not the raw count
3  the window count m at n_eff >= (z/eps)^2
4  the shuffled-marker null, blind
5  the fold-even loop, at chance
6  the target: eps >= 0.05 at z >= 5 over n_eff >= 10,000
```

The autocorrelation requirement is new and it came out of E15. A run that reports 10,000
raw windows at `rho = 0.8` has 1,182 effective ones and has not met the bar. That is a
real way to publish a false crossing, and it is now excluded in advance.
