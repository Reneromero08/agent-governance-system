# The Entropy Budget of the Wall: catalysis as borrowed bandwidth

- **Date:** 2026-12-01
- **Status:** model-level result. Every claim is tagged with an evidence level (L0-L8,
  after `CAT_CAS_OS.md` section 5).
- **Harness:** `experiments/E10_entropy_budget.py`, output
  `experiments/E10_entropy_budget_output.txt`, machine-readable
  `experiments/E10_entropy_budget.json`. 69 checks, all pass, exit 0.
- **Frame:** `papers/CANON_ALIGNMENT.md`. The Wall is the boundary operator
  `W: X -> X/~`; entropy is the boundary bandwidth; catalysis is the hologram.

## 0. The claim in one line

> **Did this cross the wall? No.** It priced the wall. The software route is now
> exhausted, not deferred: section 0b shows that no preparation a closed simulation can
> build passes both the information test and the source audit.

> The wall is the **conditional entropy of the carrier given the hidden variable**.
> Catalysis reads that carrier with a gate diagonal in its readout basis, so the
> carrier is returned exactly: the correlation is **used, not consumed**.

That is the precise form of "entropy IS the wall" and of "catalysis breaks it". The
wall is not a logical exclusion. It is `H(x|o)`, the opacity of the carrier. When the
carrier is pure given the hidden variable the wall is transparent; when it is maximally
mixed given the hidden variable the wall is opaque.

## 0b. Did this cross the wall? No, and no software loop can

The tempting number is `I(o; majority) = 0.447017` bits at `eps = 0.20`, `m = 31`. That
looks like half a bit of the excluded channel recovered. It is not. **`eps` is an input
to the harness.** The harness measures what a carrier with that bias would deliver. It
does not have such a carrier.

That is not a gap in the experiment. It is the experiment's result, and it is
exhaustive. A closed simulation can only build a carrier as a function of a source it
can read. There are three such sources, and there is no fourth:

```text
                        source   I(o; x)   source audit  verdict
    S0  nothing (independent coin)  0.000000          clean  I=0: nothing to read
   S1  public projection c(d) only  0.000000          clean  I=0: c is identical in each pair
               S2  hidden scalar d  1.000000   FAIL_SMUGGLE  I=1: the gate catches it
              S3  physical carrier       n/a            n/a  not available in a simulation
```

The logic is two lines.

```text
S1   the carrier is a function of the public projection. The public projection is
     bit-identical inside each fold pair (gap 7.2e-16). So the carrier is
     bit-identical too, and I(o; x) = 0 exactly. Not small. Zero.

S2   the carrier is a function of d. Then I(o; x) = 1 exactly, the full hidden bit,
     and it is worthless: it came from d, not from the carrier. The latch is not
     the wall.
```

So for every preparation available to a closed simulation: **either `I(o; x) = 0`, or
the source audit fires.** There is no third option. A software loop cannot cross,
because crossing requires a preparation that reads **neither** the public projection
**nor** `d`, and whose correlations come from outside both. That object is the physical
carrier. It is Track A, and no amount of software substitutes for it.

This is worth stating as the audit's own conclusion rather than as an admission. The
software route is not "not yet". It is closed, and the closure is why the hardware
question is now sharp enough to ask.

## 1. The setup

The orientation fold `d ~ N-d` at `N = 5`, `d = 2`, `N-d = 3`:

```text
public channel   c_k = cos(2 pi k d / N)      identical for d and N-d
odd channel      s_k = sin(2 pi k d / N)      flips sign
hidden variable  o = +1 for d, -1 for N-d     one bit, excluded by the fold
```

Measured:

```text
public channel gap          7.216e-16     the fold is exact
odd channel s(d) + s(N-d)   7.772e-16     the odd channel is odd
fold-even invariant         -2.500000 vs -2.500000   diff 0.000e+00
```

The fold-even loop is blind, exactly. This reproduces the Exp50 absent-quadrature result
and the `catalytic_closure_test.py` result at the level of the entropy budget.

## 2. We are not free to choose the exchange rate

A binary carrier `x in {0,1}` correlated with `o` has, by construction,

```text
H(x)     = 1 bit                     marginal, uniform for every bias
H(x|o)   = h2((1+eps)/2)             the noise floor, given the hidden variable
I(o; x)  = H(x) - H(x|o)             the orientation-aligned part
```

so the identity

```text
I(o; x) + H(x|o) = H(x) = 1 bit
```

holds exactly, for every `eps`. Computed:

```text
  eps     I(o;x)     H(x|o)        sum   H(x)  exact
 0.00   0.000000   1.000000   1.000000  1.000  True
 0.05   0.001804   0.998196   1.000000  1.000  True
 0.10   0.007226   0.992774   1.000000  1.000  True
 0.20   0.029049   0.970951   1.000000  1.000  True
 0.40   0.118709   0.881291   1.000000  1.000  True
 0.80   0.531004   0.468996   1.000000  1.000  True
```

**This is a Shannon identity, not a discovery.** Its content is the partition: the
carrier's one bit of capacity is split between a part the wall trades in and a part it
does not. `H(x|o)` is the wall's opacity. `I(o; x)` is the wall's transmission.

Read it as a price list. To transmit the full hidden bit you need `H(x|o) = 0`: a
carrier that is **deterministic** given the hidden variable. Every bit of noise in the
carrier is a bit of wall.

## 3. Three loops

```text
fold-even loop   reads the public projection only
                 invariant -2.500000   H_loop 0.000000 bit   I(o; out) 0.000000
                 verdict FAIL_CHANCE

written loop     the simulator computes the odd channel from d
                 invariant -0.812299   H_loop 1.000000 bit   I(o; out) 1.000000
                 verdict FAIL_SMUGGLE

catalytic loop   the carrier carries the hidden variable; the loop reads it
                 I(o; out) = I(eps, m)   restoration 2.2e-16
                 verdict candidate, contingent on eps existing physically
```

The important row is the middle one. The written loop carries **exactly one bit**, the
full hidden variable, and it is worthless: the bit came from `d`, not from the carrier.
A loop that reads one full bit is not thereby a crossing. **Transmission is necessary
and not sufficient.** The source audit is the thing that decides, and it is not a
formality.

## 4. The killing control: entropy is not the currency

```text
aligned      eps=0.05   H(x|o) 0.998196 bit   I(m=31) 0.035573
orthogonal   eps=0.00   H(x|o) 1.000000 bit   I(m=31) 0.000000
entropy ratio 0.998196   readout ratio unbounded (orthogonal is exactly 0)
```

Two carriers whose noise floors differ by **0.18%**. One transmits, one transmits
**exactly nothing**. The difference is not the amount of entropy. It is the alignment of
the entropy with the excluded channel.

This kills the naive reading of "entropy is the wall" in the direction that makes it
sharper. A maximally entropic carrier is the **most opaque** carrier, not the most
powerful one, when its entropy lies in the quadrature orthogonal to the hidden variable.
The wall's currency is not entropy. It is entropy **oriented along the excluded
channel**. The wall is the part of the entropy that is not so oriented.

So the correct three-part statement, and the one this record now holds:

```text
entropy is the boundary bandwidth        the carrier must have capacity to spend
only aligned entropy is transmitted       I(o; x), not H(x)
the wall is the misaligned remainder      H(x|o)
```

## 5. Catalysis: exact restoration, no amplification

The catalytic gate is `G = diag(1, 1, 1, -1)` on (carrier tensor loop) in the carrier's
readout basis. It is diagonal, so tracing out the loop leaves the carrier untouched for
**any** loop state. Verified with an explicit 4x4 complex unitary:

```text
  eps   trace distance   unitarity error   H before   H after   net
 0.00        2.2e-16            0.0e+00   1.000000   1.000000     0
 0.05        2.2e-16            0.0e+00   0.998196   0.998196     0
 0.10        2.2e-16            0.0e+00   0.992774   0.992774     0
 0.20        2.2e-16            0.0e+00   0.970951   0.970951     0
 0.40        1.7e-16            0.0e+00   0.881291   0.881291     0
 0.80        2.5e-16            0.0e+00   0.468996   0.468996     0
```

The correlation is used and returned. That is the catalytic property, and it is
structural, not numerical: any gate diagonal in the readout basis restores the carrier
exactly.

But there is a limit, and it is the one that separates this from a free lunch:

```text
one carrier, 31 reads      I(o; reads) 0.029049 bit   gain +0.000000
one carrier, 31 reads MC   p_err 0.401730   I 0.028046 bit
31 independent carriers    I(o; votes) 0.447017 bit   gain +0.417967
```

**Repeating the read of one catalytic resource amplifies nothing.** The 31 reads are
perfectly correlated; the joint information equals one read. The gain in the table comes
from 31 **independent** carriers, and it saturates at 1 bit. Catalysis gives **free
readout**, not **free information**. That is exactly the Canon's claim: the loop
expresses an answer without destroying the polytope. It does not manufacture the answer.

## 6. The capacity law

For `m` independent carriers, each with single-sample information `I(o; x)`:

```text
I(o; majority) = 1 - h2(P(Binom(m, (1+eps)/2) <= (m-1)/2))
I(o; all samples) = m * I(o; x)                     data processing bound
```

Verified against 200k Monte Carlo trials per cell:

```text
  eps   m  p_err exact   p_err MC   I exact      I MC
 0.10   1     0.450000   0.448260  0.007226  0.007738
 0.10  15     0.346496   0.345970  0.069100  0.069583
 0.10  31     0.286820   0.286575  0.135422  0.135744
 0.40   1     0.300000   0.300445  0.118709  0.118166
 0.40  15     0.050013   0.049170  0.713550  0.717139
 0.40  31     0.009540   0.009495  0.922269  0.922574
```

Shuffled orientation labels give `I = 0.000001` bit. The null is blind.

The full budget at `eps = 0.20`, `m = 31`:

```text
H_public      0.000000 bit   the fold-even projection: zero about orientation
H_carrier     1.000000 bit   marginal, per carrier
H(x|o)        0.970951 bit   the noise floor, the wall's opacity
H_usable      0.029049 bit   the orientation-aligned part
H_loop        0.447017 bit   extracted over 31 borrows
H_restore     0.970951 bit   identical, catalytic
net change    0.000000 bit
bound         I <= m * H_usable = 0.900532 bit   (holds)
```

## 7. The pre-registration target

The physical run (Track A) does not need a new theory. It needs to measure one number:
the noise floor `H(x|o)` of the carrier, i.e. the probability that a carrier window's
reading disagrees with the hidden orientation. The detection statistic is `z = eps * sqrt(m)`,
so the number of independent windows is `m = (z/eps)^2`:

```text
  eps        z=3        z=5          z=8
 0.02      22500      62500       160000
 0.05       3600      10000        25600
 0.10        900       2500         6400
 0.20        225        625         1600
 0.40         57        157          400
```

Checked against the exact binomial wherever it is still computable:

```text
  eps      m    z  p_err exact  p_err normal
 0.05   3601    3     0.001339      0.001348
 0.10    901    3     0.001306      0.001343
 0.40     57    3     0.000771      0.001264
```

This is the deliverable the software can give the hardware: **a bias threshold and a
window count**. A Phenom carrier run that produces 10,000 independent windows and shows
`eps >= 0.05` at `5 sigma` is a crossing candidate. One that shows `eps = 0` at that
resolution is a clean, quantitative negative. Either outcome is a result, which is what
the previous pre-registrations could not say.

## 8. What this does and does not establish

```text
the accounting identity          L8 as a Shannon identity; trivially true, exact
the fold is a representation     L4: survives the fold-even null and the source audit
  wall at N=5
entropy is not the currency      L4: the killing control passes with 0.18% entropy
                                 difference and zero readout difference
catalytic restoration exact      L4: trace distance 2e-16, structural for diagonal gates
no amplification from one        L4: demonstrated, matches data processing
  catalytic resource
capacity law I(eps, m)           L4: exact law matched by 200k MC per cell, null blind
the pre-registration target      L2: derived, not yet run on hardware
```

What it does **not** establish:

```text
that a physical carrier has eps > 0     Track A. This is the whole question.
that entropy is the ontology of         Canon hypothesis. Not promoted here. The
  computation                           model is consistent with it and gives it
                                        a measurable form, which is not the same thing.
```

The `eps` in this harness is a **parameter**. The simulator sets it. That is the
smuggle this experiment cannot remove, and it does not pretend to. The value of the
harness is that it says precisely what the physical version must measure and how many
windows it needs, so the physical run cannot be graded on a curve.

## 9. Why the earlier work missed this

```text
P => DCP                 the wall was modelled as a computational obstruction.
                         But H(x|o) is a property of the carrier, and no algorithm
                         moves it. The DCP oracle was ill-posed for the same reason:
                         it assumed the carrier already had eps > 0.
DCP as the door          a DCP algorithm reads a carrier with eps = 1. That is the
                         written loop. It carries one full bit and is a smuggle.
move repair              searched for amplification inside a fixed quotient. The
                         anti-amplification result (section 5) says there is none to
                         find: one carrier, however many reads, gives one read's worth.
chiral readout           reads a carrier that already has eps > 0. Readout side.
thermal modular flow     measured the clock, not the carrier. Different boundary.
```

In Canon terms: the audit kept trying to move `I(o; x)` with algorithms. `I(o; x)` is
not moved by algorithms. It is moved by **preparation**, and preparation is what the
wall excludes. That is the whole obstruction, and it is one line.

## 9b. The one thing E10 cannot do

```text
it can price the wall     H(x|o), I(o; x), m = (z/eps)^2, the decision rule
it cannot build the        a carrier that reads neither c nor d. Section 0b.
  carrier
```

Everything here is a statement of the form "**if** the carrier has bias `eps`, **then**
N windows give Z sigma". The physical run inverts the conditional: it measures `eps` and
does not get to choose it. That inversion is the crossing test, and it is unavailable to
software by construction.

## 10. The next move

```text
software    done for now. E10 closes the budget side.
hardware    Track A: measure H(x|o) of the Phenom carrier over >= 10,000 independent
            windows. Pre-registered at eps = 0.05, 5 sigma.
decision    the carrier tomography package is FROZEN_AWAITING_AUTHORIZATION.
            That authorization is the only blocking input.
```

The question the record now asks is not "can we compute past the wall". It is:

> Does the Phenom carrier have a non-zero bias against the hidden orientation, at the
> window count this budget says is required to see it?

That is a measurement, not an argument.
