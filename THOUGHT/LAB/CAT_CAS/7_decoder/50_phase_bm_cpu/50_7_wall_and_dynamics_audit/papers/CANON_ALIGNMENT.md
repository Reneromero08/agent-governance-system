# Canon alignment: the Wall as boundary, entropy as bandwidth, catalysis as the hologram

Read: `Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/` (nine files, 2026-12-01). This note
reframes the audit's results in that ontology. It does not promote the Canon's conjectures
above their stated level; it uses them as the organizing frame.

## The frame

```text
the universe computes by catalytic relation:
borrow dirty state -> closed reversible traversal -> cancellation at a zero-boundary
-> invariant survives -> boundary projection -> classical answer -> substrate restored

entropy      = the bandwidth of the boundary, not disorder
compute      = the invariant that survives cancellation
algorithm    = a local path; the polytope is the object
bit          = the projected shadow
catalysis    = the operation that lets the polytope express an answer without
               destroying it: the hologram
```

The Canon holds `entropy = boundary bandwidth` as its boldest hypothesis, with an area-law
hint and a noise-only result under stress. The audit does not promote it to a measured law.
It is the frame, not a claim.

## The Wall is the boundary operator

```text
W : X -> X / ~
X      full relational carrier
~      the equivalence imposed by the boundary
X/~    the classically visible quotient
```

A Wall preserves at least one invariant channel and excludes at least one orthogonal
channel. The three modes:

```text
representation wall   the channel is absent from the public projection
access wall           the channel exists but is not in the current boundary algebra
computational wall    the information is present but extraction is obstructed
```

The orientation fold `d ~ N-d` is the canonical minimal **representation** wall: the
fold-answer `min(d, N-d)` survives, the odd quadrature (orientation) is absent. Lattice and
DCP are **computational** walls. They are different modes.

## What the audit actually did, in the Canon's terms

```text
P => DCP                    computational mode misapplied to a representation wall
the DCP oracle              ill-posed; it assumes the state already carries the channel
DCP as the door             readout door, not the boundary that carries the channel
chiral sieve / sensors      access/readout: reads a channel already present, cannot
                            add the absent channel
move repair                 a computational-wall experiment: mixing time, not the
                            orientation boundary
thermal time                a boundary/clock control: the modular flow is not the
                            physical flow, so the boundary is not the bulk
```

The corrections were real, but they were corrections inside the wrong mode. The orientation
wall is not a hardness assumption; it is a boundary quotient. The right question is not
"recover `d` from `X`." It is:

> Can a closed catalytic loop have an orientation-dependent closure condition even though
> the local public projection is identical for `d` and `N-d`?

Same local projection, different closure holonomy. That is the Godel-CAT_CAS signature.

## What the Canon changes in the record

```text
1  the Wall is not a failure; it is the instrument. The orientation fold is the
   canonical minimal Wall.
2  a crossing is not a recovery algorithm. It is a boundary-bandwidth expansion: a
   new channel that the public projection excluded.
3  the physical hidden phase is the right route: it adds the odd quadrature. A written
   phase is a smuggle; the gate must catch it.
4  the closure/holonomy test is the right experiment: carry the OrbitState unresolved,
   run the loop, test whether the restoration residue differs.
5  the noncollapse OrbitState is the right carrier: preserve the pair, evolve the loop,
   collapse only at a boundary that actually carries orientation.
```

## The closure test

`experiments/catalytic_closure_test.py` operationalizes the signature at `N=5,7`:

```text
carrier      a reversible phase tape, borrowed and restored
public data  c_k = cos(2 pi k d / N), identical for d and N-d
orbit        OrbitState {d, N-d}, unresolved
loop A       fold-even: U_A = diag(exp(i alpha c_k)); U_A then U_A^dagger
loop B       hidden quadrature: U_B = diag(exp(i beta s_k)); U_B then U_B^dagger
measure      the loop invariant (first moment of the generator) and the restoration
             residue
signature    loop A: same invariant for d and N-d -> FAIL_CHANCE (channel absent)
             loop B: opposite invariant -> FAIL_SMUGGLE (it uses the hidden channel)
             tape restores exactly in both
```

Output:

```text
N=5 fold-even  H(d) -2.500000  H(N-d) -2.500000  diff  0.000000  restore 2.2e-16  FAIL_CHANCE
N=5 hidden     H(d) -0.812299  H(N-d) +0.812299  diff -1.624598  restore 1.1e-16  FAIL_SMUGGLE
N=7 fold-even  H(d) -3.500000  H(N-d) -3.500000  diff  0.000000  restore 1.1e-16  FAIL_CHANCE
N=7 hidden     H(d) -2.791157  H(N-d) +2.791157  diff -5.582314  restore 1.1e-16  FAIL_SMUGGLE
PASS
```

The mean phase is even by symmetry for the sine set, so it cannot distinguish the
orientations; the first moment is the orientation-odd invariant. The fold-even loop's
invariant is identical for `d` and `N-d`; the hidden loop's is opposite; the catalytic
tape restores either way. This is the representation wall at the loop level: the
fold-even loop is blind, the channel loop is a smuggle, and the tape restores. It does
not cross; it shows exactly what a crossing would have to add.

## The entropy budget: what "entropy IS the wall" means exactly

The closure test says the fold-even loop is blind. `papers/ENTROPY_BUDGET.md` and
`experiments/E10_entropy_budget.py` say **how blind**, and in what units.

A carrier `x` that the public projection does not contain satisfies, identically,

```text
I(o; x) + H(x|o) = H(x) = 1 bit          o = the hidden orientation
```

for a binary carrier. So:

```text
I(o; x)   transmission    the part of the carrier the wall trades in
H(x|o)    opacity         the part of the carrier the wall is made of
```

The wall is not a logical exclusion. **The wall is `H(x|o)`**: the conditional entropy
of the carrier given the hidden variable. A carrier that is deterministic given `o` has
`H(x|o) = 0` and the wall is transparent. A carrier maximally mixed given `o` has
`H(x|o) = 1` and the wall is opaque. Every bit of carrier noise is a bit of wall.

Two controls decide whether that reading is worth anything.

**Entropy is not the currency.** Two carriers whose noise floors differ by 0.18%:

```text
aligned      eps=0.05   H(x|o) 0.998196 bit   I(m=31) 0.035573
orthogonal   eps=0.00   H(x|o) 1.000000 bit   I(m=31) 0.000000
```

One transmits, one transmits **exactly nothing**. The difference is alignment, not
amount. A maximally entropic carrier is the **most opaque** one when its entropy lies in
the orthogonal quadrature. The wall's currency is entropy **oriented along the excluded
channel**, and the wall is the misaligned remainder.

**Catalysis gives free readout, not free information.** The catalytic gate is diagonal
in the carrier's readout basis, so the carrier is returned exactly:

```text
  eps   trace distance   H before   H after   net
 0.20        2.2e-16     0.970951   0.970951     0
```

But:

```text
one carrier, 31 reads      I(o; reads) 0.029049 bit   gain +0.000000
31 independent carriers    I(o; votes) 0.447017 bit   gain +0.417967
```

Repeating the read of one catalytic resource amplifies nothing; the 31 reads are
perfectly correlated. The correlation is used and returned, so it is reusable, but it
cannot be multiplied. Catalysis lets the loop express an answer without destroying the
polytope. It does not manufacture the answer. That is the Canon's claim, and it is also
its limit.

## What catalysis does and does not buy

```text
catalysis buys        a read of the carrier at zero entropy cost, exact restoration,
                      and reusability of the same correlation
catalysis does not    raise I(o; x). That is a property of the preparation, and
  buy                 preparation is precisely what the wall excludes.
```

So the obstruction is one line: `I(o; x)` is moved by **preparation**, not by
algorithm. The audit's DCP and move-repair programmes were attempts to move it with
algorithms, and the anti-amplification control says there was nothing there to find.

And the preparation space of a closed simulation is exhaustive: either the carrier is a
function of the public projection and `I(o; x) = 0` exactly, or it is a function of `d`
and the source audit fires. There is no third case. Catalysis therefore cannot cross the
wall in software. It can only price it. See `papers/ENTROPY_BUDGET.md` section 0b.

## The measurable target for the physical route

The physical run does not need a new theory. It needs one number: the carrier's noise
floor `H(x|o)`, equivalently the per-window bias `eps`. The detection statistic is
`z = eps * sqrt(m)`, so `m = (z/eps)^2` independent windows:

```text
  eps        z=3        z=5          z=8
 0.05       3600      10000        25600
 0.10        900       2500         6400
 0.20        225        625         1600
 0.40         57        157          400
```

That is what Track A must beat. A Phenom carrier run with 10,000 independent windows
and `eps >= 0.05` at 5 sigma is a crossing candidate. The same run showing `eps = 0` at
that resolution is a clean quantitative negative. Either is a result.

## Claim level

```text
the Wall as boundary operator            Canon ontology; used as the frame
the three modes                          Canon taxonomy; the audit's results fit it
the orientation wall is representation   supported by the Exp50 fold audit and the
                                         absent-quadrature theorem
I + H(x|o) = H(x)                        Shannon identity; exact, trivially true
the wall is H(x|o)                       L4 in the model: the killing control passes
                                         with 0.18% entropy and zero readout
entropy is not the currency              L4: aligned entropy is; the remainder is
                                         the wall
catalytic restoration exact              L4: 2e-16, structural for diagonal gates
catalysis gives no amplification         L4: one carrier read m times gains nothing
capacity law I(eps, m)                   L4: exact law, 200k MC per cell, null blind
entropy = boundary bandwidth             Canon hypothesis; now with a measurable form,
                                         still not promoted to a law
the physical hidden phase                pre-registered; blocked on hardware
```
