# The chiral case: a measured fourth readout model

The audit's readout note considered three access models: a pair projector (one copy), a
fixed antisymmetric observable (`Theta(N/s^2)`), and a fold-even POVM (infinite). It said
the boundary was not exhaustive. The repo's construct-side campaign has a measured fourth
case, and it is the one that matters.

## Source

`THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/`:

```text
06_superradiant_sieve/REPORT_SUPERRADIANT_SIEVE.md   chiral collective read
TERMINUS.md                                           absent-quadrature closure
02_fold_audit/                                        Stage 1 fold audit + no-smuggle gate
02_fold_audit/stage3/hardened_gate.py                 hardened gate
```

Claim ceiling of the source: L4-5, built and smuggle-audited, not promoted.

## The result

A fixed, `d`-independent chiral array breaks the mirror. It is a real readout of the
orientation, not a smuggled one:

```text
achiral (mirror-symmetric)   AUC 0.500 exactly; Im(Gamma_G) = 0
chiral                       AUC 0.609, 0.507, 0.582, 0.508 at n = 4, 6, 8, 10
                             T(N-d) = -T(d), nonzero
```

So the statement "any fixed operator commuting with `R` is blind" is true, and the chiral
operator does not commute with `R`. Mirror-blindness is not the whole readout wall.

## The price

The chiral read does not become polynomial:

```text
chiral collective             no M* up to 16N; peak AUC decays toward chance
independent single-copy B1    M* = Theta(N) = 2^n, M*/N ~ 0.25
structured small labels       SUBEXP, Kuperberg 2^{O(sqrt n)}
```

The mechanism is the missing resonance, not the missing handedness. The chiral channel
supplies the handedness; a geometry tuned to `d` is sign-definite (even in `d`) and reads
nothing. The collective enhancement is a sum-rule-conserving polynomial amplitude gain; it
does not focus the non-character that carries the orientation.

## The absent quadrature

`TERMINUS.md` states the construct-side closure: the public data is real and even
(`c_m = c_{N-m}`), so the conjugate (sin) quadrature is identically zero. The even
fold-answer `min(d, N-d)` is free; the orientation is the absent quadrature. Six
independent non-Hermitian sensors, the holo phase substrate and the chiral sieve all
converge on the same boundary by the same mechanism. The remaining open questions are the
dihedral lower bound (complexity) and a physical re-evaluation requiring `d` (smuggle);
neither is a lab-buildable substrate.

## What it changes in the audit

```text
1  the readout boundary has a fourth, measured case: fixed chiral operator.
   It reads orientation, so the "mirror-symmetric operator is blind" theorem is not
   the whole boundary; the cost is the missing resonance.
2  the visibility continuum is the noisy version of the antisymmetric row, not a
   classification of all instruments. The chiral case sits outside it.
3  the hardened gate (02_fold_audit/stage3/hardened_gate.py) is the standard for any
   future orientation claim: random-private-fold and d <-> N-d invariance, with
   deliberate smuggle controls that must be caught.
```

## What it does not change

The preparation hinge. A readout escape is not a preparation crossing. The chiral array
reads an orientation that is already present in the state; it does not create one from
fold-even public data. The Wall's load-bearing proposition is untouched.

The audit's `READOUT_BOUNDARY.md` remains the visibility continuum; this note is the
measured chiral case it did not have. Provenance is the repo files, not a new experiment.
