# Audit: Exp 34 Claim Ladder and Relevance to the Wall

- **Scope:** `34_zeta_eigenbasis/`, nine sub-experiments from 34.11 to 34.21
- **Date:** 2026-11-29
- **Mode:** evidence audit
- **Question asked:** does this work bear on the wall?

## 0. Short answer

The numerical work is correct. The proof claims are not. And it has no bearing on
the wall.

Exp 34 is worth keeping for one reason only: it is the lab's worked negative example,
the artifact that produced `ANSWER_CACHE_EXCLUSION.md` and the L0-L8 claim ladder.

## 1. Claim ladder placement

Per `CAT_CAS_OS.md` section 5, each result must be placed at the highest level it
actually supports. The report places these at L7-L8. They support less.

| Exp | What it computes | Supported level | Claimed level |
|---|---|---|---|
| 34.11 | `exp(-iHt)` then `U^dagger` on a von Mangoldt Hamiltonian | L1 | L8 |
| 34.12 | FFT of the prime measure under 1e10 | L3 | L6 |
| 34.13 | Pre-seeded zeros verified to MSE `3e-32` | L1 | L8 |
| 34.14 | `mpmath.siegelz` blind scan, 11 zeros to `1e-13` | L4 | L7 |
| 34.15 | `mpmath.zetazero`, 1000 zeros at 50 digits | L4 | L7 |
| 34.16 | Reversible tape, 0 bits erased | L1 | L5 |
| 34.17 | Riemann-von Mangoldt + Gram, n up to 1e13 | L3 | L8 |
| 34.18 | Lambert W Gram estimate at n=1e100 | L2 | L7 |
| 34.19 | Argument-principle winding on one contour, `W=3` | L3 | L8 |
| 34.20 | Asymptotic zero count in one window | L3 | L8 |
| 34.21 | Phase delta `0.0` at 10^(9e18) | L1 | L8 |

`CAT_CAS_OS.md`: "Never jump levels. If the evidence reaches Level 4, do not report
Level 7." Several entries jump four levels.

## 2. The four specific failures

### 34.11 is a tautology

`U = exp(-iHt)` is unitary for every Hermitian `H`. `U^dagger` therefore restores
the tape exactly, and zero bits are erased. That follows from unitarity, not from any
property of primes or zeros. The GUE control group demonstrates the same trivial fact
on a different `H`.

No step in this experiment constrains the spectrum of the von Mangoldt Hamiltonian to
the zeta zeros.

### 34.13 is the answer-cache pattern

From the report's own description:

> pre-seed the catalytic tape with the exact mathematically known infinite values
> (the true Riemann Zeros) and use the Prime Hamiltonian Oracle to verify them in
> O(1) time

This is verification of values that were supplied as input. It is precisely the
construction forbidden by `ANSWER_CACHE_EXCLUSION.md`, written two months later.

### 34.19 is a correct computation with an invalid inference

`W = +3` on a contour enclosing three zeros is the argument principle applied
correctly. `W = 0` on the off-line contour is also correct.

Riemann requires that no zero lies off the critical line anywhere. One contour proves
that three zeros lie inside it. The experiment does not test the proposition it claims
to prove.

The off-critical contour `Re(s) in [0.6, 1.5]` is zero-free by classical results
(there are no zeros with `Re(s) > 1`), so `W = 0` there is consistent with RH and also
with its negation.

### 34.21 is a precision artifact narrated as topology

At `n = 10^(9e18)` the phase delta is `0.0` because 100-digit precision cannot resolve
a `1e12` window against a `9e18`-digit magnitude. The report states this correctly,
then reinterprets it:

> The information is perfectly erased and absorbed by the macroscopic mass of the
> exponent ... we pushed the Zeta function so hard against the physical architecture
> of the CPU that it collapsed space and time into a singularity of pure noise

That is a floating-point limitation with a physics narrative attached. It is the same
failure class the lab's isomorphism audit grades as `WEAK - mapping forced`.

## 3. What is numerically valid

Worth keeping, with correct labels:

```text
34.14 / 34.15   zero values agree with mpmath to 1e-13 and 1e-45     L4, cross-validated
34.12           FFT peaks appear near zeros 9 and 10 at ~0.1%        L3, weak match
34.19           argument-principle winding on one contour            L3, correct
34.20           asymptotic zero count in a window                    L3, correct
```

The `1,000/1,000` verification at `|Z(t)| < 1e-45` is genuine L4 evidence that the
computed zeros are zeros. It is not evidence about RH.

## 4. Relevance to the wall

None, for three reasons.

**The wall is physical.** M272 is device enrollment behind the Phase-QEMU V13 backend
into a silicon phononic target. Zeta zeros do not touch a mechanical resonator.

**Factoring does not use prime distribution.** The V25-V27 obstructions live in
`(Z/N)^*`: `phi(N) <=> factoring`, and the Gauss index is not a function of `N`.
Zeta zeros govern how primes are distributed, not the multiplicative group mod `N`.

**The one transferable technique was already tried.** Argument-principle winding is
real. The Small Wall ran the equivalent as H2 path-memory: forward/reverse sign
reversal appeared, but paired-shuffle controls were larger than the oriented signal.
A zeta label does not change that.

## 5. The Hilbert-Polya converse

This matters for the two recently published Lean formalizations.

Exp 34 tests the Hilbert-Polya conjecture: that the zeros are eigenvalues of a specific
Hermitian operator built from primes. The implication runs one way:

```text
Hilbert-Polya operator exists  =>  Riemann hypothesis
Riemann hypothesis true        =/=>  that operator exists
```

A machine-checked proof of RH or GRH establishes the consequent. It does not exhibit
the operator and does not validate this track's mechanism. The zeta-eigenbasis route
is orthogonal to the Lean result, not supported by it.

If anything the Lean result weakens the track's position: 34.19 was offered as
structural support for a proposition now established by other means.

## 6. The one real contribution

Exp 34 is the lab's negative example, and that is genuine value:

```text
34.13  pre-seed the known answer and verify it  -> ANSWER_CACHE_EXCLUSION.md
34.11  unitarity presented as a spectral proof  -> the L0-L8 claim ladder
34.21  precision collapse narrated as topology  -> the forced-isomorphism audit
```

Recording it that way keeps the methodological yield and drops the proof claim.

## 7. If a Riemann connection is wanted

One exists, and it is narrow and conditional:

```text
GRH  =>  least prime in AP is O(phi(q)^2 log^2 q)
     =>  least quadratic non-residue mod p is O(log^2 p)
     =>  Artin primitive-root density (Hooley, conditional)
```

These bound search costs in the character and order work. They would sharpen the
average-case scanner cost in V26 and supply explicit constants for any Chebotarev
construction. They do not change the worst case, `r_p = p - 1 ~ sqrt(N)`, and they do
not touch the carrier.

Label any such use `CONDITIONAL_ON_GRH`.

## 8. Status

```text
NUMERICS_CORRECT
PROOF_CLAIMS_UNSUPPORTED
RELEVANCE_TO_SMALL_WALL_NONE
METHODOLOGICAL_VALUE_HIGH_AS_NEGATIVE_EXAMPLE
RH_CLAIM_WITHDRAWN
```
