# A missing split prime leaves a reflection defect in the gas

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error read.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer both missing orientations from depleted Picard gas
OFF-FRAME: supplied full-level reflection, coprime products and spectrum

Research-Gate: diagnostic theorem, finite falsification and a post-test consequence on an inherited pair. No optimization, new spectral search or external performance claim.

**The radial channel knows the sum and cannot tell the two reflections apart. The angular channel knows the difference but can almost erase the sum.** At norm 13, squaring turns a well separated angular response into a poor instrument for the sum. The exact multiplier is −239/28561. Its reciprocal magnifies error about 119.5 times.

The [forecast](PLAN.md) tested angular recovery on the [occupied Picard pair](../picard_pair/PAIR.md). Remove the Gaussian prime **and its conjugate**, including every multiple of either. Repeat separately for norms 5 and 13. Supply the reflection law and coprime products. The missing prime powers are free unknowns in the reader.

| Calculation on the same grid | Half-width < 0.03 | Excludes reflected label | Disjoint reader intervals |
|---|---:|---:|---:|
| [Angular, direct interval solve](prediction.json) | 4/16 | 12/16 | 12/16 |
| [Angular, independent rational bound](enclosure.json) | 12/16 | 12/16 | 12/16 |
| [Post-test radial sum and angular difference](joint.json) | 16/16 | 16/16 | 16/16 |

[Grade](grade.json). Sixteen means two primes, two orientations, two powers and two reflected forms. Reflection just swaps columns. These are eight distinct coefficients of one pair at one spectral parameter. All three reports contain all the transport reference intervals. The angular-only claim at the stated precision failed. That failure is about these bounds, not an impossibility proof. The joint consequence uses the same certified linear equations and no new readings. It is retrospective.

## What the instrument knows

The input spectrum is R=64.45547594040859 ±10⁻¹⁰. Use the unit-invariant full-level eigenforms with real coefficients a(m), a(1)=1, |a(m)|≤650|m| from [occupation](../picard_occupancy/OCCUPANCY.md), [transport](../picard_transport/TRANSPORT.md) and [the parity charts](../picard_pair/PAIR.md). We inherit the Gaussian Hecke conventions of [De Clerck, Hartnoll and Yang](https://arxiv.org/pdf/2507.08788#page=19). With p=b b̄, b=2+i or 3+2i, define for n=0 or 4

    Hₙ(s) = Σ_{m mod units, p ∤ |m|²} a(m) exp(−in arg m) |m|^(−s).

This is the infinite gas with the two local factors removed. Sample s=12+it, t=j/4, −768≤j≤768. Count 1,537 complex values per harmonic, 3,074 per source and mask, 12,296 across all four cases before symmetry reuse. Each value may have arbitrary error of modulus ≤10⁻²⁴. This is a demanding precision assumption. No critical-line samples, zero labels, spatial points or measures from another mask enter the equations. Each branch is evaluated separately. Signed t allows extraction of cosine and imaginary angular series by pairing j with −j, using reality of a. Only +4 is required beside 0.

[Source](gas.py) and [filtered packet](panel.json). This is a rigorous simulation of linear observations with coherent error bounds. It does not supply an independently measured experimental gas tape. The source reads the complete pinned even and odd chart files, drops all terms whose norm is divisible by p before calibration, and never fills a hole using a local factor. In the odd chart the original normalization W(2+i)=1 came from a full spatial problem. Normalize at a retained split prime m instead, using

    d W(v) = sign(W(m)) sqrt(1+C(m²)−C(m)²) W(v)/W(m).

Use m=4+i (negative) when deleting 5 and m=2+i (positive) when deleting 13. The identity follows by averaging the square relation at this other prime over the two forms. The source thus uses arithmetic including a determinant at a retained prime. The reader assumes no missing-prime recurrence. The grade uses the narrower transport intervals and the square relation as reference. These sources share the spectral chart and its assumptions. Treat the determinant check as consistency, not independent discovery of Hecke theory. Masking is at the gas constructor, not upstream of the spectral existence proof.

## Why an absence is measurable

Write ρ=|m|, y=exp u, K*(x)=exp(πR/2)K_{iR}(x). Replace ρ^(−s) in Hₙ by y^(n+1)ρⁿ K*(2πρy) to get Gₙ(u). Write Fₙ for the all-mode counterpart. Full-level inversion supplies Fₙ(u)=conj Fₙ(−u) by the vertical value for n=0 and the [fourth angular Taylor coefficient](../picard_pair/PAIR.md) for n=4. For ℓ=log √p and w=exp(−in arg b), coprime multiplicativity gives

    Fₙ(u) = Σ_{j≥0} p^(−j/2) Aₙⱼ Gₙ(u+jℓ)
    Aₙⱼ = Σ_{h=0}^j w^(2h−j) a(b^h) a(b̄^(j−h)).

This is grouping an absolutely convergent series by valuation. Both primes are absent from G. Aₙ₀=1. Thus the reflection failure of G is exactly canceled by the returns at translated log heights. The unknowns p^(−j/2) Aₙⱼ enter **linearly**, even if the same-prime recurrence is unknown. A free local rescaling of all shifted copies is constrained by global symmetry. If a candidate changes a local power while preserving H, it has to satisfy these same equations.

Evaluate the difference of F(u) and conj F(−u) at u=k/32, k=0,...,7. Keep real rows for positive k and imaginary rows including zero for order four. Through J=3 at 5 and J=2 at 13 there are 7 radial rows of rank 3 and 2 respectively, and 15 real angular rows of rank 6 and 4. Charge the omitted terms directly in F as lengths ≥25 or ≥13√13>46. Infinite freedom is controlled by the supplied growth bound.

## The arithmetic of the blind spot

After removing products of lower powers at degree j the remaining angular term is

    cos(4jθ) (x+y) − i sin(4jθ) (x−y),   θ=arg b,

where x=a(bʲ), y=a(b̄ʲ). In particular subtract xy from degree two using the **degree-one** x,y. No same-prime recurrence occurs. At every degree radial gives the sum directly after subtraction of the corresponding interior terms. The multiplier of the difference at degree two for b=3+2i has magnitude 28560/28561. Its companion cosine has magnitude only 239/28561. In contrast, at 2+i the magnitudes are 336/625 and 527/625. This geometry can be calculated before a single measurement. It does not predict the conditioning of the preceding reflection solve.

For a Gaussian split prime neither multiplier can vanish exactly. Otherwise b/b̄ would be a root of unity by taking a power, impossible because b and b̄ are nonassociate primes. For a radial gas alone conjugating every index preserves the actual mask and every reading, even with infinitely many frequencies. A harmonic on unit classes must have order divisible by four. Thus 4 is the lowest positive available order and suffices here with radial. This does not minimize the frequency count. If the sign of the angle is uncalibrated, reflection and a sign reversal give identical observations. The unordered pair survives. A nonzero known odd response can calibrate that one bit. This is a concrete instance of the [Compass swap criterion](../../../../../_refactor/handoffs/COMPASS-20261222092401.md).

On the positive branch the [joint bounds](joint.json), rounded outward, are

| Gaussian prime | Prime | Square |
|---|---|---|
| 2+i | [0.47349, 0.47518] | [−0.77724, −0.77277] |
| 2−i | [−1.60600, −1.60431] | [1.57428, 1.57875] |
| 3+2i | [−1.26074, −1.25965] | [0.58384, 0.59234] |
| 3−2i | [−1.25288, −1.25180] | [0.56411, 0.57261] |

Every joint determinant a(b)²−a(b²) encloses one inside [0.99440,1.00560]. For norm 13 the square boxes have a gap >0.01124. The [one-class spatial test](../picard_ray/PICARD.md) had slight overlap there. The interfaces differ. Gas uses every retained norm and assumes coprime multiplicativity. Spatial recovery used one class and no such law. Neither dominates on equal costs.

## What remains open

This answers the [Canon question](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Final%20Polytope.md) for two differently masked interfaces conditional on the same full-level law. The angular failure is useful because it singles out a falsifiable, arithmetic prediction. On an unfamiliar family, freeze the phase convention and predict which powers lose their sum or difference **before** measuring. Withhold the target and both orientations upstream. Challenge the reflection law itself against alternative signs and scales, including a case with an extra level dilation. Recovering coefficients under a given symmetry is a different test from discovering the symmetry.

[Error proof and replay](BOUNDS.md) · [Reader](read.py) · [Independent arithmetic](verify.py) · [Joint consequence](joint.py) · [Grader](grade.py)

Carrier: software_orbit
Geometry: independent reflection equations and the two quadratures of a prime power
Tape-native loop: mask both orientations, bound their returns, challenge the opposite branch
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error read.py --check
Hardware dependency: none
