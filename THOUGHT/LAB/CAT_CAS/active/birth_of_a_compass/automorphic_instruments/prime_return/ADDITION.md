# One sum has the same exact fibers as the prime tuple

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an arithmetic field and recover the prime actions missing from one nonprincipal theta wave
OFF-FRAME: quadratic ideals, Fourier-shell access, a fixed real angular normalization and an odd order at two

Research-Gate: diagnostic theorem after the joint trace test. The numerical check is retrospective. No optimization or priority claim.

## Statement

Use the unramified angular family of [LAW](LAW.md) at **one fixed field, one positive integer h and odd class number**. Write λχ(p) in unitary normalization. For a finite set S of distinct rational primes let

    L_S(χ) = Σ_{p in S} λχ(p).

Then L_S(χ)=L_S(χ′) if and only if λχ(p)=λχ′(p) for every p in S. Thus the same subgroup index determines the size of a fiber. A single scalar observation can encode several prime directions if the instrument has access to the entire sum. The number of prime inputs is a separate cost.

## Why a difference cannot disappear

Work in a number field containing all the character values in the finite comparison and their conjugates. These are algebraic by the finite ideal relations. Normalize a valuation above a rational prime p by v(p)=1. The facts needed here are prime ideal factorization, integrality tested at every finite place, and the integral norm of an algebraic integer. See [Milne, Algebraic Number Theory](https://www.jmilne.org/math/CourseNotes/ANT.pdf).

Suppose the tuples differ at p. Only a split prime can do this. Take x=χ(P) and z=χ′(P)/χ(P) with z≠1. At **every** place above p, v(x) is either h or −h. In fact, if P^m=(α), then x^m=(α/conj(α))^h, with all p-adic support on P and its conjugate. All character values at primes q≠p are units at these places. Thus the differences from q≠p are integral there.

Write δ=λχ(p)−λχ′(p). Since z is a unit,

    δ=(1−z)x + (1−z⁻¹)x⁻¹.
    v(δ)=v(1−z)−h.

The two summands have distinct valuations because h>0. If the sum over S vanished, δ would be integral at every place above p. Hence (1−z)/p^h would be integral at all of them, and trivially at all other finite places. It would be a nonzero algebraic integer. Yet z has odd order and all its conjugates are roots of unity different from −1. Every complex conjugate of (1−z)/p^h has modulus strictly below one, contradicting the absolute norm bound. This proves the claim. The same reasoning works with integral weights w_p prime to their own p.

This proof concerns normalized coefficients. Multiplying by p^h to use raw angular coefficients destroys the valuation argument. A varying field, a mix of weights, arbitrary linear weights and arbitrary partial waves are outside the theorem. [Prime.lean](Prime.lean) checks the local algebraic factorization and the final additive obstruction under the given closure hypotheses. It does not formalize the number-field argument.

## Exact identification versus usable precision

The [fixed test](SUM.md) compared 2,700 unordered prime pairs. The independent matrices give the same partitions after addition in all 2,700. Of those, 1,685 distinguish every wave in their field. Agreement of overlapping numerical intervals alone would be insufficient for the equality cases. The theorem controls those. For D=4027 the pair (13,17) yields nine different sums with minimum separation above 0.075. Its matrices have a cyclic sum even though neither component is cyclic.

**The margin can shrink sharply.** At D=503 the independently recovered waves at indices 0 and 1 have differences 1.16001590277… at 67 and −1.15996773636… at 83. The sum is about 0.0000481664. Thus a common error radius 0.0001 on the scalar permits confusion while the first coordinate alone easily separates this pair. The loss factor exceeds 24,083. This is a comparison per reported answer. Adding already uncertain readings may cost even more.

There is no common positive margin over h, even for a fixed finite S which generates the group. Choose a nontrivial class character ξ of odd order and a fixed extension χ at h=1. At angular index h compare χ^h ξ with χ^h ξ⁻¹. These are distinct. By simultaneous recurrence on a finite torus, arbitrarily large h make χ(P)^h arbitrarily close to one for all selected split P. To see this, partition the torus into arbitrarily small boxes and subtract two powers lying in the same box. Bounded return exponents along a refining sequence would force an exact period, whose multiples also work. The compared real prime coefficients then approach the same values. At every finite h the tuple and its sum still separate them. This shows a lack of uniform absolute resolution across the family. It does not assert a fixed gap loss factor between tuple and sum for that sequence.

One conservative finite alternative uses the joint multiplication matrices. Within a field let g be their common dimension, M=∏_{p in S} p^h, k=|S|≥1. Each Mλχ(p) is integral by the same valuations. All conjugates of each unitary coefficient have modulus ≤2. The sums are eigenvalues of a rational g by g matrix in the full principal trace basis, since products of coefficients and their uniform averages are rational. A nonzero difference Δ between two sums therefore has degree at most g(g−1) for g≥2, by counting ordered pairs of distinct roots. Apply the norm bound to MΔ. It gives

    |Δ| ≥ M⁻¹ (4kM)^(1−g(g−1)).

The bound is deliberately weak. The [exact rational matrices and root brackets](EVIDENCE.md) give far better precision on the tested examples.

Carrier: software_orbit
Geometry: first return of a split ideal and multiplicity of the invisible ideal classes
Tape-native loop: read powers of two, infer the discriminant, predict missing prime actions, test from principal shell sums
Repro: bash replay.sh
Hardware dependency: none
