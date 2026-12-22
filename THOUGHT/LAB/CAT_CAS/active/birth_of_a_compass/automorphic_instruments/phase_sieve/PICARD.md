# Two split ideals from one angular phase

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read simultaneous good-prime losses in a noisy critical-line phase
OFF-FRAME: known gamma family, bounded conductor and erasures, unit local roots with real sum and determinant

Research-Gate: diagnostic theory derived after the transfer. No new spectral run here.

The [real-base experiment](REPORT.md) resolves the first two harmonics of one missing Euler factor. For a split prime in the Picard gas, two factors can occupy the same pair of frequencies. There is extra information in the complex plane.

## Claim and scope

Take the [normalized Picard eigenbranch](../picard_transport/TRANSPORT.md), angular order +4 with a fixed orientation convention. Use the supplied [critical-line completion](../picard_pair/PAIR.md) making the intact wave real. For a finite set of deletions assume the local roots have product one and modulus one. More generally the following expansion works when both roots have modulus strictly below the square root of their ideal norm. The noisy bounds of the real experiment require different charges in that case.

Use s=1+it in the absolute-value convention. For a split rational prime p=π conjugate(π), fix w=exp(−4i arg π). Its conjugate ideal has weight conjugate(w). The local variable is w p^(−s/2). Write λ,μ for the two real traces. Let xⱼ be the sum of j-th powers of the two roots at π when that factor is deleted, and zero otherwise. Define yⱼ for its conjugate in the same way. Then this norm contributes

    −2 Im Σ(j≥1) [ Aⱼ exp(−ijt log p/2) / (j p^(j/2)) ],
    Aⱼ = wʲ xⱼ + conjugate(w)ʲ yⱼ

to the unwrapped doubled phase of the completed masked wave, up to a constant. This follows by taking the local logarithms. Isolated critical zeros admit the same continuation as in the [phase theorem](LAW.md). Distinct rational primes have disjoint harmonic frequencies. The full signed time trace gives the real part of Aⱼ from the sine term and its imaginary part from the cosine term. The mean of the trigonometric series is zero. A continuous lift is unique up to a constant on the full line.

For j=1 and 2,

    xⱼ + yⱼ = Re Aⱼ / Re(wʲ),
    xⱼ − yⱼ = Im Aⱼ / Im(wʲ).

Neither denominator vanishes. Otherwise w^(2j) is ±1, making π/conjugate(π) a root of unity in the Gaussian field. Its only possibilities are units and the two ideals would be associates, contradicting splitting. Therefore

    (x₁²−x₂)/2  and  (y₁²−y₂)/2

are the two deletion indicators, each exactly zero or one. This includes the case of a zero trace at either ideal. The trace of a **retained** factor is not inferred by this test. At an inert prime the first frequency is log p since its ideal norm is p², and there is only one axis. At the ramified prime there is likewise a single axis. The 24-base grid of the real experiment is not the correct grid for these cases.

## What can invalidate the inference?

Radial order zero gives w=1. The difference equations disappear. At a common radial trace the two single deletions then agree exactly. Reversing the calibration of the angular coordinate also exchanges the ideal labels. Near-vanishing denominators can make the finite test expensive even though uniqueness holds. For example for π=2+i one has w=(−7−24i)/25, whereas for π=3+2i the real part of w² is close to zero. Any finite experiment must account for the actual condition numbers, the local root bound, the availability of phase at weak readings and the tail of every retained harmonic.

A decisive next test is to commit the split-ideal masks on occupied Picard waves, predict separate recovery and abstention from the two angular denominators, and run a reader that sees just one signed angular direction over time. Check the probe against the spatially computed completed wave. Using the local phase formula itself to manufacture every reading would assume the conclusion. This proof is about identifiability from an ideal trace, not evidence that a finite reader already achieved it.

Carrier: software_orbit
Geometry: doubled phase drift and two harmonics per base
Tape-native loop: release directions, lift phases, certify local determinants, seal a challenge, open the reply
Repro: bash replay.sh
Hardware dependency: none
