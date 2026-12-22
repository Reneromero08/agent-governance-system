# What each observer measures

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compare incomplete spatial waves and complex gas across different arithmetic levels
OFF-FRAME: odd theta systems, calibrated norms, completed gas, signed coordinates, common spectral arguments

Research-Gate: diagnostic numerical enclosure argument. No optimization.

The spatial arm of [emit.py](emit.py) samples the series directly on y=exp(u) for u=j/64 and −640≤j≤640. At q=9d, index 3l, the integer n is divisible by 3. The contribution at n=3k is 3k exp(−π y k²/d) with k congruent to l modulo 3d. Pair opposite signs. The first omitted positive integer K exceeds 40/√y. Bound all omissions by

    3K exp(−aK²)/(1−ρ),  a=πy/d,  ρ=(1+1/K) exp(−a(2K+1)).

The code sometimes uses the weaker factor 2 instead of 1+1/K, checks ρ<1 and requires tail below 10⁻¹⁸⁴. The mesh samples are stored in memory as integers with radius 2 in units of 10⁻¹⁶⁶. Digests are over those integers in channel order. The raw grids are regenerated on replay. No channel is filled using its reflection.

## Why a finite mesh controls both infinite ends

Let z=u+iv and consider G(z)=exp((s+1)z/2) F_q(exp(z)). In |v|≤1.1 both exp(z) and exp(−z) have positive real part. Poisson reflection from the [preceding argument](../theta_return/LAW.md) extends by analyticity there. For u≥0 and Y=exp(u), each unweighted spatial coordinate is bounded by

    Σ n exp(−n²Y/80) ≤ exp(−Y/80) / (1−exp(−1/80))² < 10⁴ exp(−Y/80),

where the sum is over positive integers and π cos(1.1)/99 > 1/80. For u≤0 take Y=exp(−u), apply the reflection, and include the extra factor Y^(3/2) times a sine-matrix row norm in ℓ¹, less than 10. For these arguments both Re((s+1)/2) and 3/2−Re((s+1)/2) are between zero and one, and 1.1 |Im(s)|/2<21. Thus every integrand coordinate on either edge has envelope

    10⁵ exp(21) Y exp(−Y/80).

The integral on each edge is at most 2·10⁵ exp(21)·80. Shift the Fourier contour to the appropriate edge for each nonzero alias at multiples of 2π·64. The geometric sum bounds the infinite trapezoid error by twice the edge integral bound divided by exp(2π·64·1.1)−1. This is below 10⁻¹⁷⁴. On the real mesh replace 80 by 32 and exp(21) by 1. Integrating the decreasing envelope beyond |u|=10 bounds the omitted two tails by 2·10⁵·32 exp(−exp(10)/32), below 10⁻²⁸⁰. The code adds 10⁻¹⁴³ in each component in addition to interval evaluation of all retained samples.

## Gas and comparison

For B the source uses at w=1−s the completed partial series

    (r/π)^((w+1)/2) Γ((w+1)/2) r^(−w)
      [ ζ(w,j/r) − ζ(w,1−j/r) ].

This follows by grouping terms in absolute convergence, then continuing the two Hurwitz functions. The independent spatial audit compares all 99 new spatial integrals to the same formula at s with their own q and j, requiring interval overlap. No gas values enter the spatial integral. The two routes share FLINT ball arithmetic.

Reader packets have radius 2 in units of 10⁻¹¹⁰. Real and imaginary parts are separate columns. The signed questions use coefficient mesh 10⁻⁸⁰ with a direct orthogonality check below 10⁻⁶⁰ on the prefix. Test results and omitted replies are separate files. Python open guards restrict the two learner modes and scalar response mode to the named inputs. They are reproducibility checks within one workspace. The coordinator knows the construction. The labels are hidden from the decision functions.

Carrier: software_orbit
Geometry: intersection of two restricted Mellin spans and transfer of coefficient norms
Tape-native loop: select witness from visible readings, open one return, recover relations, check fresh values
Repro: bash replay.sh
Hardware dependency: none
