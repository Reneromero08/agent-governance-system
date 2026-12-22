# Independent construction on the critical line

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py 3 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recovery of a common scale from complementary prime erasures
OFF-FRAME: scalar reflection grammar, integer parameter bounds, critical-line access

Research-Gate: diagnostic construction and independent numerical audit. This is a mathematical point oracle for infinite functions. It uses the lattice, not the hidden local Euler factors, to continue the masked series.

## The bases

Use O of discriminant −d in {−7,−8,−11}. Its basis is 1,ω with ω=((d mod 2)+i√d)/2. In each case there are only the units ±1 and one ideal class, as can also be seen by the reduced forms with leading coefficient ≤√(d/3)<2. With r=1 or 3, use the unitary ideal character (z/|z|)^(2r) on (z). The norm-n aggregate is real by conjugation and bounded by the divisor count, hence by n. This is the angular normalization of [Hecke's theta construction](https://www.math.mcgill.ca/goren/GS/Thetas.pdf#page=11). The full normalized theta wave is

    F(y) = √y (2πy)^r / 2  Σ_{z∈O} z^(2r) exp(−2πy|z|²).

The zero vector contributes nothing. The same planar Fourier transform as in the [three-class proof](../blind_classes/PROOF.md) gives F(y)=F(1/(dy)), with sign +1 and completion (√d/(2π))^s Γ(s+r). Apply the commuting operations F(y) ↦ F(y)+uₚ F(py) for p=3 and 5, uₚ=−1,0,1. These include genuinely higher-level cusp combinations and do not all have to be newforms. The nine choices retain the cross term u₃u₅ F(15y). Mellin transformation gives the two factors in the [period proof](CLOCK.md).

## Masked continuation

At p delete exactly the residues with p dividing the norm. The entire added copy at p vanishes. The operation at the other prime q commutes with this mask. Construct the remaining **base** gas with m(z)=[p∤|z|²] on O/pO. Write m∨(z) for the symplectic finite Fourier transform

    m∨(i+jω) = (1/p) Σ_{a+bω mod p} m(a+bω) exp(2πi(ib−ja)/p).

The cosine suffices by negation. On the lattice of area A=√d/2 the dual of pO is iO/(pA). Poisson summation on each coset of pO gives F_m(y)=F_{m∨}(1/(p²dy)). Specifically the density 1/(p²A), Fourier factor (−i)^(2r)(2y)^(−1−2r) and rotation (i/(pA))^(2r) leave the factor 1/p on comparing the two height normalizations. This constructs the reciprocal wave using only the known mask, lattice and angular order. It does not require that the masked theta series be self-reciprocal.

Set h=2π/(p√d), s=1/2+it. Let aₙ and bₙ be the half-lattice sums of the unitary angular character with the two weights m and m∨ respectively. The sums are real by conjugation. Split the Mellin integral at height 1/(p√d) and substitute the reciprocal height on the lower part. For the upper [incomplete gamma function](https://dlmf.nist.gov/8.2#E2), put Wₙ=n^(−s)Γ(s+r,hn). The result, before applying the surviving signed copy at q, is

    Hₚ,base(s) = Σ [aₙ Wₙ + bₙ h^(2it) conj Wₙ] / Γ(s+r).

The positive exponent is necessary. The first implementation used −2it, causing every scale candidate to fail. Substitution gives (p²d)^(1/2−s)(2π)^(2s−1)=h^(2it). The [negative control](negative.py) regenerates the two original wrong tapes by hash and reproduces the empty sets. The same order, heights, tolerances and inference equations were used after this source correction. The output files were replaced with the corrected packets.

[Source](source.py) sums to norm 320. The integration bound |Γ(s+r,x)|≤2 x^(r−1/2) exp(−x) follows for x≥2r by comparison of the integrand after translation with exp(−u/2). Since |m∨|≤p, an absolute numerator tail starting at N=321 is bounded by

    2(p+1) N (hN)^r exp(−hN) / (1−(1+1/N)^(r+1) exp(−h)).

The lattice index cut covers the full disk by |i+jω|²=(i+(d mod 2)j/2)²+dj²/4. The interval for the complex sum includes both tail components and then the remaining copy multiplier. Values are quantized on a 10⁻²⁴ grid and every enclosure must fit its public 10⁻¹⁸ disk.

## Independent audit

[Audit](audit.py) starts from the unmasked form. It enumerates the separate norm equation 4n=a²+db² including parity and unit multiplicities. It computes the base L via the full, undilated reflection at height 1/√d, with a tail from 121 and no residue transform. It constructs the actual local polynomial from the first two norm aggregates as 1−a(p)X+(a(p)²−a(p²))X². This is valid at 3 and 5 since both are unramified. For split primes the two unit parameters are conjugate with product 1. For inert primes the one norm-p² parameter is 1. The two polynomial types give quadratic coefficient +1 or −1 respectively.

The independent calculation supplies labels only after the joined scale result and local fits have been written. All 648 complex disks are checked, including the 108 at the held-out frequency. The implementation and normalization routes differ, but both use the same mathematics and Arb arithmetic. The code audit hook limits file opens, not access by hostile code. The designer knew the roster. No spectral benchmark against the old Picard point count is implied.

Carrier: software_orbit
Geometry: a deleted norm class and its dual residue weighting
Tape-native loop: transform the retained lattice and separately verify through full Euler data
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py 3 --check
Hardware dependency: none
