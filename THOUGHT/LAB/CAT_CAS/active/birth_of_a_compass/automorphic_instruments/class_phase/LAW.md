# Identifying a local deletion from projective phase

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an erased Euler polynomial and global scale from critical line directions
OFF-FRAME: scalar real reflection, integer scale ceiling, one prime erasure, stable real polynomial grammar

Research-Gate: diagnostic proof for the fixed observation grammar. The central coefficient check follows the panel.

## Global reflection turns deletion into a signal

Let J be the Mellin transform in [the spatial normalization](BOUNDS.md). On the line s=1/2+it assume a real scalar functional equation with scale D and sign ε. Specifically D^(s/2) J(s) equals ε times its conjugate. For a single deleted Euler factor with real polynomial P(z)=1+Bz+Cz², z=exp(−it log p), the observation away from zeros is

    R(t) = J_deleted(s) / conjugate(J_deleted(s))
         = ε exp(−it log D) P(z) / P(conjugate z).

No real amplitude survives. An observer with access to the locations of zeros, absolute signs or magnitudes would have a different experiment. At a simultaneous zero the direction is undefined. The theorem uses only times where the reading exists.

For each proposed D, ε, p let r=ε exp(it log D)R. Then

    (z−r conjugate z) B + (z²−r conjugate(z²)) C = r−1.

[The reader](recover.py) uses real minors of the first two times and checks all 18 real residuals. Every interval compatible with the original readings must survive. Residual overlap is a necessary condition, not a general sufficiency proof. No singular pivot was silently skipped. Each scored survival has a generating witness or an explicit exact alias. Every input process receives only the files named in its access guard. The phase model is supplied. The free coefficients, scales and signs are solved for.

## Why nine directions suffice for the exact identity

Compare two parameter choices (D,ε,p,P), (E,η,q,Q). Put t=j/4. Clear denominators in the two expressions and remove the common phase exp(−it(log D+log E)/2). Equality means the exponential sum

    S(j) = Σ_{a,b=0}² Pₐ Q_b [ε exp(−ij θ_ab) − η exp(ij θ_ab)]
    θ_ab = log(D/E)/8 + (a log p − b log q)/4

vanishes. Its 18 possible nodes include both signs of every angle. Negative indices are conjugates. Nine positive times give j=−9,…,−1 and 1,…,9. The missing j=0 matters, especially when the signs differ.

An annihilating polynomial for the sequence is

    A(X)=∏_{a,b} [X²−2 cos(θ_ab) X+1].

The coefficient of X⁹ is strictly negative over the entire declared domain. [nine.py](nine.py) multiplies the nine real quadratics with outward interval arithmetic for every ordered pair of the nine primes, covering log(D/E)/8 continuously from −5/8 to 5/8 by bisection. The [407 resulting intervals](nine.json) give an upper bound below −3.68. This covers every real D,E between 1 and 100. Repeated nodes, zero polynomial coefficients and the intact control are allowed.

Apply the recurrence at index −9. Only the central term survives, so S(0)=0 too. The distinct angles are in (−π,π), so none of their distinct frequencies can alias on this mesh. Vandermonde independence on consecutive indices forces all combined coefficients to vanish. Equality extends to every real time after cross multiplication. This proves sufficiency within this family. It does not establish a minimum sample count or a functional equation for an arbitrary unknown gas.

## Where uniqueness comes from

Assume both local polynomials have no zeros on or inside the unit disk. Evaluation at zero time now fixes ε=η. Each polynomial has a continuous analytic logarithm normalized at z=0. On the unit circle its argument stays bounded even over infinitely many turns. Equality of the phase laws then forces D=E by comparing the unbounded linear terms in their continuous lifts.

If p=q, P/Q is analytic on the disk with real boundary values, hence constant by the maximum principle on its imaginary part. The constant is 1. If p≠q, the quotient phases have incommensurable periods by unique factorization. A common continuous function with both periods is constant. The same argument gives P=Q=1. No prime label can be recovered for an intact signal.

This argument also works for a complex local polynomial if a second channel supplies the negative-time equations, provided conjugation in the denominator is applied to the coefficients too. Without that symmetry nine positive readings no longer automatically supply nine negative ones.

## Exact boundary failure

For |z|=1 and e=±1, wherever defined,

    e (1+e z)/(1+e conjugate z) = z.

Scale 23, sign +1 and polynomial P therefore have identical measured directions to scale 1, sign e and polynomial (1+e z)P at prime 23. This fits both the intact case P=1 and the ramified deletion P=1−z/√23. The competing scale-one polynomial has a boundary zero. No candidate of this kind is asserted to be a weight-one automorphic form of scale one.

Strict stability gives exact uniqueness but no uniform finite-precision separation near that boundary. Replacing e z by r e z with r increasing to one from below gives strictly stable alternatives converging at every tested point. The actual phase boxes have slack by construction. Reporting the false aliases in the unrestricted fit is essential. Admitting the discrete class model later excludes them by additional prior information. [FormalGen](kernel.json) checked three polynomial identities in [Lean](Alias.lean). The analytic proof and interval computations remain separate.

## The remaining equivalence relation

After the scale and factor are known, class characters on a cyclic group of odd prime order h enter through the single value 2 cos(2π l k/h) at a split prime of class ±k. For k≠0 multiplication by k permutes residues and equality of cosines forces l=±l′ mod h. For a principal split prime, inert prime or ramified prime in this family the polynomial is independent of l. Without deletion it is also independent of l. No extra direction on that same mask at any common nonzero argument of the critical line will recover l. A split nonprincipal prime supplies exactly the missing distinction. This is why a new access channel helps even though more samples of the original channel cannot.

Carrier: software_orbit
Geometry: complex directions under reflection and a prime deletion
Tape-native loop: infer scale and local polynomial, distinguish unresolved characters by one new direction, predict complex gas
Repro: bash replay.sh
Hardware dependency: none
