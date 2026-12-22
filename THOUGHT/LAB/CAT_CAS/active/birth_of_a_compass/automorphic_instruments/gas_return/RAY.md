# A single residue class determines the visible wave

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: observe dual coefficients from a finite complex gas panel
OFF-FRAME: theory with supplied weight, single prime mask and two local types

Research-Gate: diagnostic theorem after the gas test, checked on the same records. No new acquisition claim.

The [two-phase experiment](GAS.md) can skip a step. After identifying p, keep only the coefficients with index 1 mod p in the return filter. Every character has χ(1)=1. The resulting arithmetic response is exactly the same as if the observer knew the full character. This answers one question while making a different question impossible. From this one class alone all characters of the same modulus are indistinguishable.

## Statement

Let f be any holomorphic cusp form of even weight k on Γ₀(p), with trivial character and p prime. Write P for deletion of multiples of p, Eᵣ for the Fourier projection onto n≡r mod p, W for the weight-k Fricke operation at p², and Q=P W. Set H=Pf. For every r≠0 mod p the following holds as an identity of functions.

    H = (p−1) (I−Q²) Eᵣ f / (1−p⁻²).

In particular the projection Eᵣ on this source space has exactly the same kernel as P. The missing subspace is the set of level-one dilations g(pz), by the [previous kernel argument](../cusp_return/RETURN.md). An equivalent formula for a masked record F=Σ χ(n)aₙ e(nz) gives χ(r)H on the right. At r=1 no knowledge of χ is needed. At a primitive root r, the first Fourier coefficient of the result identifies χ(r) when f is normalized. This last inference can fail for mixtures whose first coefficient vanishes.

## Proof

Let Tₐ f(z)=f(z+a/p), with a taken modulo p. The [translation calculation](PHASE.md) gives W Tₐ f = T_{−a⁻¹} f for each nonzero a. Reversal permutes these p−1 translates by an involution. A linear combination of them with weights summing to zero has no coefficients divisible by p. This remains true after W. On such combinations Q² is the identity.

On H itself, QH=H/p. For completeness, split the source using the [old and new decomposition](https://kimballmartin.github.io/mfs/mfs.pdf#page=141). On the level-one eigenforms and the primitive level-p forms the [two explicit expressions for WH](../cusp_return/RETURN.md) both have f/p as the only term surviving P, so that QH=Pf/p. The remaining old dilations are killed by P before W acts. Linearity extends the identity to the whole space.

Put Bᵣ=(p−1) Eᵣ f. From additive Fourier inversion, with e(x)=exp(2πix),

    Bᵣ − H = (1/p) Σ_{a≠0} [ (p−1)e(−ar/p) + 1 ] Tₐ f.

The a=0 term has canceled and the displayed weights sum to zero. Thus (I−Q²)(Bᵣ−H)=0, while (I−Q²)H=(1−p⁻²)H. This proves the claim. The identity also proves that deleting every nonzero residue class but one loses no additional source dimensions under the stated model. It is a consequence of standard modular symmetries. No claim of priority is made.

## A simpler readout for the gas

For a normalized eigenform, the coefficient at index p in WH divided by p^(k/2) is the scalar λ in [GAS](GAS.md). Since W(Bᵣ−H) contains no multiple of p, for the masked observation F we have

    (p−1) [q^p] W Eᵣ F / p^(k/2) = χ(r) λ.

The same equation holds at every multiple of p with the corresponding coefficient of WH. Thus the Fourier alias bound of the earlier p-th filter is unchanged. The series truncation and sample error bounds are multiplied by p−1 when the filter selects one residue. No character inference enters the class-1 measurement. The full vector of responses is λ times a character on the units. If λ vanishes it carries no orientation. The previous function identity remains valid in that case.

[Separate reader](ray.py) · [Verifier](audit_ray.py) · [300 complex disks](rays.json). A new reader received the same gas bytes. It used the determinant to force the missing prime, with no generator or candidate list. It computed the class-1 decision before reading out the other classes. It resolved all **56/56** old or signed-new cases correctly. For all **300/300** nonzero residue responses the predicted complex number lies in the stored disk. The largest radius is 0.0000157570. Comparing each disk to the four Gaussian-unit multiples of the class-1 disk gave exactly one phase on these masks. That four-way check is a scoring control using the tested alphabet. It does not test general characters of higher order.

The single-class result was derived after seeing the earlier scores. It was replayed without changing gas inputs, precision or source. This is algebraic support for a simpler instrument, consistent with [Compass's control on alternative measurements](../../../../../_refactor/handoffs/COMPASS-20261222085636.md). The point samples mix all coefficients and are shared by all filters. No saving in their number has been demonstrated. The operator theorem uses an entire function on one class. Finite precision is checked only for the scalar readouts, with the same supplied scope and failure at high determinants as in GAS.

Carrier: software_orbit
Geometry: the involution on translates and its complementary eigenspaces
Tape-native loop: remove all but one residue class, apply reversal, check the missing-prime response
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error audit_ray.py --check
Hardware dependency: none
