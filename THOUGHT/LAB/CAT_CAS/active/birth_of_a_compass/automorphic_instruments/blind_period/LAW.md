# The geometry of the missing Euler factors

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values

Research-Gate: diagnostic theory with explicit limits, retrospective bounds and counterexamples. No optimization or novelty claim.

## Translate to erase a local factor

Use the normalization M(s)=Γ(s)(2π)^(−s)L(s), and let the star on a function conjugate its coefficients, so M*(s)=conj(M(conj(s))). For a primitive holomorphic wave the relation in these conventions is

    M(s) = ε N^(k/2−s) M*(k−s).

For the input family, start with one of the real balanced products in [He and McKay, Table 1](https://link.springer.com/content/pdf/10.1007/JHEP01%282014%29113.pdf#page=7) of level B, twist by a nonreal character χ of prime modulus q coprime to B, and take N=Bq². As in [the earlier translation proof](../cusp_twins/LAW.md), the Fricke image of the a/q translate uses b ≡ −1/(aB) mod q. The weight in the translation sum changes from conjugate χ(a) to χ(−B)χ(b). Thus ε=χ_base(q)χ(−B)τ(χ)/τ(conjugate χ), using the exponential Gauss sum with positive angle. This follows from the given base modular laws and balanced eta transformation. We take Hecke recurrences and the tempered coefficient bound as inputs. We recover an integer reflection scale, with no independent proof of minimal conductor.

Deleting all multiples of a good prime multiplies M by A(X), where X=p^(−s) and A=1−a_p X+b_p X². The reflected denominator has the conjugate polynomial at p^(−k)/X. This is an equality of continuations since the deletion identity holds on the half-plane of absolute convergence. For any product of deletions S,

    R(s) = M_mask(s)/M_mask*(k−s)
         = ε N^(k/2−s) ∏ F_p(p^(−s)),
    F_p(X) = A_p(X) / A_p*(p^(−k)/X).

Use only regular nonzero measured values. Each F_p is unchanged under s ↦ s+iT_p with T_p=2π/log p. This is the source of the geometry. The translations commute and act on the same complex variable.

## One deleted prime and two possible correspondences

The reader first tests all candidate pairings and completion parameters. With only one loss,

    R(s+iT_p)/R(s)=exp(−iT_p log N).

The modulus must equal one. For a fixed p the phase determines N up to p^j. If N and N' are positive integers prime to p the ambiguity is gone, since N'/N=p^j forces j=0. This explains both the prime-to-level assumption and its failure mode. Two repeated positions and an explicit interval comparison against 1≤N≤4096 implement this step. The first modulus test already removes every wrong shift in this finite panel. That is an empirical fact, without a uniform single-site guarantee.

After dividing out the conductor exponential, divide by X^d for candidate degree d. The quotient is a rational function with monic denominator X^d A*(p^(−k)/X) and numerator εA(X). Solve by linear interpolation with 2d+1 observations then check all remaining points, the reversed coefficients and |ε|=1. For good tempered degree two the numerator roots have modulus p^((1−k)/2) and the denominator roots p^((−1−k)/2), so no cancellation is possible. At five distinct X, two such degree-at-most-two rational functions for the same d would have equal cross products. We also explicitly test d=0,1, whose monomial prefactors differ. The interval fits enclose the theoretical parameters. Extra overlapping equations alone would not prove existence.

If the banks contain both a wave and its coefficient conjugate, the same left response can be formed either directly at k−s from the conjugate address or with conjugation at k−conj(s) from the physical address. These are identical functions, including at all new arguments. Even infinite anonymous data preserve this ambiguity. A common action for all rows gives two assignments. If actions can vary, each two-cycle can be flipped independently. The observed 14 disjoint cycles give 2¹⁴ perfect assignments, ignoring descriptive redundancies. A physically linked sign at a real coordinate distinguishes a conjugate pair whenever it is nonzero. With the common action one such bit is necessary and sufficient. It need not be requested adaptively if a discriminating port is known. The experiment supplies the link on request. It does not infer physical wiring from the anonymous data.

## Overlapping losses and a finite test

For a subset J of trial primes define

    D_J(s) = ∏_{U⊆J} R(s + i Σ_{q∈U} T_q) ^ ((−1)^|U|).

Pair each term with its neighbor across direction q. Any q-periodic multiplier cancels. For at least two directions the global exponential and all constant phases cancel as well, since the signed counts and signed sums of shifts are zero. No logarithm or unwrapping is needed.

For a menu of four primes, take all shifts except the target p. This is an eight-vertex face of a 16-vertex cube. Its alternating product depends only on p. When p is absent it equals one. The full cube gives one on every in-menu case and can expose surviving outsiders. The five outsider examples have one out-of-menu prime 13, possibly with other in-menu losses.

**Finite separation theorem.** Suppose the surviving factor is rational of degree d in both numerator and denominator after removing a monomial, analytic and nonzero at zero and nonconstant there after normalization. Let r≥2 other distinct prime directions be applied. Then at most d·2^r regular distinct X can give face value one. For a good degree-two loss and three other axes, 17 distinct positions suffice.

To see this, write the surviving factor as c X^d G(X), G(0)=1 after normalization. For a general removed monomial its exponent may differ. Constants and monomials cancel. If j>0 is the first nonconstant Taylor order of log G, the coefficient at j in the logarithm of the face acquires multiplier

    ∏_{q∈J} (1−exp(−2πi j log p/log q)).

No factor vanishes, since p^j cannot equal an integer power of q. The face is therefore nonconstant. Clearing denominators in its difference from one gives a nonzero polynomial of degree at most d·2^r. The 17 offsets spaced by .04 span less than a turn for every menu prime. This argument generalizes to any number of independent trial periods with the stated irrational pairwise ratios. Rationally related directions such as powers of the same prime need separate treatment. Multiple independent outsiders can interfere. This gives sufficiency, not minimality or a numerical condition number.

**Finite-precision supplement.** [uniform.py](uniform.py) treats either a real weight-one trace in [−2,2] with determinant +1, or trace zero with determinant −1. At both real parts and for each of the four target faces plus the full cube for a single outsider 13, it covers the interval with dyadic boxes. On each box some one of the 17 points has |numerator−denominator| > 10⁻¹⁰ |denominator| using interval bounds, after factoring X from each quadratic. All denominators are nonzero by their root radii. The [880 leaves](cover.json) thus include a quantitative test beyond the archived coefficients. In particular when every measured enclosure on a face contains one and has diameter smaller than the separation threshold the corresponding loss is excluded in this class. The witness may change with the trace. This argument assumes no additional unmodeled factor after the other directions cancel.

At Re s=k/2 the reflected arguments are conjugate and every reflected ratio has magnitude one. This erases the distinction for the ratio-magnitude reader, including with infinitely many samples. Individual raw magnitudes may still vary. A genuine phase response requires complex measurements.

## Picard transfer and a different symmetry

Use [the occupied window](../picard_occupancy/OCCUPANCY.md), the [joint Hecke normalization](../picard_transport/TRANSPORT.md), the [paired reflection](../picard_contour/CONTOUR.md) and the angular convention of [De Clerck, Hartnoll and Yang](https://arxiv.org/pdf/2507.08788#page=21). Assume the same ideal mask on the +4 and −4 branches of the same normalized eigenline. In length coordinates w=1+it the unmasked completions satisfy Λ₊(w)=Λ₋(2−w). The gamma factors are included. For a prime ideal of norm p generated by π put z=exp(−4i arg π), X=z p^(−w/2) and c its real Hecke trace. Its deletion changes the ratio by

    (1−cX+X²)/conj(1−cX+X²).

The period in t is 4π/log p. Conjugate ideals share this period, so one face can isolate only their joint contribution. At each of 5,13,17,29 the archived trace intervals C±dW are contained in (−2,2). Since |X|=1/√p the local divisors do not vanish. The four signatures are 1, the two single-ideal faces, and their product. Disjoint enclosures on every axis give an injective product of 4⁴ choices. This depends on the orientation fixed at 2+i. Changing the reference changes the names.

Center the 16 imaginary coordinates symmetrically about zero. On the face for p, complementing its three bits changes t to −t modulo the target period and exchanges numerator and denominator positions of the alternating product. For a fixed c, conjugating z has exactly the same effect as reversing t and conjugating the ratio. Since the local ratio has unit magnitude these two inversions cancel. The face is **exactly blind to angular conjugation at fixed weight**. With offset δ, conjugation instead connects the faces at δ and −δ. The interval test at 3/8 disproves blindness for the four supplied positive-hand traces. This is a statement about these face summaries, not every possible experiment on the raw signal.

Carrier: software_orbit
Geometry: imaginary translation periods, conjugate channels and missing local polynomials
Tape-native loop: integrate translated waves, scramble two banks, infer compatible assignments, ask for a sign and verify
Repro: bash replay.sh
Hardware dependency: none
