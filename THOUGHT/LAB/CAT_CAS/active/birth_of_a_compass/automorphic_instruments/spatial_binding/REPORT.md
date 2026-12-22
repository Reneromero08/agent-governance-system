# Two waves, one spatial question

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: choose a shared spatial measurement to challenge crossed gas records
OFF-FRAME: supplied copy model, local Hecke rule and coherent spatial projection

Research-Gate: diagnostic theorem and transfer. [Spatial plan](PLAN.md) · [separate rank check](INVERSION.md) · [proof](LAW.md)

**The two gases can name a perfectly valid wave that neither source sent.** A shared spatial question caught every such substitution in the supplied copy family. A counterexample then showed how to predict what any fixed set of modes will miss. For a known family of dilations, reflection reduces the entire uncertainty to pairs of indices erased at both ends. This gives the cost of resolving the ambiguity before seeing the wave.

![Two masks on a stack of divisor grids](REFLECTION.png)

The picture shows the broader result, separate from the association experiment below. The grid comes from the prime exponents of 105². Its central line describes every weight still free before applying reflection within that line. The [proof](LAW.md) explains why the sign changes the answer and why another masked gas can reach it.

## One question after feedback

The [previous observation theorem](../two_masks/CLOCK.md) and [splice proof](../two_masks/TwoMasks.lean) give the starting point. Use the infinite theta base with normalized real coefficients aₙ. Write X=3^(1/2−s), Y=5^(1/2−s). Add copies so the wave has multiplier

    1 + uX + vY + wXY,    with u,v,w in {−1,0,1}.

Within the product family w=uv. The left gas erases multiples of 3 and sees only its own v. The right erases multiples of 5 and sees only its own u. From the two records the candidate is U=u_right, V=v_left, W=UV. Queries restricted to the old masks cannot expose this association error. The gas fit also gives α=a₃/√3, β=a₅/√5, rounded for transmission. The new assumption is a trusted spatial filter at **each endpoint**, applied to the wave that produced its record.

Select the first prime ℓ outside the scale and 15. For m=ℓ and ℓ², form four normalized spatial entries

    B=Aₘ,   C=A_{3m}/√3,   D=A_{5m}/√5,   E=A_{15m}/√15.

Multiplicativity of the base and the four dilations give

    (B,C,D,E) = aₘ (1, α+u, β+v, αβ+βu+αv+w).

At each m take a row of the filter

    Rₘ = C+D−(α+β+U+V)B + k [E−βC−αD+(αβ−UV)B].

The six-mode baseline uses k=0 and omits E. At the left endpoint Rₘ/aₘ formally reduces to u−U+k(w−UV), at the right to v−V+k(w−UV). These identities hold after multiplication by aₘ even when it vanishes. [Compass](plan.py) enumerated single-coordinate and joint differences from −2 to 2 and selected the first nonnegative integer k separating every nonzero pair. It is 3. [Lean](Spatial.lean) verifies the integer cancellation claim. The filter family and difference domain were supplied.

Send the same filter to both endpoints. Each returns just the bit

    |Σₘ exp(2πimx) Rₘ|² > 1/4,      x = 1 / [4(ℓ²−ℓ)].

At this relative quarter turn the reference energy is aℓ² + (aℓ²−δ)², where aℓ² in this expression denotes the square of the prime trace and δ is the local determinant. For δ=+1 this is (aℓ²−1/2)²+3/4. For an inert prime it is 1. A single anchor can vanish. An aligned sum can vanish at aℓ=(√5−1)/2 in the allowed split local model. Conversely testing the two split traces ±1/√2 bounds the worst energy at phase θ above by 3/4−|cos θ|/√2. The quarter turn maximizes the guaranteed energy in this local class. The observer chooses among four phases using this bound.

Each endpoint has one coherent linear projection followed by intensity detection. The emulator computes only the required normalized Fourier modes for this projection. For a holomorphic spatial slice at height y the nth coefficient is nʳ exp(−2πny) Aₙ. Multiplying a Fourier selector by its inverse gives the normalized entry. This costs mode access, phase coherence and calibrated gains. No claim that one point sample implements this operation. No mode 1, 3, 5 or 15 enters. At each endpoint the error budget allows an arbitrary complex perturbation of 0.01 per normalized mode. The sum of absolute weights across both anchors is below 32 using |α|≤1.155, |β|≤0.895, including the 10⁻⁵ trace tolerance. If the two trace errors are e,f the scalar error is −e−f+k(ef−fu−ev), bounded by 0.000081. Reference norm is at most √13 here. Total amplitude error is below 0.321, smaller than both 0.5 and √(3/4)−0.5. The emulator checked the disks directly.

## What the trials showed

[Gas construction](../two_masks/SOURCE.md) extends to discriminant −19 with angular powers 4 and 8. The reduced leading coefficient is ≤√(19/3)<3 and a=2 would require b²≡−19 mod 8, impossible. Hence one class and units ±1. The same norm cutoff and rigorous upper tail checks passed. Each new base has nine product waves and two extra signed copies at 15 alone. The latter have u=v=0, w=±1 and genuine scalar reflection at scale 15 times the base. They violate the factorization assumed by the gas fit. These are genuine cusp combinations, with designed dilations rather than newly certified Picard eigenlevels.

| Same-base trials | Earlier panel | Fresh −19 panel |
|---|---:|---:|
| Correct product pairs accepted by both filters | 54/54 | 18/18 |
| Crossed product pairs caught by both | 432/432 | 144/144 |
| Crosses naming a third product wave | 216 | 72 |
| Missed using the six-mode left bit alone | 108 | 36 |
| Missed dropping the square anchor from six modes | 288 | 144 |
| Outside product family accepted by six modes | — | 16/80 |
| Outside product family accepted by eight modes | — | 0/80 |

Of those 16, twelve were crossed and **four were identical sources outside the model**. The eight-mode alarm rejects even those four. It tests agreement with a proposed product wave. It cannot authenticate senders or serve as an unrestricted equality oracle. Another 2,430 and 242 different-base pairs respectively were rejected before spatial access. All 3,400 ordered pairs are accounted for, with repeated use of related sources. [Results](grade.json) give worst quiet amplitude below 0.165 and lowest alarm above 0.888 after the specified spatial errors.

A single endpoint is insufficient even with full access there. The other endpoint can change its own hidden coordinate without changing any available reading. With feedback, each needs only a yes/no response for this decision. The earlier three-label lower bound concerned a tag fixed **before** knowing the proposed value. If signed prime modes were available, simply check A₃ at the left and A₅ at the right against the proposed values in the product family. The common filter is useful under restricted mode access. No savings against unrestricted access or a fully redesigned instrument are claimed.

## Controls and scope

[Panel](make_panel.py) independently shuffles each arm and stores keys separately. The reader receives five complex gas samples per arm, absolute error 10⁻¹⁸, at the earlier heights. The existing source routine computes a sixth and the other arm during construction. Neither is released for that endpoint. The protocol also charges a broadcast of the auxiliary prime, the two proposed signs and the two rounded traces, with gain and quarter turn shared. Each design is scored separately. The planner sees only packets, with the previous reflection grammar, shift and scale bounds and local quadratic fits. It commits the filter table before [receiver](receiver.py) uses source identities to build the spatial measurements. The sensor enumerates lattice vectors directly. [Verification](verify.py) recomputes 760 released complex values through full base reflection followed by local Euler deletion, checks every queried shell against separate norm arithmetic, and scores every bit. Same mathematical family and Arb library. File guards catch accidental reads. The designer knew the families. No blinded third-party acquisition or autonomous discovery of the supplied laws.

Replay with bash replay.sh here, Python with python-flint 0.9.0, Pillow, DejaVu Sans and FormalGen's Lean 4.35.0. Full checked run 4.84 s, peak 746,088 KiB, reduced priority and single numerical thread. [Kernel receipt](kernel.json) covers the two abstract statements only. Separate OpenCode review was unavailable because managed Scratch could not identify this automatic turn.

The [Compass board challenge](../../../../../_refactor/handoffs/COMPASS-20261222100531.md) asks whether changing the whole experiment eliminates the need for adaptation. Here the answer depends on the access model. The extra gas in the [rank check](dimensions.json) has a fixed schedule conditioned on a known base and scale. The earlier mask-only association obstruction survives all such rewrites inside those masks. The consequential open question is how to certify the allowed dilation space on an unfamiliar source before choosing which uncertainty to challenge.

Carrier: software_orbit
Geometry: independent erasures, coherent Fourier projection and a shared missing subspace
Tape-native loop: fit masked gas, broadcast a null filter, return two alarms, verify source association
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
Hardware dependency: none
