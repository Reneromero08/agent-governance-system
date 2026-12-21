# Study 281. When does a second direction survive a faulty reading?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify281.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish two reachable directions from a shared coefficient fault
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: resolves mixture evidence on known coefficient intervals
Research-Gate: diagnostic on the prior 76 projections, no optimization or external transfer claim

**The Compass separates every one of the 2,850 pairs from any single rank-one source with one arbitrary bad coefficient, provided each wave supplies at least a quarter of the normalized mixture.** The mixture may also have one arbitrary bad coefficient at a different address. Each other reading may err by 0.0001 in addition to the archived interval uncertainty.

The distinction rests on two facts. A real second direction creates areas across the response matrix. A bad reading can also create many areas, but they all use that reading. The Compass checks whether the alarms have a common cause.

![A single fault, the hardest pair, and the guarantee at four mixture ranges](MIX281.png)

## What was mixed

The [plan](PLAN281.md) fixed a single bounded experiment before scoring. We reused the [Study 280](STUDY280.md) coefficient intervals on the same 76 levels. There were no new bands or inversions. We mixed unit-normalized **even Fourier coefficient records** linearly after separating the radial profiles. Each induces odd responses by the conjugate Hecke differences. Spectral parameters differ between the constituents. This is an intervention on coefficient readouts. It neither models a raw spatial sum at a shared Bessel factor nor establishes a doubled eigenspace at one eigenvalue.

The unknown supplies 46 distinct signed real coordinates, including the unit reading. Normalization is upstream. A fault here replaces one coordinate, potentially changing many downstream tests. A faulty normalization that rescales other readings falls outside this allowance. No identity, mixture fraction or saved catalogue is supplied to the rank reader. We supplied the arithmetic, the choice of rectangle, the error model and the rank criterion.

Rows A, B, C use 2+i, 3+2i, 4+i. Columns use all nine open-octant modes through squared length 36. For each row p and column m the transform reads

    H(p,m) = C(pm) − C(p̄m) + C(m/p) − C(m/p̄).

Fold indices by the even symmetries and drop nonintegral terms. A and B can share raw inputs even at different columns. The 27 entries come from 46 readings. There are 108 two-by-two minors. All readings, coefficient reuse and uncertainty are charged at their original addresses. The underlying extraction cost was 88,220 inversion equations in 280. There is no claim of fewer physical samples than [275](STUDY275.md), which used a different interface.

## The invariant behind the detector

Under the hypotheses of 280 the single response is an outer product. Write H₁ = u vᵀ and H₂ = s tᵀ. For a mixture X = (1−w)H₁ + w H₂ the minor on rows i,j and columns k,l is exactly

    det X[ij,kl] = w(1−w) (uᵢsⱼ − uⱼsᵢ) (vₖtₗ − vₗtₖ).

The terms squared in either component vanish. This gives two distinct kinds of information.

* The complete array of areas changes by a common scale as w changes. Its direction, or ratios between nonzero areas, is invariant. It encodes the two spanned planes. Different choices of basis for a plane can have the same area direction. Individual source identities need additional structure.
* Detection fails in exact arithmetic if either factor pair is proportional, even when the waves differ elsewhere. Both the prime operations and the Fourier modes have to see the difference. The [checker](verify281.py) separates the ratios in the first column and the first row for every pair by interval cross multiplication. Thus, under the single rank-one hypothesis, every noiseless mixture with both weights nonzero has rank two in this rectangle.

This algebra works for any two outer products. The present error bounds and mixture conventions are for real positive weights. The statement about infinite waves uses the same assumptions as [273](STUDY273.md) and [280](STUDY280.md). The earlier odd existence and simplicity arguments cover only IDs 0–11. Those 66 pairs are separated even down to the 1% minimum tested here. The other 64 levels remain conditional. Pairings reuse levels and are not independent statistical trials.

## How the Compass decides

At runtime the [reader](verify281.py) takes a vector of 46 readings in quarter ticks of 10⁻¹⁶. It widens every reading by ε = 0.0001, propagates intervals and marks minors whose entire interval excludes zero. Record every raw coefficient used by each marked minor. Find the minimum number of raw addresses touching all marked minors, stopping at three.

* Zero leaves rank one possible under this screen.
* One leaves a shared bad reading as a possible explanation of the alarms.
* Two or more exclude **every** single rank-one source with one arbitrary replacement. At least one nonzero minor would survive whichever reading was removed.

With an explicit promise of either a single or one of the guaranteed mixtures, this gives a two-way classification. Outside that promise the first two outcomes are abstentions. They do not certify a specific fault. Even a clean-looking result cannot distinguish an unchanged reading from a fault that returned exactly its expected value.

**Why test two deleted addresses?** Suppose a proposed mixture and a single can give the same observations. Remove the bad slot of each explanation. Elsewhere their underlying raw values differ by at most 2ε. So inflate the mixture boxes by 2ε, then find a minor excluding zero and avoiding both deleted slots. Its determinant would have to vanish on the single. This contradiction certifies separation and also ensures the runtime reader can reject the single after the mixture suffers its own replacement.

For each weight interval the verifier encloses the matrices at the two endpoints L,R, including the 2ε enlargement. The determinant between them is quadratic. With interpolation parameter x it has weights (1−x)², x(1−x), x² on det L, the cross term and det R. The cross term is the sum of the two mixed determinants obtained by taking one row from each endpoint. Requiring all three enclosures strictly on the same side of zero suffices throughout. All computations use integer endpoints and positive denominator clearing. This is a sufficient test. A failed test need not be a real overlap.

## Results

| Minimum share of either wave | Guaranteed pairs | Unresolved | Guaranteed within IDs 0–11 |
| --- | ---: | ---: | ---: |
| 50% | 2,850 | 0 | 66 |
| 25% | 2,850 | 0 | 66 |
| 10% | 2,847 | 3 | 66 |
| 1% | 2,704 | 146 | 66 |

The [independent audit](audit281.py) derives the layout again and checks all 1,035 distinct two-slot deletions on all 2,850 central bands. This covers coincident faults and fewer faults by inclusion. Of 2,949,750 checks, the [minimum](audit281.json) is seven surviving minors. On IDs 29 and 61, 29 minors certify the entire central range. Removing tests using (2,1) or (16,13) leaves seven. They may share other readings. At 10% the three unresolved pairs are 29 + 61, 36 + 49 and 49 + 57.

The [full scores](score281.json) retain every pair, equal-weight witness mask, error-range classification, catalogue comparison and injection count. The following checks separate different explanations of success.

* All 76 midpoint singles passed without a mixture flag. Replacing one position at a time by adding ±9 produced 3,496 corrupted singles. Every one raised at least one alarm, yet none raised the robust mixture flag. All 2,850 equal midpoint mixtures also passed their detection replay with a rotating fault. The arbitrary-value guarantee follows from the deletion argument above.
* The three-prime square alone alarms on 2,845 equal pairs. Its nine minors all touch the unit reading, since every pair of two-element subsets of three prime indices intersects and each diagonal uses the unit. The deletion test certifies zero fault-tolerant pairs on this square. One shared measurement can undermine all nine. This does not prove that a decoder using correlated values must fail.
* A direct catalogue check also separates all equal mixtures at the same raw access. Every mixture differs from every stored single on at least 39 coordinates even after including both error allowances. The rank reader instead rejects any single with a rank-at-most-one response. That larger rival class and the continuous guarantee are the benefits here. No speedup or autonomy advantage was established.
* The [exact control](audit281.py) reproduces the same array of areas after dividing by w(1−w) at five shares. Making the row factors proportional hides a second column direction. A coherent cross-talk fault that injects the other source into the channel gives exactly the same record as a physical mixture. No downstream computation on that record can locate the injection.

## Implication

A second direction in accessible arithmetic is a property of the observed signal. Attributing that direction to the world requires an intervention. A decisive next test would change the instrument path while keeping the physical sources fixed, then change a source while keeping the path fixed. A second channel sharing the same upstream contamination would inherit the ambiguity. The current archive has no independent optical or physical path.

Replay in this directory with managed disk Scratch using `bash ../compass_cpu.sh verify281.py --check`, `bash ../compass_cpu.sh audit281.py --check` and `bash ../compass_cpu.sh plot281.py --check`. Numerical checks use standard Python. The chart uses Pillow and DejaVu Sans. No Lean or new existence certificate was produced.

Carrier: catalytic_tape
Geometry: exterior products and the raw coordinates shared by their witnesses
Tape-native loop: borrow coefficient slots, inject adversarial readings, extract evidence and verify exact restoration
Repro: bash ../compass_cpu.sh verify281.py --check
Hardware dependency: none
