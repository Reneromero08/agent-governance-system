# Study 283. How much access breaks synchronization?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify283.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify access that separates synchronized injection from source
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: synthetic signed coefficient access with public phase commands and optional monitor paths
Research-Gate: diagnostic on a finite access menu and reused intervals, no transfer or deployment claim

**A protected monitor after the first phase switch and before the addition suffices. Five matched coefficient addresses are enough on this archive.** An extra public sign command on its own leaves both stories identical. A tap before any modulation sees the source but cannot distinguish its amplitude from an unknown offset. The useful monitor has both properties. It sees a signal the injector cannot rewrite and it sees that signal change in a known way.

The [plan](PLAN283.md), [anonymous access search](design283.py), [pilot record](access283.json), [subset search](select283.py) and [chosen addresses](choice283.json) were committed in `bc4d943af` before fault replay. These are simulated signed readings from the 76 existing levels, no new bands or physical instruments.

![Protected tap and the weakest third separation](TAP283.png)

## The two worlds

Use the normalized coefficient records from [280](STUDY280.md) and [281](STUDY281.md). Let L = w(B−A). A genuine upstream mixture has source A+L and zero local addition. The rival has source A and supplies the missing contribution locally. This is the synchronized failure case of [282](STUDY282.md). Each world gives the same unit-normalized passive record. The question assumes these two explanations. It does not establish that two physical waves exist or that the archive contains a repeated eigenvalue.

In order along the path the controls are P, an additional public R, the summing point, and Q. Use signs p,r,q ∈ {−1,+1}. The synchronized injector supplies prL. For **every command** the main readings therefore coincide before disturbances.

    genuine       qrp(A+L)
    injected      q(rpA + rpL)

An adaptive choice of the next command cannot break equality of the histories. The optional monitor after P reads p(A+L) or pA. The missing term is now visible to one reader only. If an injector can also write pL into this monitor, or enters upstream of it, the ambiguity returns exactly. A fully public control can work here because the protected location limits where the signal can enter.

## What the Compass selected

We supplied the circuit menu, an independent calibration input for the source and for synchronized addition, the binary grammar, drift and fault model, and an interval comparison goal. The designer sees only command numbers and exact unit response pairs. It factors each candidate into a sign sequence and a response direction in the two input coordinates. It compares directions with the main reader, then finds deletion-resistant time contrasts. It receives no placement names or spectra in this step. The later address selection uses the entire archive.

| Candidate observation | Source and synchronized addition, up to sign | Result |
|---|---|---|
| Main, pre-Q copy, reversed copy | (1,1) | One direction even with the third switch |
| Unmodulated input | (1,0) | Its constant trace is absorbed by the offset |
| After P | (1,0) | Independent direction survives drift and faults |

The main axis is (1,1). The constant tap could contribute only a constant in time, so no combination of rejected taps suffices. Moving the selected tap across the summing point while keeping its sign pattern removed every successful design. A hand-chosen protected path and the same schedule would work equally well.

**Invariant.** After removing the space of allowable nuisance responses, the source and the injected signal must have linearly independent response columns. Otherwise an unknown source can absorb the injection. With one arbitrary time per path, independence must persist after deleting any two times per path, one fault position for each rival explanation. With bounded noise, the remaining separation must also exceed the error. This combines the rank idea in 280 with the fault accounting in 281. The matrix now describes *where* a contribution enters.

## Time and cost

The chosen commands are 0,1,0,1,1,0. Both paths see +,−,+,−,−,+. P changes four times, R and Q stay fixed. Of 32,768 six-frame programs starting at rest, 3,200 work on the chosen tap. The learner searched from three frames. In five or fewer frames one sign occurs at most twice. Deleting those frames makes a path constant, losing it to its own unknown offset. This lower bound is for the per-path amplitude task with binary modulation and independent drift.

Each path at each address has signed response x times the sign, plus its own arbitrary offset and linear time drift. The remaining absolute error is at most ε = 0.0001 except at one arbitrary time for each path and address. One further coefficient address can fail altogether. Normalization is fixed before all readings. Relative scale, sign, timing, address correspondence and protection of the selected monitor are assumed.

The [reader](verify283.py) takes linear combinations annihilating offset and slope. For each possible bad time it intersects the remaining amplitude constraints, then takes the hull over those alternatives. Any two feasible amplitudes differ by at most 2ε/(2/3) = 0.0003, since the selected contrasts retain margin 2/3 after every two-time deletion. The [audit](audit283.py) checks those contrasts and an explicit worst deletion. At zero-based times other than 1 and 5, the sign differs from (5−2t)/3 by at most 2/3. No higher uniform margin is possible for that sequence.

Flag an address when the two amplitude intervals are disjoint or a path is internally inconsistent. Under a genuine signal at most one address can flag. If the true local contribution exceeds **0.0006** in magnitude, a functioning address must flag. Three such addresses guarantee two flags even after losing one. The audit also constructs paired ambiguous time traces exactly at 0.0006 for unrestricted unknown amplitudes. This is a per-address obstruction. A catalogue-aware decoder could exploit additional constraints.

The calibration table costs 8 settings × 5 paths × 2 pilot inputs = 80 exact scalars, with no calibration uncertainty. Deployment uses six frames × five matched addresses × two paths = **60 scalar readings**, of which 30 are monitor readings. Full coverage would use 552. This count assumes selective access. The earlier inversions and storage of 76 × 46 intervals for choosing addresses are additional. No new inversion or hardware timing was performed.

## Why five

At 1% replacement call a pair blind at an address if the distance between its two archived coefficient intervals is at most 0.06. Each address therefore has a set of blind pairs. The sufficient rule is that every distinct pair must be visible at least three times.

* All 15,180 triples and 163,185 quartets failed. The first successful five in stored lexicographic order were **(1,1), (2,0), (9,2), (11,10), (13,0)**. The [designer](select283.py) visited 333,923 subsets including 155,557 unsuccessful fives. There is no uniqueness claim.
* Independent check. Four addresses work exactly when their blind sets are pairwise disjoint. Among 1,035 address pairs the [graph](audit283.json) has six disjointness edges and zero triangles. Five addresses work when no three of their blind sets share a pair. All ten triple intersections of the chosen set are empty.
* IDs 13 and 61 set the smallest third-largest interval gap, 0.061410712920801. Thus any replacement strictly above approximately 0.97703% suffices here. The full 46-address sufficient threshold is about 0.08897%. Both are properties of the present bounds and decision rule. The first five stored addresses guarantee 2,778/2,850 pairs. Shifting the selected set by one index on both paths guarantees 2,839.

Five is minimal for this comparison on this archive at 1%. Outside the archive even one omitted nonunit address can hide one of exactly three affected channels. Lose a second channel on the injected side and counterfeit the third on the genuine side. Both observations now agree. This example concerns unrestricted coefficient vectors. If every possible change has at least three sufficiently strong nonunit coordinates but their positions are arbitrary, all 45 nonunit addresses are needed for this direct coordinate rule. More general projections are a separate question.

## Replay and limits

[Replay records](score283.json) cover both orders at 1%, with midpoint inputs, independent time errors, large offset and drift, a replaced time per path per address and a targeted address exchanged between explanations. These examples illustrate the interval proof, which covers the entire 1% to 99% range including equal mixtures.

| Test | Outcome |
|---|---:|
| Genuine classified correctly | 5,700/5,700 |
| Synchronized injection detected | 5,700/5,700 |
| Both decisions correct on ordered pairs among IDs 0–11 | 132/132 |
| Genuine records falsely flagged after cycling monitor addresses only | 5,700/5,700 |
| Injector can write the missing term on the monitor | 5,700/5,700 identical records |

Only the first twelve levels inherit the earlier odd-wave enclosure arguments. The other levels are conditional projections. The design used all individual records and derives all pairwise gaps. This is a closed-archive result. The untrusted monitor and misbinding controls expose different vulnerabilities. A common false source can erase a distinction, while wrong channel correspondence can manufacture one. No independent assurance of monitor integrity follows from the two paths alone.

Run `bash ../compass_cpu.sh SCRIPT --check` in this directory with managed disk Scratch, replacing SCRIPT successively with `design283.py`, `select283.py`, `verify283.py`, `audit283.py` and `plot283.py`. The chart uses Pillow and DejaVu Sans. The other checks use standard Python. There is no new Lean or PDE certificate.

Carrier: catalytic_tape
Geometry: independent response directions after removing drift and fault locations
Tape-native loop: borrow monitor signs, challenge the input, compare and restore
Repro: bash ../compass_cpu.sh verify283.py --check
Hardware dependency: none
