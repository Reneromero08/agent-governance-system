# Study 285. A source verdict without a wire map

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify285.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 attribute a second component with unresolved wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: binary decision on signed synthetic coefficient paths

Research-Gate: diagnostic fault theorem and closed-archive falsification only

**Yes for one failed monitor wire.** Of seven readings, genuine mixtures must match at least six across the two paths. A synchronized injection can match at most five under the archive assumptions, even with one arbitrary monitor wire. No channel identification or pure calibration presentations are required. The guarantee covers every ordered pair of distinct levels and every replacement share from 1% to 99%.

**A fault on both sides changes the answer.** We constructed an injection that passes the same anonymous test at 1% with one failed address affecting both paths. The fault can manufacture two matches. This defeats this test, leaving open what a more informed observer could recover.

![Anonymous decisions and the paired failure](MATCH285.png)

## Two experiments with identical main readings

Use the [Study 283](STUDY283.md) location model with the seven [Study 284](STUDY284.md) coefficient addresses on both paths. A and B denote normalized signed vectors. At share w the main amplitude is M = (1−w)A + wB in both explanations. The protected monitor sees M for a genuine second component and A for injection after the monitor. Upstream addition or access to the whole monitor makes these explanations observationally identical. All 5,700 shared-contamination controls agreed.

The reader receives six-frame streams, the common time program, bounds and the permitted number of bad wires. It sees no archive values, level ID, correspondence, bad-wire label or calibration records. The signed scale and time synchronization remain known. Study 283's offset, linear drift, noise up to 0.0001 and one arbitrary time per path and coefficient still apply. One further monitor stream can be arbitrary throughout. We also test the stronger case of one address with arbitrary streams on both paths.

## The invariant is the number of matches that must be missing

Take the interval for each amplitude from the earlier six-frame reader. Join a main interval to a monitor interval if they intersect. A failed read with no interval has no edges. Let ν be the maximum number of disjoint edges. The reader only needs the number. Relabeling either path preserves ν. Equivalently, the number of unmatched main readings is

    n − ν = max over sets U of main readings of ( |U| − |neighbors of U| ).

This is Hall deficiency. It counts how many readings cannot be explained even under the most favorable assignment. Two explanations can disagree about which channel failed yet agree on the cause of the signal.

With f failed monitor streams a genuine signal has ν ≥ n−f. Each altered column can create at most one match. Thus a healthy injection with ν ≤ n−2f−1 remains distinguishable after those faults. For n = 7 and f = 1 we must exclude five simultaneous healthy matches. With paired failures, erasing the affected row and column leaves a graph in which only four healthy edges may suffice to fool the test. A damaged row and column can each add a separate edge.

## What ran

The [plan](PLAN285.md) was committed at `a9cc35d5a`. The [replay](verify285.py) uses the same 76 archived levels at 1% replacement and midpoint inputs. It scrambles the monitor, then tests every ordered copy of one complete monitor trace onto a different wire. For each of 42 fixed faults, all 5,700 directed mixtures are tested in each class. For wires a and b, swapping their routes and reversing the copy direction leaves the same two copies of a. The code checks this identity on the six raw readings throughout, then restores the borrowed stream. Even the full history under this copy model cannot distinguish the two fault locations.

| Outcome | Genuine | Injection |
|---|---:|---:|
| Correct decisions | 239,400/239,400 | 239,400/239,400 |
| Observed matches | 6 or 7 | 0, 1 or 2 |
| Pairs correct under every copy, first twelve levels | 132/132 | 132/132 |
| Remaining 64, within group | 4,032/4,032 | 4,032/4,032 |
| Across groups | 1,536/1,536 | 1,536/1,536 |

The [counts](score285.json) reuse the same wave pairs for each fault. They are dependent tests. Comparing scrambled channels position by position falsely rejected all 5,700 genuine cases even before copying.

## Why the whole interval of shares is covered

A functioning decoded interval contains its true amplitude and has diameter at most 0.00030. An overlap requires a true difference of at most 0.00060. For main address i and monitor address j the necessary condition for injection is

    |(1−w)Aᵢ + wBᵢ − Aⱼ| ≤ 0.00060.

For i = j this reduces to w |Bᵢ−Aᵢ| ≤ 0.00060. Using independent copies of Aᵢ on the two paths destroys this cancellation. We retained the [loose calculation](bound285.json) that left 104 pairs unresolved even for the known five at 1%. The [shared-source calculation](shared285.py) restores Study 283's known-order result. Both use the same deployed reader.

Each possible edge occupies a closed interval of shares, determined by two linear inequalities. The sweep includes both ends at ties and checks every edge arrival. Removing edges alone cannot increase the matching number. There is no sampling grid for the primary result. The [audit](audit285.py) independently computed Hall deficiency and added all possible corrupt endpoint edges on 5,650 graph records across the two calculations.

| Addresses on main and monitor | Unresolved at 1%, monitor fault | Unresolved over 1%–99%, monitor fault | Unresolved over 1%–99%, paired fault |
|---|---:|---:|---:|
| Five and five, labelled | 0 | 0 | 0 |
| Five and five, anonymous | 0 | 21 | 704 |
| Five and seven, anonymous | 4 | 63 | 1,315 |
| Seven and seven, anonymous | 0 | 1 | 11 |
| Seven and seven, with joint consistency proof | 0 | **0** | **7** |

These are counts out of 5,700 left open by bounds. Five against five assumes the correct subset can be selected before the wires are anonymized. Extra unlabelled monitor choices alone can give an adversary more ways to match. Merely counting rows with any possible match leaves two cases open on seven against seven for a monitor fault. On all 46 addresses the coarse ten-slab row bound left 971 cases open for a paired fault. That comparison measures looseness of the bound. It says nothing about optimal use of 46 channels.

### The exceptional pair, 49 into 8

The [edge sweep](shared285.json) allowed three five-edge matchings. Number the seven slots from zero in the order (1,1), (2,0), (9,2), (11,10), (13,0), (13,13), (18,4). All three use 0→0 and 1→1. The other edges are

* 2→3, 3→4, 4→2
* 2→3, 3→4, 4→5
* 2→3, 4→2, 5→6

A single A and a single share must satisfy every edge together. Propagating the overlap inequalities through shared coefficients eliminates the first and third alternatives. The middle chain can still pass that relaxation near 37% replacement. The exact partner identities of Study 284 constrain the same source simultaneously. With x = A₀ and y = A₁ we have y = x²−1, A₅ = xA₄ and A₆ = yA₂. Enforcing these rules eliminates the chain.

The [certificate](audit285.json) records 12 excluded subintervals for that chain. For each possible matching the audit intersects the share ranges, rounds bounds outward in integer ticks, propagates constraints, and bisects only unresolved intervals. It rejects only on an empty intersection. Reaching the depth limit leaves a case unresolved. This arithmetic argument was derived after the loose bound failed. It does not change the reader. In particular the instrument never has to identify level 49 or estimate x.

## How a paired fault fools it

Seven pairs remain open under the stronger fault model after joint checking. The [witness](witness285.py) tests local coefficient points within the boxes of levels 57 and 38, obeying all three product relations. At 1% the four differences for 1→1, 2→2, 5→4 and 6→6 are approximately 0.000054, −0.000546, 0.000244 and 0.000513. Using the affine drift and distinct possible bad times from [283](audit283.py), each pair of six-frame records admits an overlapping value. Failing address 0 on both paths adds 0→3 and 3→0. The [result](witness285.json) goes from four matches to six, a false acceptance. The labelled test still rejects. No exact global wave realization of those local points is claimed.

Outside the archive a simple obstruction is possible even with no bad wires. Take A = (1,3,5,6,7,8,9) and B = (5,−1,5,6,7,8,9). At 50% the mixture just exchanges the first two entries of A. An anonymous monitor can then give exactly the same readings in both worlds. This example concerns unrestricted vectors.

## Cost and limits

Seven channels × two paths × six frames cost **84 scalars per decision**, with zero wire-calibration records. Known wiring costs 60. Both assume the old instrument design, including 80 pilot scalars and prior archive work. Five against seven costs 72 and the full bank 552. The earlier wiring calibration used 504 scalars in its replay, or 84 by its clean two-level bound. Its guarantee assumes functioning wires during calibration. There is no run-time or hardware performance claim.

The finite calculations use the existing 76 projections. Only the first twelve inherit the earlier wave enclosure arguments. The continuous proof is conditional on the archival boxes, pure source arithmetic, the signed sensor model and the two allowed causes. The synthetic copy replay and the analytical guarantee are different evidence. No new bands, independent population, Lean proof or physical black-hole observation.

Run `bash ../compass_cpu.sh SCRIPT --check` here with managed disk Scratch for bound285.py, shared285.py, verify285.py, audit285.py, witness285.py and plot285.py. The chart needs Pillow and DejaVu Sans.

Carrier: catalytic_tape
Geometry: maximum compatible matching after forgetting coefficient order
Tape-native loop: borrow a wire, copy a neighbor, test agreement and restore
Repro: bash ../compass_cpu.sh verify285.py --check
Hardware dependency: none
