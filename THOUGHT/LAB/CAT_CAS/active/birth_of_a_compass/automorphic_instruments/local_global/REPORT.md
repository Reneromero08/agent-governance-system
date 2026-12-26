# Eight waves agree at every modulus

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: discover global lattice ambiguity hidden by every local quadratic measurement
OFF-FRAME: binary integral positive forms, unlabelled congruence counts, one minimum and binary spatial cutoffs

Research-Gate: diagnostic theorem and transfer. Replayed. No tuning, optimization, hardware advantage or priority claim.

**The Compass recovered the field in every case, yet even perfect knowledge of all the unlabelled modular quadratic spaces could not identify the wave.** The remaining choices are local orientations that cannot all be changed independently by one integer basis. Asking whether a second spatial direction has appeared below a cutoff resolved each case with one to three bits.

![Four local signs and eight waves](SIGNS.png)

[Plan](PLAN.md) · [Proof and bounds](LAW.md) · [Committed policy](policy.json) · [Forecasts](sealed.json) · [Checks](audit.json) · [Heat comparison](heat.json) · [Replay](replay.sh)

## A concrete ambiguity

The two orange rows are

    210 X² + 121 XY + 280 Y²
    210 X² + 191 XY + 306 Y².

Both have discriminant −220559. For every modulus there is an invertible relabeling of the coordinates carrying one form to the other. Both have shortest squared length 210. Neither represents **any** of the 564 primes through 4096, so even those extra shell counts agree. But at 280 the first lattice gains an independent vector and the second still has only one occupied direction. In their normalized complex series at 6+2i the values already differ by more than 0.15.

Why eight? The four prime factors of 210 contribute four binary choices of local root. That gives the 16 vertices of a tesseract. Reversing all four signs at once is a global reflection. The eight opposite pairs describe different integral lattices. The drawing fixes the sign at 2 and displays the other three relative signs. For squarefree minimum a with k prime factors, the [argument](LAW.md) gives 2^(k−1) waves under its hypotheses. The sign count grows without bound. For instance take successively larger squarefree a and D=4a(a+1)−1. This family only needs integral discriminants, not primality of D.

## What was supplied and what was recovered

The reader knows a reduced, positive integral binary form with 0<b<a<c, odd b, negative discriminant −D with D≤524288 and coprime to a. It receives the shortest norm and 31 counts of modular zeros, with no marked coordinates. The authors chose the cohort by rule. It spans 14 prime discriminants and all 52 candidate lattices for the selected minima and discriminants. The observer receives no roster or discriminant list. It uses elementary quadratic residue theory and a supplied binary decision interface. [Source](source.py) and [reader](ask.py) run separately. After imports the reader restricts file opens to the anonymous observations and output. It caches identical local inputs. The [predictor](predict.py) opens the sealed policy and reply bits, then checks a sufficient domain for its tail estimate after choosing the lattice. The source answers the committed tree without making the raw second norm available.

| Number of prime factors | Groups | Lattices per group | Worst-case bits per lattice |
|---|---:|---:|---:|
| 2 | 6 | 2 | 1 |
| 3 | 6 | 4 | 2 |
| 4 | 2 | 8 | 3 |

* All 14 discriminants were unique in the declared search. The 22 unseen modular counts per lattice matched on all 1,144 checks.
* The full spatial addresses were correct on 52/52. Removing the last reply leaves two alternatives in every case. All 98 within-group pairs passed explicit transport modulo 9,081,072,000. The [proof](LAW.md) extends the maps to every modulus.
* All 29,328 held-out prime counts agreed, including 505 nonzero ones. Two pairs remained tied at this prime budget. We saw 274 nonzero counts at primes congruent to 3 modulo 4 in 45 records. Importing the [previous odd Gaussian norm rule](../uniform_picard/REPORT.md) would discard real observations.
* All 104 complex predictions agreed within the sealed 10⁻⁸ criterion. The maximum absolute difference bounds were below 1.01·10⁻¹² at 6+2i and 2.26·10⁻²⁴ at 1/2+1.25i. The forecast intervals separated all 98 pairs at each point. The first comparison used a direct infinite-series enclosure. The second used the same functional equation at the reflected point with a different summation split. The [Epstein functional equation](https://encyclopediaofmath.org/wiki/Epstein_zeta-function) is supplied mathematically, with scale set by the recovered discriminant.

Each modular observation forgets the basis. A sensor identifying individual global integer vectors has strictly more access. The proof concerns unlabelled quadratic spaces and their compatible local relabelings. It does not say that two distinct automorphic eigenforms have all the same Euler factors.

## Where the hidden signs reappear

In a **post-score** test we separated the normalized heat sum into its two axes and the terms coupling them. Neither axis carries the missing orientation. The first mixed term orders all candidates, with the higher terms changing each predicted difference by less than 1% of its leading value. [Montgomery's Lemma 4](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/5DBECC9443FE5D2E9722D50F9DB6FAE5/S0017089500007047a.pdf/minimal_theta_functions.pdf#page=6) already establishes strict ordering at every positive temperature parameter in this region. The [error bound](LAW.md) quantifies a sufficient margin at the self-dual point.

Across 98 pairs the smallest measured separation there was 0.00033510264, between b=169 and b=181 at D=220919. An absolute reading error bounded by 2⁻¹³ separates all pairs when a and D are known. A 2⁻¹² guarantee permits an overlap for that pair. This is an absolute precision comparison, not a claim that transmitting a real number is cheaper than three binary answers.

## Cost and boundary

The initial query included 52 minima and 1,612 modular counts. Enumerating the skew domains used 45,676 integer sites to measure minima and 8,111,532 modular sites. The balanced policy used 108 additional binary replies across the cohort, recomputing counts over 3,780 sites. Testing the smallest remaining cutoff first takes 136 replies for these same cases. One unrestricted second-minimum measurement per record would suffice. The information lower bound charges binary replies only. Grading separately spent another 8,111,532 modular sites on basis controls and 43,668,664 sites on held-out local tests, plus the [spatial and analytic checks](validate.py). No cost advantage over unrestricted enumeration is inferred.

[Lean](Local.lean) and [FormalGen](kernel.json) verified three algebraic steps. All analytic intervals and the orbit count have separate arguments. The early post-score heat script resolved a sibling module with the same name and stopped before calculation. The corrected import was pinned before any heat score. Replay with the Lab Python environment, python-flint, Pillow, DejaVu fonts, FormalGen and Lean. One low-priority process uses the existing four-CPU affinity limit.

The global series here is an Epstein zeta function for one lattice. Its coefficients need not multiply on coprime inputs. In the displayed family no lattice even represents 1. The next Primon question is how to recover the **multiplicative combinations** from spatial observations without handing the reader the ideal class group. A successful reader should predict prime actions and the complex response on withheld classes, including the four records with no visible prime through 4096. The [earlier prime return result](../prime_return/REPORT.md) gives a comparison when the ideal arithmetic is supplied.

Carrier: software_orbit
Geometry: local isometries, incompatible choices of orientation and global theta shells
Tape-native loop: census modular zeros, derive candidate lattices, request cutoffs, predict prime shells and infinite Mellin values
Repro: bash replay.sh
Hardware dependency: none
